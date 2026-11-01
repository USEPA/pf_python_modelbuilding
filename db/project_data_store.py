"""Durable, versioned project data. These collections are not disposable caches.

Readers pin one verified import for their lifetime. SQL rows retain their original
field names and lossless Python values; large fields are resolved transparently.
No module import creates a network connection.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import struct
import time as monotonic_time
import uuid
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from typing import Any, Iterable

from db.mongo_hosts import normalize_mongo_hosts

try:
    from pymongo.errors import PyMongoError
except ImportError:
    class PyMongoError(Exception):
        pass

SCHEMA_VERSION = 1
PREFIX = "pf_project_"
VALUE_LIMIT_BYTES = 4 * 1024 * 1024
CHUNK_SIZE_BYTES = 8 * 1024 * 1024
DOCUMENT_TARGET_BYTES = 12 * 1024 * 1024
TYPE_KEY = "__pf_type__"
ALLOWED_SCHEMAS = frozenset({"qsar_datasets", "qsar_descriptors", "qsar_models", "exp_prop"})
EXCLUDED_TABLES = frozenset({
    "qsar_models.qsar_predicted_neighbors", "qsar_models.qsar_predicted_ad_estimates",
    "qsar_models.prediction_reports", "qsar_models.predictions_dashboard",
})
# Explicitly reviewed source tables. A future table must be reviewed here before
# it can silently enlarge a migration (derived report tables can exceed 1 TB).
PROJECT_TABLES = frozenset({
    "exp_prop.literature_sources", "exp_prop.parameter_values", "exp_prop.parameters",
    "exp_prop.parameters_acceptable_units", "exp_prop.properties", "exp_prop.properties_acceptable_parameters",
    "exp_prop.properties_acceptable_units", "exp_prop.properties_in_categories", "exp_prop.property_categories",
    "exp_prop.property_values", "exp_prop.public_sources", "exp_prop.source_chemicals", "exp_prop.units",
    "qsar_datasets.data_point_contributors", "qsar_datasets.data_points", "qsar_datasets.data_points_in_splittings",
    "qsar_datasets.datasets", "qsar_datasets.datasets_in_cheminformatics_modules", "qsar_datasets.datasets_in_dashboard",
    "qsar_datasets.properties", "qsar_datasets.properties_in_categories", "qsar_datasets.property_categories",
    "qsar_datasets.splittings", "qsar_datasets.units",
    "qsar_descriptors.compounds", "qsar_descriptors.descriptor_sets", "qsar_descriptors.descriptor_values",
    "qsar_models.ad_methods", "qsar_models.config", "qsar_models.descriptor_embeddings",
    "qsar_models.dsstox_other_casrns", "qsar_models.dsstox_records", "qsar_models.dsstox_snapshots",
    "qsar_models.file_types", "qsar_models.methods", "qsar_models.model_bytes", "qsar_models.model_files",
    "qsar_models.model_sets", "qsar_models.model_statistics", "qsar_models.models",
    "qsar_models.models_in_consensus_models", "qsar_models.models_in_model_sets", "qsar_models.predictions",
    "qsar_models.sources", "qsar_models.statistics", "qsar_models.model_set_reports", "qsar_models.bobs",
})

COLLATION_COLLECTION = PREFIX + "collation_mappings"
SORT_KEY_COLLECTION = PREFIX + "sort_keys"


def _source_identity(source):
    return {key: source.get(key) for key in ("snapshot", "database", "host", "port")}


def _requires_canonical_order(manifest):
    return bool(manifest.get("canonical_order", {}).get("required") or (
        any(item["table"] == "qsar_datasets.data_points" for item in manifest.get("tables", []))
        and manifest.get("source", {}).get("snapshot") and manifest.get("source", {}).get("database")))


def _canonical_reference(database, manifest):
    reference = database[COLLATION_COLLECTION].find_one({"_id": manifest["_id"], "state": "verified"})
    attached = manifest.get("canonical_order")
    if not reference or not attached:
        if _requires_canonical_order(manifest):
            raise ProjectDataUnavailableError("Verified source collation order has not been attached to this import")
        return None
    if (reference.get("source") != _source_identity(manifest.get("source", {}))
            or any(reference.get(key) != attached.get(key) for key in ("mapping_id", "count", "sha256"))):
        raise ProjectDataIntegrityError("Source collation order does not match the project import")
    return reference


def _verify_canonical_rows(database, reference, progress=None):
    digest, count = hashlib.sha256(), 0
    cursor = database[SORT_KEY_COLLECTION].find({"version": reference["_id"], "mapping_id": reference["mapping_id"]}).sort([("rank", 1)])
    if hasattr(cursor, "batch_size"):
        cursor = cursor.batch_size(10000)
    try:
        for item in cursor:
            if item.get("rank") != count or not isinstance(item.get("canon_qsar_smiles"), (str, type(None))):
                raise ProjectDataIntegrityError("Source collation ranks are incomplete or invalid")
            update_row_hash(digest, {"rank": count, "canon_qsar_smiles": item["canon_qsar_smiles"]})
            count += 1
            if progress and count % 50000 == 0:
                progress("collation_verify_progress", version=reference["_id"], rows=count)
    finally:
        if hasattr(cursor, "close"):
            cursor.close()
    if count != reference["count"] or digest.hexdigest() != reference["sha256"]:
        raise ProjectDataIntegrityError("Source collation ranks failed their integrity check")
    return reference


class ProjectDataUnavailableError(RuntimeError):
    """A complete, verified project data version is unavailable."""


class ProjectDataIntegrityError(ProjectDataUnavailableError):
    """Stored project data conclusively failed an integrity check."""


def validate_table(table: str) -> str:
    if not re.fullmatch(r"[a-z_][a-z_0-9]*\.[a-z_][a-z_0-9]*", table):
        raise ValueError("Expected a schema-qualified project table")
    if table not in PROJECT_TABLES:
        raise ValueError("Table is outside the project migration scope")
    return table


def table_collection_name(table: str) -> str:
    return PREFIX + validate_table(table).replace(".", "__")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def encode_value(value: Any) -> Any:
    """Encode values without BSON's datetime precision or Decimal restrictions."""
    tag = lambda kind, **data: {TYPE_KEY: kind, **data}
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value if -(2**63) <= value < 2**63 else tag("int", value=str(value))
    if isinstance(value, float):
        return value if math.isfinite(value) else tag("float", bits=struct.pack("!d", value).hex())
    if isinstance(value, Decimal):
        return tag("decimal", value=str(value))
    if isinstance(value, datetime):
        return tag("datetime", value=value.isoformat(timespec="microseconds"), fold=value.fold)
    if isinstance(value, date):
        return tag("date", value=value.isoformat())
    if isinstance(value, time):
        return tag("time", value=value.isoformat(timespec="microseconds"), fold=value.fold)
    if isinstance(value, timedelta):
        return tag("timedelta", days=value.days, seconds=value.seconds, microseconds=value.microseconds)
    if isinstance(value, uuid.UUID):
        return tag("uuid", value=str(value))
    if isinstance(value, (bytes, bytearray, memoryview)):
        kind = "memoryview" if isinstance(value, memoryview) else type(value).__name__
        return tag(kind, value=base64.b64encode(bytes(value)).decode("ascii"))
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            return tag("mapping", items=[[encode_value(key), encode_value(item)] for key, item in value.items()])
        if TYPE_KEY in value or any(key.startswith("$") or "." in key for key in value):
            return tag("mapping", items=[[key, encode_value(item)] for key, item in value.items()])
        return {key: encode_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [encode_value(item) for item in value]
    if isinstance(value, tuple):
        return tag("tuple", items=[encode_value(item) for item in value])
    raise TypeError(f"Unsupported project data type: {type(value).__name__}")


def decode_value(value: Any, blob_loader=None) -> Any:
    try:
        return _decode_value(value, blob_loader)
    except ProjectDataUnavailableError:
        raise
    except (KeyError, TypeError, ValueError, ArithmeticError, struct.error):
        raise ProjectDataIntegrityError("Project data value encoding is invalid") from None


def _decode_value(value: Any, blob_loader=None) -> Any:
    if isinstance(value, list):
        return [decode_value(item, blob_loader) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get(TYPE_KEY)
    if not kind:
        return {key: decode_value(item, blob_loader) for key, item in value.items()}
    if kind == "blob":
        if blob_loader is None:
            raise ProjectDataUnavailableError("A project data blob needs its repository")
        return decode_value(json.loads(blob_loader(value)), blob_loader)
    if kind == "int":
        return int(value["value"])
    if kind == "float":
        return struct.unpack("!d", bytes.fromhex(value["bits"]))[0]
    if kind == "decimal":
        return Decimal(value["value"])
    if kind == "datetime":
        return datetime.fromisoformat(value["value"]).replace(fold=value.get("fold", 0))
    if kind == "date":
        return date.fromisoformat(value["value"])
    if kind == "time":
        return time.fromisoformat(value["value"]).replace(fold=value.get("fold", 0))
    if kind == "timedelta":
        return timedelta(days=value["days"], seconds=value["seconds"], microseconds=value["microseconds"])
    if kind == "uuid":
        return uuid.UUID(value["value"])
    if kind in {"bytes", "bytearray", "memoryview"}:
        raw = base64.b64decode(value["value"], validate=True)
        return bytearray(raw) if kind == "bytearray" else memoryview(raw) if kind == "memoryview" else raw
    if kind == "mapping":
        return {decode_value(key, blob_loader): decode_value(item, blob_loader) for key, item in value["items"]}
    if kind == "tuple":
        return tuple(decode_value(item, blob_loader) for item in value["items"])
    raise ProjectDataIntegrityError("Unknown project data value encoding")


def canonical_row_bytes(row: dict) -> bytes:
    return _json_bytes(encode_value(row))


def update_row_hash(digest, row: dict) -> None:
    payload = canonical_row_bytes(row)
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)


def connect_project_mongo():
    """Use the shared Mongo credentials, independently of cache feature flags."""
    try:
        from pymongo import MongoClient
    except ImportError as exc:
        raise ProjectDataUnavailableError("pymongo is required for permanent project data") from exc
    user, password = os.getenv("MONGO_USER"), os.getenv("MONGO_PASSWORD")
    if bool(user) != bool(password):
        raise ProjectDataUnavailableError("Mongo authentication configuration is incomplete")
    kwargs = dict(
        host=normalize_mongo_hosts(os.getenv("MONGO_HOST", "localhost")),
        port=int(os.getenv("MONGO_PORT", "27017")),
        appname="predictor_project_data",
        serverSelectionTimeoutMS=int(os.getenv("MONGO_SERVER_SELECTION_TIMEOUT_MS", "10000")),
        connectTimeoutMS=int(os.getenv("MONGO_CONNECT_TIMEOUT_MS", "10000")),
        socketTimeoutMS=int(os.getenv("MONGO_SOCKET_TIMEOUT_MS", "120000")),
        compressors=os.getenv("MONGO_PROJECT_COMPRESSORS", "zlib"),
    )
    if user:
        kwargs.update(username=user, password=password, authSource=os.getenv("MONGO_AUTH_SOURCE", "admin"))
    client = None
    try:
        client = MongoClient(**kwargs)
        client.admin.command("ping")
        return client, client[os.getenv("MONGO_DATABASE", "predictor")]
    except Exception:
        if client is not None:
            try:
                client.close()
            except PyMongoError:
                pass
        raise ProjectDataUnavailableError("Permanent Mongo project data is unavailable") from None


def _filter_query(filters: dict | None) -> dict:
    result = {}
    for field, value in (filters or {}).items():
        if field in {"$and", "$or", "$nor"}:
            result[field] = [_filter_query(item) for item in value]
        elif field.startswith("$"):
            raise ValueError("Unsupported project row filter")
        elif isinstance(value, dict) and any(key.startswith("$") for key in value):
            operators = {}
            for op, operand in value.items():
                if op not in {"$in", "$nin", "$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$exists"}:
                    raise ValueError("Unsupported project row filter operator")
                operators[op] = [encode_value(item) for item in operand] if op in {"$in", "$nin"} else encode_value(operand)
            result["row." + field] = operators
        else:
            result["row." + field] = encode_value(value)
    return result


def _sort_fields(sort):
    if not sort:
        return [("ordinal", 1)]
    if isinstance(sort, str):
        sort = [(sort, 1)]
    elif isinstance(sort, tuple) and len(sort) == 2 and isinstance(sort[0], str):
        sort = [sort]
    return [("row." + item, 1) if isinstance(item, str) else ("row." + item[0], item[1]) for item in sort]


class MongoProjectRepository:
    _is_project_repository = True

    def __init__(self, database=None, version=None, client=None, require_verified=True, split_revision="active"):
        self._client = client
        if database is None:
            self._client, database = connect_project_mongo()
        self.database = database
        try:
            if version is None:
                version = os.getenv("PREDICTOR_DATA_VERSION") or None
            if version is None:
                active = database[PREFIX + "active"].find_one({"_id": "active"})
                version = active.get("version") if active else None
            self.version = version
            self._manifest = database[PREFIX + "imports"].find_one({"_id": version}) if version else None
            if not self._manifest or self._manifest.get("schema_version") != SCHEMA_VERSION:
                raise ProjectDataUnavailableError("No compatible project data version is available; migrate and activate one first")
            if require_verified and self._manifest.get("state") != "verified":
                raise ProjectDataUnavailableError("Project data version is incomplete or unverified")
            self._tables = {item["table"]: item for item in self._manifest["tables"]}
            self._canonical_ranks = {}
            self._canonical_mapping = None
            from db.mongo_split_data import resolve_revision
            selected_split = (os.getenv("PREDICTOR_SPLIT_REVISION") or "active") if split_revision == "active" else split_revision
            self.split_revision = resolve_revision(database, self.version, selected_split)
        except PyMongoError:
            self.close()
            raise ProjectDataUnavailableError("Permanent Mongo project data is unavailable") from None
        except Exception:
            self.close()
            raise

    def _read_blob(self, reference):
        if reference.get("version") != self.version:
            raise ProjectDataIntegrityError("Project blob belongs to another import")
        cursor, chunks = None, []
        try:
            cursor = self.database[PREFIX + "blobs"].find({"version": self.version, "blob_id": reference["blob_id"]}).sort([("chunk", 1)])
            for ordinal, item in enumerate(cursor):
                if item["chunk"] != ordinal:
                    raise ProjectDataIntegrityError("Project blob chunks are incomplete")
                chunks.append(bytes(item["data"]))
        except PyMongoError:
            raise ProjectDataUnavailableError("Permanent Mongo project data is unavailable") from None
        finally:
            if cursor is not None and hasattr(cursor, "close"):
                try:
                    cursor.close()
                except PyMongoError:
                    pass
        payload = b"".join(chunks)
        if len(chunks) != reference["chunks"] or len(payload) != reference["bytes"] or hashlib.sha256(payload).hexdigest() != reference["sha256"]:
            raise ProjectDataIntegrityError("Project blob failed its integrity check")
        return payload

    def get_blob(self, value):
        return decode_value(value, self._read_blob)

    def _iter_source_rows(self, table, filters=None, sort=None):
        validate_table(table)
        if table not in self._tables:
            raise ProjectDataUnavailableError(f"Table {table} is absent from this project data version")
        query = {"version": self.version, **_filter_query(filters)}
        cursor = None
        try:
            cursor = self.database[table_collection_name(table)].find(query).sort(_sort_fields(sort))
            if hasattr(cursor, "batch_size"):
                cursor = cursor.batch_size(10000)
            for document in cursor:
                yield decode_value(document["row"], self._read_blob)
        except PyMongoError:
            raise ProjectDataUnavailableError("Permanent Mongo project data is unavailable") from None
        finally:
            if cursor is not None and hasattr(cursor, "close"):
                try:
                    cursor.close()
                except PyMongoError:
                    pass

    def iter_rows(self, table, filters=None, sort=None):
        if table == "qsar_datasets.data_points_in_splittings" and self.split_revision is not None:
            from db.mongo_split_data import effective_rows
            yield from effective_rows(self, filters=filters, sort=sort)
        else:
            yield from self._iter_source_rows(table, filters=filters, sort=sort)

    def with_split_revision(self, revision):
        """Cheap non-owning view; closing it never closes the caller's client."""
        return MongoProjectRepository(database=self.database, version=self.version, split_revision=revision)

    def rows(self, table, filters=None, sort=None):
        return list(self.iter_rows(table, filters=filters, sort=sort))

    def one(self, table, filters=None):
        iterator = self.iter_rows(table, filters=filters)
        try:
            return next(iterator, None)
        finally:
            iterator.close()

    def sort_canonical_rows(self, rows, field="canon_qsar_smiles"):
        """Stable SQL collation order, captured from this exact source snapshot."""
        rows = list(rows)
        try:
            reference = self._canonical_mapping or _canonical_reference(self.database, self._manifest)
            if reference is None:  # Legacy/fake imports without source snapshot metadata.
                return sorted(rows, key=lambda row: (row.get(field) is None, row.get(field) or ""))
            self._canonical_mapping = reference
            missing = list(dict.fromkeys(row.get(field) for row in rows if row.get(field) not in self._canonical_ranks))
            for start in range(0, len(missing), 1000):
                cursor = self.database[SORT_KEY_COLLECTION].find({"version": self.version, "mapping_id": reference["mapping_id"], "canon_qsar_smiles": {"$in": missing[start:start + 1000]}})
                try:
                    for item in cursor:
                        self._canonical_ranks[item["canon_qsar_smiles"]] = item["rank"]
                finally:
                    if hasattr(cursor, "close"):
                        cursor.close()
            if any(value not in self._canonical_ranks for value in missing):
                raise ProjectDataIntegrityError("Canonical structure is missing from its verified source order")
            return sorted(rows, key=lambda row: self._canonical_ranks[row.get(field)])
        except PyMongoError:
            raise ProjectDataUnavailableError("Permanent source collation data is unavailable") from None

    def close(self):
        if self._client is not None:
            try:
                self._client.close()
            except PyMongoError:
                pass
            finally:
                self._client = None


def get_project_repository(backend=None, version=None, split_revision="active"):
    backend = (backend or os.getenv("PREDICTOR_DATA_BACKEND", "mongo")).lower()
    if backend in {"postgres", "postgresql", "sql"}:
        return None
    if backend != "mongo":
        raise ValueError("PREDICTOR_DATA_BACKEND must be mongo or postgres")
    return MongoProjectRepository(version=version, split_revision=split_revision)


def is_mongo_repository(obj):
    return getattr(obj, "_is_project_repository", False) is True


_INDEX_FIELDS = {
    "qsar_datasets.data_points": [("fk_dataset_id", "canon_qsar_smiles"), ("canon_qsar_smiles",)],
    "qsar_datasets.data_point_contributors": [("fk_data_point_id",), ("exp_prop_property_values_id",), ("dtxsid",), ("dtxcid",)],
    "qsar_datasets.data_points_in_splittings": [("fk_data_point_id", "fk_splitting_id"), ("fk_splitting_id", "split_num")],
    "qsar_datasets.datasets_in_dashboard": [("fk_datasets_id",), ("fk_property_id",)],
    "qsar_descriptors.descriptor_values": [("fk_descriptor_set_id", "canon_qsar_smiles"), ("canon_qsar_smiles",)],
    "qsar_models.dsstox_records": [("fk_dsstox_snapshot_id", "dtxcid"), ("dtxcid",), ("dtxsid",)],
    "qsar_models.predictions": [("fk_model_id", "fk_splitting_id"), ("canon_qsar_smiles",)],
    "qsar_models.model_statistics": [("fk_model_id",), ("fk_statistic_id",)],
    "qsar_models.model_bytes": [("fk_model_id",)],
    "qsar_models.model_files": [("fk_model_id", "fk_file_type_id")],
    "exp_prop.property_values": [("fk_source_chemical_id",)],
    "exp_prop.parameter_values": [("fk_property_value_id",)],
    "exp_prop.source_chemicals": [("source_dtxsid",)],
}


class ProjectDataImporter:
    """Stage a fresh immutable version; verification and activation are separate."""

    def __init__(self, database=None, client=None):
        self._client = client
        if database is None:
            self._client, database = connect_project_mongo()
        self.database = database
        self.version = None

    def manifest(self, version=None):
        return self.database[PREFIX + "imports"].find_one({"_id": version or self.version})

    def start(self, version, source, tables):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", version):
            raise ValueError("Invalid project import version")
        tables = [validate_table(table) for table in tables]
        if not tables or len(set(tables)) != len(tables):
            raise ValueError("An import needs a nonempty list of distinct project tables")
        collection = self.database[PREFIX + "imports"]
        if collection.find_one({"_id": version}):
            raise ProjectDataUnavailableError("Import version already exists; restart with a new version and a fresh source snapshot")
        manifest = {"_id": version, "schema_version": SCHEMA_VERSION, "state": "importing", "created_at": datetime.now(timezone.utc), "source": source, "tables": [{"table": table, "state": "pending"} for table in tables]}
        collection.insert_one(manifest)
        self.database[PREFIX + "blobs"].create_index([("version", 1), ("blob_id", 1), ("chunk", 1)], unique=True)
        self.version = version
        return manifest

    def _save_manifest(self, manifest):
        result = self.database[PREFIX + "imports"].replace_one({"_id": manifest["_id"], "state": "importing"}, manifest)
        if getattr(result, "matched_count", 1) != 1:
            raise ProjectDataUnavailableError("Import manifest changed while writing")

    def write_canonical_order(self, version, values, source, collation, batch_size=10000, progress=None):
        """Publish an independent verified mapping; never rewrite raw manifests."""
        manifest = self.manifest(version)
        if not manifest or _source_identity(manifest.get("source", {})) != _source_identity(source):
            raise ProjectDataIntegrityError("Collation snapshot does not match the project import")
        existing = self.database[COLLATION_COLLECTION].find_one({"_id": version})
        if existing:
            if existing.get("state") != "verified" or existing.get("source") != _source_identity(source):
                raise ProjectDataIntegrityError("A different source collation mapping already exists")
            return _verify_canonical_rows(self.database, existing, progress)
        mapping_id = uuid.uuid4().hex
        collection = self.database[SORT_KEY_COLLECTION]
        collection.create_index([("mapping_id", 1), ("rank", 1)], unique=True)
        collection.create_index([("mapping_id", 1), ("canon_qsar_smiles", 1)], unique=True)
        digest, count, batch = hashlib.sha256(), 0, []
        for value in values:
            if not isinstance(value, (str, type(None))):
                raise ProjectDataIntegrityError("Invalid canonical value in source collation mapping")
            update_row_hash(digest, {"rank": count, "canon_qsar_smiles": value})
            batch.append({"version": version, "mapping_id": mapping_id, "rank": count, "canon_qsar_smiles": value})
            count += 1
            if len(batch) >= batch_size:
                collection.insert_many(batch, ordered=True)
                batch = []
            if progress and count % 50000 == 0:
                progress("collation_import_progress", version=version, rows=count)
        if batch:
            collection.insert_many(batch, ordered=True)
        reference = {"_id": version, "mapping_id": mapping_id, "state": "verified", "source": _source_identity(source), "collation": collation, "count": count, "sha256": digest.hexdigest(), "verified_at": datetime.now(timezone.utc)}
        _verify_canonical_rows(self.database, reference, progress)
        self.database[COLLATION_COLLECTION].insert_one(reference)
        return reference

    def attach_canonical_order(self, version=None, allow_pending=False):
        version = version or self.version
        manifest = self.manifest(version)
        if not manifest or manifest.get("state") not in {"importing", "verified"}:
            raise ProjectDataUnavailableError("Project import is unavailable")
        if not allow_pending and any(item.get("state") != "imported" for item in manifest["tables"]):
            raise ProjectDataUnavailableError("Finish the raw import before attaching auxiliary collation metadata")
        reference = self.database[COLLATION_COLLECTION].find_one({"_id": version, "state": "verified"})
        if not reference:
            raise ProjectDataUnavailableError("Verified source collation mapping is unavailable")
        if reference.get("source") != _source_identity(manifest.get("source", {})):
            raise ProjectDataIntegrityError("Collation snapshot does not match the project import")
        _verify_canonical_rows(self.database, reference)
        manifest["canonical_order"] = {"required": True, **{key: reference[key] for key in ("mapping_id", "count", "sha256", "collation")}}
        result = self.database[PREFIX + "imports"].replace_one({"_id": version, "state": manifest["state"]}, manifest)
        if getattr(result, "matched_count", 1) != 1:
            raise ProjectDataUnavailableError("Project import changed while attaching source collation")
        return reference

    def _write_blob(self, value):
        payload = _json_bytes(value)
        digest = hashlib.sha256(payload).hexdigest()
        blob_id = digest
        collection = self.database[PREFIX + "blobs"]
        count = math.ceil(len(payload) / CHUNK_SIZE_BYTES)
        for chunk in range(count):
            key = {"version": self.version, "blob_id": blob_id, "chunk": chunk}
            collection.replace_one(key, {**key, "data": payload[chunk * CHUNK_SIZE_BYTES:(chunk + 1) * CHUNK_SIZE_BYTES]}, upsert=True)
        return {TYPE_KEY: "blob", "version": self.version, "blob_id": blob_id, "chunks": count, "bytes": len(payload), "sha256": digest}

    def _encode_row(self, row):
        encoded = encode_value(row)
        sizes = {key: len(_json_bytes(value)) for key, value in encoded.items()}
        for key, size in list(sizes.items()):
            if size > VALUE_LIMIT_BYTES:
                encoded[key] = self._write_blob(encoded[key])
                sizes[key] = len(_json_bytes(encoded[key]))
        while sum(sizes.values()) > DOCUMENT_TARGET_BYTES:
            key = max(sizes, key=sizes.get)
            encoded[key] = self._write_blob(encoded[key])
            sizes[key] = len(_json_bytes(encoded[key]))
        return encoded

    def write_table(self, table, rows: Iterable[dict], batch_size=500):
        table = validate_table(table)
        manifest = self.manifest()
        if not manifest or manifest["state"] != "importing":
            raise ProjectDataUnavailableError("Start a fresh import before writing data")
        entry = next((item for item in manifest["tables"] if item["table"] == table), None)
        if entry is None or entry["state"] != "pending":
            raise ProjectDataUnavailableError("Table is absent or already written; restart with a fresh import version")
        entry["state"] = "writing"
        self._save_manifest(manifest)
        collection = self.database[table_collection_name(table)]
        collection.create_index([("version", 1), ("ordinal", 1)], unique=True)
        digest, count, batch = hashlib.sha256(), 0, []
        column_names = None
        for row in rows:
            row = dict(row)
            if column_names is None:
                column_names = list(row)
            update_row_hash(digest, row)
            batch.append({"version": self.version, "ordinal": count, "row": self._encode_row(row)})
            count += 1
            if len(batch) >= batch_size:
                collection.insert_many(batch, ordered=True)
                batch = []
        if batch:
            collection.insert_many(batch, ordered=True)
        fields = set(column_names or [])
        for index in [("id",), ("name",), *_INDEX_FIELDS.get(table, [])]:
            if all(field in fields for field in index):
                collection.create_index([("version", 1), *(("row." + field, 1) for field in index)])
        entry.update(state="imported", count=count, sha256=digest.hexdigest(), columns=column_names or [])
        self._save_manifest(manifest)
        return {"count": count, "sha256": digest.hexdigest()}

    def verify(self, version=None, progress=None, batch_size=10000):
        version = version or self.version
        manifest = self.manifest(version)
        if not manifest or manifest["state"] not in {"importing", "verified"}:
            raise ProjectDataUnavailableError("Import version is unavailable")
        if any(entry.get("state") != "imported" for entry in manifest["tables"]):
            raise ProjectDataUnavailableError("Cannot verify a partially imported version")
        repository = MongoProjectRepository(database=self.database, version=version, require_verified=False)
        try:
            reference = _canonical_reference(self.database, manifest)
            if reference:
                _verify_canonical_rows(self.database, reference, progress)
            for entry in manifest["tables"]:
                started = monotonic_time.monotonic()
                if progress:
                    progress("verify_table_start", version=version, table=entry["table"], expected_rows=entry["count"])
                digest, count = hashlib.sha256(), 0
                cursor = self.database[table_collection_name(entry["table"])].find({"version": version}).sort([("ordinal", 1)])
                if hasattr(cursor, "batch_size"):
                    cursor = cursor.batch_size(batch_size)
                try:
                    for document in cursor:
                        if document.get("ordinal") != count:
                            raise ProjectDataIntegrityError("Imported row order is incomplete")
                        try:
                            update_row_hash(digest, decode_value(document["row"], repository._read_blob))
                        except (KeyError, TypeError, ValueError, ArithmeticError, struct.error):
                            raise ProjectDataIntegrityError("Imported row encoding is invalid") from None
                        count += 1
                        if progress and count % 50000 == 0:
                            progress("verify_table_progress", version=version, table=entry["table"], rows=count, elapsed_seconds=round(monotonic_time.monotonic() - started, 3))
                finally:
                    if hasattr(cursor, "close"):
                        try:
                            cursor.close()
                        except PyMongoError:
                            pass
                if count != entry["count"] or digest.hexdigest() != entry["sha256"]:
                    raise ProjectDataIntegrityError(f"Integrity verification failed for {entry['table']}")
                if progress:
                    progress("verify_table_verified", version=version, table=entry["table"], rows=count, sha256=digest.hexdigest(), elapsed_seconds=round(monotonic_time.monotonic() - started, 3))
        except ProjectDataIntegrityError:
            if manifest["state"] == "verified":
                invalid = {**manifest, "state": "invalid", "invalidated_at": datetime.now(timezone.utc), "invalidation_reason": "integrity_check_failed"}
                self.database[PREFIX + "imports"].replace_one({"_id": version, "state": "verified"}, invalid)
            raise
        if manifest["state"] == "importing":
            manifest.update(state="verified", verified_at=datetime.now(timezone.utc))
            self._save_manifest(manifest)
        self.version = version
        return manifest

    def activate(self, version=None):
        version = version or self.version
        manifest = self.manifest(version)
        if not manifest or manifest.get("state") != "verified":
            raise ProjectDataUnavailableError("Only a verified import can become active")
        _canonical_reference(self.database, manifest)
        self.database[PREFIX + "active"].replace_one({"_id": "active"}, {"_id": "active", "version": version, "activated_at": datetime.now(timezone.utc)}, upsert=True)
        return manifest

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None
