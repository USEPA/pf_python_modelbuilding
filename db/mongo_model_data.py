"""Permanent model publication and imported model reads without PostgreSQL.

Dataset imports are immutable. New models and revisions are published separately
and become visible only after their snapshot and files have been stored.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from functools import wraps
from datetime import datetime, timezone
import json
import mimetypes
import os
from pathlib import Path
from types import SimpleNamespace
import uuid

import pandas as pd
from pymongo.errors import DuplicateKeyError, PyMongoError

from db import model_cache
from db.project_data_store import PREFIX, ProjectDataUnavailableError
from util.serialization_compat import deserialize_model, refresh_legacy_serialized_model, serialize_model


def _guard_mongo_errors(function):
    @wraps(function)
    def guarded(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except PyMongoError as exc:
            raise ProjectDataUnavailableError("Permanent Mongo model data is unavailable") from exc
    return guarded


def _key(repo, model_id):
    return f"{repo.version}:{int(model_id)}"


def _publication(repo, model_id):
    return repo.database[PREFIX + "models"].find_one({"_id": _key(repo, model_id), "state": "complete"})


def _restore_model(payload):
    try:
        model = deserialize_model(payload)
        if model is None:
            raise ValueError("Empty model snapshot")
        model, _ = refresh_legacy_serialized_model(model)
        return model
    except Exception as exc:
        raise ProjectDataUnavailableError("Permanent model snapshot could not be restored") from exc


@_guard_mongo_errors
def allocate_model_id(repo, model=None):
    existing = getattr(model, "modelId", None)
    if existing not in (None, "", 0, "0"):
        return str(int(existing))
    from pymongo import ReturnDocument
    largest = max((int(row["id"]) for row in repo.rows("qsar_models.models")), default=0)
    counter = repo.database[PREFIX + "counters"]
    try:
        counter.update_one({"_id": "model_id"}, {"$max": {"value": largest}}, upsert=True)
    except DuplicateKeyError:
        # A different publisher may create the initial counter concurrently.
        counter.update_one({"_id": "model_id"}, {"$max": {"value": largest}})
    row = counter.find_one_and_update({"_id": "model_id"}, {"$inc": {"value": 1}}, return_document=ReturnDocument.AFTER)
    if not row:
        raise ProjectDataUnavailableError("Could not allocate a model ID")
    value = str(int(row["value"]))
    if model is not None:
        model.modelId = value
    return value


def _write_binary(repo, owner, payload):
    collection = repo.database[PREFIX + "model_chunks"]
    collection.create_index([("owner_key", 1), ("chunk_index", 1)], unique=True)
    info = model_cache._write_blob(collection, owner, payload)
    return {"owner_key": owner, "sha256": hashlib.sha256(payload).hexdigest(), "length": len(payload), **info}


def _read_binary(repo, reference):
    try:
        payload = model_cache._read_blob(repo.database[PREFIX + "model_chunks"], reference["owner_key"], reference["chunk_count"])
    except Exception as exc:
        raise ProjectDataUnavailableError("Permanent model artifact could not be restored") from exc
    if payload is None or len(payload) != reference["length"] or hashlib.sha256(payload).hexdigest() != reference["sha256"]:
        raise ProjectDataUnavailableError("Permanent model artifact failed its integrity check")
    return payload


def _file_value(model_id, type_id, value, filename=None, mime_type=None):
    if isinstance(value, (str, Path)):
        path = Path(value)
        raw = path.read_bytes()
        filename = filename or path.name
    elif isinstance(value, tuple):
        raw, supplied_name, supplied_mime = value
        raw, filename, mime_type = bytes(raw), filename or supplied_name, mime_type or supplied_mime
    else:
        raw = bytes(value)
    if not filename:
        suffix = {1: "QMRF.pdf", 2: "ExcelSummary.xlsx", 3: "ScatterPlot.png", 4: "Histogram.png", 5: "webpage.html"}.get(int(type_id), str(type_id))
        filename = f"Model_{model_id}_{suffix}"
    return raw, filename, mime_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"


def _complete_metadata(repo, model):
    descriptor = repo.one("qsar_descriptors.descriptor_sets", {"name": getattr(model, "descriptorSetName", None)}) or {}
    defaults = {
        "modelSource": "Model building", "modelMethodDescriptionURL": getattr(model, "description_url", None),
        "modelMethodDescription": getattr(model, "description", None),
        "descriptorService": descriptor.get("descriptor_service"),
        "headersTsv": descriptor.get("headers_tsv"),
        "applicabilityDomainDescription": None, "propertyDescription": None,
        "unitsDisplay": getattr(model, "unitsModel", None), "qsarReadyRuleSet": "qsar-ready",
    }
    for name, value in defaults.items():
        if getattr(model, name, None) is None:
            setattr(model, name, value)
    model._project_data_version = repo.version
    if not hasattr(model, "_project_split_revision"):
        model._project_split_revision = getattr(repo, "split_revision", None)


@_guard_mongo_errors
def publish_model(repo, model, results, files=None):
    model_id = allocate_model_id(repo, model)
    model.modelId = model_id
    _complete_metadata(repo, model)
    old = _publication(repo, model_id)
    revision = uuid.uuid4().hex
    prefix = f"published:{repo.version}:{model_id}:{revision}"
    snapshot = _write_binary(repo, prefix + ":model", serialize_model(model))
    artifacts = dict(old.get("files", {})) if old else {}
    for type_id, value in (files or {}).items():
        raw, name, mime = _file_value(model_id, type_id, value)
        artifacts[str(int(type_id))] = {**_write_binary(repo, prefix + f":file:{int(type_id)}", raw), "filename": name, "mime_type": mime}
    document = {
        "_id": _key(repo, model_id), "data_version": repo.version,
        "model_id": int(model_id), "revision": revision, "state": "complete",
        "snapshot": snapshot, "files": artifacts,
        "statistics": model_cache._bson_safe(getattr(model, "modelStatistics", {}) or {}),
        "results": model_cache._bson_safe(results or {}),
        "is_public": bool(getattr(model, "is_public", False)),
        "created_at": old.get("created_at") if old and old.get("created_at") else datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
        "dataset_name": getattr(model, "datasetName", None),
        "descriptor_set_name": getattr(model, "descriptorSetName", None),
        "splitting_name": getattr(model, "splittingName", None),
        "model_method_name": getattr(model, "modelMethod", None) or getattr(model, "qsar_method", None),
        "embedding": list(model.embedding) if getattr(model, "embedding", None) is not None else [],
    }
    describe = getattr(model, "get_model_description_dict", None)
    if callable(describe):
        document["description"] = model_cache._bson_safe(describe())
    collection = repo.database[PREFIX + "models"]
    collection.create_index([("data_version", 1), ("model_id", 1)], unique=True)
    if old:
        result = collection.replace_one({"_id": document["_id"], "revision": old["revision"]}, document)
        matched = result.matched_count
    else:
        result = collection.update_one({"_id": document["_id"]}, {"$setOnInsert": document}, upsert=True)
        matched = result.upserted_id is not None
    if not matched:
        raise ProjectDataUnavailableError("Model was published concurrently; the newer revision was retained")
    # These are derived caches; failure never invalidates the durable publication.
    try:
        if model_cache.model_artifact_cache_enabled():
            model_cache.write_model_snapshot(model_id, model)
            for type_id, artifact in artifacts.items():
                model_cache.write_model_file(model_id, type_id, _read_binary(repo, artifact), artifact["filename"], artifact["mime_type"])
            from model_ws_db_utilities import ModelDetails, ModelPredictor
            from util.report_cache_enrichment import enrich_model_details, REPORT_ENRICHMENT_VERSION
            details = ModelDetails(model)
            details.modelCoefficients = getattr(model, "_regression_coefficients", None)
            predictor = ModelPredictor()
            predictor.addPerformance(details)
            file_api = os.getenv("FILE_API_SERVER")
            if not file_api:
                from util import predict_constants as pc
                file_api = pc.URL_LOCAL_FILE_API
            predictor.addLinks(details, file_api)
            payload, _ = enrich_model_details(vars(details), model)
            model_cache.write_model_details(model_id, file_api, payload, report_version=REPORT_ENRICHMENT_VERSION)
    except Exception:
        import logging
        logging.warning("Permanent model was published; derived cache warming will retry on read")
    return model_id


@_guard_mongo_errors
def get_model_bytes(repo, model_id):
    publication = _publication(repo, model_id)
    if publication:
        return _read_binary(repo, publication["snapshot"])
    rows = repo.rows("qsar_models.model_bytes", {"fk_model_id": int(model_id)}, sort=[("id", 1)])
    if not rows or any(row.get("bytes") is None for row in rows):
        return None
    return b"".join(bytes(row["bytes"]) for row in rows)


@_guard_mongo_errors
def get_model_descriptor_service(repo, model_id):
    """Resolve the descriptor policy from metadata, without loading an estimator."""
    publication = _publication(repo, model_id)
    row = publication if publication is not None else repo.one("qsar_models.models", {"id": int(model_id)})
    descriptor_set = (row or {}).get("descriptor_set_name")
    if not descriptor_set:
        return None
    descriptor = repo.one("qsar_descriptors.descriptor_sets", {"name": descriptor_set}) or {}
    return descriptor.get("descriptor_service")


@_guard_mongo_errors
def available_model_file_types(repo, model_id):
    """Read artifact metadata without loading model snapshots or file blobs."""
    publication = _publication(repo, model_id)
    result = {int(key) for key, reference in (publication or {}).get("files", {}).items()
              if isinstance(reference, dict) and reference.get("length", 0) > 0}
    table = "qsar_models.model_files"
    if hasattr(repo, "_tables"):
        if table not in repo._tables:
            return result
        from db.project_data_store import table_collection_name
        cursor = repo.database[table_collection_name(table)].find(
            {"version": repo.version, "row.fk_model_id": int(model_id), "row.file": {"$ne": None}},
            {"_id": 0, "row.fk_file_type_id": 1},
        )
        try:
            result.update(int(document["row"]["fk_file_type_id"]) for document in cursor)
        finally:
            if hasattr(cursor, "close"):
                cursor.close()
    else:
        # In-memory repository implementations need no binary projection.
        result.update(int(row["fk_file_type_id"]) for row in repo.rows(table, {"fk_model_id": int(model_id)})
                      if row.get("file"))
    return result


@_guard_mongo_errors
def load_model_file(repo, model_id, type_id):
    publication = _publication(repo, model_id)
    reference = publication.get("files", {}).get(str(int(type_id))) if publication else None
    if reference:
        return _read_binary(repo, reference), reference["filename"], reference["mime_type"]
    row = repo.one("qsar_models.model_files", {"fk_model_id": int(model_id), "fk_file_type_id": int(type_id)})
    if not row or row.get("file") is None:
        raise FileNotFoundError(f"No model artifact for model {model_id}, type {type_id}")
    return _file_value(model_id, type_id, row["file"])


@_guard_mongo_errors
def store_model_file(repo, model_id, type_id, path_or_bytes, filename=None, mime_type=None):
    model = load_model(repo, model_id)
    if model is None:
        raise FileNotFoundError(f"No model {model_id}")
    value = _file_value(model_id, type_id, path_or_bytes, filename, mime_type)
    publication = _publication(repo, model_id)
    publish_model(repo, model, publication.get("results", {}) if publication else {}, files={int(type_id): value})


@_guard_mongo_errors
def get_model_statistics(repo, model_id):
    names = {row["id"]: row["name"] for row in repo.rows("qsar_models.statistics")}
    result = {}
    for row in repo.rows("qsar_models.model_statistics", {"fk_model_id": int(model_id)}):
        name = names.get(row["fk_statistic_id"])
        if name and name != "Coverage_Training":
            result[name] = row.get("statistic_value")
    publication = _publication(repo, model_id)
    if publication:
        result.update(publication.get("statistics", {}))
    return result


@_guard_mongo_errors
def update_model_statistics(repo, model_id, updates):
    model = load_model(repo, model_id)
    if model is None:
        raise FileNotFoundError(f"No model {model_id}")
    model.modelStatistics = (getattr(model, "modelStatistics", None) or {}) | updates
    model.__dict__.pop("_model_details_cache", None)
    publication = _publication(repo, model_id)
    publish_model(repo, model, publication.get("results", {}) if publication else {})
    from model_registry import models
    for key in (int(model_id), str(model_id)):
        models.pop(key, None)


def _metadata_row(repo, model_id):
    row = repo.one("qsar_models.models", {"id": int(model_id)})
    if row is None:
        return None, None
    dataset = repo.one("qsar_datasets.datasets", {"name": row.get("dataset_name")}) or {}
    unit = repo.one("qsar_datasets.units", {"id": dataset.get("fk_unit_id")}) or {}
    display = repo.one("qsar_datasets.units", {"id": dataset.get("fk_unit_id_contributor")}) or {}
    prop = repo.one("qsar_datasets.properties", {"id": dataset.get("fk_property_id")}) or {}
    descriptors = repo.one("qsar_descriptors.descriptor_sets", {"name": row.get("descriptor_set_name")}) or {}
    splitting = repo.one("qsar_datasets.splittings", {"name": row.get("splitting_name")}) or {}
    ad = repo.one("qsar_models.ad_methods", {"id": row.get("fk_ad_method")}) or {}
    source = repo.one("qsar_models.sources", {"id": row.get("fk_source_id")}) or {}
    method = repo.one("qsar_models.methods", {"id": row.get("fk_method_id")}) or {}
    details = row.get("details")
    if isinstance(details, memoryview):
        details = details.tobytes()
    if isinstance(details, str):
        details = details.encode()
    if isinstance(details, dict):
        details = json.dumps(details).encode()
    values = (
        row["id"], row.get("name_ccd"), memoryview(details or b"{}"), dataset.get("id"),
        dataset.get("name"), dataset.get("description"), unit.get("abbreviation_ccd"), display.get("abbreviation_ccd"),
        dataset.get("dsstox_mapping_strategy"), prop.get("name_ccd"), prop.get("description"),
        descriptors.get("id"), descriptors.get("name"), descriptors.get("descriptor_service"), descriptors.get("headers_tsv"),
        splitting.get("id"), splitting.get("name"), ad.get("name"), ad.get("description"), source.get("name"),
        method.get("name"), method.get("description"), method.get("description_url"),
    )
    return row, values


def _dsstox_records(repo, dataset_name, snapshot_id=1, external=False):
    dataset = repo.one("qsar_datasets.datasets", {"name": dataset_name}) or {}
    points = repo.rows("qsar_datasets.data_points", {"fk_dataset_id": dataset.get("id")})
    cids = {str(point.get("qsar_dtxcid") or "").split("|", 1)[0] for point in points}
    records = repo.rows("qsar_models.dsstox_records", {"fk_dsstox_snapshot_id": snapshot_id, "dtxcid": {"$in": sorted(cids)}})
    by_cid = defaultdict(list)
    for record in records:
        by_cid[record["dtxcid"]].append(record)
    from util.missing_dsstox_records import _load_missing_dsstox_records_from_resources
    fallback = _load_missing_dsstox_records_from_resources()
    output = []
    for point in points:
        cid = str(point.get("qsar_dtxcid") or "").split("|", 1)[0]
        for record in by_cid[cid] or ([] if external else [{}]):
            missing = fallback.get(cid, {}) if not external and not record.get("dtxsid") else {}
            output.append({
                "canonicalSmiles": point.get("canon_qsar_smiles"), "sid": record.get("dtxsid") or missing.get("sid"),
                "cid": record.get("dtxcid") or cid, "casrn": record.get("casrn") or missing.get("casrn"),
                "name": record.get("preferred_name") or missing.get("name") or (cid if not external else None),
                "smiles": record.get("smiles") or missing.get("smiles"), "inchiKey": record.get("indigo_inchi_key"),
            })
    return pd.DataFrame(output, columns=["canonicalSmiles", "sid", "cid", "casrn", "name", "smiles", "inchiKey"])


def _predictions(repo, model_id, dataset_name, splitting_ids, split_num=None, cv=False, require_membership=True):
    dataset = repo.one("qsar_datasets.datasets", {"name": dataset_name}) or {}
    points = repo.rows("qsar_datasets.data_points", {"fk_dataset_id": dataset.get("id")})
    by_id = {row["id"]: row for row in points}
    if require_membership:
        assignments = repo.rows("qsar_datasets.data_points_in_splittings", {"fk_data_point_id": {"$in": list(by_id)}, "fk_splitting_id": {"$in": splitting_ids}})
    else:
        assignments = [{"fk_data_point_id": point["id"], "fk_splitting_id": splitting} for point in points for splitting in splitting_ids]
    predictions = repo.rows("qsar_models.predictions", {"fk_model_id": int(model_id), "fk_splitting_id": {"$in": splitting_ids}})
    lookup = {}
    for prediction in predictions:
        lookup.setdefault((prediction["canon_qsar_smiles"], prediction["fk_splitting_id"]), []).append(prediction)
    output = []
    for assignment in assignments:
        if split_num is not None and assignment.get("split_num") != split_num:
            continue
        point = by_id[assignment["fk_data_point_id"]]
        splitting = assignment["fk_splitting_id"]
        for prediction in lookup.get((point["canon_qsar_smiles"], splitting), []):
            row = {"id": point["canon_qsar_smiles"], "exp": point["qsar_property_value"], "pred": prediction.get("qsar_predicted_value")}
            if cv:
                row["cv_fold"] = splitting - 1
            output.append(row)
    return pd.DataFrame(output, columns=["id", "exp", "pred"] + (["cv_fold"] if cv else []))


@_guard_mongo_errors
def load_model(repo, model_id):
    publication = _publication(repo, model_id)
    if publication:
        model = _restore_model(_read_binary(repo, publication["snapshot"]))
        model._project_data_version = repo.version
        if not hasattr(model, "_project_split_revision"):
            model._project_split_revision = None
        return model
    # Imported estimators were fitted with the original imported assignments.
    # A newly generated active split must never rewrite their training evidence.
    if hasattr(repo, "with_split_revision"):
        repo = repo.with_split_revision(None)
    source, metadata = _metadata_row(repo, model_id)
    if source is None:
        return None
    payload = get_model_bytes(repo, model_id)
    if payload is None:
        return None
    model = _restore_model(payload)
    for derived in ("_model_details_cache", "_runtime_cache_ready", "_ad_runtime_cache"):
        model.__dict__.pop(derived, None)
    if not hasattr(model, "is_binary"):
        model.is_binary = False
    from model_ws_db_utilities import ModelInitializer
    initializer = ModelInitializer()
    initializer.row_to_model_details(model, metadata)
    model.is_public = bool(source.get("is_public", False))
    initializer.updateUnits(model)
    model.modelStatistics = get_model_statistics(repo, model_id)
    from db import mongo_training_data as du
    model.df_training, model.df_prediction = du.get_training_prediction_instances(repo, model.datasetName, model.descriptorSetName, model.splittingName)
    if not model.df_training.empty:
        folds = model.df_training[["ID"]].copy()
        folds["cv_fold"] = model.splittingId - 1
        model.df_training = model.df_training.merge(folds, on="ID", how="left")
    model.num_training, model.num_prediction = len(model.df_training), len(model.df_prediction)
    model.df_dsstoxRecords = _dsstox_records(repo, model.datasetName)
    model.df_preds_test = _predictions(repo, model_id, model.datasetName, [1], split_num=1)
    cv_ids = [row["id"] for row in repo.rows("qsar_datasets.splittings") if str(row.get("name", "")).startswith("RND_REPRESENTATIVE_CV")]
    model.df_preds_training_cv = _predictions(repo, model_id, model.datasetName, cv_ids, cv=True)
    model.external_dataset_name = getattr(model, "external_dataset_name", None) or source.get("external_dataset_name")
    model.__dict__.pop("_external_source_records_unavailable", None)
    if model.external_dataset_name:
        details = du.get_dataset_details(repo, model.external_dataset_name)
        if details is None:
            # Some source snapshots retain external validation arrays whose raw
            # dataset was never copied into this SQL database. They remain the
            # original model's evidence; another dataset cannot supply its
            # measurements or provenance.
            model._external_source_records_unavailable = True
            embedded = getattr(model, "df_external", None)
            if embedded is not None:
                model.num_external = len(embedded)
        else:
            model.external_dataset_description = getattr(model, "external_dataset_description", None) or details.get("dataset_description")
            model.df_external = du.get_external_instances(repo, model)
            model.num_external = len(model.df_external)
            model.df_dsstoxRecords_external = _dsstox_records(repo, model.external_dataset_name, external=True)
            model.df_preds_external = _predictions(repo, model_id, model.external_dataset_name, [43], require_membership=False)
    model._project_data_version = repo.version
    model._project_split_revision = None
    return model


@_guard_mongo_errors
def available_models(repo):
    from model_ws_db_utilities import ModelInitializer
    from models.ModelBuilder import Model
    initializer = ModelInitializer()
    result = {}
    for row in repo.rows("qsar_models.models", {"fk_source_id": 3, "is_public": True}):
        _, metadata = _metadata_row(repo, row["id"])
        if metadata is None:
            continue
        model = Model()
        initializer.row_to_model_details(model, metadata)
        result[str(row["id"])] = model.get_model_description_dict()
    for publication in repo.database[PREFIX + "models"].find({"data_version": repo.version, "state": "complete", "is_public": True}):
        if publication.get("description"):
            result[str(publication["model_id"])] = publication["description"]
    return list(result.values())
