"""Immutable generated splitting revisions over a verified source import.

Only selected (dataset, splitting) groups are replaced. Imported rows and their
verification hashes never change. A version-scoped pointer publishes all groups
atomically; existing repository instances keep their pinned revision.
"""
from collections import defaultdict
from datetime import datetime, timezone
from functools import wraps
import hashlib
import uuid

try:
    from pymongo.errors import DuplicateKeyError, PyMongoError
except ImportError:
    class PyMongoError(Exception):
        pass
    class DuplicateKeyError(PyMongoError):
        pass
from db.project_data_store import PREFIX, ProjectDataUnavailableError, ProjectDataIntegrityError, encode_value, decode_value, update_row_hash

TABLE = "qsar_datasets.data_points_in_splittings"
HEADS = PREFIX + "split_heads"
REVISIONS = PREFIX + "split_revisions"
ROWS = PREFIX + "split_rows"


def guarded(function):
    @wraps(function)
    def call(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except PyMongoError:
            raise ProjectDataUnavailableError("Mongo splitting data are unavailable") from None
    return call


@guarded
def resolve_revision(database, version, revision="active"):
    if revision in (None, "base"):
        return None
    if revision == "active":
        head = database[HEADS].find_one({"_id": version})
        revision = head.get("revision") if head else None
    if revision is not None:
        document = database[REVISIONS].find_one({"_id": revision, "data_version": version, "state": "complete"})
        if not document:
            raise ProjectDataUnavailableError("Pinned splitting revision is unavailable")
    return revision


def _revision(repository):
    revision = getattr(repository, "split_revision", None)
    if revision is None:
        return None
    document = repository.database[REVISIONS].find_one({"_id": revision, "data_version": repository.version, "state": "complete"})
    if not document:
        raise ProjectDataUnavailableError("Pinned splitting revision is unavailable")
    return document


def _matches(row, filters):
    for field, expected in (filters or {}).items():
        if field in {"$and", "$or", "$nor"}:
            values = [_matches(row, item) for item in expected]
            if (field == "$and" and not all(values)) or (field == "$or" and not any(values)) or (field == "$nor" and any(values)):
                return False
            continue
        actual = row.get(field)
        if isinstance(expected, dict) and any(key.startswith("$") for key in expected):
            for operation, value in expected.items():
                if operation == "$in" and actual not in value:
                    return False
                if operation == "$nin" and actual in value:
                    return False
                if operation == "$eq" and actual != value:
                    return False
                if operation == "$ne" and actual == value:
                    return False
                if operation == "$exists" and (field in row) != value:
                    return False
                if operation in {"$gt", "$gte", "$lt", "$lte"}:
                    if actual is None or value is None:
                        return False
                    if not {"$gt": actual > value, "$gte": actual >= value, "$lt": actual < value, "$lte": actual <= value}[operation]:
                        return False
                if operation not in {"$in", "$nin", "$eq", "$ne", "$exists", "$gt", "$gte", "$lt", "$lte"}:
                    raise ValueError("Unsupported splitting filter operator")
        elif actual != expected:
            return False
    return True


def _group_rows(repository, group):
    digest, count = hashlib.sha256(), 0
    cursor = repository.database[ROWS].find({"data_version": repository.version, "owner": group["owner"], "dataset_id": group["dataset_id"], "split_id": group["split_id"]}).sort([("ordinal", 1)])
    result = []
    try:
        for document in cursor:
            if document.get("ordinal") != count:
                raise ProjectDataIntegrityError("Generated splitting rows are incomplete")
            row = decode_value(document["row"])
            update_row_hash(digest, row)
            result.append(row)
            count += 1
    finally:
        if hasattr(cursor, "close"):
            cursor.close()
    if count != group["count"] or digest.hexdigest() != group["sha256"]:
        raise ProjectDataIntegrityError("Generated splitting rows failed their integrity check")
    return result


@guarded
def effective_rows(repository, filters=None, sort=None):
    revision = _revision(repository)
    if revision is None:
        return list(repository._iter_source_rows(TABLE, filters=filters, sort=sort))
    groups = {(group["dataset_id"], group["split_id"]): group for group in revision["groups"]}
    dataset_ids = sorted({key[0] for key in groups})
    requested = (filters or {}).get("fk_data_point_id")
    point_cache = getattr(repository, "_split_point_datasets", None)
    if point_cache is None:
        point_cache = repository._split_point_datasets = {}
    if isinstance(requested, dict) and set(requested) == {"$in"}:
        requested_ids = list(requested["$in"])
    elif requested is not None and not isinstance(requested, dict):
        requested_ids = [requested]
    else:
        requested_ids = None
    if requested_ids is not None:
        missing = [point for point in requested_ids if point not in point_cache]
        for start in range(0, len(missing), 1000):
            selected = missing[start:start + 1000]
            point_cache.update({point: None for point in selected})
            point_cache.update({point["id"]: point["fk_dataset_id"] for point in repository.rows("qsar_datasets.data_points", {"id": {"$in": selected}})})
        dataset_by_point = {point: point_cache[point] for point in requested_ids}
    else:
        loaded = getattr(repository, "_split_loaded_datasets", set())
        missing_datasets = sorted(set(dataset_ids) - loaded)
        if missing_datasets:
            point_cache.update({point["id"]: point["fk_dataset_id"] for point in repository.rows("qsar_datasets.data_points", {"fk_dataset_id": {"$in": missing_datasets}})})
        repository._split_loaded_datasets = loaded | set(missing_datasets)
        dataset_by_point = point_cache
    result = [row for row in repository._iter_source_rows(TABLE, filters=filters)
              if (dataset_by_point.get(row.get("fk_data_point_id")), row.get("fk_splitting_id")) not in groups]
    # Group payloads are verified before filtering; truncation cannot go unnoticed.
    cache = getattr(repository, "_split_group_cache", None)
    if cache is None:
        cache = repository._split_group_cache = {}
    for group in revision["groups"]:
        if group["dataset_id"] not in set(dataset_by_point.values()):
            continue
        split_filter = (filters or {}).get("fk_splitting_id")
        if split_filter is not None and not _matches({"fk_splitting_id": group["split_id"]}, {"fk_splitting_id": split_filter}):
            continue
        key = group["owner"], group["dataset_id"], group["split_id"], group["count"], group["sha256"]
        if key not in cache:
            cache[key] = _group_rows(repository, group)
        result.extend(dict(row) for row in cache[key] if _matches(row, filters))
    if sort:
        fields = [(sort, 1)] if isinstance(sort, str) else [sort] if isinstance(sort, tuple) and len(sort) == 2 and isinstance(sort[0], str) else sort
        for item in reversed(fields):
            field, direction = (item, 1) if isinstance(item, str) else item
            result.sort(key=lambda row: (row.get(field) is None, row.get(field)), reverse=direction < 0)
    return result


def _dataset(repository, name):
    row = repository.one("qsar_datasets.datasets", {"name": name})
    if row is None:
        raise ValueError(f"Dataset '{name}' was not found")
    return row


def splitting_id(repository, name):
    row = repository.one("qsar_datasets.splittings", {"name": name})
    if row is None:
        raise ValueError(f"Splitting '{name}' was not found")
    return int(row["id"])


def descriptor_points(repository, dataset_name, descriptor_set_name):
    dataset = _dataset(repository, dataset_name)
    points = repository.rows("qsar_datasets.data_points", {"fk_dataset_id": dataset["id"]})
    counts = defaultdict(int)
    smiles = list(dict.fromkeys(point.get("canon_qsar_smiles") for point in points if point.get("canon_qsar_smiles") is not None))
    for descriptor_set in repository.rows("qsar_descriptors.descriptor_sets", {"name": descriptor_set_name}):
        for start in range(0, len(smiles), 1000):
            for row in repository.rows("qsar_descriptors.descriptor_values", {"fk_descriptor_set_id": descriptor_set["id"], "canon_qsar_smiles": {"$in": smiles[start:start + 1000]}}):
                counts[row["canon_qsar_smiles"]] += 1
    return [point for point in sorted(points, key=lambda row: row["id"]) for _ in range(counts[point.get("canon_qsar_smiles")])]


@guarded
def publish_assignments(repository, changes, user="system"):
    """Publish [{dataset_name, split_ids, rows}] as one atomic revision."""
    current = _revision(repository)
    groups = {(group["dataset_id"], group["split_id"]): dict(group) for group in (current or {}).get("groups", [])}
    revision = uuid.uuid4().hex
    collection = repository.database[ROWS]
    collection.create_index([("owner", 1), ("dataset_id", 1), ("split_id", 1), ("ordinal", 1)], unique=True)
    changed = set()
    for change in changes:
        dataset = _dataset(repository, change["dataset_name"])
        dataset_id = int(dataset["id"])
        split_ids = {int(value) for value in change["split_ids"]}
        valid_splits = {int(row["id"]) for row in repository.rows("qsar_datasets.splittings", {"id": {"$in": list(split_ids)}})}
        if valid_splits != split_ids:
            raise ValueError("Generated assignments reference an unknown splitting")
        points = {int(point["id"]) for point in repository.rows("qsar_datasets.data_points", {"fk_dataset_id": dataset_id})}
        rows = defaultdict(list)
        partitions = {}
        for supplied in change["rows"]:
            row = dict(supplied)
            point_id, split_id, split_num = (int(row[field]) for field in ("fk_data_point_id", "fk_splitting_id", "split_num"))
            if point_id not in points or split_id not in split_ids or split_num not in (0, 1):
                raise ValueError("Generated assignment is outside its dataset/splitting scope")
            previous_partition = partitions.setdefault((point_id, split_id), split_num)
            if previous_partition != split_num:
                raise ValueError("A point cannot belong to both partitions of one splitting")
            row.update(fk_data_point_id=point_id, fk_splitting_id=split_id, split_num=split_num)
            rows[split_id].append(row)
        for split_id in sorted(split_ids):
            key = dataset_id, split_id
            if key in changed:
                raise ValueError("A splitting group may be replaced only once per publication")
            changed.add(key)
            digest = hashlib.sha256()
            documents = []
            for ordinal, row in enumerate(rows[split_id]):
                update_row_hash(digest, row)
                documents.append({"data_version": repository.version, "owner": revision, "dataset_id": dataset_id,
                                  "split_id": split_id, "ordinal": ordinal, "row": encode_value(row)})
                if len(documents) >= 1000:
                    collection.insert_many(documents, ordered=True)
                    documents = []
            if documents:
                collection.insert_many(documents, ordered=True)
            group = {"dataset_id": dataset_id, "split_id": split_id, "owner": revision,
                     "count": len(rows[split_id]), "sha256": digest.hexdigest()}
            _group_rows(repository, group)
            groups[key] = group
    if not changed:
        return getattr(repository, "split_revision", None)
    document = {"_id": revision, "data_version": repository.version, "parent": getattr(repository, "split_revision", None),
                "state": "complete", "created_at": datetime.now(timezone.utc), "created_by": user,
                "groups": [groups[key] for key in sorted(groups)]}
    repository.database[REVISIONS].insert_one(document)
    head = repository.database[HEADS]
    expected = getattr(repository, "split_revision", None)
    if expected is None:
        try:
            result = head.update_one({"_id": repository.version}, {"$setOnInsert": {"_id": repository.version, "revision": revision}}, upsert=True)
            matched = result.upserted_id is not None
        except DuplicateKeyError:
            matched = False
    else:
        result = head.replace_one({"_id": repository.version, "revision": expected}, {"_id": repository.version, "revision": revision})
        matched = result.matched_count == 1
    if not matched:
        raise ProjectDataUnavailableError("Splittings changed concurrently; the newer revision was retained")
    repository.split_revision = revision
    return revision


def dataset_assignments(repository, dataset_name, split_ids=None):
    dataset = repository.one("qsar_datasets.datasets", {"name": dataset_name})
    if dataset is None:
        return []
    points = [point["id"] for point in repository.rows("qsar_datasets.data_points", {"fk_dataset_id": dataset["id"]})]
    result = []
    for start in range(0, len(points), 1000):
        filters = {"fk_data_point_id": {"$in": points[start:start + 1000]}}
        if split_ids:
            filters["fk_splitting_id"] = {"$in": list(split_ids)}
        result.extend(repository.rows(TABLE, filters))
    return result


def delete_assignments(repository, dataset_name, split_ids=None):
    existing = dataset_assignments(repository, dataset_name, split_ids)
    selected = list(split_ids) if split_ids else sorted({row["fk_splitting_id"] for row in existing})
    if selected:
        publish_assignments(repository, [{"dataset_name": dataset_name, "split_ids": selected, "rows": []}])
    return len(existing)
