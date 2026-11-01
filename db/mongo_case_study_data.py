"""Native source/publication reads used by case-study scripts."""
from collections import defaultdict
import math
from types import SimpleNamespace

from db.project_data_store import PREFIX, ProjectDataUnavailableError


def _in(repository, table, field, values, filters=None):
    values = list(dict.fromkeys(value for value in values if value is not None))
    for start in range(0, len(values), 1000):
        yield from repository.rows(table, {**(filters or {}), field: {"$in": values[start:start + 1000]}})


def _points(repository, dataset_name):
    datasets = repository.rows("qsar_datasets.datasets", {"name": dataset_name})
    return list(_in(repository, "qsar_datasets.data_points", "fk_dataset_id", (row["id"] for row in datasets)))


def training_smiles(repository, dataset_name):
    points = _points(repository, dataset_name)
    members = defaultdict(list)
    for row in _in(repository, "qsar_datasets.data_points_in_splittings", "fk_data_point_id", (p["id"] for p in points), {"fk_splitting_id": 1, "split_num": 0}):
        members[row["fk_data_point_id"]].append(row)
    return [{"canon_qsar_smiles": point.get("canon_qsar_smiles")} for point in points for _ in members[point["id"]]]


def split_smiles(repository, dataset_name, split_num, descriptor_set_name, splitting_name):
    points = _points(repository, dataset_name)
    sets = repository.rows("qsar_descriptors.descriptor_sets", {"name": descriptor_set_name})
    descriptor_counts = defaultdict(int)
    for descriptor in sets:
        for row in _in(repository, "qsar_descriptors.descriptor_values", "canon_qsar_smiles", (p.get("canon_qsar_smiles") for p in points), {"fk_descriptor_set_id": descriptor["id"]}):
            # This SQL join includes existing descriptor rows with NULL vectors.
            if row.get("canon_qsar_smiles") is not None:
                descriptor_counts[row["canon_qsar_smiles"]] += 1
    members = defaultdict(list)
    for splitting in repository.rows("qsar_datasets.splittings", {"name": splitting_name}):
        for row in _in(repository, "qsar_datasets.data_points_in_splittings", "fk_data_point_id", (p["id"] for p in points), {"fk_splitting_id": splitting["id"], "split_num": split_num}):
            members[row["fk_data_point_id"]].append(row)
    return [{"canon_qsar_smiles": point.get("canon_qsar_smiles")}
            for point in sorted(points, key=lambda item: item["id"])
            for _ in members[point["id"]]
            for _ in range(descriptor_counts[point.get("canon_qsar_smiles")])]


def case_models(repository, dataset_name, include_model=True):
    """Publications supersede imported metadata, including a moved dataset."""
    records = {int(row["id"]): {"id": int(row["id"]), "source": row, "publication": None, "model": None}
               for row in repository.rows("qsar_models.models", {"dataset_name": dataset_name})}
    database = getattr(repository, "database", None)
    if database is None:  # Lightweight repository fixtures contain source rows only.
        return list(records.values())
    from pymongo.errors import PyMongoError
    from db.mongo_model_data import load_model
    try:
        cursor = database[PREFIX + "models"].find({"data_version": repository.version, "state": "complete"})
        try:
            publications = list(cursor)
        finally:
            if hasattr(cursor, "close"):
                cursor.close()
        for publication in publications:
            model_id = int(publication["model_id"])
            published_dataset = publication.get("dataset_name")
            if published_dataset is not None and published_dataset != dataset_name:
                records.pop(model_id, None)
                continue
            if not include_model and published_dataset == dataset_name:
                source = records.get(model_id, {}).get("source")
                records[model_id] = {"id": model_id, "source": source, "publication": publication, "model": None}
                continue
            model = load_model(repository, model_id)
            if model is None:
                raise ProjectDataUnavailableError("Published case-study model is unavailable")
            if getattr(model, "datasetName", None) != dataset_name:
                records.pop(model_id, None)
                continue
            source = records.get(model_id, {}).get("source") or repository.one("qsar_models.models", {"id": model_id})
            # Keep case-study summaries small instead of retaining fitted
            # estimators and full descriptor matrices for every historical run.
            summary = SimpleNamespace(**{key: getattr(model, key, None) for key in (
                "datasetName", "embedding", "qsar_method", "regressor_name", "modelMethod", "is_binary")})
            records[model_id] = {"id": model_id, "source": source, "publication": publication, "model": summary}
        return list(records.values())
    except PyMongoError:
        raise ProjectDataUnavailableError("Case-study model data are unavailable") from None


def model_ids(repository, dataset_name):
    return [record["id"] for record in case_models(repository, dataset_name, include_model=False)]


def _max_stat(values):
    values = [value for value in values if value is not None]
    # PostgreSQL orders numeric/float NaN above finite values for MAX.
    for value in values:
        try:
            if math.isnan(value):
                return value
        except (ValueError, TypeError):
            pass
    return max(values) if values else None


def model_metrics(repository, dataset_name, binary=False):
    definitions = {row["id"]: row.get("name") for row in repository.rows("qsar_models.statistics")}
    tags = ("BA_Test", "BA_CV_Training", "BA_External") if binary else ("RMSE_Test", "RMSE_CV_Training", "RMSE_External")
    names = ("ba_test", "ba_cv", "ba_external") if binary else ("rmse_test", "rmse_cv", "rmse_external")
    output = []
    for record in case_models(repository, dataset_name):
        source, publication, model = record["source"] or {}, record["publication"], record["model"]
        if publication:
            method = getattr(model, "qsar_method", None) or getattr(model, "regressor_name", None) or getattr(model, "modelMethod", None)
            if method and not str(method).endswith(("_classifier", "_regressor")):
                method = str(method) + ("_classifier" if getattr(model, "is_binary", False) else "_regressor")
            embedding = getattr(model, "embedding", None)
            variables = max(1, len(embedding)) if embedding is not None else None
            created_at = publication.get("created_at", source.get("created_at"))
        else:
            method_row = repository.one("qsar_models.methods", {"id": source.get("fk_method_id")}) if source.get("fk_method_id") is not None else None
            embedding_row = repository.one("qsar_models.descriptor_embeddings", {"id": source.get("fk_descriptor_embedding_id")}) if source.get("fk_descriptor_embedding_id") is not None else None
            if method_row is None or embedding_row is None:  # Preserve both INNER joins.
                continue
            method = method_row.get("name")
            embedding = embedding_row.get("embedding_tsv")
            variables = str(embedding).count("\t") + 1 if embedding is not None else None
            created_at = source.get("created_at")
        stats = defaultdict(list)
        for row in repository.rows("qsar_models.model_statistics", {"fk_model_id": record["id"]}):
            if definitions.get(row.get("fk_statistic_id")) in tags:
                stats[definitions[row["fk_statistic_id"]]].append(row.get("statistic_value"))
        values = {tag: _max_stat(stats[tag]) for tag in tags}
        if publication:
            values.update({key: value for key, value in publication.get("statistics", {}).items() if key in tags})
        output.append({"id": record["id"], "created_at": created_at, "method_name": method, "variables": variables,
                       **{name: values[tag] for name, tag in zip(names, tags)}})
    # SQL ASC puts missing method names last; DESC puts NULL variable counts first.
    return sorted(output, key=lambda row: (row["method_name"] is None, row["method_name"] or "", row["variables"] is not None, -(row["variables"] or 0)))
