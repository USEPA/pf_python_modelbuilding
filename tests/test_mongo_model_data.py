import copy
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from db import mongo_model_data as data
from db.project_data_store import PREFIX, ProjectDataUnavailableError
from util.serialization_compat import serialize_model
try:
    from tests.test_project_data_store import FakeCollection, FakeCursor, _matches
except ModuleNotFoundError:
    from test_project_data_store import FakeCollection, FakeCursor, _matches


class ModelCursor(FakeCursor):
    def sort(self, fields, direction=None):
        return super().sort([(fields, direction)] if isinstance(fields, str) else fields)


class ModelCollection(FakeCollection):
    def __init__(self):
        super().__init__()
        self.lock = threading.RLock()

    def find(self, query, _projection=None):
        with self.lock:
            return ModelCursor(row for row in self.documents if _matches(row, query))

    def replace_one(self, query, replacement, upsert=False):
        with self.lock:
            return super().replace_one(query, replacement, upsert)

    def update_one(self, query, update, upsert=False):
        with self.lock:
            row = next((row for row in self.documents if _matches(row, query)), None)
            created = row is None
            if created:
                if not upsert:
                    return SimpleNamespace(matched_count=0, upserted_id=None)
                row = copy.deepcopy(query)
                self.documents.append(row)
            for operator, changes in update.items():
                if operator == "$setOnInsert" and created:
                    row.update(copy.deepcopy(changes))
                elif operator == "$max":
                    for key, value in changes.items():
                        row[key] = max(row.get(key, value), value)
                elif operator == "$inc":
                    for key, value in changes.items():
                        row[key] = row.get(key, 0) + value
            return SimpleNamespace(matched_count=int(not created), upserted_id=row.get("_id") if created else None)

    def find_one_and_update(self, query, update, **_kwargs):
        with self.lock:
            self.update_one(query, update)
            return self.find_one(query)

    def delete_many(self, query):
        with self.lock:
            self.documents[:] = [row for row in self.documents if not _matches(row, query)]

    def bulk_write(self, operations, **_kwargs):
        for operation in operations:
            self.replace_one(operation._filter, operation._doc, upsert=operation._upsert)


class ModelDatabase(dict):
    def __init__(self):
        super().__init__()
        self.lock = threading.RLock()

    def __missing__(self, key):
        with self.lock:
            if key not in self:
                self[key] = ModelCollection()
            return self[key]


class ModelRepository:
    _is_project_repository = True

    def __init__(self, tables=None, database=None, version="source-v1"):
        self.tables = copy.deepcopy(tables or {})
        self.database = database if database is not None else ModelDatabase()
        self.version = version
        self.closed = False

    def rows(self, table, filters=None, sort=None):
        query = filters or {}
        rows = [copy.deepcopy(row) for row in self.tables.get(table, []) if _matches(row, query)]
        if sort:
            for key, direction in reversed(sort):
                rows.sort(key=lambda row: row[key], reverse=direction < 0)
        return rows

    def one(self, table, filters=None):
        return next(iter(self.rows(table, filters)), None)

    def close(self):
        self.closed = True

    def execute(self, *_args, **_kwargs):
        raise AssertionError("Model storage must not execute SQL")


def published_model(model_id=None, score=0.5):
    return SimpleNamespace(modelId=model_id, descriptorSetName="test-descriptors", unitsModel="u",
                           description="fixture method", description_url="https://example.invalid/method",
                           modelStatistics={"R2_Test": score}, embedding=["x"], is_public=False)


def source_tables():
    from models.ModelBuilder import Model
    legacy = Model()
    payload = serialize_model(legacy)
    split = len(payload) // 2
    details = {"is_binary": False, "remove_log_p_descriptors": False, "embedding": ["x"],
               "description": "fixture", "description_url": "https://example.invalid",
               "qsar_method": "reg", "hyperparameters": {}, "hyperparameter_grid": {}, "use_pmml": False}
    return {
        "qsar_models.models": [{"id": 501, "name_ccd": "imported model", "dataset_name": "primary",
            "descriptor_set_name": "test-descriptors", "splitting_name": "main", "fk_ad_method": 1,
            "fk_source_id": 3, "fk_method_id": 1, "external_dataset_name": "external",
            "details": json.dumps(details).encode(), "is_public": True}],
        "qsar_models.model_bytes": [{"id": 2, "fk_model_id": 501, "bytes": payload[split:]},
                                    {"id": 1, "fk_model_id": 501, "bytes": payload[:split]}],
        "qsar_models.model_files": [{"id": 1, "fk_model_id": 501, "fk_file_type_id": 2, "file": b"legacy-excel"}],
        "qsar_datasets.datasets": [{"id": 1, "name": "primary", "description": "primary data", "fk_unit_id": 1,
            "fk_unit_id_contributor": 1, "fk_property_id": 1, "dsstox_mapping_strategy": '{"omitSalts": false}'},
            {"id": 2, "name": "external", "description": "external data"}],
        "qsar_datasets.units": [{"id": 1, "abbreviation_ccd": "u"}],
        "qsar_datasets.properties": [{"id": 1, "name_ccd": "fixture property", "description": "property description"}],
        "qsar_descriptors.descriptor_sets": [{"id": 1, "name": "test-descriptors", "headers_tsv": "x", "descriptor_service": "TEST"}],
        "qsar_models.ad_methods": [{"id": 1, "name": "domain", "description": "domain description"}],
        "qsar_models.sources": [{"id": 3, "name": "source"}],
        "qsar_models.methods": [{"id": 1, "name": "reg", "description": "method", "description_url": "https://example.invalid"}],
        "qsar_datasets.splittings": [{"id": 1, "name": "main"}, {"id": 2, "name": "RND_REPRESENTATIVE_CV1"}, {"id": 43, "name": "external"}],
        "qsar_datasets.data_points": [
            {"id": 10, "fk_dataset_id": 1, "canon_qsar_smiles": "C", "qsar_property_value": 1.0, "qsar_dtxcid": "CID1|CID9"},
            {"id": 11, "fk_dataset_id": 1, "canon_qsar_smiles": "CC", "qsar_property_value": 2.0, "qsar_dtxcid": "CID2"},
            {"id": 12, "fk_dataset_id": 2, "canon_qsar_smiles": "CO", "qsar_property_value": 3.0, "qsar_dtxcid": "CID3"}],
        "qsar_descriptors.descriptor_values": [{"id": i, "fk_descriptor_set_id": 1, "canon_qsar_smiles": smiles, "values_tsv": str(i)} for i, smiles in enumerate(("C", "CC", "CO"), 1)],
        "qsar_datasets.data_points_in_splittings": [{"fk_data_point_id": 10, "fk_splitting_id": 1, "split_num": 0},
            {"fk_data_point_id": 11, "fk_splitting_id": 1, "split_num": 1},
            {"fk_data_point_id": 10, "fk_splitting_id": 2, "split_num": 1}],
        "qsar_models.predictions": [{"fk_model_id": 501, "canon_qsar_smiles": smiles, "fk_splitting_id": split_id, "qsar_predicted_value": prediction}
            for smiles, split_id, prediction in (("C", 2, 1.1), ("CC", 1, 2.1), ("CO", 43, 3.1))],
        "qsar_models.dsstox_records": [{"dtxcid": "CID1", "dtxsid": "SID1", "fk_dsstox_snapshot_id": 1, "preferred_name": "methane", "casrn": "74-82-8"}],
        "qsar_models.statistics": [{"id": 1, "name": "R2_Test"}, {"id": 2, "name": "Coverage_Training"}],
        "qsar_models.model_statistics": [{"fk_model_id": 501, "fk_statistic_id": 1, "statistic_value": 0.75},
                                         {"fk_model_id": 501, "fk_statistic_id": 2, "statistic_value": 0.8}],
    }


class MongoModelPublicationTests(unittest.TestCase):
    def setUp(self):
        self.repo = ModelRepository({"qsar_models.models": [{"id": 501}],
            "qsar_descriptors.descriptor_sets": [{"id": 1, "name": "test-descriptors", "headers_tsv": "x", "descriptor_service": "TEST"}]})
        self.cache_flag = patch.object(data.model_cache, "model_artifact_cache_enabled", return_value=False)
        self.cache_flag.start()
        self.addCleanup(self.cache_flag.stop)

    def test_allocated_ids_follow_imported_max_and_are_atomic(self):
        with ThreadPoolExecutor(max_workers=8) as executor:
            ids = list(executor.map(lambda _item: int(data.allocate_model_id(self.repo)), range(40)))
        self.assertEqual(sorted(ids), list(range(502, 542)))
        existing = published_model("23")
        self.assertEqual(data.allocate_model_id(self.repo, existing), "23")
        another_version = ModelRepository({"qsar_models.models": [{"id": 900}]}, self.repo.database, "source-v2")
        model = published_model()
        self.assertEqual(data.allocate_model_id(another_version, model), "901")
        self.assertEqual(model.modelId, "901")
        self.assertEqual(data.allocate_model_id(self.repo), "902")

    def test_concurrent_initial_counter_creation_retries_the_existing_counter(self):
        counter = self.repo.database[PREFIX + "counters"]
        update = counter.update_one
        first = True
        def competing_upsert(query, changes, upsert=False):
            nonlocal first
            if first:
                first = False
                update(query, changes, upsert=True)
                raise data.DuplicateKeyError("Concurrent counter insertion")
            return update(query, changes, upsert=upsert)
        with patch.object(counter, "update_one", side_effect=competing_upsert):
            self.assertEqual(data.allocate_model_id(self.repo), "502")

    def test_complete_document_appears_only_after_every_artifact_is_stored(self):
        real_write = data._write_binary
        observations = []
        def observed_write(repo, owner, payload):
            self.assertIsNone(repo.database[PREFIX + "models"].find_one({"state": "complete"}))
            observations.append(owner)
            return real_write(repo, owner, payload)
        with patch.object(data, "_write_binary", side_effect=observed_write):
            model_id = data.publish_model(self.repo, published_model(), {"test": True}, {2: b"excel", 3: b"plot"})
        self.assertEqual(len(observations), 3)
        publication = data._publication(self.repo, model_id)
        self.assertEqual(publication["state"], "complete")
        self.assertEqual(set(publication["files"]), {"2", "3"})
        self.assertEqual(data.load_model_file(self.repo, model_id, 2)[0], b"excel")

    def test_failed_artifact_write_keeps_previous_publication_visible(self):
        model = published_model()
        model_id = data.publish_model(self.repo, model, {}, {2: b"previous"})
        revision = data._publication(self.repo, model_id)["revision"]
        real_write = data._write_binary
        def fail_file(repo, owner, payload):
            if ":file:" in owner:
                raise OSError("disk full fixture")
            return real_write(repo, owner, payload)
        with patch.object(data, "_write_binary", side_effect=fail_file):
            with self.assertRaises(OSError):
                data.publish_model(self.repo, model, {}, {2: b"new"})
        self.assertEqual(data._publication(self.repo, model_id)["revision"], revision)
        self.assertEqual(data.load_model_file(self.repo, model_id, 2)[0], b"previous")

    def test_permanent_snapshot_and_files_work_with_cache_warming_disabled(self):
        with patch.object(data.model_cache, "write_model_snapshot") as warm_snapshot, patch.object(data.model_cache, "write_model_file") as warm_file:
            model_id = data.publish_model(self.repo, published_model(), {"tag": "result"}, {2: (b"workbook", "custom.xlsx", "application/custom")})
        warm_snapshot.assert_not_called()
        warm_file.assert_not_called()
        restored = data.load_model(self.repo, model_id)
        self.assertEqual(restored.modelId, model_id)
        self.assertEqual(restored._project_data_version, self.repo.version)
        self.assertEqual(restored.descriptorService, "TEST")
        self.assertEqual(data.load_model_file(self.repo, model_id, 2), (b"workbook", "custom.xlsx", "application/custom"))

    def test_cache_warming_failure_does_not_invalidate_durable_model(self):
        with patch.object(data.model_cache, "model_artifact_cache_enabled", return_value=True), patch.object(data.model_cache, "write_model_snapshot", side_effect=RuntimeError("cache unavailable")):
            model_id = data.publish_model(self.repo, published_model(), {}, {2: b"excel"})
        self.assertIsNotNone(data.load_model(self.repo, model_id))
        self.assertEqual(data.load_model_file(self.repo, model_id, 2)[0], b"excel")

    def test_file_and_snapshot_corruption_are_rejected(self):
        model_id = data.publish_model(self.repo, published_model(), {}, {2: b"excel"})
        publication = data._publication(self.repo, model_id)
        reference = publication["files"]["2"]
        reference["sha256"] = "0" * 64
        with self.assertRaises(ProjectDataUnavailableError):
            data._read_binary(self.repo, reference)
        chunks = self.repo.database[PREFIX + "model_chunks"].documents
        for reference in (publication["snapshot"], publication["files"]["2"]):
            next(row for row in chunks if row["owner_key"] == reference["owner_key"])["data"] = b"invalid compressed bytes"
        with self.assertRaises(ProjectDataUnavailableError):
            data.load_model(self.repo, model_id)
        with self.assertRaises(ProjectDataUnavailableError):
            data.load_model_file(self.repo, model_id, 2)

    def test_statistics_revision_is_durable_and_preserves_files(self):
        model_id = data.publish_model(self.repo, published_model(), {}, {2: b"excel"})
        import model_registry
        cached = {model_id: object(), int(model_id): object()}
        with patch.object(model_registry, "models", cached):
            data.update_model_statistics(self.repo, model_id, {"R2_Test": 0.95, "MAE_Test": 0.1})
        self.assertEqual(cached, {})
        restored = data.load_model(self.repo, model_id)
        self.assertEqual(restored.modelStatistics, {"R2_Test": 0.95, "MAE_Test": 0.1})
        self.assertEqual(data.get_model_statistics(self.repo, model_id), restored.modelStatistics)
        self.assertEqual(data.load_model_file(self.repo, model_id, 2)[0], b"excel")

    def test_competing_revisions_do_not_overwrite_the_winner(self):
        model_id = data.publish_model(self.repo, published_model(), {})
        old = data._publication(self.repo, model_id)
        barrier = threading.Barrier(2)
        def same_revision(_repo, _model_id):
            barrier.wait(timeout=5)
            return copy.deepcopy(old)
        def publish(score):
            try:
                return data.publish_model(self.repo, published_model(model_id, score), {})
            except ProjectDataUnavailableError:
                return None
        with patch.object(data, "_publication", side_effect=same_revision), ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(publish, (0.8, 0.9)))
        self.assertEqual(sum(result is not None for result in results), 1)
        self.assertIn(data.load_model(self.repo, model_id).modelStatistics["R2_Test"], (0.8, 0.9))

    def test_publications_are_separate_for_pinned_data_versions(self):
        model_id = data.publish_model(self.repo, published_model(7, 0.1), {})
        other = ModelRepository(self.repo.tables, self.repo.database, "source-v2")
        data.publish_model(other, published_model(7, 0.9), {})
        self.assertEqual(data.load_model(self.repo, model_id).modelStatistics["R2_Test"], 0.1)
        self.assertEqual(data.load_model(other, model_id).modelStatistics["R2_Test"], 0.9)


class MongoImportedModelTests(unittest.TestCase):
    def setUp(self):
        self.repo = ModelRepository(source_tables())

    def test_imported_bytes_metadata_matrices_predictions_and_external_data(self):
        import model_ws_db_utilities as service
        with patch.object(service, "getEngine", side_effect=AssertionError("PostgreSQL accessed")), patch.object(service, "getSession", side_effect=AssertionError("PostgreSQL accessed")):
            model = data.load_model(self.repo, 501)
        self.assertEqual(model.modelId, "501")
        self.assertEqual(model.propertyName, "fixture property")
        self.assertEqual(model.unitsModel, "u")
        self.assertEqual(model.modelStatistics, {"R2_Test": 0.75})
        self.assertEqual(model.df_training["ID"].tolist(), ["C"])
        self.assertEqual(model.df_training["cv_fold"].tolist(), [0])
        self.assertEqual(model.df_prediction["ID"].tolist(), ["CC"])
        self.assertEqual(model.df_preds_test["pred"].tolist(), [2.1])
        self.assertEqual(model.df_preds_training_cv["pred"].tolist(), [1.1])
        self.assertEqual(model.df_preds_external["pred"].tolist(), [3.1])
        self.assertEqual(model.num_external, len(model.df_external))
        self.assertEqual(model.df_dsstoxRecords["sid"].iloc[0], "SID1")
        self.assertEqual(model._project_data_version, "source-v1")

    def test_imported_file_defaults_and_missing_artifacts(self):
        raw, name, mime = data.load_model_file(self.repo, 501, 2)
        self.assertEqual(raw, b"legacy-excel")
        self.assertEqual(name, "Model_501_ExcelSummary.xlsx")
        self.assertIn("spreadsheet", mime)
        with self.assertRaises(FileNotFoundError):
            data.load_model_file(self.repo, 501, 99)
        self.assertIsNone(data.load_model(self.repo, 9999))

    def test_legacy_external_name_survives_conflicting_metadata_and_null_vectors(self):
        payload = b"".join(bytes(row["bytes"]) for row in sorted(self.repo.tables["qsar_models.model_bytes"], key=lambda row: row["id"]))
        legacy = data.deserialize_model(payload)
        legacy.external_dataset_name = "external"
        legacy._external_source_records_unavailable = True
        legacy._runtime_cache_ready = True
        legacy._model_details_cache = {"payload": {"old": True}}
        self.repo.tables["qsar_models.model_bytes"] = [{"id": 1, "fk_model_id": 501, "bytes": serialize_model(legacy)}]
        self.repo.tables["qsar_models.models"][0]["external_dataset_name"] = "absent source dataset"
        self.repo.tables["qsar_datasets.data_points"].append({"id": 13, "fk_dataset_id": 2, "canon_qsar_smiles": "CN", "qsar_property_value": 4.0})
        self.repo.tables["qsar_descriptors.descriptor_values"].append({"id": 4, "fk_descriptor_set_id": 1, "canon_qsar_smiles": "CN", "values_tsv": None})
        model = data.load_model(self.repo, 501)
        self.assertEqual(model.external_dataset_name, "external")
        self.assertEqual(model.df_external["ID"].tolist(), ["CO"])
        self.assertFalse(getattr(model, "_external_source_records_unavailable", False))
        self.assertFalse(getattr(model, "_runtime_cache_ready", False))
        self.assertFalse(hasattr(model, "_model_details_cache"))

    def test_missing_external_source_preserves_embedded_arrays_and_metadata(self):
        import pandas as pd
        import model_ws_db_utilities as service
        payload = b"".join(bytes(row["bytes"]) for row in sorted(self.repo.tables["qsar_models.model_bytes"], key=lambda row: row["id"]))
        legacy = data.deserialize_model(payload)
        legacy.external_dataset_name = "KOC v2 external"
        legacy.external_dataset_description = "Embedded external validation v2"
        legacy.num_external = 3
        legacy.df_external = pd.DataFrame({"ID": ["external-a", "external-b", "external-c"],
                                           "Property": [1.0, 2.0, 3.0], "x": [4.0, 5.0, 6.0]}, index=[7, 8, 9])
        legacy.df_preds_external = pd.DataFrame({"id": ["external-a", "external-c"], "exp": [1.0, 3.0], "pred": [1.1, 2.9]})
        legacy.df_dsstoxRecords_external = pd.DataFrame({"canonicalSmiles": ["external-a"], "sid": ["SID-A"],
                                                        "cid": ["CID-A"], "casrn": [None], "name": ["Embedded chemical"],
                                                        "smiles": [None], "inchiKey": [None]})
        frames = {name: getattr(legacy, name).copy(deep=True) for name in
                  ("df_external", "df_preds_external", "df_dsstoxRecords_external")}
        serialized = serialize_model(legacy)
        self.repo.tables["qsar_models.model_bytes"] = [{"id": 1, "fk_model_id": 501, "bytes": serialized}]
        # The SQL metadata still names an existing, different external set.
        # It must never replace the embedded v2 evidence or its identities.
        original_tables = copy.deepcopy(self.repo.tables)
        with patch.object(service, "getEngine", side_effect=AssertionError("PostgreSQL accessed")), patch.object(
            service, "getSession", side_effect=AssertionError("PostgreSQL accessed")
        ), patch("db.mongo_training_data.get_external_instances", side_effect=AssertionError("Missing source dataset queried")):
            model = data.load_model(self.repo, 501)
        self.assertEqual(model.external_dataset_name, "KOC v2 external")
        self.assertEqual(model.external_dataset_description, "Embedded external validation v2")
        self.assertEqual(model.num_external, 3)
        self.assertTrue(model._external_source_records_unavailable)
        for name, expected in frames.items():
            pd.testing.assert_frame_equal(getattr(model, name), expected)
        self.assertEqual(self.repo.tables, original_tables)
        self.assertEqual(self.repo.tables["qsar_models.model_bytes"][0]["bytes"], serialized)

    def test_dsstox_main_join_preserves_duplicates_and_external_requires_snapshot_match(self):
        self.repo.tables["qsar_models.dsstox_records"].append({"dtxcid": "CID1", "dtxsid": "SID1duplicate", "fk_dsstox_snapshot_id": 1})
        main = data._dsstox_records(self.repo, "primary")
        self.assertEqual(main["canonicalSmiles"].tolist(), ["C", "C", "CC"])
        self.assertEqual(main["sid"].iloc[:2].tolist(), ["SID1", "SID1duplicate"])
        self.assertTrue(data._dsstox_records(self.repo, "external", external=True).empty)

    def test_corrupt_imported_snapshot_is_generic_storage_error(self):
        self.repo.tables["qsar_models.model_bytes"] = [{"id": 1, "fk_model_id": 501, "bytes": b"broken snapshot"}]
        with self.assertRaises(ProjectDataUnavailableError) as caught:
            data.load_model(self.repo, 501)
        self.assertNotIn("broken snapshot", str(caught.exception))

    def test_explicit_repository_bypasses_cached_model_from_other_version(self):
        import model_ws_db_utilities as service
        cached = SimpleNamespace(modelId="501", _project_data_version="wrong-version")
        with patch.object(service, "models", {"501": cached}), patch.object(service.model_cache, "read_model_snapshot", return_value=cached) as read_cache:
            model = service.ModelInitializer().init_model("501", repository=self.repo)
        read_cache.assert_not_called()
        self.assertEqual(model._project_data_version, self.repo.version)
        self.assertIsNot(model, cached)

    def test_available_models_preserves_visibility_filter_and_source_metadata(self):
        tables = source_tables()
        private = copy.deepcopy(tables["qsar_models.models"][0])
        private.update(id=502, is_public=False)
        foreign = copy.deepcopy(tables["qsar_models.models"][0])
        foreign.update(id=503, fk_source_id=4)
        tables["qsar_models.models"] += [private, foreign]
        descriptions = data.available_models(ModelRepository(tables))
        self.assertEqual(len(descriptions), 1)
        self.assertEqual(str(descriptions[0]["modelId"]), "501")


if __name__ == "__main__":
    unittest.main()
