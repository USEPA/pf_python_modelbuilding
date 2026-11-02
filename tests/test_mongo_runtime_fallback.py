"""The permanent source must survive absent caches and explicit version pins."""
import copy
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from db import model_cache
from db import mongo_model_data
from db.project_data_store import ProjectDataUnavailableError
import model_ws_db_utilities as service
from util import get_model_file as files, helpers
try:
    from tests.test_mongo_model_data import ModelRepository, source_tables
except ModuleNotFoundError:
    from test_mongo_model_data import ModelRepository, source_tables


class MongoRuntimeFallbackTests(unittest.TestCase):
    def setUp(self):
        self.repositories = []
        def repository(**options):
            repo = ModelRepository(source_tables(), version=options.get("version") or os.getenv("PREDICTOR_DATA_VERSION") or "source-v1")
            self.repositories.append(repo)
            return repo
        self.patches = [
            patch.dict(os.environ, {"PREDICTOR_DATA_BACKEND": "mongo", "PREDICTOR_DATA_VERSION": ""}),
            patch.object(service, "models", {}), patch.object(files, "cache", {}),
            patch.object(service, "_REPORT_ENRICHMENT_BACKOFF", {}),
            patch("db.project_data_store.get_project_repository", side_effect=repository),
            patch.object(service, "getEngine", side_effect=AssertionError("PostgreSQL accessed")),
            patch.object(service, "getSession", side_effect=AssertionError("PostgreSQL accessed")),
            patch.object(files, "fetch_model_file_from_postgres", side_effect=AssertionError("PostgreSQL accessed")),
            patch.object(model_cache, "model_artifact_cache_enabled", return_value=True),
            patch.object(model_cache, "read_model_snapshot", return_value=None),
            patch.object(model_cache, "read_model_file", return_value=None),
            patch.object(model_cache, "read_model_details", return_value=(None, 0)),
            patch.object(model_cache, "write_model_snapshot"),
            patch.object(model_cache, "write_model_file"),
            patch.object(model_cache, "write_model_details"),
            patch.object(model_cache, "write_model_details_if_absent", return_value=True),
            patch.object(model_cache, "update_model_details_if_unchanged", return_value=True),
        ]
        for current in self.patches:
            current.start()
            self.addCleanup(current.stop)

    def test_empty_disposable_caches_restore_model_and_file_from_permanent_rows(self):
        model = service.ModelInitializer().init_model("501")
        self.assertEqual(model._project_data_version, "source-v1")
        self.assertEqual(model.df_training["ID"].tolist(), ["C"])
        self.assertEqual(model.modelStatistics["R2_Test"], 0.75)
        self.assertEqual(files.fetch_model_file(501, 2)[0], b"legacy-excel")
        self.assertTrue(all(repo.closed for repo in self.repositories))

    def test_unavailable_artifact_caches_do_not_hide_permanent_model_or_file(self):
        with patch.object(model_cache, "read_model_snapshot", side_effect=model_cache.ModelArtifactCacheUnavailableError("cache offline")), patch.object(
            model_cache, "read_model_file", side_effect=model_cache.ModelArtifactCacheUnavailableError("cache offline")
        ):
            model = service.ModelInitializer().init_model("501")
            self.assertEqual(model.modelId, "501")
            self.assertEqual(files.fetch_model_file(501, 2)[0], b"legacy-excel")
        self.assertTrue(all(repo.closed for repo in self.repositories))

    def test_cache_warming_failure_never_invalidates_a_restored_source_model(self):
        with patch.object(model_cache, "write_model_snapshot", side_effect=RuntimeError("broken cache codec")):
            model = service.ModelInitializer().init_model("501")
        self.assertEqual(model.modelId, "501")
        self.assertTrue(self.repositories[-1].closed)

    def test_report_enrichment_can_use_permanent_model_with_artifact_cache_disabled(self):
        with patch.object(model_cache, "model_artifact_cache_enabled", return_value=False):
            model = service.ModelPredictor._load_cached_report_model(501)
        self.assertIsNotNone(model)
        self.assertEqual(model._project_data_version, "source-v1")
        self.assertEqual(model.num_training, 1)
        self.assertTrue(self.repositories[-1].closed)

    def test_report_enrichment_can_use_permanent_model_after_artifact_miss_or_outage(self):
        for failure in (None, model_cache.ModelArtifactCacheUnavailableError("cache offline")):
            with self.subTest(failure=failure), patch.object(model_cache, "read_model_snapshot", side_effect=failure):
                model = service.ModelPredictor._load_cached_report_model(501)
            self.assertEqual(model._project_data_version, "source-v1")
            self.assertEqual(model.num_training, 1)
            self.assertTrue(self.repositories[-1].closed)

    def test_pin_bypasses_resident_model_and_disposable_snapshot_from_another_version(self):
        stale = SimpleNamespace(modelId="501", _project_data_version="old-version")
        service.models["501"] = stale
        with patch.dict(os.environ, {"PREDICTOR_DATA_VERSION": "source-v2"}), patch.object(
            model_cache, "read_model_snapshot", return_value=stale
        ) as read_snapshot:
            model = service.ModelInitializer().init_model("501")
        self.assertIsNot(model, stale)
        self.assertEqual(model._project_data_version, "source-v2")
        read_snapshot.assert_not_called()
        self.assertTrue(self.repositories[-1].closed)

    def test_pin_bypasses_resident_file_and_disposable_file_from_another_version(self):
        stale = (b"old workbook", "old.xlsx", "application/old")
        files.cache[(501, 2)] = stale
        with patch.dict(os.environ, {"PREDICTOR_DATA_VERSION": "source-v2"}), patch.object(
            model_cache, "read_model_file", return_value=stale
        ) as read_file:
            value = files.fetch_model_file(501, 2)
        self.assertEqual(value[0], b"legacy-excel")
        self.assertEqual(self.repositories[-1].version, "source-v2")
        read_file.assert_not_called()

    def test_pin_metadata_bypasses_disposable_details_and_uses_pinned_model(self):
        stale = {"modelId": "501", "modelName": "old", "propertyName": "old property",
                 "propertyIsBinary": False, "performance": {"train": {"N": 999}}}
        with patch.dict(os.environ, {"PREDICTOR_DATA_VERSION": "source-v2"}), patch.object(
            model_cache, "read_model_details", return_value=(stale, 1)
        ) as read_details:
            details, error = service.ModelPredictor().get_model_details_dict_for_model_id(501, "/api/predictor_models/model/file/")
        self.assertIsNone(error)
        self.assertEqual(details["propertyName"], "fixture property")
        self.assertEqual(details["performance"]["train"]["N"], 1)
        read_details.assert_not_called()
        self.assertTrue(any(repo.version == "source-v2" for repo in self.repositories))

    def test_pin_predictions_do_not_read_or_write_unversioned_prediction_cache(self):
        predictor = service.ModelPredictor()
        generated = {
            "chemicalIdentifiers": {"smiles": "CC", "canonicalSmiles": "CC"},
            "modelResults": {"predictionValueUnitsModel": 2.0, "predictionValueUnitsDisplay": 2.0,
                             "unitsModel": "u", "unitsDisplay": "u", "predictionError": None,
                             "adEstimates": [{"AD": True}]},
            "neighborResultsTraining": {"neighbors": [{"exp": 1.0, "pred": 1.0, "distance": 0.0}], "MAE": 0.0},
            "neighborResultsPrediction": {"neighbors": [{"exp": 1.0, "pred": 1.0, "distance": 0.0}], "MAE": 0.0},
        }
        stale = copy.deepcopy(generated)
        stale["modelResults"].update(predictionValueUnitsModel=111.0, predictionValueUnitsDisplay=111.0)
        with patch.dict(os.environ, {"PREDICTOR_DATA_VERSION": "source-v2"}), patch.object(
            predictor, "_build_prediction_cache_key", return_value="INCHI-501"
        ), patch.object(predictor, "_build_prediction_cache_lookup_keys", return_value=["INCHI-501"]), patch.object(
            service, "get_cached_predictions", return_value={"INCHI-501": copy.deepcopy(stale)}
        ) as read_predictions, patch.object(service, "cache_predictions") as write_predictions, patch.object(
            predictor, "_cached_prediction_conflicts_with_cache_key", return_value=False
        ), patch.object(predictor, "_ensure_cached_prediction_uses_input_chemical", side_effect=lambda report, _smiles: report), patch.object(
            predictor, "_resolve_model_context", return_value=(SimpleNamespace(), {"modelId": "501"}, None)
        ), patch.object(predictor, "_standardize_smiles_batch", return_value=[{}]), patch.object(
            predictor, "_predict_model_smiles_batch_from_standardized_results", return_value=[generated]
        ):
            result = predictor._predict_from_db_batch(501, ["CC"], include_model_details=False)
        self.assertEqual(result[0]["modelResults"]["predictionValueUnitsModel"], 2.0)
        read_predictions.assert_not_called()
        write_predictions.assert_not_called()

    def test_pin_local_metadata_enrichment_uses_model_instead_of_unversioned_details(self):
        repo = ModelRepository(source_tables(), version="source-v2")
        model = mongo_model_data.load_model(repo, 501)
        file_api = "/api/predictor_models/model/file/"
        model._model_details_cache = {"file_api": file_api, "payload": {"modelId": "501"}, "report_version": 0}
        stale = {"modelId": "501", "propertyName": "old property"}
        with patch.dict(os.environ, {"PREDICTOR_DATA_VERSION": "source-v2"}), patch.object(
            model_cache, "read_model_details", return_value=(stale, 0)
        ) as read_details:
            details = service.ModelPredictor()._get_model_details_dict(model, file_api)
        self.assertEqual(details["propertyName"], "fixture property")
        read_details.assert_not_called()

    def test_pin_top_level_metadata_ignores_resident_response_from_another_version(self):
        import app
        old = {"endpoints": [{"modelId": 501, "modelName": "old version"}]}
        with patch.dict(os.environ, {"PREDICTOR_DATA_VERSION": "source-v2"}), patch.object(app, "_metadata", old), patch.object(
            app, "METADATA_MODEL_IDS", (501,)
        ), patch.object(app, "METADATA_MODEL_BUILD_YEARS", {501: 2026}), patch.object(
            app, "collect_model_details_for_metadata", return_value=[{"modelId": 501, "modelName": "pinned version"}]
        ) as collect:
            metadata = app.get_metadata()
            self.assertIs(app._metadata, old)
        self.assertEqual(metadata["endpoints"][0]["modelName"], "pinned version")
        collect.assert_called_once_with([501])

    def test_unavailable_pinned_source_is_generic_503_at_prediction_boundary(self):
        boundary_predictor = SimpleNamespace(predictFromDB=lambda model_id, *_args, **_kwargs: service.ModelInitializer().init_model(model_id))
        with patch.dict(os.environ, {"PREDICTOR_DATA_VERSION": "source-v2"}), patch(
            "db.project_data_store.get_project_repository", side_effect=ProjectDataUnavailableError("private connection secret")
        ), patch.object(helpers, "_get_request_predictor", return_value=boundary_predictor):
            response = helpers.make_predictdb_response(501, smiles="C")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private connection secret", response.body.decode())


if __name__ == "__main__":
    unittest.main()
