"""Read-through report upgrades must never repeat the prediction workflow."""
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

import model_ws_db_utilities as runtime
from db.project_data_store import ProjectDataUnavailableError
from util import predict_constants as pc


MODEL_ID = 1066
FILE_API = "/api/predictor_models/model/file/"


class LazyCacheEnrichmentTests(unittest.TestCase):
    def setUp(self):
        self.predictor = runtime.ModelPredictor.__new__(runtime.ModelPredictor)
        self.original_details = {
            "modelId": MODEL_ID,
            "modelMethod": "rf_1",
            "propertyIsBinary": True,
            "propertyName": pc.RBIODEG, "unitsModel": pc.BINARY, "unitsDisplay": pc.BINARY,
            "descriptorService": "webtest",
            "performance": {
                "train": {"MAE": 0.0},
                "fiveFoldICV": {"MAE": 0.3},
                "external": {"MAE": 0.4},
                "externalAD": {},
            },
            "customMetadata": {"retain": [1, 2]},
        }
        self.details_store = {"payload": copy.deepcopy(self.original_details), "version": 0}
        self.model = SimpleNamespace(
            modelId=str(MODEL_ID), is_binary=True, num_categories=2,
            propertyName=pc.RBIODEG, unitsModel=pc.BINARY, unitsDisplay=pc.BINARY, descriptorService="webtest",
            num_training=4, num_prediction=4,
            df_training=pd.DataFrame({"ID": list("abcd"), "Property": [0, 0, 1, 1]}),
            df_prediction=pd.DataFrame({"ID": list("efgh"), "Property": [0, 0, 1, 1]}),
            modelStatistics={
                "Concordance_Training": 0.75,
                "BA_Training": 0.75, "SN_Training": 0.5, "SP_Training": 1.0,
                "Concordance_CV_Training": 0.5,
                "BA_CV_Training": 0.5, "SN_CV_Training": 0.5, "SP_CV_Training": 0.5,
                "Concordance_Test": 0.0,
                "BA_Test": 0.0, "SN_Test": 0.0, "SP_Test": 0.0,
            },
            do_predictions=Mock(side_effect=AssertionError("Inference is forbidden on a cache hit")),
        )
        self.records = {}
        self.prediction_writes = []
        self._patches = []
        self.addCleanup(self._stop_patches)
        runtime._REPORT_ENRICHMENT_BACKOFF.clear()
        self.addCleanup(runtime._REPORT_ENRICHMENT_BACKOFF.clear)
        self._start(patch.dict(runtime.models, {}, clear=True))
        self._start(patch(
            "db.project_data_store.get_project_repository",
            side_effect=ProjectDataUnavailableError("Permanent report source unavailable in this cache-only fixture"),
        ))
        self._start(patch.object(runtime.model_cache, "model_artifact_cache_enabled", return_value=True))
        self.read_details = self._start(patch.object(
            runtime.model_cache, "read_model_details", side_effect=self._read_details,
        ))
        self.update_details = self._start(patch.object(
            runtime.model_cache, "update_model_details_if_unchanged", side_effect=self._update_details,
        ))
        self.write_details = self._start(patch.object(
            runtime.model_cache, "write_model_details", side_effect=self._write_details,
        ))
        self.create_details = self._start(patch.object(
            runtime.model_cache, "write_model_details_if_absent", side_effect=self._create_details,
        ))
        self.read_snapshot = self._start(patch.object(
            runtime.model_cache, "read_model_snapshot", return_value=self.model,
        ))
        self._start(patch.object(runtime, "get_cached_predictions", side_effect=self._read_predictions))
        self.write_predictions = self._start(patch.object(
            runtime, "enrich_cached_predictions", side_effect=self._write_predictions,
        ))
        self._start(patch.object(
            self.predictor, "_build_prediction_cache_key", side_effect=lambda _, smiles: f"{smiles}-1066",
        ))
        self._start(patch.object(
            self.predictor, "_build_prediction_cache_lookup_keys", side_effect=lambda _, smiles: [f"{smiles}-1066"],
        ))
        self._start(patch.object(self.predictor, "_cached_prediction_conflicts_with_cache_key", return_value=False))
        self._start(patch.object(
            self.predictor, "_ensure_cached_prediction_uses_input_chemical", side_effect=lambda value, _: value,
        ))
        for name in (
            "_resolve_model_context", "_ensure_model_runtime_cache", "_standardize_smiles_batch",
            "_calculate_descriptors_batch", "_predict_model_smiles_batch_from_standardized_results",
        ):
            self._start(patch.object(
                self.predictor, name, side_effect=AssertionError(f"Unexpected cache-hit workflow: {name}"),
            ))
        self._start(patch.object(
            runtime.ModelInitializer, "init_model", side_effect=AssertionError("Full model initialization forbidden"),
        ))
        self._start(patch.object(runtime, "getSession", side_effect=AssertionError("PostgreSQL forbidden")))

    def _start(self, patcher):
        self._patches.append(patcher)
        return patcher.start()

    def _stop_patches(self):
        for patcher in reversed(self._patches):
            patcher.stop()

    def _read_details(self, model_id, file_api, *, include_report_version=False):
        self.assertEqual(int(model_id), MODEL_ID)
        payload = copy.deepcopy(self.details_store["payload"])
        return (payload, self.details_store["version"]) if include_report_version else payload

    def _update_details(self, model_id, file_api, original, enriched, *, report_version):
        if self.details_store["payload"] != original:
            return False
        self.details_store = {"payload": copy.deepcopy(enriched), "version": report_version}
        return True

    def _write_details(self, model_id, file_api, payload, *, report_version=0):
        self.details_store = {"payload": copy.deepcopy(payload), "version": report_version}

    def _create_details(self, model_id, file_api, payload, *, report_version=0):
        if self.details_store["payload"] is not None:
            return False
        self.details_store = {"payload": copy.deepcopy(payload), "version": report_version}
        return True

    def _read_predictions(self, keys):
        return copy.deepcopy({key: self.records[key] for key in keys if key in self.records})

    def _write_predictions(self, items):
        items = list(items)
        self.prediction_writes.extend(copy.deepcopy(items))
        changed = 0
        for key, original, enriched in items:
            self.assertNotIn("*", key)
            if self.records.get(key) == original:
                self.records[key] = copy.deepcopy(enriched)
                changed += 1
        return changed

    @staticmethod
    def _prediction(smiles, value=0.25):
        return {
            "chemicalIdentifiers": {"smiles": smiles, "name": f"Cached {smiles}"},
            "modelResults": {"predictionValueUnitsModel": value, "predictionValueUnitsDisplay": value,
                             "unitsModel": pc.BINARY, "unitsDisplay": pc.BINARY,
                             "predictionError": None, "adEstimates": [{"AD": True}]},
            "neighborResultsTraining": {
                "set": "Training", "MAE": 0.0, "BA": 0.0,
                "neighbors": [{"exp": 0, "pred": 0.1}, {"exp": 1, "pred": 0.9}],
            },
            "neighborResultsPrediction": {
                "set": "Test", "MAE": 0.8,
                "neighbors": [{"exp": 0, "pred": 0.9}, {"exp": 1, "pred": 0.1}],
            },
            "unknownField": {"preserved": True},
        }

    def _set_current_details(self):
        details = copy.deepcopy(self.original_details)
        details["numCategories"] = 2
        for name in ("train", "fiveFoldICV", "external"):
            details["performance"][name].update(N=4, A=0.5, BA=0.5, SN=0.5, SP=0.5)
        details["performance"]["externalAD"].update(
            BA_inside_AD=None, BA_outside_AD=None, Fraction_inside_AD=None,
        )
        self.details_store = {"payload": details, "version": 1}
        return details

    def test_all_hit_batch_enriches_once_preserving_order_duplicates_and_existing_zero(self):
        original_a = self._prediction("CC")
        original_b = self._prediction("CCO", value=0.75)
        self.records = {"CC-1066": copy.deepcopy(original_a), "CCO-1066": copy.deepcopy(original_b)}

        output = self.predictor._predict_from_db_batch(MODEL_ID, ["CCO", "CC", "CCO"])

        self.assertEqual([row["chemicalIdentifiers"]["smiles"] for row in output], ["CCO", "CC", "CCO"])
        self.assertEqual([row["modelResults"]["predictionValueUnitsModel"] for row in output], [0.75, 0.25, 0.75])
        for row in output:
            self.assertEqual(row["modelResults"]["adEstimates"], [{"AD": True}])
            self.assertEqual(row["unknownField"], {"preserved": True})
            self.assertEqual(row["modelDetails"]["performance"]["train"]["N"], 4)
            self.assertEqual(row["neighborResultsTraining"]["BA"], 0.0)
            self.assertEqual(row["neighborResultsTraining"]["SN"], 1.0)
            self.assertEqual(row["neighborResultsTraining"]["SP"], 1.0)
            self.assertEqual(row["neighborResultsPrediction"]["BA"], 0.0)
        self.assertEqual({key for key, _, _ in self.prediction_writes}, {"CC-1066", "CCO-1066"})
        self.assertEqual(len(self.prediction_writes), 2)
        self.update_details.assert_called_once()
        self.read_snapshot.assert_called_once()
        self.model.do_predictions.assert_not_called()
        self.assertEqual(self.original_details["performance"]["train"], {"MAE": 0.0})
        self.assertNotIn("SN", original_a["neighborResultsTraining"])

    def test_repeated_hit_reads_persisted_enrichment_without_reloading_or_rewriting(self):
        self.records = {"CC-1066": self._prediction("CC")}

        first = self.predictor._predict_from_db_batch(MODEL_ID, ["CC"])
        writes = len(self.prediction_writes)
        second = self.predictor._predict_from_db_batch(MODEL_ID, ["CC"])

        self.assertEqual(second, first)
        self.assertEqual(len(self.prediction_writes), writes)
        self.read_snapshot.assert_called_once()
        self.update_details.assert_called_once()
        self.assertEqual(self.details_store["version"], 1)
        self.assertNotIn("report_version", second[0]["modelDetails"])

    def test_missing_snapshot_keeps_old_metadata_and_retries_only_after_backoff(self):
        self.read_snapshot.return_value = None
        with patch.object(runtime.time, "monotonic", return_value=100.0):
            first = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)
            second = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)
        self.assertEqual(first, self.original_details)
        self.assertEqual(second, self.original_details)
        self.read_snapshot.assert_called_once()
        self.update_details.assert_not_called()

        self.read_snapshot.return_value = self.model
        with patch.object(runtime.time, "monotonic", return_value=100000.0):
            third = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)
        self.assertEqual(third["performance"]["train"]["N"], 4)
        self.assertEqual(self.read_snapshot.call_count, 2)

    def test_absent_metadata_document_is_rebuilt_and_persisted_without_prediction_workflow(self):
        self.details_store = {"payload": None, "version": 0}
        self.model._model_details_cache = {"file_api": FILE_API, "payload": copy.deepcopy(self.original_details)}
        self.records = {"CC-1066": self._prediction("CC")}

        first = self.predictor._predict_from_db_batch(MODEL_ID, ["CC"])
        second = self.predictor._predict_from_db_batch(MODEL_ID, ["CC"])

        self.assertEqual(first, second)
        self.assertEqual(first[0]["modelDetails"]["performance"]["train"]["N"], 4)
        self.assertEqual(first[0]["modelDetails"]["customMetadata"], {"retain": [1, 2]})
        self.assertEqual(first[0]["neighborResultsTraining"]["SN"], 1.0)
        self.assertEqual(self.details_store["version"], 1)
        self.create_details.assert_called_once()
        self.read_snapshot.assert_called_once()
        self.update_details.assert_not_called()
        self.write_details.assert_not_called()
        self.assertEqual(len(self.prediction_writes), 1)

    def test_absent_metadata_and_unavailable_snapshot_still_return_cached_prediction(self):
        self.details_store = {"payload": None, "version": 0}
        self.records = {"CC-1066": self._prediction("CC")}
        self.read_snapshot.side_effect = runtime.model_cache.ModelArtifactCacheUnavailableError("offline")
        with patch.object(runtime.time, "monotonic", return_value=100.0):
            first = self.predictor._predict_from_db_batch(MODEL_ID, ["CC"])
            second = self.predictor._predict_from_db_batch(MODEL_ID, ["CC"])

        self.assertEqual(first, second)
        self.assertEqual(first[0]["modelResults"]["predictionValueUnitsModel"], 0.25)
        self.assertNotIn("error", first[0])
        self.assertIsNone(first[0].get("modelDetails"))
        self.assertNotIn("SN", first[0]["neighborResultsTraining"])
        self.read_snapshot.assert_called_once()
        self.create_details.assert_not_called()
        self.update_details.assert_not_called()
        self.write_predictions.assert_not_called()

    def test_embedded_legacy_metadata_survives_when_document_and_snapshot_are_unavailable(self):
        embedded = copy.deepcopy(self._set_current_details())
        embedded["legacyOnly"] = {"retain": "yes"}
        self.details_store = {"payload": None, "version": 0}
        prediction = self._prediction("CC")
        prediction["modelDetails"] = copy.deepcopy(embedded)
        self.records = {"CC-1066": prediction}
        self.read_snapshot.side_effect = runtime.model_cache.ModelArtifactCacheUnavailableError("offline")

        result = self.predictor._predict_from_db_batch(MODEL_ID, ["CC"])

        self.assertEqual(result[0]["modelDetails"], embedded)
        self.assertEqual(result[0]["modelResults"]["predictionValueUnitsModel"], 0.25)
        self.assertEqual(result[0]["neighborResultsTraining"]["SN"], 1.0)
        self.assertEqual(self.records["CC-1066"]["modelDetails"], embedded)
        self.assertNotIn("error", result[0])
        self.create_details.assert_not_called()
        self.update_details.assert_not_called()

    def test_partial_snapshot_does_not_mark_metadata_complete_or_block_later_repair(self):
        self.read_snapshot.return_value = SimpleNamespace(
            modelId=str(MODEL_ID), is_binary=True, num_categories=None,
            num_training=None, num_prediction=None, df_training=None,
            df_prediction=None, modelStatistics={},
        )
        with patch.object(runtime.time, "monotonic", return_value=100.0):
            first = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)
            second = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)

        self.assertEqual(first, second)
        self.assertIsNone(first.get("numCategories"))
        self.assertIsNone(first["performance"]["train"].get("N"))
        self.assertEqual(self.details_store["version"], 0)
        self.read_snapshot.assert_called_once()

        self.read_snapshot.return_value = self.model
        with patch.object(runtime.time, "monotonic", return_value=100000.0):
            complete = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)
        self.assertEqual(complete["numCategories"], 2)
        self.assertEqual(complete["performance"]["train"]["N"], 4)
        self.assertEqual(self.details_store["version"], 1)
        self.assertEqual(self.read_snapshot.call_count, 2)

    def test_missing_statistics_remain_retryable_even_with_known_counts_and_prior_version(self):
        complete_statistics = copy.deepcopy(self.model.modelStatistics)
        for prior_version in (0, 1):
            with self.subTest(prior_version=prior_version):
                runtime._REPORT_ENRICHMENT_BACKOFF.clear()
                partial = copy.deepcopy(self.original_details)
                partial["numCategories"] = 2
                for name in ("train", "fiveFoldICV", "external"):
                    partial["performance"][name]["N"] = 4
                self.details_store = {"payload": partial, "version": prior_version}
                incomplete_model = SimpleNamespace(
                    modelId=str(MODEL_ID), is_binary=True, num_categories=2,
                    num_training=4, num_prediction=4,
                    df_training=None, df_prediction=None,
                    df_preds_training_cv=None, df_preds_test=None, modelStatistics={},
                )
                self.read_snapshot.reset_mock()
                self.read_snapshot.return_value = incomplete_model
                with patch.object(runtime.time, "monotonic", return_value=100.0):
                    first = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)
                    second = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)

                self.assertEqual(first, second)
                self.assertEqual(first["numCategories"], 2)
                self.assertEqual(first["performance"]["train"]["N"], 4)
                self.assertIsNone(first["performance"]["train"].get("BA"))
                self.assertEqual(self.details_store["version"], 0)
                self.read_snapshot.assert_called_once()

                incomplete_model.modelStatistics = copy.deepcopy(complete_statistics)
                with patch.object(runtime.time, "monotonic", return_value=100000.0):
                    repaired = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)

                self.assertEqual(repaired["performance"]["train"]["BA"], 0.75)
                self.assertEqual(repaired["performance"]["external"]["A"], 0.0)
                self.assertEqual(repaired["performance"]["external"]["BA"], 0.0)
                self.assertEqual(repaired["performance"]["train"]["MAE"], 0.0)
                self.assertEqual(self.details_store["version"], 1)
                self.assertEqual(self.read_snapshot.call_count, 2)

    def test_unknown_category_count_defers_neighbor_metrics_until_model_type_is_known(self):
        self.records = {"CC-1066": self._prediction("CC")}
        # This subset cannot establish whether the full model has two or three
        # classes; cached ternary predictions are class labels, not probabilities.
        self.records["CC-1066"]["neighborResultsTraining"]["neighbors"] = [
            {"exp": 0, "pred": 0}, {"exp": 1, "pred": 1},
        ]
        self.read_snapshot.return_value = SimpleNamespace(
            modelId=str(MODEL_ID), is_binary=True, num_categories=None,
            num_training=None, num_prediction=None, df_training=None,
            df_prediction=None, modelStatistics={},
        )
        with patch.object(runtime.time, "monotonic", return_value=100.0):
            unknown = self.predictor._predict_from_db_batch(MODEL_ID, ["CC"])
        self.assertNotIn("SN", unknown[0]["neighborResultsTraining"])
        self.assertNotIn("RECALL_CLASS_0", unknown[0]["neighborResultsTraining"])
        self.write_predictions.assert_not_called()
        self.assertEqual(self.details_store["version"], 0)

        self.model.num_categories = 3
        for tag in ("_Training", "_CV_Training", "_Test"):
            for category in range(3):
                self.model.modelStatistics[f"RECALL_CLASS_{category}{tag}"] = 1.0
        self.read_snapshot.return_value = self.model
        with patch.object(runtime.time, "monotonic", return_value=100000.0):
            known = self.predictor._predict_from_db_batch(MODEL_ID, ["CC"])
        report = known[0]["neighborResultsTraining"]
        self.assertEqual(known[0]["modelDetails"]["numCategories"], 3)
        self.assertEqual(report["RECALL_CLASS_0"], 1.0)
        self.assertEqual(report["RECALL_CLASS_1"], 1.0)
        self.assertIsNone(report["RECALL_CLASS_2"])
        self.assertNotIn("SN", report)
        self.assertEqual(self.details_store["version"], 1)

    def test_metadata_created_concurrently_wins_over_rebuilt_snapshot(self):
        concurrent = copy.deepcopy(self._set_current_details())
        concurrent["performance"]["train"]["N"] = 99
        concurrent["concurrentOnly"] = "keep"
        self.details_store = {"payload": None, "version": 0}

        def another_writer_creates_document(*args, **kwargs):
            self.details_store = {"payload": copy.deepcopy(concurrent), "version": 1}
            return False

        self.create_details.side_effect = another_writer_creates_document
        result = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)

        self.assertEqual(result, concurrent)
        self.assertEqual(self.details_store["payload"], concurrent)
        self.create_details.assert_called_once()
        self.read_snapshot.assert_called_once()
        self.update_details.assert_not_called()
        self.write_details.assert_not_called()

    def test_unavailable_snapshot_does_not_turn_cached_prediction_into_error(self):
        self.records = {"CC-1066": self._prediction("CC")}
        self.read_snapshot.side_effect = runtime.model_cache.ModelArtifactCacheUnavailableError("offline")

        output = self.predictor._predict_from_db_batch(MODEL_ID, ["CC"])

        self.assertEqual(output[0]["modelResults"]["predictionValueUnitsModel"], 0.25)
        self.assertNotIn("error", output[0])
        self.assertEqual(output[0]["modelDetails"], self.original_details)
        self.update_details.assert_not_called()

    def test_failed_metadata_write_keeps_enriched_response_during_backoff(self):
        self.update_details.side_effect = runtime.model_cache.ModelArtifactCacheUnavailableError("read-only storage")
        with patch.object(runtime.time, "monotonic", return_value=100.0):
            first = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)
            second = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)

        self.assertEqual(first["performance"]["train"]["N"], 4)
        self.assertEqual(second, first)
        self.assertEqual(self.details_store["payload"], self.original_details)
        self.read_snapshot.assert_called_once()
        self.update_details.assert_called_once()

    def test_current_metadata_does_not_load_or_rewrite_snapshot(self):
        current = self._set_current_details()

        result = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)

        self.assertEqual(result, current)
        self.read_snapshot.assert_not_called()
        self.update_details.assert_not_called()

    def test_registry_model_supplies_metadata_without_loading_snapshot(self):
        with patch.dict(runtime.models, {MODEL_ID: self.model}, clear=True):
            result = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)

        self.assertEqual(result["performance"]["train"]["N"], 4)
        self.read_snapshot.assert_not_called()
        self.update_details.assert_called_once()

    def test_concurrent_reader_with_stale_payload_reuses_successful_upgrade(self):
        # Both requests read the legacy document before the first update lands.
        self.read_details.side_effect = lambda *args, **kwargs: (copy.deepcopy(self.original_details), 0)

        first = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)
        second = self.predictor._read_model_details_cache(MODEL_ID, FILE_API)

        self.assertEqual(second, first)
        self.read_snapshot.assert_called_once()
        self.update_details.assert_called_once()

    def test_in_memory_model_metadata_is_repaired_without_full_rebuild(self):
        self.model._model_details_cache = {"file_api": FILE_API, "payload": copy.deepcopy(self.original_details)}
        self.model.getOriginalRegressionCoefficients2 = Mock(side_effect=AssertionError("Estimator access forbidden"))
        with patch.object(runtime, "ModelDetails", side_effect=AssertionError("Full metadata rebuild forbidden")):
            first = self.predictor._get_model_details_dict(self.model, FILE_API)
            second = self.predictor._get_model_details_dict(self.model, FILE_API)

        self.assertEqual(first["performance"]["train"]["N"], 4)
        self.assertEqual(first["performance"]["external"]["BA"], 0.0)
        self.assertEqual(second, first)
        self.assertEqual(self.model._model_details_cache["report_version"], 1)
        self.update_details.assert_called_once()
        self.write_details.assert_not_called()
        self.read_snapshot.assert_not_called()
        self.model.getOriginalRegressionCoefficients2.assert_not_called()

    def test_partial_in_memory_metadata_stays_retryable_without_repeated_reads_or_writes(self):
        model = SimpleNamespace(
            modelId=str(MODEL_ID), is_binary=True, num_categories=None,
            num_training=None, num_prediction=None, df_training=None,
            df_prediction=None, modelStatistics={},
            _model_details_cache={"file_api": FILE_API, "payload": copy.deepcopy(self.original_details)},
        )
        self.details_store = {"payload": None, "version": 0}
        with patch.object(runtime.time, "monotonic", return_value=100.0):
            first = self.predictor._get_model_details_dict(model, FILE_API)
            second = self.predictor._get_model_details_dict(model, FILE_API)

        self.assertEqual(first, second)
        self.assertEqual(model._model_details_cache["report_version"], 0)
        self.assertGreater(model._model_details_cache["enrichment_retry_after"], 100.0)
        self.assertEqual(self.details_store["version"], 0)
        self.read_details.assert_called_once()
        self.write_details.assert_called_once()
        self.update_details.assert_not_called()

        model.num_training = model.num_prediction = 4
        model.num_categories = 2
        model.modelStatistics = self.model.modelStatistics
        with patch.object(runtime.time, "monotonic", return_value=100000.0):
            complete = self.predictor._get_model_details_dict(model, FILE_API)

        self.assertEqual(complete["numCategories"], 2)
        self.assertEqual(complete["performance"]["train"]["N"], 4)
        self.assertEqual(model._model_details_cache["report_version"], 1)
        self.assertEqual(model._model_details_cache["enrichment_retry_after"], 0)
        self.assertEqual(self.details_store["version"], 1)
        self.assertEqual(self.read_details.call_count, 2)
        self.assertEqual(self.write_details.call_count, 1)
        self.update_details.assert_called_once()
        self.read_snapshot.assert_not_called()

    def test_current_persisted_metadata_wins_over_stale_in_memory_values(self):
        current = self._set_current_details()
        current["persistedOnly"] = {"source": "newer document"}
        stale = copy.deepcopy(self.original_details)
        stale["performance"]["train"]["N"] = 999
        self.model._model_details_cache = {"file_api": FILE_API, "payload": stale}

        result = self.predictor._get_model_details_dict(self.model, FILE_API)

        self.assertEqual(result, current)
        self.assertEqual(self.model._model_details_cache["payload"], current)
        self.assertEqual(stale["performance"]["train"]["N"], 999)
        self.read_snapshot.assert_not_called()
        self.update_details.assert_not_called()
        self.write_details.assert_not_called()

    def test_metadata_omission_does_not_disable_neighbor_enrichment(self):
        self._set_current_details()
        self.records = {"CC-1066": self._prediction("CC")}

        result = self.predictor._predict_from_db_batch(MODEL_ID, ["CC"], include_model_details=False)

        self.assertNotIn("modelDetails", result[0])
        self.assertEqual(result[0]["neighborResultsTraining"]["SN"], 1.0)
        self.assertEqual(len(self.prediction_writes), 1)
        self.read_snapshot.assert_not_called()

    def test_mixed_batch_enriches_hit_even_when_missing_model_blocks_other_rows(self):
        self._set_current_details()
        self.records = {"CC-1066": self._prediction("CC")}
        with (
            patch.object(self.predictor, "_resolve_model_context", return_value=(None, None, "model unavailable")),
            patch.object(
                self.predictor, "_build_prediction_error_report",
                side_effect=lambda smiles, details, error: {
                    "chemicalIdentifiers": {"smiles": smiles}, "modelResults": None,
                    "error": {"code": "model_unavailable", "message": error},
                },
            ),
        ):
            result = self.predictor._predict_from_db_batch(MODEL_ID, ["CC", "CCC"])

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["modelResults"]["predictionValueUnitsModel"], 0.25)
        self.assertEqual(result[0]["neighborResultsTraining"]["SN"], 1.0)
        self.assertEqual(result[1]["error"]["code"], "model_unavailable")
        self.assertEqual([item[0] for item in self.prediction_writes], ["CC-1066"])
        self.read_snapshot.assert_not_called()

    def test_wildcard_hit_updates_only_the_concrete_matching_key(self):
        self._set_current_details()
        concrete_key = "AAAAAAAAAAAAAA-BBBBBBBBBB-C-1066"
        wildcard_key = "AAAAAAAAAAAAAA*-1066"
        self.records = {concrete_key: self._prediction("CC")}

        def wildcard_values(_):
            value = copy.deepcopy(self.records[concrete_key])
            return {wildcard_key: value, concrete_key: value}

        with (
            patch.object(runtime, "get_cached_predictions", side_effect=wildcard_values),
            patch.object(self.predictor, "_build_prediction_cache_key", return_value="requested-exact-1066"),
            patch.object(self.predictor, "_build_prediction_cache_lookup_keys", return_value=[wildcard_key]),
        ):
            output = self.predictor._predict_from_db_batch(MODEL_ID, ["CC"])

        self.assertEqual(output[0]["neighborResultsTraining"]["SN"], 1.0)
        self.assertEqual([item[0] for item in self.prediction_writes], [concrete_key])
        self.assertEqual(set(self.records), {concrete_key})


if __name__ == "__main__":
    unittest.main()
