import copy
import math
from types import SimpleNamespace
import unittest

from util.report_cache_enrichment import (
    REPORT_ENRICHMENT_VERSION,
    enrich_model_details,
    enrich_prediction_report,
    model_details_have_core_metadata,
    model_details_need_enrichment,
)


class Frame:
    """Small dataframe stand-in; the helper must not import pandas to read it."""
    def __init__(self, rows, columns=None):
        self.rows = rows
        self.columns = columns or list(rows[0]) if rows else columns or []

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, column):
        return [row.get(column) for row in self.rows]

    def to_dict(self, orient):
        assert orient == "records"
        return copy.deepcopy(self.rows)


class MetadataEnrichmentTests(unittest.TestCase):
    def test_counts_and_statistics_are_additive_preserving_zero_false_and_unknown_data(self):
        payload = {
            "propertyIsBinary": True, "modelMethod": "rf_model",
            "custom": {"enabled": False, "items": [1]},
            "performance": {"train": {"BA": 0.0}, "fiveFoldICV": {"N": 0}, "external": {"SP": False}},
        }
        original = copy.deepcopy(payload)
        model = SimpleNamespace(
            num_training=10, num_prediction=4, num_categories=2,
            modelStatistics={
                "BA_Training": 0.9, "SN_Training": 0.8, "SP_Training": 1.0,
                "Concordance_Training": 0.95, "BA_CV_Training": 0.7,
                "BA_Test": 0.6, "SP_Test": 0.75, "Coverage_Test": 0.0,
            },
        )
        result, changed = enrich_model_details(payload, model)
        self.assertTrue(changed)
        self.assertEqual(payload, original)
        self.assertEqual(result["performance"]["train"], {"N": 10, "BA": 0.0, "SN": 0.8, "SP": 1.0, "A": 0.95})
        self.assertEqual(result["performance"]["fiveFoldICV"]["N"], 0)
        self.assertIs(result["performance"]["external"]["SP"], False)
        self.assertEqual(result["performance"]["externalAD"]["Fraction_inside_AD"], 0.0)
        result["custom"]["items"].append(2)
        self.assertEqual(payload, original)

    def test_cv_and_test_frames_fill_statistics_without_becoming_in_sample_metrics(self):
        payload = {"propertyIsBinary": True, "performance": {}}
        model = SimpleNamespace(
            df_training=Frame([{"ID": i, "Property": i % 2} for i in range(8)]),
            df_prediction=Frame([{"ID": i} for i in range(2)]),
            df_preds_training_cv=Frame([{"exp": 0, "pred": 0.2}, {"exp": 1, "pred": 0.9}]),
            df_preds_test=Frame([{"exp": 0, "pred": 0.8}, {"exp": 1, "pred": 0.9}]),
        )
        result, _ = enrich_model_details(payload, model)
        self.assertEqual(result["numCategories"], 2)
        self.assertEqual(result["performance"]["train"], {"N": 8})
        self.assertEqual(result["performance"]["fiveFoldICV"]["BA"], 1.0)
        self.assertEqual(result["performance"]["external"]["BA"], 0.5)
        self.assertEqual(result["performance"]["external"]["N"], 2)

    def test_category_inference_prefers_explicit_then_fitted_classes_then_training(self):
        model = SimpleNamespace(
            num_categories=3, model_obj=SimpleNamespace(classes_=[0, 1]),
            df_training=Frame([{"ID": 0, "Property": 0}, {"ID": 1, "Property": 1}]),
        )
        result, _ = enrich_model_details({"propertyIsBinary": True}, model)
        self.assertEqual(result["numCategories"], 3)
        model.num_categories = None
        model.model_obj.classes_ = [0, 1, 2]
        result, _ = enrich_model_details({"propertyIsBinary": True}, model)
        self.assertEqual(result["numCategories"], 3)
        del model.model_obj
        result, _ = enrich_model_details({"propertyIsBinary": True}, model)
        self.assertEqual(result["numCategories"], 2)

    def test_payload_raw_statistics_and_stored_coefficients_without_estimator_calls(self):
        class NeverPredict:
            def predict(self, *args):
                raise AssertionError("No inference during cache enrichment")

        payload = {
            "modelMethod": "reg_model", "propertyIsBinary": False,
            "modelStatistics": {"RMSE_Test": 0.0, "MAE_Test": 0.1, "PearsonRSQ_Test": 0.8},
        }
        model = SimpleNamespace(model_obj=NeverPredict(), _regression_coefficients=[{"name": "a", "coefficient": 0.0}])
        result, changed = enrich_model_details(payload, model)
        self.assertTrue(changed)
        self.assertEqual(result["modelCoefficients"], model._regression_coefficients)
        self.assertEqual(result["performance"]["external"], {"R2": 0.8, "RMSE": 0.0, "MAE": 0.1})
        repeated, changed = enrich_model_details(result, model)
        self.assertFalse(changed)
        self.assertEqual(repeated, result)

    def test_nonfinite_fields_are_filled_and_unavailable_data_is_not_invented(self):
        payload = {"propertyIsBinary": True, "performance": {"train": {"BA": float("nan"), "SN": float("inf")}}}
        result, _ = enrich_model_details(payload, SimpleNamespace(num_categories=2, modelStatistics={"BA_Training": 0.0}))
        self.assertEqual(result["performance"]["train"]["BA"], 0.0)
        self.assertNotIn("N", result["performance"]["train"])
        self.assertTrue(math.isinf(result["performance"]["train"]["SN"]))

    def test_legacy_statistic_aliases_and_numeric_strings_are_usable(self):
        result, _ = enrich_model_details({
            "propertyIsBinary": False,
            "modelStatistics": {"PearsonRSQ_CV": "0.8", "RMSE_CV_Train": 0.2, "MAE_CV": "N/A"},
        })
        self.assertEqual(result["performance"]["fiveFoldICV"], {"R2": 0.8, "RMSE": 0.2})

    def test_need_predicate_checks_report_targets_without_requiring_unrelated_legacy_fields(self):
        payload = {
            "propertyIsBinary": False,
            "performance": {name: {"N": 0, "R2": 0.0, "MAE": 0.0, "RMSE": 0.0}
                            for name in ("train", "fiveFoldICV", "external")},
        }
        self.assertFalse(model_details_need_enrichment(payload))
        payload["performance"]["train"]["N"] = None
        self.assertTrue(model_details_need_enrichment(payload))
        payload["performance"]["train"]["N"] = 0
        payload["propertyIsBinary"] = True
        self.assertTrue(model_details_need_enrichment(payload))
        self.assertEqual(REPORT_ENRICHMENT_VERSION, 1)

    def test_core_metadata_allows_zero_counts_and_undefined_class_metrics(self):
        payload = {
            "propertyIsBinary": False,
            "performance": {name: {"N": 0} for name in ("train", "fiveFoldICV", "external")},
        }
        self.assertTrue(model_details_have_core_metadata(payload))
        payload.update(propertyIsBinary=True, numCategories=3)
        payload["performance"]["external"].update(BA=None, RECALL_CLASS_2=None)
        self.assertTrue(model_details_have_core_metadata(payload))

    def test_partial_core_metadata_remains_retryable(self):
        base = {
            "propertyIsBinary": True, "numCategories": 2,
            "performance": {name: {"N": 3} for name in ("train", "fiveFoldICV", "external")},
        }
        for value in (None, -1, 1.5, float("inf"), float("nan")):
            with self.subTest(field="N", value=value):
                payload = copy.deepcopy(base)
                payload["performance"]["train"]["N"] = value
                self.assertFalse(model_details_have_core_metadata(payload))
                self.assertTrue(model_details_need_enrichment(payload))
        for value in (None, 1, 2.5, float("nan")):
            with self.subTest(field="numCategories", value=value):
                payload = copy.deepcopy(base)
                payload["numCategories"] = value
                self.assertFalse(model_details_have_core_metadata(payload))
        for value in (None, "true", 0):
            with self.subTest(field="propertyIsBinary", value=value):
                payload = copy.deepcopy(base)
                payload["propertyIsBinary"] = value
                self.assertFalse(model_details_have_core_metadata(payload))
                self.assertTrue(model_details_need_enrichment(payload))
        payload = copy.deepcopy(base)
        del payload["propertyIsBinary"]
        self.assertTrue(model_details_need_enrichment(payload))


class NeighborEnrichmentTests(unittest.TestCase):
    @staticmethod
    def report(rows):
        return {
            "modelResults": {"predictionValueUnitsModel": 0.0, "adEstimates": [False]},
            "neighborResultsTraining": {"neighbors": rows, "MAE": 0.3, "custom": [False]},
        }

    def test_binary_cache_gains_metrics_without_losing_old_data_or_mutating_input(self):
        payload = self.report([{"exp": 0, "pred": 0.1}, {"exp": 1, "pred": 0.9}])
        original = copy.deepcopy(payload)
        result, changed = enrich_prediction_report(payload, {"propertyIsBinary": True, "numCategories": 2})
        self.assertTrue(changed)
        self.assertEqual(payload, original)
        report = result["neighborResultsTraining"]
        self.assertEqual({key: report[key] for key in ("A", "BA", "SN", "SP")}, {"A": 1, "BA": 1, "SN": 1, "SP": 1})
        self.assertEqual(report["MAE"], 0.3)
        self.assertEqual(result["modelResults"], original["modelResults"])
        repeated, changed = enrich_prediction_report(result, {"propertyIsBinary": True, "numCategories": 2})
        self.assertFalse(changed)
        self.assertEqual(repeated, result)

    def test_existing_zero_false_and_nested_metadata_are_preserved(self):
        payload = self.report([{"exp": 0, "pred": 0.1}, {"exp": 1, "pred": 0.9}])
        payload["neighborResultsTraining"].update(BA=0.0, SN=False, SP=None)
        result, _ = enrich_prediction_report(payload, {"propertyIsBinary": True, "numCategories": 2})
        self.assertEqual(result["neighborResultsTraining"]["BA"], 0.0)
        self.assertIs(result["neighborResultsTraining"]["SN"], False)
        self.assertEqual(result["neighborResultsTraining"]["SP"], 1.0)
        result["neighborResultsTraining"]["custom"].append(1)
        self.assertEqual(payload["neighborResultsTraining"]["custom"], [False])

    def test_missing_ternary_class_stays_unknown_rather_than_becoming_binary_or_zero(self):
        result, _ = enrich_prediction_report(
            self.report([{"exp": 0, "pred": 0}, {"exp": 1, "pred": 2}]),
            {"propertyIsBinary": True, "numCategories": 3},
        )
        report = result["neighborResultsTraining"]
        self.assertEqual(report["RECALL_CLASS_0"], 1.0)
        self.assertEqual(report["RECALL_CLASS_1"], 0.0)
        self.assertIsNone(report["RECALL_CLASS_2"])
        self.assertIsNone(report["BA"])
        self.assertNotIn("SN", report)

    def test_malformed_rows_are_skipped_and_absent_binary_class_is_unknown(self):
        rows = [None, "bad", {}, {"exp": 0, "pred": 0.2}, {"exp": 1, "pred": float("nan")},
                {"exp": 1, "pred": 2}, {"exp": "bad", "pred": 0.2}]
        result, _ = enrich_prediction_report(self.report(rows), {"propertyIsBinary": True, "numCategories": 2})
        report = result["neighborResultsTraining"]
        self.assertEqual(report["SP"], 1.0)
        self.assertIsNone(report["SN"])
        self.assertIsNone(report["BA"])

    def test_undefined_rows_are_idempotent_and_unknown_model_type_is_not_guessed(self):
        payload = self.report([])
        result, changed = enrich_prediction_report(payload, {"propertyIsBinary": True, "numCategories": 3})
        self.assertTrue(changed)
        self.assertIsNone(result["neighborResultsTraining"]["A"])
        _, changed = enrich_prediction_report(result, {"propertyIsBinary": True, "numCategories": 3})
        self.assertFalse(changed)
        unchanged, changed = enrich_prediction_report(payload, {})
        self.assertFalse(changed)
        self.assertEqual(unchanged, payload)

    def test_continuous_mae_uses_finite_pairs_without_touching_neighbors(self):
        payload = self.report([{"exp": 1, "pred": 2}, {"exp": 3, "pred": 1}])
        del payload["neighborResultsTraining"]["MAE"]
        result, changed = enrich_prediction_report(payload, {"propertyIsBinary": False})
        self.assertTrue(changed)
        self.assertEqual(result["neighborResultsTraining"]["MAE"], 1.5)
        self.assertEqual(result["neighborResultsTraining"]["neighbors"], payload["neighborResultsTraining"]["neighbors"])

    def test_numeric_overflow_does_not_break_cached_report(self):
        payload = self.report([{"exp": 1e308, "pred": -1e308}])
        del payload["neighborResultsTraining"]["MAE"]
        result, changed = enrich_prediction_report(payload, {"propertyIsBinary": False})
        self.assertTrue(changed)
        self.assertIsNone(result["neighborResultsTraining"]["MAE"])

    def test_missing_category_metadata_defers_statistics_until_model_type_is_known(self):
        # Even an observed0/1 subset can come from a three-class model.
        for rows in (
            [{"exp": 0, "pred": 0}, {"exp": 1, "pred": 1}],
            [{"exp": 0, "pred": 0}, {"exp": 2, "pred": 2}],
        ):
            with self.subTest(rows=rows):
                payload = self.report(rows)
                unknown_details = {"propertyIsBinary": True, "numCategories": None}
                result, changed = enrich_prediction_report(payload, unknown_details)
                self.assertFalse(changed)
                self.assertEqual(result, payload)
                details, _ = enrich_model_details(unknown_details, SimpleNamespace(num_categories=3))
                result, changed = enrich_prediction_report(result, details)
                self.assertTrue(changed)
                report = result["neighborResultsTraining"]
                self.assertIsNone(report["BA"])
                self.assertNotIn("SN", report)
                self.assertNotIn("SP", report)
                self.assertIn("RECALL_CLASS_2", report)


if __name__ == "__main__":
    unittest.main()
