from types import SimpleNamespace
import unittest

import pandas as pd

import StatsCalculator as stats
from applicability_domain.ApplicabilityDomain import TESTFragmentCounts
from model_ws_db_utilities import ModelPredictor, ModelResults
from util import predict_constants as pc


class PredictionExperimentalIdentityTests(unittest.TestCase):
    def setUp(self):
        self.predictor = ModelPredictor.__new__(ModelPredictor)
        self.model = SimpleNamespace(
            df_training=pd.DataFrame({"ID": ["training"], "Property": [1.0]}),
            df_prediction=pd.DataFrame({"ID": ["test"], "Property": [2.0]}),
        )

    def experimental_result(self, cid, training, prediction):
        result = ModelResults()
        self.predictor.setExpValue({"canonicalSmiles": "new", "cid": cid}, self.model, result, training, prediction)
        return result

    def test_missing_neighbor_metadata_does_not_fail_prediction(self):
        for training, prediction in (({"neighbors": [{}]}, {"neighbors": [{}]}), ({"neighbors": []}, None), (None, None)):
            with self.subTest(training=training, prediction=prediction):
                result = self.experimental_result("DTXCID1", training, prediction)
                self.assertIsNone(result.experimentalValueUnitsModel)
                self.assertIsNone(result.experimentalValueSet)

    def test_test_neighbor_can_match_without_training_neighbors(self):
        result = self.experimental_result("DTXCID1", None, {"neighbors": [{"cid": "DTXCID1", "exp": 0.0}]})
        self.assertEqual(result.experimentalValueUnitsModel, 0.0)
        self.assertEqual(result.experimentalValueSet, "Test")

    def test_placeholder_identifiers_do_not_assign_neighbor_experiment(self):
        for cid in (None, "", " ", "N/A"):
            with self.subTest(cid=cid):
                result = self.experimental_result(cid, {"neighbors": [{"cid": cid, "exp": 5.0}]}, None)
                self.assertIsNone(result.experimentalValueUnitsModel)
                self.assertIsNone(result.experimentalValueSet)

    def test_exact_training_smiles_keeps_experiment_without_neighbor_metadata(self):
        result = ModelResults()
        self.predictor.setExpValue({"canonicalSmiles": "training"}, self.model, result, {"neighbors": [{}]}, None)
        self.assertEqual(result.experimentalValueUnitsModel, 1.0)
        self.assertEqual(result.experimentalValueSet, "Training")


class NeighborClassificationStatisticsTests(unittest.TestCase):
    def test_binary_neighbors_use_cutoff_and_known_labels(self):
        frame = pd.DataFrame({"exp": [0, 1, 1, 0, 1, None], "pred": [0.2, 0.8, 0.3, 0.7, None, 0.9]})
        result = stats.calculate_binary_statistics_sklearn(frame, 0.5, pc.TAG_TEST)
        self.assertEqual(result[pc.COVERAGE + pc.TAG_TEST], 0.8)
        self.assertEqual(result[pc.BALANCED_ACCURACY + pc.TAG_TEST], 0.5)
        self.assertEqual(result[pc.SENSITIVITY + pc.TAG_TEST], 0.5)
        self.assertEqual(result[pc.SPECIFICITY + pc.TAG_TEST], 0.5)

    def test_three_class_neighbors_report_each_class_recall(self):
        frame = pd.DataFrame({"exp": [0, 1, 2], "pred": [0, 2, 2]})
        result = stats.calculate_ternary_statistics_sklearn(frame, pc.TAG_TEST)
        self.assertAlmostEqual(result[pc.BALANCED_ACCURACY + pc.TAG_TEST], 2 / 3)
        self.assertEqual([result[key + pc.TAG_TEST] for key in (pc.RECALL_CLASS_0, pc.RECALL_CLASS_1, pc.RECALL_CLASS_2)], [1, 0, 1])

    def test_neighbor_report_selects_binary_statistics(self):
        predictor = ModelPredictor.__new__(ModelPredictor)
        model = SimpleNamespace(is_binary=True)
        report = predictor._build_neighbor_report(
            model, ["CC", "CO"], [0.1, 0.2],
            {"CC": {"exp": 0, "pred": 0.1}, "CO": {"exp": 1, "pred": 0.9}},
            {"CC": {"canonicalSmiles": "CC"}, "CO": {"canonicalSmiles": "CO"}},
            "Binary 0/1", "Training", "Neighbors",
        )
        self.assertEqual([report[key] for key in ("BA", "SN", "SP")], [1, 1, 1])


class FragmentApplicabilityOrderTests(unittest.TestCase):
    def evaluate(self, test_index=None, ids=("same", "same")):
        columns = ["ID", "Property", "As [+5 valence, one double bond]", "-N=S=O"]
        training = pd.DataFrame([["a", 0, 1, 1], ["b", 1, 2, 2]], columns=columns)
        prediction = pd.DataFrame([[ids[0], None, 1, 1], [ids[1], None, 3, 3]], columns=columns, index=test_index)
        return TESTFragmentCounts(training, prediction, False).evaluate([])

    def test_duplicate_identifiers_keep_individual_ad_results(self):
        result = self.evaluate()
        self.assertEqual(result["idTest"].tolist(), ["same", "same"])
        self.assertEqual(result["AD"].tolist(), [True, False])
        self.assertEqual(result["_row_pos"].tolist(), [0, 1])

    def test_nonmonotonic_dataframe_index_preserves_input_order(self):
        result = self.evaluate([11, 2], ids=("first", "second"))
        self.assertEqual(result["AD"].tolist(), [True, False])
        self.assertEqual(result["idTest"].tolist(), ["first", "second"])
        self.assertEqual(result["_row_pos"].tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
