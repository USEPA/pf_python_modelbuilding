"""Fragment AD is per chemical; incomplete rows must not destroy predictions."""
import copy
import json
import socket
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from applicability_domain.ApplicabilityDomain import TESTFragmentCounts
from applicability_domain import applicability_domain_utilities as adu
from model_ws_db_utilities import ModelPredictor
from util import predict_constants as pc
from util.units_converter import UnitsConverter


FIRST = "As [+5 valence, one double bond]"
MIDDLE = "-CH3 [aliphatic attach]"
LAST = "-N=S=O"
METHOD = pc.Applicability_Domain_TEST_Fragment_Counts


class FragmentADBatchTests(unittest.TestCase):
    def setUp(self):
        self.training = pd.DataFrame({"ID": ["training-a", "training-b"], "Property": [1., 2.],
                                      FIRST: [1., 2.], MIDDLE: [1., 2.], LAST: [0., 1.]})
        self.model = SimpleNamespace(df_training=self.training, df_prediction=self.training.iloc[:0],
                                     remove_log_p_descriptors=False, embedding=[FIRST, MIDDLE, LAST],
                                     modelMethod="rf", modelId="fixture", propertyName="fixture", unitsModel="unit",
                                     unitsDisplay="unit", applicabilityDomainName=METHOD)
        self.predictor = ModelPredictor.__new__(ModelPredictor)
        self.predictor._units_converter = UnitsConverter()
        for target in ("socket.socket.connect", "socket.socket.connect_ex", "socket.create_connection", "pymongo.MongoClient"):
            item = patch(target, side_effect=AssertionError("Network/storage forbidden in fragment AD tests"))
            item.start()
            self.addCleanup(item.stop)

    @staticmethod
    def frame(values, ids=None, index=None):
        ids = ids if ids is not None else [f"chemical-{i}" for i in range(len(values))]
        return pd.DataFrame([[identifier, None, *row] for identifier, row in zip(ids, values)],
                            columns=["ID", "Property", FIRST, MIDDLE, LAST], index=index)

    def evaluate(self, frame):
        return TESTFragmentCounts(self.training, frame, False).evaluate([])

    def public_ad(self, frame):
        return self.predictor._determine_applicability_domain_batch(self.model, METHOD, frame)

    def test_mixed_positive_zero_negative_and_nan_keep_every_position(self):
        frame = self.frame([(1, 1, 0), (0, 0, 0), (-1, 0, 0), (np.nan, 0, 0), (3, 1, 0)])
        output = self.evaluate(frame)
        self.assertEqual(output["_row_pos"].tolist(), list(range(5)))
        self.assertEqual(output["idTest"].tolist(), frame.ID.tolist())
        self.assertEqual(output["conclusion"].tolist(), ["Inside", "Unknown", "Unknown", "Unknown", "Outside"])
        for position in (1, 2, 3):
            self.assertIsNone(output.iloc[position]["AD"])
            self.assertIsInstance(output.iloc[position]["fragment_table"], list)
        self.assertEqual([row["conclusion"] for row in self.public_ad(frame)], output["conclusion"].tolist())

    def test_one_nan_does_not_remove_another_chemicals_fragment_or_mutate_inputs(self):
        frame = self.frame([(1, 0, 0), (np.nan, 1, 0)])
        original, training = frame.copy(deep=True), self.training.copy(deep=True)
        combined, _ = adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
            self.training, frame, False, [], METHOD, filterColumnsInBothSets=True)
        alone, _ = adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
            self.training, frame.iloc[[0]], False, [], METHOD, filterColumnsInBothSets=True)
        self.assertIs(combined.iloc[0]["AD"], True)
        self.assertEqual(combined.iloc[0]["fragment_table"], alone.iloc[0]["fragment_table"])
        self.assertIsNone(combined.iloc[1]["AD"])
        pd.testing.assert_frame_equal(frame, original)
        pd.testing.assert_frame_equal(self.training, training)

    def test_missing_fragment_measurement_is_unknown_instead_of_inside(self):
        frame = self.frame([(1, 1, 0)]).drop(columns=[MIDDLE])
        result = self.public_ad(frame)[0]
        self.assertIsNone(result["AD"])
        self.assertEqual(result["conclusion"], "Unknown")
        self.assertIn("unavailable", result["reasoning"])

    def test_missing_fragment_block_and_ambiguous_headers_are_unknown(self):
        for frame in (self.frame([(1, 1, 0)]).drop(columns=[FIRST]),
                      self.frame([(1, 1, 0)]).rename(columns={MIDDLE: FIRST})):
            with self.subTest(columns=frame.columns.tolist()):
                result = self.public_ad(frame)[0]
                self.assertEqual(result["conclusion"], "Unknown")
                self.assertIsNone(result["AD"])
                self.assertEqual(result["fragment_table"], [])

    def test_incomplete_training_range_does_not_assert_inside_or_invent_a_range(self):
        self.training.loc[0, FIRST] = np.nan
        result = self.public_ad(self.frame([(1, 0, 0)]))[0]
        self.assertEqual(result["conclusion"], "Unknown")
        self.assertIsNone(result["fragment_table"][0]["training_min"])

    def test_positive_fragment_missing_from_training_is_not_silently_ignored(self):
        self.training = self.training.drop(columns=[MIDDLE])
        self.model.df_training = self.training
        result = self.public_ad(self.frame([(0, 1, 0)]))[0]
        self.assertEqual(result["conclusion"], "Unknown")
        self.assertIsNone(result["AD"])

    def test_duplicate_ids_and_nonmonotonic_indices_keep_positional_results(self):
        frame = self.frame([(1, 1, 0), (0, 0, 0), (3, 1, 0)], ids=["same", "same", "last"], index=[12, 4, -3])
        output = self.evaluate(frame)
        self.assertEqual(output.idTest.tolist(), ["same", "same", "last"])
        self.assertEqual(output._row_pos.tolist(), [0, 1, 2])
        self.assertEqual([row["conclusion"] for row in self.public_ad(frame)], ["Inside", "Unknown", "Outside"])

    def test_sparse_positional_results_do_not_reindex_duplicate_ids_to_the_wrong_row(self):
        frame = self.frame([(1, 1, 0), (0, 0, 0), (3, 1, 0)], ids=["same", "same", "last"], index=[12, 4, -3])
        sparse = self.evaluate(frame).iloc[[2, 0]].copy()
        with patch.object(adu, "generate_applicability_domain_with_preselected_descriptors_from_dfs", return_value=(sparse, None)):
            result = self.public_ad(frame)
        self.assertEqual([row["conclusion"] for row in result], ["Inside", "Unknown", "Outside"])
        self.assertIn("position", result[1]["reasoning"])

    def test_legacy_sparse_duplicate_ids_are_unknown_rather_than_guessed(self):
        frame = self.frame([(1, 1, 0), (3, 1, 0)], ids=["same", "same"])
        ambiguous = self.evaluate(frame).iloc[[0]].drop(columns=["_row_pos"])
        with patch.object(adu, "generate_applicability_domain_with_preselected_descriptors_from_dfs", return_value=(ambiguous, None)):
            result = self.public_ad(frame)
        self.assertEqual([row["conclusion"] for row in result], ["Unknown", "Unknown"])

    def test_legacy_unique_ids_can_be_aligned_when_returned_in_another_order(self):
        frame = self.frame([(1, 1, 0), (3, 1, 0)])
        shuffled = self.evaluate(frame).iloc[::-1].drop(columns=["_row_pos"])
        with patch.object(adu, "generate_applicability_domain_with_preselected_descriptors_from_dfs", return_value=(shuffled, None)):
            result = self.public_ad(frame)
        self.assertEqual([row["conclusion"] for row in result], ["Inside", "Outside"])

    def test_malformed_legacy_fragment_table_does_not_fail_another_result(self):
        frame = self.frame([(1, 1, 0), (2, 1, 0)])
        output = self.evaluate(frame)
        output.at[0, "fragment_table"] = float("nan")
        with patch.object(adu, "generate_applicability_domain_with_preselected_descriptors_from_dfs", return_value=(output, None)):
            result = self.public_ad(frame)
        self.assertEqual([row["conclusion"] for row in result], ["Unknown", "Inside"])
        json.dumps(result, allow_nan=False)

    def test_gcm_unknown_positive_fragment_is_explicitly_outside_and_not_mutated(self):
        self.model.modelMethod = "gcm_regressor"
        self.model.embedding = [FIRST]
        frame = self.frame([(0, 1, 0)])
        output = self.evaluate(frame)
        original = copy.deepcopy(output.iloc[0]["fragment_table"])
        result = self.predictor._build_applicability_domain_result_from_row(self.model, METHOD, output.iloc[0], None)
        self.assertIs(result["AD"], False)
        self.assertEqual(result["conclusion"], "Outside")
        self.assertEqual(result["fragment_table"][0]["fragment"], MIDDLE + "**")
        self.assertEqual(output.iloc[0]["fragment_table"], original)

    def test_xgboost_escaped_headers_match_the_same_fragment_ranges(self):
        frame = self.frame([(1, 1, 0)]).rename(columns=TESTFragmentCounts._column_key)
        result = self.public_ad(frame)[0]
        self.assertIs(result["AD"], True)
        self.assertEqual(result["conclusion"], "Inside")

    def test_strategy_failure_preserves_an_explicit_unknown_for_every_prediction(self):
        frame = self.frame([(1, 1, 0), (2, 1, 0)])
        with patch.object(adu, "generate_applicability_domain_with_preselected_descriptors_from_dfs", side_effect=ValueError("fixture failure")):
            results = self.public_ad(frame)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(row["AD"] is None and row["conclusion"] == "Unknown" for row in results))

    def test_duplicate_output_positions_are_unknown_instead_of_overwriting_a_chemical(self):
        frame = self.frame([(1, 1, 0), (2, 1, 0)])
        output = self.evaluate(frame)
        output['_row_pos'] = [0, 0]
        with patch.object(adu, "generate_applicability_domain_with_preselected_descriptors_from_dfs", return_value=(output, None)):
            results = self.public_ad(frame)
        self.assertTrue(all(result["AD"] is None for result in results))

    def test_malformed_alignment_fields_do_not_escape_as_a_batch_error(self):
        frame = self.frame([(1, 1, 0), (2, 1, 0)])
        duplicate_fields = pd.concat([self.evaluate(frame), self.evaluate(frame)[['AD']]], axis=1)
        invalid_id = self.evaluate(frame).iloc[[0]].drop(columns=['_row_pos'])
        invalid_id['idTest'] = invalid_id['idTest'].astype(object)
        invalid_id.at[0, 'idTest'] = ['not', 'a', 'scalar']
        for output in (duplicate_fields, invalid_id):
            with self.subTest(columns=output.columns.tolist()), \
                 patch.object(adu, 'generate_applicability_domain_with_preselected_descriptors_from_dfs', return_value=(output, None)):
                results = self.public_ad(frame)
            self.assertEqual(len(results), 2)
            self.assertTrue(all(value['AD'] is None for value in results))

    def test_malformed_distance_row_does_not_destroy_healthy_distance_ad(self):
        method = pc.Applicability_Domain_TEST_Embedding_Euclidean
        frame = self.frame([(1, 1, 0), (2, 1, 0)])
        output = pd.DataFrame({'_row_pos': [0, 1], 'idTest': frame.ID,
                               'ids': [np.nan, ['training-a']], 'distances': [np.nan, [0.1]], 'AD': [True, True]})
        with patch.object(self.predictor, '_fast_test_embedding_euclidean_ad_batch', return_value=None), \
             patch.object(adu, 'generate_applicability_domain_with_preselected_descriptors_from_dfs', return_value=(output, 0.5)), \
             patch.object(self.predictor, 'setExpPredValuesForADAnalogs', return_value=[{'id': 'training-a'}]):
            result = self.predictor._determine_applicability_domain_batch(self.model, method, frame)
        self.assertEqual([value['conclusion'] for value in result], ['Unknown', 'Inside'])

    def test_distance_reference_space_is_stable_with_one_invalid_test_row(self):
        train = pd.DataFrame({'ID': list('abcdef'), 'Property': np.arange(6, dtype=float),
                              'x': [0., 1., 2., 3., 4., 5.], 'y': [2., 0., 3., 1., 5., 4.]})
        test = pd.DataFrame({'ID': ['good', 'bad'], 'Property': [None, None],
                             'x': [1., np.nan], 'y': [1., 2.]}, index=[32, -1])
        original = test.copy(deep=True)
        method = pc.Applicability_Domain_TEST_Embedding_Euclidean
        output, cutoff = adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
            train, test, False, ['x', 'y'], method, filterColumnsInBothSets=True)
        alone, alone_cutoff = adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
            train, test.iloc[[0]], False, ['x', 'y'], method, filterColumnsInBothSets=True)
        self.assertEqual(output['_row_pos'].tolist(), [0, 1])
        self.assertIsNone(output.iloc[1]['AD'])
        self.assertEqual(output.iloc[1]['conclusion'], 'Unknown')
        np.testing.assert_allclose(output.iloc[0]['distances'], alone.iloc[0]['distances'])
        self.assertEqual(cutoff, alone_cutoff)
        pd.testing.assert_frame_equal(test, original)

        self.model.df_training, self.model.embedding = train, ['x', 'y']
        with patch.object(self.predictor, '_fast_test_embedding_euclidean_ad_batch', side_effect=ValueError('non-finite input')), \
             patch.object(self.predictor, 'setExpPredValuesForADAnalogs', side_effect=lambda model, ids: [{'id': value} for value in ids]):
            results = self.predictor._determine_applicability_domain_batch(self.model, method, test)
        self.assertIn(results[0]['conclusion'], ('Inside', 'Outside'))
        self.assertEqual(results[1]['conclusion'], 'Unknown')

    def test_real_report_finalization_keeps_numeric_predictions_when_ad_is_unknown(self):
        frame = self.frame([(1, 1, 0), (0, 0, 0), (np.nan, 0, 0)])
        chemicals = [{"canonicalSmiles": identifier, "smiles": "CC", "sid": None} for identifier in frame.ID]
        with patch.object(self.predictor, "_prepare_chemical_for_report", side_effect=lambda value: dict(value)):
            reports = self.predictor._build_reports_for_precomputed_predictions(
                self.model, frame, chemicals, np.array([0.1, 0.2, 0.3]), None, False)
        self.assertEqual([row["modelResults"]["predictionValueUnitsModel"] for row in reports], [0.1, 0.2, 0.3])
        self.assertEqual([row["modelResults"]["adEstimates"][0]["conclusion"] for row in reports], ["Inside", "Unknown", "Unknown"])
        json.dumps(reports, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
