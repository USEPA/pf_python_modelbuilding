"""A cached logarithmic display must never masquerade as linear KOC."""
import copy
import unittest

from util import predict_constants as pc
from util.model_result_units import LOG_KOC_MODEL_IDS, normalize_log_koc_prediction
from util.report_cache_enrichment import enrich_prediction_report, prediction_report_missing_fields


class KocCacheUnitTests(unittest.TestCase):
    @staticmethod
    def report(value=2.0):
        return {
            'chemicalIdentifiers': {'smiles': 'CCO', 'canonicalSmiles': 'CCO'},
            'modelResults': {'predictionValueUnitsModel': value, 'predictionValueUnitsDisplay': value,
                             'experimentalValueUnitsModel': -2.0, 'experimentalValueUnitsDisplay': -2.0,
                             'unitsModel': pc.LOG_L_KG, 'unitsDisplay': pc.LOG_L_KG,
                             'predictionError': None, 'adEstimates': [{'AD': True}]},
            'neighborResultsTraining': {'neighbors': [{'exp': 1.0, 'pred': 1.0}]},
            'neighborResultsPrediction': {'neighbors': [{'exp': 1.0, 'pred': 1.0}]},
        }

    def test_partial_log_display_cache_uses_exponent_instead_of_copying_log_value(self):
        for model_id in LOG_KOC_MODEL_IDS:
            with self.subTest(model_id=model_id):
                report = self.report()
                original = copy.deepcopy(report)
                normalized = normalize_log_koc_prediction(report, model_id)
                details = {'modelId': model_id, 'propertyName': pc.KOC, 'propertyIsBinary': False,
                           'unitsModel': pc.LOG_L_KG, 'unitsDisplay': pc.LOG_L_KG, 'unitsLinear': pc.L_KG,
                           'performance': {'train': {'N': 1}, 'external': {'N': 1}}}
                enriched, _ = enrich_prediction_report(normalized, details)
                result = enriched['modelResults']
                self.assertEqual(result['predictionValueUnitsLinear'], 100.0)
                self.assertEqual(result['experimentalValueUnitsLinear'], 0.01)
                self.assertEqual(result['predictionValueUnitsDisplay'], 2.0)
                self.assertEqual(prediction_report_missing_fields(enriched, details), ())
                self.assertEqual(normalize_log_koc_prediction(normalized, model_id), normalized)
                self.assertEqual(report, original)

    def test_null_linear_hole_and_zero_log_prediction_are_repaired(self):
        report = self.report(0.0)
        report['modelResults']['predictionValueUnitsLinear'] = None
        result = normalize_log_koc_prediction(report, 1754)['modelResults']
        self.assertEqual(result['predictionValueUnitsLinear'], 1.0)

    def test_legacy_linear_display_and_existing_explicit_values_are_preserved(self):
        report = self.report()
        report['modelResults'].update(unitsDisplay=pc.L_KG, predictionValueUnitsDisplay=100.123)
        self.assertEqual(normalize_log_koc_prediction(report, 1754)['modelResults']['predictionValueUnitsLinear'], 100.123)
        report['modelResults']['predictionValueUnitsLinear'] = 100.456
        self.assertEqual(normalize_log_koc_prediction(report, 1754)['modelResults']['predictionValueUnitsLinear'], 100.456)

    def test_missing_or_invalid_model_value_does_not_infer_a_linear_prediction(self):
        for value in (None, True, '2', float('nan'), float('inf'), 1000.0):
            with self.subTest(value=value):
                report = self.report(value)
                report['modelResults']['predictionValueUnitsDisplay'] = 2.0
                self.assertIsNone(normalize_log_koc_prediction(report, 1754)['modelResults']['predictionValueUnitsLinear'])

    def test_unknown_units_do_not_relabel_a_display_value_as_linear(self):
        report = self.report()
        report['modelResults'].update(unitsModel=None, unitsDisplay=None, predictionValueUnitsDisplay=27.0)
        self.assertIsNone(normalize_log_koc_prediction(report, 1754)['modelResults']['predictionValueUnitsLinear'])


if __name__ == '__main__':
    unittest.main()
