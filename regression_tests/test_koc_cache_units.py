"""A cached logarithmic display must never masquerade as linear KOC."""
import copy
import unittest

from util import predict_constants as pc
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

    @staticmethod
    def details(model_id=1754, property_name=pc.KOC):
        return {'modelId': model_id, 'propertyName': property_name, 'propertyIsBinary': False,
                'unitsModel': pc.LOG_L_KG, 'unitsDisplay': pc.LOG_L_KG, 'unitsLinear': pc.L_KG,
                'performance': {'train': {'N': 1}, 'external': {'N': 1}}}

    def test_partial_log_display_cache_uses_exponent_instead_of_copying_log_value(self):
        for model_id, property_name in ((1754, pc.KOC), (1961, pc.KOC), (99999, pc.LOG_KOC)):
            with self.subTest(model_id=model_id, property_name=property_name):
                report = self.report()
                original = copy.deepcopy(report)
                details = self.details(model_id, property_name)
                enriched, changed = enrich_prediction_report(report, details)
                self.assertTrue(changed)
                result = enriched['modelResults']
                self.assertEqual(result['predictionValueUnitsDisplay'], 100.0)
                self.assertEqual(result['experimentalValueUnitsDisplay'], 0.01)
                self.assertEqual(result['predictionValueUnitsModel'], 2.0)
                self.assertEqual(result['unitsDisplay'], pc.L_KG)
                for name in ('predictionValueUnitsLinear', 'experimentalValueUnitsLinear', 'unitsLinear'):
                    self.assertNotIn(name, result)
                self.assertEqual(prediction_report_missing_fields(enriched, details), ())
                self.assertEqual(enrich_prediction_report(enriched, details), (enriched, False))
                self.assertEqual(report, original)

    def test_null_linear_hole_and_zero_log_prediction_are_repaired(self):
        report = self.report(0.0)
        report['modelResults']['predictionValueUnitsLinear'] = None
        result = enrich_prediction_report(report, self.details())[0]['modelResults']
        self.assertEqual(result['predictionValueUnitsDisplay'], 1.0)
        self.assertNotIn('predictionValueUnitsLinear', result)

    def test_legacy_unit_marker_allows_repair_without_model_details(self):
        for embedded in (None, 'invalid'):
            with self.subTest(embedded=embedded):
                report = self.report()
                report['modelDetails'] = embedded
                report['modelResults'].update(unitsLinear=pc.L_KG, predictionValueUnitsLinear=100.0)
                repaired, changed = enrich_prediction_report(report, None)
                self.assertTrue(changed)
                self.assertEqual(repaired['modelResults']['predictionValueUnitsDisplay'], 100.0)
                self.assertEqual(repaired['modelResults']['experimentalValueUnitsDisplay'], 0.01)
                self.assertEqual(repaired['modelResults']['unitsDisplay'], pc.L_KG)
                self.assertNotIn('unitsLinear', repaired['modelResults'])
                self.assertEqual(enrich_prediction_report(repaired, None), (repaired, False))

    def test_log_units_alone_do_not_identify_a_koc_model(self):
        report = self.report()
        for property_name in (pc.BCF, pc.BAF):
            with self.subTest(property_name=property_name):
                metadata = self.details(property_name=property_name)
                metadata.pop('unitsLinear')
                enriched, _ = enrich_prediction_report(report, metadata)
                self.assertEqual(enriched['modelResults'], report['modelResults'])
        self.assertEqual(enrich_prediction_report(report, None), (report, False))

    def test_incomplete_external_metadata_uses_matching_embedded_property(self):
        report = self.report()
        report['modelDetails'] = self.details()
        partial_details = {**self.details(), 'propertyName': None}
        repaired, _ = enrich_prediction_report(report, partial_details)
        self.assertEqual(repaired['modelDetails']['unitsDisplay'], pc.L_KG)
        self.assertEqual(repaired['modelResults']['unitsDisplay'], pc.L_KG)
        self.assertEqual(repaired['modelResults']['predictionValueUnitsDisplay'], 100.0)
        self.assertEqual(prediction_report_missing_fields(repaired, partial_details), ())

    def test_legacy_linear_display_and_existing_explicit_values_are_preserved(self):
        report = self.report()
        result = report['modelResults']
        result.update(unitsDisplay=pc.L_KG, predictionValueUnitsDisplay=100.123)
        self.assertEqual(enrich_prediction_report(report, self.details())[0]['modelResults']['predictionValueUnitsDisplay'], 100.123)
        result.update(unitsLinear=pc.L_KG, predictionValueUnitsLinear=100.456)
        self.assertEqual(enrich_prediction_report(report, self.details())[0]['modelResults']['predictionValueUnitsDisplay'], 100.123)
        result.update(unitsDisplay=pc.LOG_L_KG, unitsLinear=pc.L_KG,
                      predictionValueUnitsDisplay=2.0, predictionValueUnitsLinear=100.456)
        migrated = enrich_prediction_report(report, self.details())[0]['modelResults']
        self.assertEqual(migrated['predictionValueUnitsDisplay'], 100.456)
        self.assertNotIn('predictionValueUnitsLinear', migrated)
        self.assertNotIn('unitsLinear', migrated)

    def test_missing_or_invalid_model_value_does_not_infer_a_linear_prediction(self):
        for value in (None, True, '2', float('nan'), float('inf'), 1000.0):
            with self.subTest(value=value):
                report = self.report(value)
                report['modelResults']['predictionValueUnitsDisplay'] = 2.0
                enriched = enrich_prediction_report(report, self.details())[0]
                self.assertIn('modelResults.predictionValueUnitsDisplay', prediction_report_missing_fields(enriched, self.details()))

    def test_unknown_units_do_not_relabel_a_display_value_as_linear(self):
        report = self.report()
        report['modelResults'].update(unitsModel=None, unitsDisplay=None, predictionValueUnitsDisplay=27.0)
        enriched = enrich_prediction_report(report, self.details())[0]
        self.assertEqual(enriched['modelResults']['predictionValueUnitsDisplay'], 100.0)
        self.assertEqual(enriched['modelResults']['unitsDisplay'], pc.L_KG)
        report['modelResults'].update(unitsModel=pc.LOG_L_KG, unitsDisplay='unknown')
        enriched = enrich_prediction_report(report, self.details())[0]
        self.assertIn('modelResults.unitsDisplay:metadata_conflict',
                      prediction_report_missing_fields(enriched, self.details()))


if __name__ == '__main__':
    unittest.main()
