import copy
import json
from pathlib import Path
import unittest
from util.prediction_cache_key_utils import build_prediction_cache_key, build_prediction_cache_lookup_keys, ensure_chemical_inchi_key, prediction_chemical_conflicts_with_cache_key

CHEMICALS = json.loads(Path(__file__).with_name('chemicals.json').read_text())
KEYS = {smiles: c['inchiKey'] for c in CHEMICALS for smiles in (c['smiles'], c['alternate'])}

class PredictionIdentityRegressionTests(unittest.TestCase):
    def test_batch_key_order_matches_single_requests_with_duplicates_and_invalid(self):
        values = [CHEMICALS[1]['smiles'], 'C1', CHEMICALS[0]['alternate'], CHEMICALS[1]['smiles']]
        self.assertEqual([build_prediction_cache_key(1065, KEYS.get, smiles=s) for s in values], [CHEMICALS[1]['inchiKey']+'-1065', None, CHEMICALS[0]['inchiKey']+'-1065', CHEMICALS[1]['inchiKey']+'-1065'])

    def test_model_ids_isolate_exact_and_connectivity_cache_keys(self):
        for chemical in CHEMICALS:
            with self.subTest(chemical=chemical['name']):
                first = build_prediction_cache_lookup_keys(1065, KEYS.get, smiles=chemical['smiles'])
                second = build_prediction_cache_lookup_keys(1066, KEYS.get, smiles=chemical['alternate'])
                self.assertEqual(len(first), 2)
                self.assertEqual(first[0], chemical['inchiKey']+'-1065')
                self.assertTrue(set(first).isdisjoint(second))

    def test_cached_chemical_mismatch_rejected_after_reordered_requests(self):
        first, second = CHEMICALS
        key = build_prediction_cache_key(1065, KEYS.get, smiles=first['smiles'])
        for chemical, conflict in ((second, True), (first, False), (second, True)):
            payload = {'chemicalIdentifiers': {'canonicalSmiles': chemical['alternate']}}
            self.assertEqual(prediction_chemical_conflicts_with_cache_key(key, payload, KEYS.get), conflict)

    def test_identifier_enrichment_does_not_mutate_shared_request(self):
        chemical = {'canonicalSmiles': CHEMICALS[0]['alternate'], 'sid': CHEMICALS[0]['sid']}
        original = copy.deepcopy(chemical)
        enriched = ensure_chemical_inchi_key(chemical, KEYS.get)
        self.assertEqual(chemical, original)
        self.assertEqual(enriched['inchiKey'], CHEMICALS[0]['inchiKey'])
        enriched['inchiKey'] = 'changed'
        self.assertNotIn('inchiKey', chemical)

    def test_unit_normalization_preserves_zero_negative_and_missing_predictions(self):
        from util.report_cache_enrichment import enrich_prediction_report
        from util import predict_constants as pc
        details = {'modelId': 1961, 'propertyName': pc.KOC,
                   'unitsModel': pc.LOG_L_KG, 'unitsDisplay': pc.LOG_L_KG}
        for value, linear in [(0.0, 1.0), (-2.0, 0.01), (None, None)]:
            with self.subTest(value=value):
                original = {'modelResults': {'predictionValueUnitsModel': value,
                            'predictionValueUnitsDisplay': value, 'unitsModel': pc.LOG_L_KG, 'unitsDisplay': pc.LOG_L_KG}}
                before = copy.deepcopy(original)
                result, _ = enrich_prediction_report(original, details)
                self.assertEqual(result['modelResults']['predictionValueUnitsModel'], value)
                self.assertEqual(result['modelResults']['predictionValueUnitsDisplay'], linear)
                self.assertNotIn('predictionValueUnitsLinear', result['modelResults'])
                self.assertEqual(result['modelResults']['unitsDisplay'], pc.L_KG)
                self.assertEqual(enrich_prediction_report(result, details), (result, False))
                self.assertEqual(original, before)

    def test_normalizing_one_model_does_not_change_neighboring_batch_results(self):
        from util.report_cache_enrichment import enrich_prediction_report
        from util import predict_constants as pc
        source = {'modelResults': {'predictionValueUnitsModel': 2.0, 'predictionValueUnitsDisplay': 2.0,
                                   'unitsModel': pc.LOG_L_KG, 'unitsDisplay': pc.LOG_L_KG}}
        batch = [copy.deepcopy(source), copy.deepcopy(source)]
        details = [
            {'modelId': 99999, 'propertyName': pc.LOG_KOC, 'unitsModel': pc.LOG_L_KG, 'unitsDisplay': pc.LOG_L_KG},
            {'modelId': 1754, 'propertyName': pc.BCF, 'unitsModel': pc.LOG_L_KG, 'unitsDisplay': pc.LOG_L_KG},
        ]
        output = [enrich_prediction_report(p, model)[0] for p, model in zip(batch, details)]
        self.assertEqual(output[0]['modelResults']['predictionValueUnitsDisplay'], 100.0)
        self.assertEqual(output[1], source)
        self.assertEqual(batch, [source, source])
