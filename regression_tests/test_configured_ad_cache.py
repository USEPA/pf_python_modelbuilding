"""A cache hit must contain every AD criterion configured for that model."""
import copy
import unittest

from util import predict_constants as pc
from util.report_cache_enrichment import prediction_report_missing_fields


EUCLIDEAN = pc.Applicability_Domain_TEST_Embedding_Euclidean
FRAGMENTS = pc.Applicability_Domain_TEST_Fragment_Counts


def euclidean():
    return {'AD': True, 'adMethod': {'name': EUCLIDEAN}, 'conclusion': 'Inside',
            'value': 0.25, 'AD_Cutoff': 1.0, 'analogs': [{'distance': 0.25}]}


def unknown_fragments():
    return {'AD': None, 'adMethod': {'name': FRAGMENTS}, 'conclusion': 'Unknown',
            'reasoning': 'No positive TEST fragment counts are available', 'fragment_table': []}


def fragment(inside=True):
    return {'AD': inside, 'adMethod': {'name': FRAGMENTS}, 'conclusion': 'Inside' if inside else 'Outside',
            'fragment_table': [{'fragment': '-CH3 [aliphatic attach]', 'test_value': 1.0,
                                'training_min': 1.0, 'training_max': 2.0}]}


class ConfiguredADCacheTests(unittest.TestCase):
    def setUp(self):
        self.details = {'modelId': 1754, 'propertyName': pc.KOC, 'propertyIsBinary': False,
                        'unitsModel': pc.LOG_L_KG, 'unitsDisplay': pc.LOG_L_KG,
                        'descriptorService': 'webtest', 'applicabilityDomainName': EUCLIDEAN + ' and ' + FRAGMENTS,
                        'performance': {'train': {'N': 1}, 'external': {'N': 1}}}
        self.report = {
            'chemicalIdentifiers': {'smiles': 'CCO', 'canonicalSmiles': 'CCO'},
            'modelResults': {'predictionValueUnitsModel': 2.0, 'predictionValueUnitsDisplay': 2.0,
                             'predictionValueUnitsLinear': 100.0, 'unitsModel': pc.LOG_L_KG,
                             'unitsDisplay': pc.LOG_L_KG, 'unitsLinear': pc.L_KG,
                             'experimentalValueUnitsLinear': None, 'experimentalValueUnitsDisplay': None,
                             'predictionError': None, 'adEstimates': [euclidean(), unknown_fragments()]},
            'neighborResultsTraining': {'neighbors': [{'exp': 1, 'pred': 1}], 'MAE': 0.0},
            'neighborResultsPrediction': {'neighbors': [{'exp': 1, 'pred': 1}], 'MAE': 0.0},
        }

    def missing(self, report=None, details=None):
        return prediction_report_missing_fields(report or self.report, details if details is not None else self.details)

    def test_old_single_criterion_cache_is_partial_but_fresh_two_criteria_is_complete(self):
        old = copy.deepcopy(self.report)
        old['modelResults']['adEstimates'] = [euclidean()]
        self.assertTrue(any(FRAGMENTS in field for field in self.missing(old)))
        self.assertEqual(self.missing(), ())

    def test_names_must_identify_each_configured_criterion(self):
        old = copy.deepcopy(self.report)
        old['modelResults']['adEstimates'][1].pop('adMethod')
        self.assertTrue(any(FRAGMENTS in field for field in self.missing(old)))

    def test_boolean_ad_and_given_conclusion_must_agree(self):
        for flag, conclusion in ((True, 'Outside'), (False, 'Inside'), (True, 'Unknown')):
            with self.subTest(flag=flag, conclusion=conclusion):
                report = copy.deepcopy(self.report)
                ad = fragment(flag)
                ad['conclusion'] = conclusion
                report['modelResults']['adEstimates'][1] = ad
                self.assertTrue(any('AD_conflict' in field for field in self.missing(report)))
        report = copy.deepcopy(self.report)
        report['modelResults']['adEstimates'][0].pop('conclusion')
        self.assertIn('modelResults.adEstimates[0].conclusion', self.missing(report))

    def test_unknown_criterion_requires_a_reason_and_is_not_replaced_with_inside(self):
        self.assertEqual(self.missing(), ())
        self.assertIsNone(self.report['modelResults']['adEstimates'][1]['AD'])
        report = copy.deepcopy(self.report)
        report['modelResults']['adEstimates'][1]['reasoning'] = ''
        self.assertTrue(any(field.endswith('.AD') for field in self.missing(report)))

    def test_configured_fragment_boolean_requires_an_actual_fragment_table(self):
        for table in (None, [], [1.0], [{'fragment': 'only a name'}]):
            with self.subTest(table=table):
                report = copy.deepcopy(self.report)
                ad = fragment(False)
                ad['fragment_table'] = table
                report['modelResults']['adEstimates'][1] = ad
                self.assertTrue(any('fragment_table' in field for field in self.missing(report)))

    def test_configured_distance_boolean_requires_its_evidence(self):
        for field in ('value', 'AD_Cutoff', 'analogs'):
            with self.subTest(field=field):
                report = copy.deepcopy(self.report)
                report['modelResults']['adEstimates'][0].pop(field)
                self.assertTrue(any(value.endswith('.' + field) for value in self.missing(report)))

    def test_unknown_distance_with_explanation_can_preserve_the_prediction(self):
        self.report['modelResults']['adEstimates'][0] = {
            'AD': None, 'adMethod': {'name': EUCLIDEAN}, 'conclusion': 'Unknown',
            'unavailableReason': 'Reference descriptors unavailable', 'analogs': []}
        self.assertEqual(self.missing(), ())

    def test_absent_model_configuration_does_not_invent_global_ad_requirements(self):
        details = copy.deepcopy(self.details)
        details.pop('applicabilityDomainName')
        self.report['modelResults']['adEstimates'] = [{'AD': True}]
        self.assertEqual(self.missing(details=details), ())

    def test_other_configured_strategy_only_requires_its_own_name_and_consistency(self):
        details = copy.deepcopy(self.details)
        details['applicabilityDomainName'] = 'Other strategy'
        self.report['modelResults']['adEstimates'] = [{'AD': True, 'adMethod': {'name': 'Other strategy'}}]
        self.assertEqual(self.missing(details=details), ())

    def _runtime_fixture(self):
        # Reuse the offline CAS store without importing a TestCase into module
        # globals (which would rediscover its tests a second time).
        from test_prediction_cache_integrity import PredictionCacheIntegrityTests
        fixture = PredictionCacheIntegrityTests(methodName='runTest')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.metadata = copy.deepcopy(self.details)
        fixture.model.modelId = '1754'
        return fixture

    def test_missing_cached_method_regenerates_once_and_cas_upgrades_then_warm_matches(self):
        fixture = self._runtime_fixture()
        old = copy.deepcopy(self.report)
        old['modelResults']['adEstimates'] = [euclidean()]
        fixture.records = {'CCO-1754': copy.deepcopy(old)}
        fixture.generate.side_effect = lambda *args, **kwargs: [copy.deepcopy(self.report)]
        first = fixture.predictor._predict_from_db_batch(1754, ['CCO'])[0]
        second = fixture.predictor._predict_from_db_batch(1754, ['CCO'])[0]
        self.assertEqual(first, second)
        self.assertEqual(self.missing(first), ())
        self.assertEqual(len(first['modelResults']['adEstimates']), 2)
        self.assertEqual(len(fixture.cas_writes), 1)
        self.assertEqual(fixture.cas_writes[0][1], old)
        self.assertFalse(fixture.new_writes)
        fixture.resolve.assert_called_once()
        fixture.generate.assert_called_once()

    def test_contradictory_cached_gcm_ad_regenerates_with_consistent_outside(self):
        fixture = self._runtime_fixture()
        fixture.metadata['modelId'] = 1763
        fixture.model.modelId = '1763'
        old, fresh = copy.deepcopy(self.report), copy.deepcopy(self.report)
        old['modelResults']['adEstimates'][1] = fragment(True)
        old['modelResults']['adEstimates'][1]['conclusion'] = 'Outside'
        fresh['modelResults']['adEstimates'][1] = fragment(False)
        fixture.records = {'CCO-1763': copy.deepcopy(old)}
        fixture.generate.side_effect = lambda *args, **kwargs: [copy.deepcopy(fresh)]
        result = fixture.predictor._predict_from_db_batch(1763, ['CCO'])[0]
        ad = result['modelResults']['adEstimates'][1]
        self.assertIs(ad['AD'], False)
        self.assertEqual(ad['conclusion'], 'Outside')
        self.assertEqual(len(fixture.cas_writes), 1)
        self.assertEqual(fixture.cas_writes[0][1], old)
        self.assertFalse(fixture.new_writes)


if __name__ == '__main__':
    unittest.main()
