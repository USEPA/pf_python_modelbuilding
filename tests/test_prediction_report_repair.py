"""Repair old cached numeric reports without inventing measurements or neighbors."""
import copy
import math
import unittest
from unittest.mock import patch

from util import predict_constants as pc
from util.report_cache_enrichment import (
    enrich_prediction_report, prediction_report_missing_fields,
    prediction_report_needs_enrichment,
)


def details():
    return {'modelId':1065,'propertyName':pc.HENRYS_LAW_CONSTANT,'propertyIsBinary':False,
            'unitsModel':pc.NEG_LOG_ATM_M3_MOL,'unitsDisplay':'atm-m3/mole',
            'performance':{'train':{'N':1526},'external':{'N':382}}}


def partial():
    return {'chemicalIdentifiers':{'smiles':'C','averageMass':None},
            'modelResults':{'predictionValueUnitsModel':0.8053475618,
                            'predictionValueUnitsDisplay':None,'experimentalValueUnitsModel':None,
                            'predictionError':None,'unitsModel':pc.NEG_LOG_ATM_M3_MOL,
                            'unitsDisplay':'atm-m3/mole','adEstimates':[{'AD':False}]},
            'neighborResultsTraining':None,'neighborResultsPrediction':None}


def complete():
    value=partial();value['modelResults']['predictionValueUnitsDisplay']=10**-0.8053475618
    for key in ('neighborResultsTraining','neighborResultsPrediction'):
        value[key]={'neighbors':[{'exp':0,'pred':0,'distance':0}],'MAE':0,'custom':False}
    return value


class CachedPredictionUnitRepairTests(unittest.TestCase):
    def test_hlc_repair_needs_no_mass_and_never_fabricates_neighbors(self):
        value=partial();before=copy.deepcopy(value)
        repaired,changed=enrich_prediction_report(value,details())
        self.assertTrue(changed);self.assertEqual(value,before)
        self.assertAlmostEqual(repaired['modelResults']['predictionValueUnitsDisplay'],10**-0.8053475618)
        self.assertEqual(repaired['modelResults']['predictionValueUnitsModel'],0.8053475618)
        self.assertIsNone(repaired['neighborResultsTraining'])
        self.assertEqual(set(prediction_report_missing_fields(repaired,details())),
                         {'neighborResultsTraining','neighborResultsPrediction'})
        self.assertTrue(prediction_report_needs_enrichment(repaired,details()))
        repeated,changed=enrich_prediction_report(repaired,details())
        self.assertFalse(changed);self.assertEqual(repeated,repaired)

    def test_known_complete_fields_and_zero_false_values_are_preserved(self):
        value=complete();before=copy.deepcopy(value)
        repaired,changed=enrich_prediction_report(value,details())
        self.assertFalse(changed);self.assertEqual(repaired,before)
        self.assertFalse(prediction_report_needs_enrichment(repaired,details()))
        value['modelResults']['predictionValueUnitsDisplay']=0
        repaired,_=enrich_prediction_report(value,details())
        self.assertEqual(repaired['modelResults']['predictionValueUnitsDisplay'],0)
        self.assertIs(repaired['neighborResultsTraining']['custom'],False)

    def test_missing_unit_labels_are_filled_from_matching_context(self):
        value=partial();value['modelResults']['unitsModel']=value['modelResults']['unitsDisplay']=None
        repaired,_=enrich_prediction_report(value,details())
        self.assertEqual(repaired['modelResults']['unitsModel'],pc.NEG_LOG_ATM_M3_MOL)
        self.assertEqual(repaired['modelResults']['unitsDisplay'],'atm-m3/mole')
        self.assertAlmostEqual(repaired['modelResults']['predictionValueUnitsDisplay'],10**-0.8053475618)

    def test_mass_dependent_water_solubility_conversion_remains_retryable(self):
        value=partial();metadata={**details(),'propertyName':pc.WATER_SOLUBILITY,'unitsModel':pc.NEG_LOG_M,'unitsDisplay':pc.MG_L}
        value['modelResults'].update(unitsModel=pc.NEG_LOG_M,unitsDisplay=pc.MG_L)
        repaired,_=enrich_prediction_report(value,metadata)
        self.assertIsNone(repaired['modelResults']['predictionValueUnitsDisplay'])
        self.assertIn('modelResults.predictionValueUnitsDisplay',prediction_report_missing_fields(repaired,metadata))
        value['chemicalIdentifiers']['averageMass']=16.04
        repaired,_=enrich_prediction_report(value,metadata)
        self.assertAlmostEqual(repaired['modelResults']['predictionValueUnitsDisplay'],10**-0.8053475618*16.04*1000)

    def test_missing_standardized_mass_is_not_borrowed_from_a_salt(self):
        value=partial();metadata={**details(),'propertyName':pc.WATER_SOLUBILITY,'unitsModel':pc.NEG_LOG_M,'unitsDisplay':pc.MG_L}
        value['modelResults'].update(unitsModel=pc.NEG_LOG_M,unitsDisplay=pc.MG_L)
        value['chemicalIdentifiers'].update(smiles='CCO.Cl',averageMass=82.5)
        value['standardizedChemical']={'canonicalSmiles':'CCO','averageMass':None}
        repaired,_=enrich_prediction_report(value,metadata)
        self.assertIsNone(repaired['modelResults']['predictionValueUnitsDisplay'])

    def test_koc_standard_display_is_repaired_from_model_values(self):
        value=partial();metadata={**details(),'modelId':1754,'propertyName':pc.KOC,
                                'unitsModel':pc.LOG_L_KG,'unitsDisplay':pc.LOG_L_KG}
        value['modelResults'].update(predictionValueUnitsModel=2,experimentalValueUnitsModel=0,
                                    unitsModel=pc.LOG_L_KG,unitsDisplay=pc.LOG_L_KG)
        repaired,_=enrich_prediction_report(value,metadata);result=repaired['modelResults']
        self.assertEqual(result['predictionValueUnitsModel'],2)
        self.assertEqual(result['predictionValueUnitsDisplay'],100)
        self.assertEqual(result['experimentalValueUnitsModel'],0)
        self.assertEqual(result['experimentalValueUnitsDisplay'],1)
        self.assertEqual(result['unitsDisplay'],pc.L_KG)
        for field in ('predictionValueUnitsLinear','experimentalValueUnitsLinear','unitsLinear'):
            self.assertNotIn(field,result)

    def test_nonfinite_conversion_and_metadata_conflicts_are_not_successful_repairs(self):
        for raw in (float('inf'),float('nan'),True,'0.805'):
            value=partial();value['modelResults']['predictionValueUnitsModel']=raw
            repaired,_=enrich_prediction_report(value,details())
            self.assertIn('modelResults.predictionValueUnitsModel',prediction_report_missing_fields(repaired,details()))
        value=partial();value['modelResults']['predictionValueUnitsModel']=-1e308
        repaired,_=enrich_prediction_report(value,details())
        self.assertIsNone(repaired['modelResults']['predictionValueUnitsDisplay'])
        value=partial();value['modelResults']['unitsModel']=pc.LOG_ATM_M3_MOL
        repaired,_=enrich_prediction_report(value,details())
        self.assertEqual(repaired['modelResults']['unitsModel'],pc.LOG_ATM_M3_MOL)
        self.assertIn('modelResults.unitsModel:metadata_conflict',prediction_report_missing_fields(repaired,details()))

    def test_explicit_unknown_ad_and_unavailable_neighbors_are_complete(self):
        value=complete();value['modelResults']['adEstimates']=[{'AD':None,'conclusion':'Unknown','reasoning':'No finite reference distances','analogs':[]}]
        for key in ('neighborResultsTraining','neighborResultsPrediction'):
            value[key]={'neighbors':[],'unavailableReason':'Reference vectors are unavailable'}
        self.assertEqual(prediction_report_missing_fields(value,details()),())
        del value['modelResults']['adEstimates'][0]['reasoning']
        self.assertIn('modelResults.adEstimates[0].AD',prediction_report_missing_fields(value,details()))

    def test_empty_neighbor_lists_require_reason_when_source_count_is_positive(self):
        value=complete();value['neighborResultsTraining']={'neighbors':[]}
        self.assertIn('neighborResultsTraining.unavailableReason',prediction_report_missing_fields(value,details()))
        metadata=details();metadata['performance']['train']['N']=0
        self.assertNotIn('neighborResultsTraining.unavailableReason',prediction_report_missing_fields(value,metadata))

    def test_explicit_errors_are_not_repaired_or_mistaken_for_successful_predictions(self):
        value={'modelResults':None,'error':{'code':'unsupported_structure','message':'Cannot predict this representation'}}
        repaired,changed=enrich_prediction_report(value,details())
        self.assertFalse(changed);self.assertEqual(repaired,value)
        self.assertFalse(prediction_report_needs_enrichment(value,details()))
        self.assertEqual(prediction_report_missing_fields({'modelResults':None},details()),('modelResults',))


class ConditionalUnitRepairStorageTests(unittest.TestCase):
    def test_repaired_copy_uses_original_value_in_cas_and_never_resurrects_or_overwrites(self):
        from db import mongo_cache
        try:
            from tests.test_cache_enrichment_storage import FakeCollection,FakeUpdateOne
        except ModuleNotFoundError:
            from test_cache_enrichment_storage import FakeCollection,FakeUpdateOne
        original=partial();repaired,_=enrich_prediction_report(original,details())
        newer={**complete(),'newer':True}
        collection=FakeCollection({'same':{'key':'same','prediction':original},'newer':{'key':'newer','prediction':newer}})
        with patch.object(mongo_cache,'_ensure_init'),patch.object(mongo_cache,'predictor_models_cache',collection),patch('pymongo.UpdateOne',FakeUpdateOne):
            count=mongo_cache.enrich_cached_predictions([(key,original,repaired) for key in ('same','newer','deleted','wild*-1065')])
        self.assertEqual(count,1)
        self.assertAlmostEqual(collection.rows['same']['prediction']['modelResults']['predictionValueUnitsDisplay'],10**-0.8053475618)
        self.assertEqual(collection.rows['newer']['prediction'],newer)
        self.assertNotIn('deleted',collection.rows)
        self.assertTrue(all(not upsert for _,_,upsert in collection.updates))
        self.assertTrue(all(query['prediction']==original for query,_,_ in collection.updates))


if __name__=='__main__':unittest.main()
