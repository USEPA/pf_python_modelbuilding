"""Warm/cold prediction integrity with real input policy and offline stores."""
import copy
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import model_ws_db_utilities as runtime
from db.project_data_store import ProjectDataUnavailableError
from util import predict_constants as pc
from util.report_cache_enrichment import prediction_report_missing_fields


class PredictionCacheIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.predictor=runtime.ModelPredictor.__new__(runtime.ModelPredictor)
        self.model_id=1065
        self.metadata={'modelId':1065,'propertyName':pc.HENRYS_LAW_CONSTANT,'propertyIsBinary':False,
                       'descriptorService':'webtest','unitsModel':pc.NEG_LOG_ATM_M3_MOL,
                       'unitsDisplay':'atm-m3/mole','performance':{'train':{'N':4},'external':{'N':4}}}
        self.model=SimpleNamespace(modelId='1065',descriptorService='webtest')
        self.records={};self.new_writes=[];self.cas_writes=[];self.patches=[]
        self.addCleanup(self._stop)
        self._start(patch.dict(os.environ,{'PREDICTOR_DATA_BACKEND':'mongo','PREDICTOR_DATA_VERSION':''}))
        self._start(patch.object(runtime,'getSession',side_effect=AssertionError('PostgreSQL forbidden')))
        self._start(patch('db.project_data_store.get_project_repository',side_effect=AssertionError('Unexpected source database access')))
        self.details=self._start(patch.object(self.predictor,'_read_model_details_cache',side_effect=lambda *args:self.metadata))
        self.read=self._start(patch.object(runtime,'get_cached_predictions',side_effect=self._read))
        self.write=self._start(patch.object(runtime,'cache_predictions',side_effect=self._new))
        self.cas=self._start(patch.object(runtime,'enrich_cached_predictions',side_effect=self._cas))
        self.key=self._start(patch.object(self.predictor,'_build_prediction_cache_key',side_effect=lambda model_id,smiles:f'{smiles}-{model_id}'))
        self.lookup=self._start(patch.object(self.predictor,'_build_prediction_cache_lookup_keys',side_effect=lambda model_id,smiles:[f'{smiles}-{model_id}']))
        self.resolve=self._start(patch.object(self.predictor,'_resolve_model_context',side_effect=lambda *args:(self.model,self.metadata,None)))
        self.standardize=self._start(patch.object(self.predictor,'_standardize_smiles_batch',side_effect=lambda _,values,model:[{'canonicalSmiles':value} for value in values]))
        self.generate=self._start(patch.object(self.predictor,'_predict_model_smiles_batch_from_standardized_results',side_effect=lambda model,api,values,*args,**kwargs:[self.report(value) for value in values]))
        self.policy=self._start(patch.object(self.predictor,'_descriptor_service_for_cached_input',return_value=None))

    def _start(self,patcher):self.patches.append(patcher);return patcher.start()
    def _stop(self):
        for patcher in reversed(self.patches):patcher.stop()
    def _read(self,keys):return copy.deepcopy({key:self.records[key] for key in keys if key in self.records})
    def _new(self,items):
        from db.mongo_cache import _prediction_has_error
        for key,value in items:
            self.new_writes.append((key,copy.deepcopy(value)))
            if not _prediction_has_error(value):self.records[key]=copy.deepcopy(value)
    def _cas(self,items):
        from db.mongo_cache import _prediction_has_error
        matched=0
        for key,original,enriched in items:
            self.cas_writes.append((key,copy.deepcopy(original),copy.deepcopy(enriched)))
            if not _prediction_has_error(enriched) and self.records.get(key)==original:self.records[key]=copy.deepcopy(enriched);matched+=1
        return matched
    def report(self,smiles,value=2.0):
        metadata=self.metadata or {'unitsModel':pc.NEG_LOG_ATM_M3_MOL,'unitsDisplay':'atm-m3/mole'}
        display=10**-value if metadata['unitsModel']==pc.NEG_LOG_ATM_M3_MOL else value
        return {'chemicalIdentifiers':{'smiles':smiles,'canonicalSmiles':smiles},
                'modelResults':{'predictionValueUnitsModel':value,'predictionValueUnitsDisplay':display,
                                'unitsModel':metadata['unitsModel'],'unitsDisplay':metadata['unitsDisplay'],
                                'predictionError':None,'adEstimates':[{'AD':True}]},
                'neighborResultsTraining':{'neighbors':[{'exp':1,'pred':1,'distance':0}],'MAE':0},
                'neighborResultsPrediction':{'neighbors':[{'exp':1,'pred':1,'distance':0}],'MAE':0}}
    def assert_refused(self,row,needle):
        self.assertIsNone((row.get('modelResults') or {}).get('predictionValueUnitsModel'))
        message=(row.get('modelResults') or {}).get('predictionError') or row.get('error')
        self.assertTrue(message);self.assertIn(needle,str(message))

    def test_cached_methane_and_cold_methane_are_refused_before_key_or_prediction(self):
        for warm in (False,True):
            with self.subTest(warm=warm):
                self.records={'C-1065':self.report('C',0.8053475618)} if warm else {}
                row=self.predictor._predict_from_db_batch(1065,['C'])[0]
                self.assert_refused(row,'more than one heavy atom')
        self.key.assert_not_called();self.lookup.assert_not_called();self.read.assert_not_called()
        self.resolve.assert_not_called();self.standardize.assert_not_called();self.generate.assert_not_called()
        self.assertFalse(self.new_writes);self.assertFalse(self.cas_writes)

    def test_repeating_units_and_rgroups_never_inherit_a_finite_graph_cache_hit(self):
        self.records={'CCO-1065':self.report('CCO')}
        for smiles in ('CCO |Sg:n:0,1::ht|','CC*','CC |RG:_R1={O*}|'):
            with self.subTest(smiles=smiles):
                row=self.predictor._predict_from_db_batch(1065,[smiles])[0]
                self.assert_refused(row,'not supported')
        self.key.assert_not_called();self.read.assert_not_called();self.resolve.assert_not_called()
        self.assertEqual(set(self.records),{'CCO-1065'})
        self.assertFalse(self.new_writes);self.assertFalse(self.cas_writes)

    def test_generalized_provenance_under_finite_key_regenerates_and_cas_replaces_only_original(self):
        old=self.report('CCO |Sg:n:0,1::ht|');self.records={'CCO-1065':copy.deepcopy(old)}
        row=self.predictor._predict_from_db_batch(1065,['CCO'])[0]
        self.assertEqual(row['chemicalIdentifiers']['smiles'],'CCO')
        self.assertEqual(prediction_report_missing_fields(row,self.metadata),())
        self.resolve.assert_called_once();self.standardize.assert_called_once();self.generate.assert_called_once()
        self.assertFalse(self.new_writes)
        self.assertEqual(len(self.cas_writes),1);self.assertEqual(self.cas_writes[0][:2],('CCO-1065',old))
        self.assertNotIn('Sg:n:',str(self.records['CCO-1065']))

    def test_missing_cached_source_provenance_regenerates_instead_of_trusting_key_alone(self):
        old=self.report('CCO');del old['chemicalIdentifiers']
        self.records={'CCO-1065':copy.deepcopy(old)}
        row=self.predictor._predict_from_db_batch(1065,['CCO'])[0]
        self.assertEqual(row['chemicalIdentifiers']['smiles'],'CCO')
        self.resolve.assert_called_once();self.generate.assert_called_once()
        self.assertEqual(self.cas_writes[0][1],old);self.assertFalse(self.new_writes)

    def test_ordinary_partial_cache_rebuilds_then_warm_read_equals_cold_complete_result(self):
        old=self.report('CCO');old['modelResults']['predictionValueUnitsDisplay']=None
        old['neighborResultsTraining']=old['neighborResultsPrediction']=None
        self.records={'CCO-1065':copy.deepcopy(old)}
        first=self.predictor._predict_from_db_batch(1065,['CCO'])[0]
        second=self.predictor._predict_from_db_batch(1065,['CCO'])[0]
        self.assertEqual(first,second);self.assertEqual(prediction_report_missing_fields(first,self.metadata),())
        self.assertEqual(len(self.cas_writes),1);self.assertEqual(self.cas_writes[0][1],old)
        self.assertFalse(self.new_writes);self.resolve.assert_called_once();self.generate.assert_called_once()

    def test_unit_only_hole_is_repaired_without_prediction_or_standardization(self):
        old=self.report('CCO');old['modelResults']['predictionValueUnitsDisplay']=None
        self.records={'CCO-1065':copy.deepcopy(old)}
        first=self.predictor._predict_from_db_batch(1065,['CCO'])[0]
        second=self.predictor._predict_from_db_batch(1065,['CCO'])[0]
        self.assertEqual(first,second);self.assertEqual(first['modelResults']['predictionValueUnitsDisplay'],0.01)
        self.resolve.assert_not_called();self.generate.assert_not_called();self.standardize.assert_not_called()
        self.assertEqual(len(self.cas_writes),1);self.assertEqual(self.cas_writes[0][1],old)

    def test_incomplete_generated_report_becomes_explicit_error_without_poisoning_cache(self):
        broken=self.report('CCO');broken['neighborResultsTraining']=None
        self.generate.return_value=None;self.generate.side_effect=lambda *args,**kwargs:[copy.deepcopy(broken)]
        row=self.predictor._predict_from_db_batch(1065,['CCO'])[0]
        self.assert_refused(row,'could not be completed')
        self.assertEqual(self.new_writes[0][1]['modelResults']['predictionValueUnitsModel'],None)
        # Production storage filters explicit error reports; no successful partial
        # numeric report may leave this orchestration boundary.
        self.assertTrue(self.new_writes[0][1]['modelResults']['predictionError'])
        self.assertEqual(self.records,{})

    def test_concurrent_recalculation_wins_over_partial_report_rebuild(self):
        old=self.report('CCO');old['neighborResultsTraining']=None
        self.records={'CCO-1065':copy.deepcopy(old)};newer=self.report('CCO',value=3.0)
        def generated(*args,**kwargs):
            self.records['CCO-1065']=copy.deepcopy(newer)
            return [self.report('CCO',value=2.0)]
        self.generate.side_effect=generated
        row=self.predictor._predict_from_db_batch(1065,['CCO'])[0]
        self.assertEqual(row['modelResults']['predictionValueUnitsModel'],2.0)
        self.assertEqual(self.records['CCO-1065'],newer)
        self.assertEqual(self.cas_writes[0][1],old);self.assertFalse(self.new_writes)

    def test_metadata_unavailable_single_atom_uses_policy_or_explicit_unavailable_refusal(self):
        old=self.report('C');self.metadata=None;self.records={'C-1065':old}
        for policy,message in (('webtest','more than one heavy atom'),(None,'descriptor metadata is unavailable')):
            with self.subTest(policy=policy):
                self.policy.return_value=policy
                row=self.predictor._predict_from_db_batch(1065,['C'])[0]
                self.assert_refused(row,message)
        self.resolve.assert_not_called();self.generate.assert_not_called()
        self.assertFalse(self.new_writes);self.assertFalse(self.cas_writes)

    def test_metadata_unavailable_valid_multiatom_hit_needs_no_policy_or_model_load(self):
        old=self.report('CCO');self.metadata=None;self.records={'CCO-1065':old}
        row=self.predictor._predict_from_db_batch(1065,['CCO'],include_model_details=False)[0]
        self.assertEqual(row['modelResults']['predictionValueUnitsModel'],2.0)
        self.policy.assert_not_called();self.resolve.assert_not_called();self.generate.assert_not_called()

    def test_known_non_webtest_single_atom_complete_hit_retains_that_models_policy(self):
        old=self.report('C');self.metadata=None;self.records={'C-1065':old};self.policy.return_value='mordred'
        row=self.predictor._predict_from_db_batch(1065,['C'],include_model_details=False)[0]
        self.assertEqual(row['modelResults']['predictionValueUnitsModel'],2.0)
        self.policy.assert_called_once_with(1065);self.resolve.assert_not_called()

    def test_mixed_unavailable_model_keeps_legacy_koc_hit_normalized_and_cas_upgraded(self):
        self.metadata.update(modelId=1754,propertyName=pc.KOC,unitsModel=pc.LOG_L_KG,unitsDisplay=pc.LOG_L_KG)
        old=self.report('CCO');old['modelResults'].update(unitsDisplay=pc.LOG_L_KG,
                                                       unitsLinear=pc.L_KG,predictionValueUnitsLinear=100)
        del old['neighborResultsTraining']['MAE']
        self.records={'CCO-1754':copy.deepcopy(old)}
        self.resolve.side_effect=None;self.resolve.return_value=(None,self.metadata,'model source unavailable')
        output=self.predictor._predict_from_db_batch(1754,['CCO','CCC'])
        result=output[0]['modelResults']
        self.assertEqual(output[0]['modelDetails']['unitsDisplay'],pc.L_KG)
        self.assertEqual(result['predictionValueUnitsModel'],2.0)
        self.assertEqual(result['predictionValueUnitsDisplay'],100)
        self.assertNotIn('predictionValueUnitsLinear',result)
        self.assertNotIn('unitsLinear',result)
        self.assertEqual(result['unitsDisplay'],pc.L_KG)
        self.assert_refused(output[1],'model source unavailable')
        self.assertEqual(self.cas_writes[0][1],old)
        self.assertEqual(self.records['CCO-1754']['modelResults']['unitsDisplay'],pc.L_KG)
        self.generate.assert_not_called()

    def test_fresh_log_koc_prediction_uses_linear_display_without_embedded_metadata(self):
        self.predictor._units_converter = runtime.UnitsConverter()
        model = SimpleNamespace(modelId='1961', propertyName=pc.LOG_KOC,
                                unitsModel=pc.LOG_L_KG, unitsDisplay=pc.LOG_L_KG)
        chemical = {'smiles': 'CCO', 'sid': None}

        def set_experimental_value(chemical, model, results, training, prediction):
            results.experimentalValueUnitsModel = 0.20
            results.experimentalValueSet = 'Training'

        with patch.object(self.predictor, 'setExpValue', side_effect=set_experimental_value):
            report = self.predictor._finalize_prediction_report(
                model, None, chemical, None, 0.42, generate_report=False,
                ad_results=[], prepared_chemical=chemical,
            )

        result = report['modelResults']
        self.assertEqual(result['unitsModel'], pc.LOG_L_KG)
        self.assertEqual(result['unitsDisplay'], pc.L_KG)
        self.assertEqual(result['experimentalValueUnitsModel'], 0.20)
        self.assertEqual(result['predictionValueUnitsModel'], 0.42)
        self.assertAlmostEqual(result['experimentalValueUnitsDisplay'], 10 ** 0.20)
        self.assertAlmostEqual(result['predictionValueUnitsDisplay'], 10 ** 0.42)
        self.assertNotIn('unitsLinear', result)
        self.assertNotIn('predictionValueUnitsLinear', result)

    def test_cached_log_koc_uses_embedded_property_when_cached_metadata_is_partial(self):
        self.metadata.update(modelId=1961, propertyName=None, unitsModel=pc.LOG_L_KG,
                             unitsDisplay=pc.LOG_L_KG)
        old = self.report('CCO')
        old['modelDetails'] = {**self.metadata, 'propertyName': pc.KOC}
        self.records = {'CCO-1961': copy.deepcopy(old)}

        row = self.predictor._predict_from_db_batch(1961, ['CCO'])[0]

        self.assertEqual(row['modelDetails']['unitsDisplay'], pc.L_KG)
        self.assertEqual(row['modelResults']['unitsDisplay'], pc.L_KG)
        self.assertEqual(row['modelResults']['predictionValueUnitsDisplay'], 100.0)
        self.resolve.assert_not_called()
        self.generate.assert_not_called()
        self.assertEqual(self.cas_writes[0][1], old)

    def test_cached_disconnected_input_reuses_current_successful_standardization_before_prediction(self):
        smiles='CCO.Cl';key=smiles+'-1065';old=self.report(smiles,value=9.0)
        self.records={key:copy.deepcopy(old)}
        self.standardize.side_effect=None
        self.standardize.return_value=[({'canonicalSmiles':'CCO'},200)]
        fresh=self.report(smiles,value=2.0)
        fresh['standardizedChemical']={'smiles':'CCO','canonicalSmiles':'CCO'}
        self.generate.side_effect=None;self.generate.return_value=[fresh]
        row=self.predictor._predict_from_db_batch(1065,[smiles])[0]
        self.assertEqual(row['modelResults']['predictionValueUnitsModel'],2.0)
        self.assertEqual(row['standardizedChemical']['canonicalSmiles'],'CCO')
        self.resolve.assert_called_once();self.standardize.assert_called_once();self.generate.assert_called_once()
        self.assertFalse(self.new_writes)
        self.assertEqual(self.cas_writes[0][:2],(key,old))
        self.assertEqual(self.records[key]['modelResults']['predictionValueUnitsModel'],2.0)

    def test_cached_disconnected_success_cannot_bypass_current_mixture_refusal(self):
        smiles='CCO.CCC';key=smiles+'-1065';old=self.report(smiles,value=9.0)
        self.records={key:copy.deepcopy(old)}
        message=smiles+": model can't run mixtures"
        self.standardize.side_effect=None;self.standardize.return_value=[(message,400)]
        failure=self.predictor._build_prediction_error_report(smiles,None,message)
        self.generate.side_effect=None;self.generate.return_value=[failure]
        row=self.predictor._predict_from_db_batch(1065,[smiles])[0]
        self.assert_refused(row,"model can't run mixtures")
        self.resolve.assert_called_once();self.standardize.assert_called_once();self.generate.assert_called_once()
        self.assertFalse(self.new_writes)
        # The old entry is not deleted or replaced with an error. Future requests
        # must validate the disconnected input again under the current workflow.
        self.assertEqual(self.records[key],old)
        self.assertEqual(self.cas_writes[0][:2],(key,old))

    def test_metadata_policy_lookup_reads_only_descriptor_metadata_and_closes_repository(self):
        repository=Mock();repository.version='fixture';repository.database={'pf_project_models':Mock(find_one=Mock(return_value=None))}
        def one(table,query):
            if table=='qsar_models.models':return {'descriptor_set_name':'WebTEST-default'}
            if table=='qsar_descriptors.descriptor_sets':return {'descriptor_service':'webtest'}
            raise AssertionError('Only descriptor policy metadata may be read')
        repository.one.side_effect=one
        with patch('db.project_data_store.get_project_repository',return_value=repository),patch('db.mongo_model_data.load_model',side_effect=AssertionError('No estimator loading')):
            self.assertEqual(runtime.ModelPredictor._descriptor_service_for_cached_input(1065),'webtest')
        repository.close.assert_called_once()
        with patch('db.project_data_store.get_project_repository',side_effect=ProjectDataUnavailableError('offline')):
            self.assertIsNone(runtime.ModelPredictor._descriptor_service_for_cached_input(1065))


if __name__=='__main__':unittest.main()
