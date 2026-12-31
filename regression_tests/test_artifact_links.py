"""Advertise actual artifacts and render indeterminate AD honestly."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from test_mongo_model_data import ModelRepository, ModelDatabase, source_tables
from db import mongo_model_data as data
from db.project_data_store import PREFIX, ProjectDataUnavailableError, table_collection_name
from util import get_model_file as files
from model_ws_db_utilities import ModelPredictor
from report_creator_dict import ReportCreator
from dominate import document
from util import predict_constants as pc

class ArtifactAvailabilityTests(unittest.TestCase):
    def test_import_and_complete_publication_files_are_unioned(self):
        repository=ModelRepository(source_tables())
        repository.database[PREFIX+'models'].documents.extend([
            {'_id':'source-v1:501','model_id':501,'state':'complete','files':{'3':{'length':100}}},
            {'_id':'source-v1:502','model_id':502,'state':'writing','files':{'1':{'length':100}}},
        ])
        self.assertEqual(data.available_model_file_types(repository,501),{2,3})
        self.assertEqual(data.available_model_file_types(repository,502),set())

    def test_projection_never_reads_large_file_or_model_blobs(self):
        queries=[]
        class Collection:
            def find_one(self,query):return None
            def find(self,query,projection):
                queries.append((query,projection))
                return [{'row':{'fk_file_type_id':2}}]
        class Database:
            def __getitem__(self,name):return Collection()
        repo=SimpleNamespace(version='v1',database=Database(),_tables={'qsar_models.model_files':{}},rows=lambda *args: (_ for _ in ()).throw(AssertionError('Full row decoded')))
        self.assertEqual(data.available_model_file_types(repo,501),{2})
        self.assertEqual(queries[0][1],{'_id':0,'row.fk_file_type_id':1})
        self.assertNotIn('row.file',queries[0][1])

    def test_file_lookup_closes_owned_repository_and_preserves_unknown_availability(self):
        repo=ModelRepository(source_tables())
        with patch('db.project_data_store.get_project_repository',return_value=repo):
            self.assertEqual(files.available_model_file_types(501),{2})
        self.assertTrue(repo.closed)
        repo.closed=False
        self.assertEqual(files.available_model_file_types(501,repository=repo),{2})
        self.assertFalse(repo.closed)
        with patch('db.project_data_store.get_project_repository',side_effect=ProjectDataUnavailableError('offline')):
            self.assertIsNone(files.available_model_file_types(501))

    def test_cached_links_drop_missing_files_and_reappear_after_upload(self):
        predictor=ModelPredictor();base='/api/predictor_models/model/file/'
        cached={'modelId':'501','urlQMRF':'/stale-pdf','urlExcelSummary':'/stale-excel'}
        before=copy.deepcopy(cached)
        with patch.object(files,'available_model_file_types',return_value={2,3,4}):
            refreshed=predictor._refresh_model_file_links(cached,501,base)
        self.assertIsNone(refreshed['urlQMRF'])
        self.assertIn('type_id=2',refreshed['urlExcelSummary'])
        self.assertEqual(cached,before)
        with patch.object(files,'available_model_file_types',return_value={1,2,3,4}):
            uploaded=predictor._refresh_model_file_links(refreshed,501,base)
        self.assertIn('type_id=1',uploaded['urlQMRF'])
        with patch.object(files,'available_model_file_types',return_value=None):
            unknown=predictor._refresh_model_file_links(cached,501,base)
        self.assertTrue(unknown['urlQMRF'])

    def test_html_omits_absent_artifact_and_distinguishes_unknown_from_outside(self):
        details={'modelName':'Fixture','urlQMRF':None,'urlExcelSummary':'/excel','modelMethod':'rf','modelMethodDescription':'Forest','modelMethodDescriptionURL':'/method','modelSource':'Fixture','propertyName':'Test','propertyDescription':'Test','propertyIsBinary':False,'unitsModel':'u','unitsDisplay':'u'}
        ads=[{'AD':None,'conclusion':'Unknown','reasoning':'No finite fragment data','fragment_table':[],'adMethod':{'name':pc.Applicability_Domain_TEST_Fragment_Counts}},
             {'AD':None,'conclusion':'Unknown','reasoning':'Required descriptor missing','analogs':[],'adMethod':{'name':pc.Applicability_Domain_TEST_Embedding_Euclidean}}]
        report={'modelDetails':details,'modelResults':{'experimentalValueUnitsModel':None,'predictionValueUnitsModel':1.2,'predictionError':None,'adEstimates':ads}}
        doc=document()
        with doc:ReportCreator.ModelResultsSection().create_model_results_table(report)
        html=str(doc)
        self.assertNotIn('QMRF',html)
        self.assertIn('href="/excel"',html)
        self.assertEqual(html.count('AD unknown'),2)
        self.assertNotIn('Outside AD',html)
