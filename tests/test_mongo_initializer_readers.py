"""Legacy/public entry points must route Mongo repositories without SQL."""
import os
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import model_ws_db_utilities as service
from db import mongo_model_data as data
from util import database_utilities as utilities
try:
    from tests.test_mongo_model_data import ModelRepository, source_tables, published_model
except ModuleNotFoundError:
    from test_mongo_model_data import ModelRepository, source_tables, published_model


class MongoInitializerReaderTests(unittest.TestCase):
    def setUp(self):
        self.repo = ModelRepository(source_tables())
        self.initializer = service.ModelInitializer()
        self.attempts = []
        def forbidden(*args, **kwargs):
            self.attempts.append(True)
            raise AssertionError('PostgreSQL forbidden')
        for item in [patch.dict(os.environ, {'PREDICTOR_DATA_BACKEND': 'mongo', 'PREDICTOR_DATA_VERSION': ''}),
                     patch('sqlalchemy.create_engine', side_effect=forbidden),
                     patch('psycopg2.connect', side_effect=forbidden),
                     patch.object(utilities, 'create_engine', side_effect=forbidden),
                     patch.object(data.model_cache, 'model_artifact_cache_enabled', return_value=False)]:
            item.start()
            self.addCleanup(item.stop)
        self.addCleanup(lambda: self.assertEqual(self.attempts, []))

    def test_session_factories_ignore_inherited_sql_engine_and_preserve_supplied_pin(self):
        with patch('db.project_data_store.get_project_repository', return_value=self.repo) as factory, patch.object(service, '_engine', object()), patch.object(service, '_session_factory', side_effect=AssertionError('stale SQL factory')):
            self.assertIsNone(service.getEngine())
            self.assertIs(service.getSession(version='pinned'), self.repo)
            factory.assert_called_once_with(backend='mongo', version='pinned')
            self.assertIs(service.getSession(repository=self.repo), self.repo)
            self.assertIs(utilities.getSession(repository=self.repo), self.repo)
        self.assertFalse(self.repo.closed)
        for factory in (service.getSession, utilities.getSession):
            with self.assertRaises(TypeError):
                factory(repository=object())
            with self.assertRaises(ValueError):
                factory(backend='typo')

    def test_all_source_readers_use_native_rows(self):
        model = SimpleNamespace(modelId='501')
        self.initializer.get_model_details(model, self.repo)
        self.assertEqual(model.datasetName, 'primary')
        self.initializer.get_model_statistics(model, self.repo)
        self.assertEqual(model.modelStatistics, {'R2_Test': 0.75})
        payload = self.initializer.get_model_bytes(501, self.repo)
        self.assertEqual(payload, data.get_model_bytes(self.repo, 501))
        self.assertIsNone(self.initializer.get_model_bytes(0, self.repo))
        self.initializer.get_training_prediction_instances(self.repo, model)
        self.assertEqual(model.df_training.ID.tolist(), ['C'])
        self.assertEqual(model.df_prediction.ID.tolist(), ['CC'])
        self.assertEqual(model.df_training.cv_fold.tolist(), [0])
        self.assertEqual(self.initializer.get_predictions(self.repo, model, 1, 1).pred.tolist(), [2.1])
        self.assertEqual(self.initializer.get_cv_predictions(self.repo, model).pred.tolist(), [1.1])
        self.assertEqual(self.initializer.get_external_dataset_name(self.repo, model), 'external')
        model.external_dataset_name = 'external'
        self.assertEqual(self.initializer.get_external_dataset_description(self.repo, model), 'external data')
        self.initializer.get_external_instances(self.repo, model)
        self.assertEqual(model.df_external.ID.tolist(), ['CO'])
        self.assertEqual(self.initializer.get_external_predictions(self.repo, model).pred.tolist(), [3.1])
        self.initializer.get_dsstox_records_for_dataset(model, self.repo)
        self.assertEqual(model.df_dsstoxRecords.sid.tolist()[0], 'SID1')
        self.initializer.get_dsstox_records_for_dataset_external(self.repo, model)
        self.assertTrue(model.df_dsstoxRecords_external.empty)
        self.assertEqual(self.initializer.getQsarDtxcid('C', 'primary', self.repo), 'CID1')
        self.assertEqual(self.initializer.getDtxsid('CID1', self.repo), ('SID1', 'methane'))
        self.assertEqual(self.initializer.getDtxsid(None, self.repo), (None, None))
        self.assertFalse(self.repo.closed)

    def test_reader_owns_only_an_implicit_repository(self):
        with patch('db.project_data_store.get_project_repository', return_value=self.repo):
            self.assertEqual(self.initializer.getDtxsid('CID1', None)[0], 'SID1')
        self.assertTrue(self.repo.closed)

    def test_implicit_readers_follow_the_models_source_and_split_pin(self):
        target = SimpleNamespace(modelId='501', _project_data_version='source-v1', _project_split_revision=None)
        with patch('db.project_data_store.get_project_repository', return_value=self.repo) as factory:
            self.initializer.get_model_statistics(target, None)
        factory.assert_called_once_with(backend='mongo', version='source-v1', split_revision=None)
        self.assertEqual(target.modelStatistics, {'R2_Test': 0.75})

    def test_published_revision_reader_does_not_restore_old_imported_metadata(self):
        model = published_model('501')
        model.datasetName = 'revised dataset'
        model.datasetId = 99
        model.df_preds_test = __import__('pandas').DataFrame({'id': ['N'], 'exp': [2], 'pred': [3]})
        model.df_training = __import__('pandas').DataFrame({'ID': ['N'], 'Property': [2], 'x': [3]})
        model.df_prediction = model.df_training.iloc[:0].copy()
        model.df_external = model.df_training.copy()
        model.df_dsstoxRecords = __import__('pandas').DataFrame({'sid': ['revised-SID']})
        data.publish_model(self.repo, model, {})
        target = SimpleNamespace(modelId='501')
        self.initializer.get_model_details(target, self.repo)
        self.assertEqual(target.datasetName, 'revised dataset')
        self.assertEqual(self.initializer.get_predictions(self.repo, target, 1, 1).id.tolist(), ['N'])
        self.initializer.get_training_prediction_instances(self.repo, target)
        self.initializer.get_external_instances(self.repo, target)
        self.initializer.get_dsstox_records_for_dataset(target, self.repo)
        self.assertEqual(target.df_training.ID.tolist(), ['N'])
        self.assertTrue(target.df_prediction.empty)
        self.assertEqual(target.df_external.ID.tolist(), ['N'])
        self.assertEqual(target.df_dsstoxRecords.sid.tolist(), ['revised-SID'])
        self.assertTrue(self.initializer.get_model_bytes(501, self.repo))
        publication = data._publication(self.repo, 501)
        created = publication['created_at']
        data.publish_model(self.repo, model, {})
        self.assertEqual(data._publication(self.repo, 501)['created_at'], created)
        self.assertEqual(publication['dataset_name'], 'revised dataset')

    def test_database_utility_reads_mongo_and_rejects_mutating_immutable_import(self):
        with patch('db.project_data_store.get_project_repository', return_value=self.repo):
            utility = utilities.DatabaseUtilities('qsar_datasets')
        self.assertIsNone(utility.engine)
        self.assertIs(utility.getSession(), self.repo)
        row = utility.get_row('datasets', name='primary')
        self.assertEqual(utility.instance_to_dict(row)['id'], 1)
        self.assertEqual(len(utility.get_rows('datasets')), 2)
        self.assertIsNone(utility.get_row('datasets', name='absent'))
        with self.assertRaisesRegex(TypeError, 'immutable'):
            utility.create_row('datasets', {'name': 'unsafe raw mutation'})
        utility = utilities.DatabaseUtilities('qsar_datasets', session=self.repo)
        self.assertEqual(utility.get_row('datasets', id=2).name, 'external')

    def test_pickle_export_roundtrip_uses_default_mongo_loader(self):
        from util.export_models import export_models, load_model_by_id
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'PROJECT_ROOT': folder}), patch('db.project_data_store.get_project_repository', return_value=self.repo), patch.object(service, 'models', {}):
            export_models([501])
            restored = load_model_by_id(501)
        self.assertEqual(restored.modelId, '501')
        self.assertEqual(restored._project_data_version, self.repo.version)


if __name__ == '__main__':
    unittest.main()
