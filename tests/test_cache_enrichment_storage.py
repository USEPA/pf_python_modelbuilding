import copy
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from db import model_cache, mongo_cache


class FakeUpdateOne:
    def __init__(self, filter_doc, update_doc, upsert=False):
        self.filter_doc = filter_doc
        self.update_doc = update_doc
        self.upsert = upsert


class FakeCollection:
    def __init__(self, rows=None):
        self.rows = copy.deepcopy(rows or {})
        self.updates = []
        self.projection = None

    def create_index(self, *args, **kwargs):
        pass

    def find_one(self, filter_doc, projection):
        self.projection = projection
        row = self.rows.get(filter_doc['key'])
        if row is None or row.get('schema_version') != filter_doc['schema_version']:
            return None
        return copy.deepcopy({key: value for key, value in row.items() if projection.get(key)})

    def replace_one(self, filter_doc, replacement, upsert=False):
        self.rows[filter_doc['key']] = copy.deepcopy(replacement)

    def update_one(self, filter_doc, update_doc, upsert=False):
        self.updates.append((filter_doc, update_doc, upsert))
        row = self.rows.get(filter_doc['key'])
        if row is None and upsert:
            self.rows[filter_doc['key']] = copy.deepcopy(update_doc['$setOnInsert'])
            return SimpleNamespace(matched_count=0, upserted_id=filter_doc['key'])
        if row is not None and all(self.values_equal(row.get(key), value) for key, value in filter_doc.items()):
            row.update(copy.deepcopy(update_doc.get('$set', {})))
            return SimpleNamespace(matched_count=1, upserted_id=None)
        return SimpleNamespace(matched_count=0, upserted_id=None)

    @classmethod
    def values_equal(cls, left, right):
        if isinstance(left, float) and isinstance(right, float) and math.isnan(left) and math.isnan(right):
            return True
        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(cls.values_equal(value, right[key]) for key, value in left.items())
        if isinstance(left, list) and isinstance(right, list):
            return len(left) == len(right) and all(cls.values_equal(a, b) for a, b in zip(left, right))
        return left == right

    def bulk_write(self, operations, ordered=False):
        return SimpleNamespace(matched_count=sum(
            self.update_one(operation.filter_doc, operation.update_doc, operation.upsert).matched_count
            for operation in operations
        ))


class ModelDetailsEnrichmentStorageTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.collection = FakeCollection()
        self.patches = [
            patch.object(model_cache, 'connect_mongo', return_value=(self.client, None, None, None)),
            patch.object(model_cache, '_get_model_details_collection', return_value=self.collection),
        ]
        for current in self.patches:
            current.start()
            self.addCleanup(current.stop)

    def test_version_metadata_does_not_change_public_payload(self):
        payload = {'modelId': 1065, 'performance': {'train': {'N': 0}}}
        model_cache.write_model_details(1065, '/files', payload, report_version=3)

        self.assertEqual(model_cache.read_model_details(1065, '/files'), payload)
        self.assertEqual(model_cache.read_model_details(1065, '/files', include_report_version=True), (payload, 3))
        self.assertIn('report_version', self.collection.projection)
        self.assertNotIn('report_version', self.collection.rows['1065:/files']['payload'])
        self.assertEqual(self.client.close.call_count, 3)

    def test_missing_and_legacy_version_metadata(self):
        self.assertEqual(model_cache.read_model_details(1065, None, include_report_version=True), (None, 0))
        self.collection.rows['1065:'] = {'key': '1065:', 'schema_version': 1, 'payload': {'modelId': 1065}}
        self.assertEqual(model_cache.read_model_details(1065, None, include_report_version=True), ({'modelId': 1065}, 0))
        self.collection.rows['1065:']['report_version'] = 'malformed'
        self.assertEqual(model_cache.read_model_details(1065, None, include_report_version=True), ({'modelId': 1065}, 0))

    def test_insert_missing_details_preserves_a_concurrent_or_existing_entry(self):
        payload = {'modelId': 1065, 'performance': {'train': {'N': 0, 'BA': float('nan')}}}
        self.assertTrue(model_cache.write_model_details_if_absent(1065, None, payload, report_version=1))
        stored = copy.deepcopy(self.collection.rows['1065:'])
        self.assertIsNone(stored['payload']['performance']['train']['BA'])
        self.assertEqual(stored['report_version'], 1)
        self.assertEqual(stored['schema_version'], model_cache.MODEL_CACHE_SCHEMA_VERSION)

        self.assertFalse(model_cache.write_model_details_if_absent(1065, None, {'new': 'different'}, report_version=2))
        self.assertEqual(self.collection.rows['1065:'], stored)
        self.assertTrue(all(update[2] for update in self.collection.updates))
        self.assertTrue(all(set(update[1]) == {'$setOnInsert'} for update in self.collection.updates))

    def test_duplicate_key_insert_race_is_a_noop(self):
        self.collection.update_one = Mock(side_effect=model_cache.DuplicateKeyError('concurrent insert'))
        self.assertFalse(model_cache.write_model_details_if_absent(1065, None, {'modelId': 1065}, report_version=1))
        self.client.close.assert_called_once_with()

    def test_insert_storage_error_is_sanitized_and_client_closed(self):
        self.collection.update_one = Mock(side_effect=model_cache.PyMongoError('private connection data'))
        with self.assertRaisesRegex(model_cache.ModelArtifactCacheUnavailableError, '^Mongo model details enrichment unavailable$'):
            model_cache.write_model_details_if_absent(1065, None, {'modelId': 1065}, report_version=1)
        self.client.close.assert_called_once_with()

    def test_conditional_update_normalizes_data_without_upserting(self):
        old = {'modelId': 1065, 'performance': {'train': {'MAE': 0}}}
        self.collection.rows['1065:'] = {'key': '1065:', 'schema_version': 1, 'payload': copy.deepcopy(old)}
        enriched = copy.deepcopy(old)
        enriched['performance']['train']['N'] = 0
        enriched['unavailable'] = float('nan')

        self.assertTrue(model_cache.update_model_details_if_unchanged(1065, None, old, enriched, 1))
        stored = self.collection.rows['1065:']
        self.assertEqual(stored['payload']['performance']['train'], {'N': 0, 'MAE': 0})
        self.assertIsNone(stored['payload']['unavailable'])
        self.assertEqual(stored['report_version'], 1)
        self.assertFalse(self.collection.updates[0][2])
        self.client.close.assert_called_once_with()

    def test_concurrent_update_and_removed_entry_are_preserved(self):
        old = {'modelId': 1065, 'modelName': 'old'}
        current = {'modelId': 1065, 'modelName': 'new'}
        self.collection.rows['1065:'] = {'key': '1065:', 'schema_version': 1, 'payload': copy.deepcopy(current)}
        self.assertFalse(model_cache.update_model_details_if_unchanged(1065, None, old, {'modelId': 1065, 'N': 10}, 1))
        self.assertEqual(self.collection.rows['1065:']['payload'], current)
        self.assertFalse(model_cache.update_model_details_if_unchanged(1066, None, old, {'modelId': 1066}, 1))
        self.assertNotIn('1066:', self.collection.rows)

    def test_storage_error_is_wrapped_and_client_closed(self):
        self.collection.rows['1065:'] = {'key': '1065:', 'schema_version': 1, 'payload': {}}
        self.collection.update_one = Mock(side_effect=model_cache.PyMongoError('private connection data'))
        with self.assertRaisesRegex(model_cache.ModelArtifactCacheUnavailableError, '^Mongo model details enrichment unavailable$'):
            model_cache.update_model_details_if_unchanged(1065, None, {}, {'N': 10}, 1)
        self.client.close.assert_called_once_with()

    def test_legacy_nonfinite_details_use_raw_bson_value_in_cas_filter(self):
        for missing_value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(missing_value=missing_value):
                raw = {'modelId': 1065, 'performance': {'train': {'N': missing_value}}}
                self.collection.rows['1065:'] = {'key': '1065:', 'schema_version': 1, 'payload': raw}
                original = model_cache.read_model_details(1065, None)
                self.assertIsNone(original['performance']['train']['N'])
                enriched = {'modelId': 1065, 'performance': {'train': {'N': 10}}}

                self.assertTrue(model_cache.update_model_details_if_unchanged(1065, None, original, enriched, 1))

                expected = self.collection.updates[-1][0]['payload']['performance']['train']['N']
                self.assertIsNotNone(expected)
                self.assertTrue(math.isnan(expected) if math.isnan(missing_value) else expected == missing_value)
                self.assertEqual(self.collection.rows['1065:']['payload'], enriched)

    def test_concurrent_finite_change_after_normalized_read_is_not_overwritten(self):
        raw = {'modelId': 1065, 'performance': {'train': {'N': float('nan')}}}
        self.collection.rows['1065:'] = {'key': '1065:', 'schema_version': 1, 'payload': raw}
        original = model_cache.read_model_details(1065, None)
        self.collection.rows['1065:']['payload']['performance']['train']['N'] = 25

        self.assertFalse(model_cache.update_model_details_if_unchanged(1065, None, original, {'modelId': 1065, 'N': 10}, 1))
        self.assertEqual(self.collection.rows['1065:']['payload']['performance']['train']['N'], 25)
        self.assertEqual(self.collection.updates, [])

    def test_concurrent_change_between_raw_reread_and_update_is_not_overwritten(self):
        raw = {'modelId': 1065, 'performance': {'train': {'N': float('nan')}}}
        self.collection.rows['1065:'] = {'key': '1065:', 'schema_version': 1, 'payload': raw}
        original = model_cache.read_model_details(1065, None)
        update_one = self.collection.update_one

        def concurrent_update(*args, **kwargs):
            self.collection.rows['1065:']['payload']['performance']['train']['N'] = 25
            return update_one(*args, **kwargs)

        with patch.object(self.collection, 'update_one', side_effect=concurrent_update):
            self.assertFalse(model_cache.update_model_details_if_unchanged(1065, None, original, {'modelId': 1065, 'N': 10}, 1))
        self.assertEqual(self.collection.rows['1065:']['payload']['performance']['train']['N'], 25)


class PredictionEnrichmentStorageTests(unittest.TestCase):
    def setUp(self):
        self.collection = FakeCollection()
        for current in (
            patch.object(mongo_cache, '_ensure_init'),
            patch.object(mongo_cache, 'predictor_models_cache', self.collection),
            patch.object(mongo_cache, 'in_memory_cache', {}),
            patch('pymongo.UpdateOne', FakeUpdateOne),
        ):
            current.start()
            self.addCleanup(current.stop)

    @staticmethod
    def report():
        return {'modelResults': {'predictionValueUnitsModel': 0}, 'neighborResultsTraining': {'MAE': 0, 'neighbors': []}}

    def test_only_concrete_unchanged_records_are_updated(self):
        original = self.report()
        enriched = copy.deepcopy(original)
        enriched['neighborResultsTraining']['BA'] = 0
        newer = copy.deepcopy(original)
        newer['newer'] = True
        self.collection.rows = {
            'first-1065': {'key': 'first-1065', 'prediction': copy.deepcopy(original)},
            'second-1065': {'key': 'second-1065', 'prediction': newer},
        }

        count = mongo_cache.enrich_cached_predictions([
            ('first-1065', original, enriched),
            ('second-1065', original, enriched),
            ('removed-1065', original, enriched),
            ('first*-1065', original, enriched),
        ])

        self.assertEqual(count, 1)
        self.assertEqual(self.collection.rows['first-1065']['prediction'], enriched)
        self.assertEqual(self.collection.rows['second-1065']['prediction'], newer)
        self.assertNotIn('removed-1065', self.collection.rows)
        self.assertNotIn('first*-1065', self.collection.rows)
        self.assertEqual(len(self.collection.updates), 3)
        self.assertTrue(all(not update[2] for update in self.collection.updates))
        self.assertNotIn('BA', original['neighborResultsTraining'])

    def test_json_string_source_is_used_verbatim_for_compare_and_set(self):
        original = json.dumps(self.report())
        enriched = json.loads(original)
        enriched['neighborResultsTraining']['BA'] = 1
        self.collection.rows['key-1065'] = {'key': 'key-1065', 'prediction': original}

        self.assertEqual(mongo_cache.enrich_cached_predictions([('key-1065', original, enriched)]), 1)
        self.assertEqual(self.collection.updates[0][0]['prediction'], original)
        self.assertEqual(self.collection.rows['key-1065']['prediction'], enriched)

    def test_nonfinite_prediction_metadata_uses_raw_source_for_compare_and_set(self):
        for missing_value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(missing_value=missing_value):
                original = self.report()
                original['neighborResultsTraining']['BA'] = missing_value
                enriched = copy.deepcopy(original)
                enriched['neighborResultsTraining']['BA'] = 0
                self.collection.rows['key-1065'] = {'key': 'key-1065', 'prediction': copy.deepcopy(original)}

                self.assertEqual(mongo_cache.enrich_cached_predictions([('key-1065', original, enriched)]), 1)

                expected = self.collection.updates[-1][0]['prediction']['neighborResultsTraining']['BA']
                self.assertIsNotNone(expected)
                self.assertTrue(math.isnan(expected) if math.isnan(missing_value) else expected == missing_value)
                self.assertEqual(self.collection.rows['key-1065']['prediction']['neighborResultsTraining']['BA'], 0)

    def test_unchanged_and_error_reports_are_not_written(self):
        original = self.report()
        with patch.object(self.collection, 'bulk_write') as write:
            self.assertEqual(mongo_cache.enrich_cached_predictions([('key', original, copy.deepcopy(original))]), 0)
            broken = copy.deepcopy(original)
            broken['modelResults']['predictionValueUnitsModel'] = None
            self.assertEqual(mongo_cache.enrich_cached_predictions([('key', original, broken)]), 0)
        write.assert_not_called()

    def test_in_memory_compare_and_set_never_creates_missing_records(self):
        original = self.report()
        enriched = copy.deepcopy(original)
        enriched['neighborResultsTraining']['BA'] = 1
        newer = dict(original, newer=True)
        mongo_cache.predictor_models_cache = None
        mongo_cache.in_memory_cache = {'first': copy.deepcopy(original), 'second': newer}

        self.assertEqual(mongo_cache.enrich_cached_predictions([
            ('first', original, enriched), ('second', original, enriched), ('missing', original, enriched),
        ]), 1)
        self.assertEqual(mongo_cache.in_memory_cache, {'first': enriched, 'second': newer})

    def test_mongo_write_failure_keeps_response_and_sanitizes_log(self):
        original = self.report()
        enriched = dict(original, extra='metadata')
        self.collection.bulk_write = Mock(side_effect=mongo_cache.PyMongoError('private password'))
        mongo_cache.in_memory_cache = {'key': copy.deepcopy(original)}
        with self.assertLogs(level='WARNING') as logs:
            self.assertEqual(mongo_cache.enrich_cached_predictions([('key', original, enriched)]), 1)
        self.assertEqual(mongo_cache.in_memory_cache['key'], enriched)
        self.assertNotIn('private password', '\n'.join(logs.output))

    def test_wildcard_memory_hit_includes_concrete_key_for_enrichment(self):
        mongo_cache.predictor_models_cache = None
        mongo_cache.in_memory_cache = {'INCHI-1065': self.report()}
        result = mongo_cache.get_cached_predictions(['INCHI*-1065'])
        self.assertEqual(result['INCHI*-1065'], result['INCHI-1065'])
        self.assertEqual(set(result), {'INCHI*-1065', 'INCHI-1065'})


if __name__ == '__main__':
    unittest.main()
