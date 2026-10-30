import copy
import math
import struct
import unittest
import uuid
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from db import project_data_store as store


def _nested(document, name):
    for part in name.split("."):
        if not isinstance(document, dict) or part not in document:
            return None
        document = document[part]
    return document


def _matches(document, query):
    for key, expected in query.items():
        if key == "$and":
            if not all(_matches(document, item) for item in expected):
                return False
            continue
        if key == "$or":
            if not any(_matches(document, item) for item in expected):
                return False
            continue
        actual = _nested(document, key)
        if isinstance(expected, dict) and any(item.startswith("$") for item in expected):
            for operator, value in expected.items():
                if operator == "$in" and actual not in value:
                    return False
                if operator == "$ne" and actual == value:
                    return False
                if operator == "$gte" and actual < value:
                    return False
        elif actual != expected:
            return False
    return True


class FakeCursor:
    def __init__(self, rows):
        self.documents = copy.deepcopy(list(rows))

    def sort(self, fields):
        for key, direction in reversed(fields):
            self.documents.sort(key=lambda item: (_nested(item, key) is None, _nested(item, key)), reverse=direction == -1)
        return self

    def batch_size(self, _count):
        return self

    def close(self):
        pass

    def __iter__(self):
        return iter(self.documents)


class FakeCollection:
    def __init__(self):
        self.documents = []
        self.indexes = []

    def create_index(self, keys, **kwargs):
        self.indexes.append((keys, kwargs))

    def find(self, query):
        return FakeCursor(row for row in self.documents if _matches(row, query))

    def find_one(self, query):
        return next(iter(self.find(query)), None)

    def insert_one(self, document):
        if "_id" in document and self.find_one({"_id": document["_id"]}):
            raise ValueError("duplicate key")
        self.documents.append(copy.deepcopy(document))

    def insert_many(self, documents, **_kwargs):
        self.documents.extend(copy.deepcopy(documents))

    def replace_one(self, query, document, upsert=False):
        for index, old in enumerate(self.documents):
            if _matches(old, query):
                self.documents[index] = copy.deepcopy(document)
                return SimpleNamespace(matched_count=1)
        if upsert:
            self.documents.append(copy.deepcopy(document))
        return SimpleNamespace(matched_count=0)


class FakeDatabase(dict):
    def __missing__(self, key):
        value = self[key] = FakeCollection()
        return value


class CodecTests(unittest.TestCase):
    def test_lossless_values_and_nested_json(self):
        values = {
            "decimal": Decimal("123456789012345678901234567890.123456789"),
            "datetime": datetime(2026, 10, 30, 12, 34, 56, 123456, timezone(timedelta(hours=5, minutes=30)), fold=1),
            "date": date(2026, 10, 30),
            "time": time(12, 34, 56, 987654, fold=1),
            "interval": timedelta(days=-20, seconds=123, microseconds=987654),
            "uuid": uuid.uuid4(), "integer": 2**100,
            "bytes": b"\x00\xff", "bytearray": bytearray(b"abc"), "memoryview": memoryview(b"xyz"),
            "nested": [{store.TYPE_KEY: "datetime", "value": "literal JSON", "nested": {"a.b": "$string"}}, None, [True, -0.0]],
            "tuple": (Decimal("1.20"), 2),
        }
        encoded = store.encode_value(values)
        decoded = store.decode_value(encoded)
        self.assertEqual(decoded, values)
        for key in values:
            self.assertIs(type(decoded[key]), type(values[key]))
        self.assertEqual(decoded["datetime"].microsecond, 123456)
        self.assertEqual(decoded["datetime"].fold, 1)
        self.assertEqual(decoded["time"].fold, 1)
        self.assertIsInstance(encoded["datetime"], dict)

    def test_nonfinite_values_and_canonical_hashes(self):
        values = [float("nan"), float("inf"), -float("inf"), Decimal("NaN"), Decimal("-Infinity")]
        decoded = store.decode_value(store.encode_value(values))
        self.assertTrue(math.isnan(decoded[0]))
        self.assertEqual(decoded[1:3], values[1:3])
        self.assertEqual(str(decoded[3]), "NaN")
        self.assertEqual(decoded[4], values[4])
        self.assertEqual(store.canonical_row_bytes({"a": 1, "b": 2}), store.canonical_row_bytes({"b": 2, "a": 1}))
        nan = struct.unpack("!d", bytes.fromhex("fff8000000000001"))[0]
        self.assertEqual(struct.pack("!d", store.decode_value(store.encode_value(nan))).hex(), "fff8000000000001")

    def test_unknown_types_fail_instead_of_becoming_strings(self):
        with self.assertRaises(TypeError):
            store.encode_value(object())

    def test_nested_json_unsafe_mongo_keys_are_tagged_and_restored(self):
        original = {"json": {"$query": {"a.b": 1}, "ordinary": [{"c.d": 2}]}}
        encoded = store.encode_value(original)
        self.assertEqual(encoded["json"][store.TYPE_KEY], "mapping")
        self.assertEqual(store.decode_value(encoded), original)


class ProjectDataStoreTests(unittest.TestCase):
    table = "qsar_datasets.datasets"

    def setUp(self):
        self.database = FakeDatabase()
        self.writer = store.ProjectDataImporter(database=self.database)

    def import_version(self, version="first", rows=None, activate=True):
        self.writer.start(version, {"snapshot": "test-read-only"}, [self.table])
        self.writer.write_table(self.table, rows if rows is not None else [{"id": 2, "name": "second"}, {"id": 1, "name": "first"}], batch_size=1)
        self.writer.verify()
        if activate:
            self.writer.activate()
        return store.MongoProjectRepository(database=self.database, version=version)

    def test_fresh_import_needs_verification_and_activation(self):
        self.writer.start("first", {}, [self.table])
        self.writer.write_table(self.table, [{"id": 1}])
        with self.assertRaises(store.ProjectDataUnavailableError):
            store.MongoProjectRepository(database=self.database, version="first")
        with self.assertRaises(store.ProjectDataUnavailableError):
            self.writer.activate()
        self.writer.verify()
        with self.assertRaises(store.ProjectDataUnavailableError):
            store.MongoProjectRepository(database=self.database)
        self.writer.activate()
        self.assertEqual(store.MongoProjectRepository(database=self.database).version, "first")

    def test_original_rows_filters_sort_and_indexes(self):
        repository = self.import_version()
        self.assertEqual([row["id"] for row in repository.rows(self.table)], [2, 1])
        self.assertEqual([row["id"] for row in repository.rows(self.table, {"id": {"$in": [1, 2]}}, sort=[("id", 1)])], [1, 2])
        self.assertEqual(repository.one(self.table, {"name": "first"}), {"id": 1, "name": "first"})
        self.assertIsNone(repository.one(self.table, {"id": 99}))
        indexes = self.database[store.table_collection_name(self.table)].indexes
        self.assertIn(([('version', 1), ('row.id', 1)], {}), indexes)

    def test_readers_pin_their_version_during_activation(self):
        pinned = self.import_version()
        self.import_version("second", [{"id": 3, "name": "third"}])
        self.assertEqual(pinned.version, "first")
        self.assertEqual(len(pinned.rows(self.table)), 2)
        self.assertEqual(store.MongoProjectRepository(database=self.database).one(self.table)["id"], 3)

    def test_empty_environment_version_uses_active_import(self):
        self.import_version()
        with patch.dict("os.environ", {"PREDICTOR_DATA_VERSION": ""}):
            self.assertEqual(store.MongoProjectRepository(database=self.database).version, "first")

    def test_safe_restart_cannot_reuse_existing_version(self):
        self.writer.start("partial", {}, [self.table])
        with self.assertRaises(store.ProjectDataUnavailableError):
            self.writer.start("partial", {}, [self.table])
        with self.assertRaises(store.ProjectDataUnavailableError):
            self.writer.verify()

    def test_incomplete_table_cannot_be_rewritten_into_mixed_snapshot(self):
        self.writer.start("partial", {}, [self.table])
        def failing_rows():
            yield {"id": 1}
            raise RuntimeError("source disconnected")
        with self.assertRaises(RuntimeError):
            self.writer.write_table(self.table, failing_rows(), batch_size=1)
        with self.assertRaises(store.ProjectDataUnavailableError):
            self.writer.write_table(self.table, [{"id": 2}])

    def test_verification_detects_corruption_and_keeps_previous_active(self):
        self.import_version()
        self.writer.start("corrupt", {}, [self.table])
        self.writer.write_table(self.table, [{"id": 3}])
        documents = self.database[store.table_collection_name(self.table)].documents
        documents[-1]["row"]["id"] = 4
        with self.assertRaises(store.ProjectDataUnavailableError):
            self.writer.verify()
        with self.assertRaises(store.ProjectDataUnavailableError):
            self.writer.activate()
        self.assertEqual(store.MongoProjectRepository(database=self.database).version, "first")

    def test_failed_reverification_invalidates_known_corrupt_version(self):
        self.import_version()
        self.database[store.table_collection_name(self.table)].documents[0]["row"]["id"] = 99
        with self.assertRaises(store.ProjectDataIntegrityError):
            self.writer.verify()
        manifest = self.writer.manifest()
        self.assertEqual(manifest["state"], "invalid")
        self.assertIn("invalidated_at", manifest)
        with self.assertRaises(store.ProjectDataUnavailableError):
            self.writer.activate()
        with self.assertRaises(store.ProjectDataUnavailableError):
            store.MongoProjectRepository(database=self.database, version="first")

    def test_transient_reverification_failure_preserves_verified_version(self):
        self.import_version()
        collection = self.database[store.table_collection_name(self.table)]
        with patch.object(collection, "find", side_effect=store.PyMongoError("temporary timeout")):
            with self.assertRaises(store.PyMongoError):
                self.writer.verify()
        self.assertEqual(self.writer.manifest()["state"], "verified")
        self.writer.activate()

    def test_unknown_codec_and_missing_ordinal_are_confirmed_integrity_errors(self):
        for corrupt in (lambda document: document["row"].update(id={store.TYPE_KEY: "unknown"}),
                        lambda document: document.pop("ordinal")):
            with self.subTest(corrupt=corrupt):
                self.database = FakeDatabase()
                self.writer = store.ProjectDataImporter(database=self.database)
                self.import_version()
                corrupt(self.database[store.table_collection_name(self.table)].documents[0])
                with self.assertRaises(store.ProjectDataIntegrityError):
                    self.writer.verify()
                self.assertEqual(self.writer.manifest()["state"], "invalid")

    def test_corrupt_blob_invalidates_verified_version(self):
        with patch.object(store, "VALUE_LIMIT_BYTES", 50), patch.object(store, "CHUNK_SIZE_BYTES", 64):
            self.import_version(rows=[{"id": 1, "data": b"large" * 100}])
        self.database[store.PREFIX + "blobs"].documents[0]["data"] = b"corrupt"
        with self.assertRaises(store.ProjectDataIntegrityError):
            self.writer.verify()
        self.assertEqual(self.writer.manifest()["state"], "invalid")

    def test_large_values_chunk_and_round_trip_then_detect_corrupt_chunk(self):
        with patch.object(store, "VALUE_LIMIT_BYTES", 50), patch.object(store, "CHUNK_SIZE_BYTES", 64):
            row = {"id": 1, "payload": b"\x00\xff" * 150, "nested": {"records": list(range(100))}}
            repository = self.import_version(rows=[row])
        self.assertEqual(repository.one(self.table), row)
        document = self.database[store.table_collection_name(self.table)].documents[0]
        self.assertEqual(document["row"]["payload"][store.TYPE_KEY], "blob")
        blobs = self.database[store.PREFIX + "blobs"].documents
        self.assertGreater(len(blobs), 1)
        blobs[0]["data"] = b"corrupt"
        with self.assertRaises(store.ProjectDataUnavailableError):
            repository.rows(self.table)

    def test_missing_rows_or_ordinals_fail_verification(self):
        self.writer.start("partial", {}, [self.table])
        self.writer.write_table(self.table, [{"id": 1}, {"id": 2}])
        self.database[store.table_collection_name(self.table)].documents.pop(0)
        with self.assertRaises(store.ProjectDataUnavailableError):
            self.writer.verify()

    def test_missing_table_and_out_of_scope_table_fail_explicitly(self):
        repository = self.import_version()
        with self.assertRaises(store.ProjectDataUnavailableError):
            repository.rows("exp_prop.property_values")
        for table in ("public.users", "qsar_models.qsar_predicted_neighbors", "qsar_models.prediction_reports", "qsar_models.predictions_dashboard", "qsar_models.future_huge_cache", "qsar_models.models;DROP", "otherdb.qsar_models.models"):
            with self.assertRaises(ValueError):
                repository.rows(table)

    def test_empty_table_can_be_verified(self):
        repository = self.import_version(rows=[])
        self.assertEqual(repository.rows(self.table), [])

    def test_unknown_backend_and_explicit_sql_mode(self):
        self.assertIsNone(store.get_project_repository("postgres"))
        with self.assertRaises(ValueError):
            store.get_project_repository("unknown")
        self.assertTrue(store.is_mongo_repository(self.import_version()))
        self.assertFalse(store.is_mongo_repository(None))

    def test_driver_failures_are_safe_unavailable_errors(self):
        repository = self.import_version()
        collection = self.database[store.table_collection_name(self.table)]
        with patch.object(collection, "find", side_effect=store.PyMongoError("private-driver-detail")):
            with self.assertRaises(store.ProjectDataUnavailableError) as caught:
                repository.one(self.table)
        self.assertNotIn("private-driver-detail", str(caught.exception))
        with patch.object(self.database[store.PREFIX + "imports"], "find_one", side_effect=store.PyMongoError("private-driver-detail")):
            with self.assertRaises(store.ProjectDataUnavailableError):
                store.MongoProjectRepository(database=self.database, version="first")


class CanonicalOrderTests(unittest.TestCase):
    table = "qsar_datasets.data_points"

    def setUp(self):
        self.database = FakeDatabase()
        self.writer = store.ProjectDataImporter(database=self.database)
        self.source = {"snapshot": "snapshot-1", "database": "qsar", "host": "source", "port": 5432}
        self.writer.start("ordered", self.source, [self.table])
        self.values = ["C", "[C]", "C#C", "C(=O)O", None]

    def capture(self):
        return self.writer.write_canonical_order("ordered", self.values, self.source, {"database_collate": "en_US.utf8"}, batch_size=2)

    def test_mapping_does_not_modify_live_raw_manifest_and_attaches_after_staging(self):
        before = self.writer.manifest()
        reference = self.capture()
        self.assertEqual(self.writer.manifest(), before)
        self.assertEqual(reference["count"], 5)
        with self.assertRaises(store.ProjectDataUnavailableError):
            self.writer.attach_canonical_order()
        self.writer.write_table(self.table, [{"id": 1, "canon_qsar_smiles": "C"}])
        with self.assertRaises(store.ProjectDataUnavailableError):
            self.writer.verify()
        self.writer.attach_canonical_order()
        self.writer.verify()
        self.writer.activate()

    def test_native_sort_uses_source_punctuation_order_stable_ties_and_null_last(self):
        self.capture()
        self.writer.attach_canonical_order(allow_pending=True)
        self.writer.write_table(self.table, [])
        self.writer.verify()
        repository = store.MongoProjectRepository(database=self.database, version="ordered")
        rows = [{"id": i, "canon_qsar_smiles": value} for i, value in enumerate([None, "C#C", "C", "C(=O)O", "[C]", "C"])]
        result = repository.sort_canonical_rows(rows)
        self.assertEqual([row["canon_qsar_smiles"] for row in result], ["C", "C", "[C]", "C#C", "C(=O)O", None])
        self.assertEqual([row["id"] for row in result[:2]], [2, 5])
        self.assertIs(result[0], rows[2])
        self.assertEqual(rows[0]["canon_qsar_smiles"], None)
        with self.assertRaises(store.ProjectDataIntegrityError):
            repository.sort_canonical_rows([{"canon_qsar_smiles": "unknown"}])

    def test_source_snapshot_binding_and_rank_integrity_are_required(self):
        with self.assertRaises(store.ProjectDataIntegrityError):
            self.writer.write_canonical_order("ordered", self.values, {**self.source, "snapshot": "other"}, {})
        reference = self.capture()
        self.writer.attach_canonical_order(allow_pending=True)
        self.writer.write_table(self.table, [])
        self.writer.verify()
        keys = self.database[store.SORT_KEY_COLLECTION].documents
        keys[0]["canon_qsar_smiles"] = "tampered"
        with self.assertRaises(store.ProjectDataIntegrityError):
            self.writer.verify()
        self.assertEqual(self.writer.manifest()["state"], "invalid")

    def test_legacy_fake_import_without_source_snapshot_can_sort_lexically(self):
        database = FakeDatabase()
        writer = store.ProjectDataImporter(database=database)
        writer.start("legacy", {}, [self.table])
        writer.write_table(self.table, [])
        writer.verify()
        repository = store.MongoProjectRepository(database=database, version="legacy")
        self.assertEqual([row["canon_qsar_smiles"] for row in repository.sort_canonical_rows([{"canon_qsar_smiles": "C"}, {"canon_qsar_smiles": "[C]"}])], ["C", "[C]"])


if __name__ == "__main__":
    unittest.main()
