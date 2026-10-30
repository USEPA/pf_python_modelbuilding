import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scripts import migrate_project_data_to_mongo as migration
from db.project_data_store import ProjectDataImporter, MongoProjectRepository, PREFIX, table_collection_name
try:
    from tests.test_project_data_store import FakeDatabase
except ModuleNotFoundError:
    from test_project_data_store import FakeDatabase


class FakeSourceCursor:
    def __init__(self, connection, name=None):
        self.connection = connection
        self.name = name
        self.closed = False
        self.results = []

    def execute(self, query, params=None):
        self.connection.queries.append((self.name, query, params))
        if "pg_export_snapshot" in query:
            self.results = [("snapshot-1", "qsar", "16.0")]
        elif "FROM pg_catalog.pg_class c" in query:
            self.results = [("qsar_datasets", "datasets", 2, 4096),
                ("qsar_models", "qsar_predicted_neighbors", 10, 100000),
                ("qsar_models", "qsar_predicted_ad_estimates", 10, 100000),
                ("qsar_models", "prediction_reports", 55600000, 1517734592512),
                ("qsar_models", "predictions_dashboard", 91700000, 26384236544),
                *self.connection.extra_inventory]
        elif "information_schema.columns" in query:
            self.results = [("id",), ("canon_qsar_smiles",)] if params[1] == "data_points" else [("id",), ("name",)]
        elif "pg_catalog.pg_database" in query:
            self.results = [("en_US.utf8", "en_US.utf8", "default", "d", True, None)]
        elif query.startswith("SELECT DISTINCT canon_qsar_smiles"):
            self.results = [("C",), ("[C]",), ("C#C",), (None,)]
        elif query.startswith("SELECT *"):
            self.results = [(1, "C#C"), (2, "C")] if '"data_points"' in query else [(1, "dataset-one"), (2, "dataset-two")]
        else:
            raise AssertionError("Unexpected source query")

    def fetchone(self):
        return self.results[0]

    def fetchall(self):
        return self.results

    def fetchmany(self, size):
        self.connection.fetch_sizes.append(size)
        result, self.results = self.results[:size], self.results[size:]
        return result

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class FakeSource:
    def __init__(self):
        self.session = None
        self.queries = []
        self.fetch_sizes = []
        self.extra_inventory = []
        self.rolled_back = False
        self.closed = False

    def set_session(self, **kwargs):
        self.session = kwargs

    def cursor(self, name=None):
        return FakeSourceCursor(self, name)

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


class ProjectMigrationTests(unittest.TestCase):
    def setUp(self):
        self.database = FakeDatabase()
        self.source = FakeSource()

    def run_main(self, arguments):
        output = io.StringIO()
        with patch.object(migration, "connect_source", return_value=self.source), patch.object(migration, "ProjectDataImporter", side_effect=lambda: ProjectDataImporter(database=self.database)), redirect_stdout(output):
            result = migration.main(arguments)
        return result, output.getvalue()

    def test_default_is_inventory_only_without_constructing_mongo(self):
        with patch.object(migration, "connect_source", return_value=self.source), patch.object(migration, "ProjectDataImporter") as importer, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(migration.main([]), 0)
        importer.assert_not_called()
        self.assertIn('"mode": "dry-run"', output.getvalue())
        self.assertTrue(self.source.rolled_back)
        self.assertTrue(self.source.closed)
        self.assertEqual(self.source.session, {"isolation_level": "REPEATABLE READ", "readonly": True, "autocommit": False})

    def test_stream_source_uses_named_cursor_and_original_columns(self):
        rows = list(migration.iter_source_rows(self.source, "qsar_datasets.datasets", batch_size=1))
        self.assertEqual(rows, [{"id": 1, "name": "dataset-one"}, {"id": 2, "name": "dataset-two"}])
        named = [(name, query) for name, query, _params in self.source.queries if name]
        self.assertEqual(len(named), 1)
        self.assertIn('ORDER BY "id", ctid', named[0][1])

    def test_source_inventory_is_scoped_and_excludes_unused_derived(self):
        result = migration.source_inventory(self.source)
        self.assertEqual([entry["table"] for entry in result], ["qsar_datasets.datasets"])
        self.assertEqual(set(self.source.queries[0][2][0]), {"qsar_models", "qsar_datasets", "qsar_descriptors", "exp_prop"})
        with self.assertRaises(ValueError):
            list(migration.iter_source_rows(self.source, "public.credentials"))

    def test_binary_tables_fetch_one_row_even_with_large_requested_batch(self):
        list(migration.iter_source_rows(self.source, "qsar_models.model_bytes", batch_size=500))
        self.assertTrue(self.source.fetch_sizes)
        self.assertEqual(set(self.source.fetch_sizes), {1})

    def test_unknown_future_table_is_reported_in_dry_run_and_blocks_writes(self):
        self.source.extra_inventory = [("qsar_models", "future_huge_cache", 1000000, 2 * 10**12)]
        with self.assertRaises(ValueError):
            migration.source_inventory(self.source)
        result, output = self.run_main([])
        self.assertEqual(result, 0)
        self.assertIn('"unknown_tables": [{"bytes": 2000000000000', output)
        result, output = self.run_main(["--write", "--version", "blocked"])
        self.assertEqual(result, 1)
        self.assertIn('"event": "unknown_tables"', output)
        self.assertIsNone(self.database[PREFIX + "imports"].find_one({"_id": "blocked"}))

    def test_table_progress_reports_processed_row_counts(self):
        with patch.object(migration, "PROGRESS_ROWS", 1):
            result, output = self.run_main(["--write", "--version", "observable"])
        self.assertEqual(result, 0)
        self.assertEqual(output.count('"event": "table_progress"'), 2)
        self.assertIn('"rows": 2', output)
        imported = next(json.loads(line) for line in output.splitlines() if json.loads(line)["event"] == "table_imported")
        self.assertGreaterEqual(imported["source_read_seconds"], 0)
        self.assertGreaterEqual(imported["target_and_encoding_seconds"], 0)
        self.assertGreaterEqual(imported["elapsed_seconds"], imported["source_read_seconds"])

    def test_verify_progress_is_optional_and_reports_table_hash_and_count(self):
        self.assertEqual(self.run_main(["--write", "--version", "observable-verify"])[0], 0)
        result, output = self.run_main(["--verify", "--progress", "--version", "observable-verify"])
        self.assertEqual(result, 0)
        events = [json.loads(line) for line in output.splitlines()]
        self.assertEqual([event["event"] for event in events], ["verify_table_start", "verify_table_verified", "verified"])
        self.assertEqual(events[0]["expected_rows"], 2)
        self.assertEqual(events[1]["rows"], 2)
        self.assertEqual(len(events[1]["sha256"]), 64)

    def test_future_cli_captures_collation_in_same_snapshot_before_raw_tables(self):
        self.source.extra_inventory = [("qsar_datasets", "data_points", 2, 4096)]
        result, output = self.run_main(["--write", "--verify", "--activate", "--version", "with-source-order"])
        self.assertEqual(result, 0, output)
        manifest = self.database[PREFIX + "imports"].find_one({"_id": "with-source-order"})
        self.assertEqual(manifest["canonical_order"]["count"], 4)
        self.assertEqual(manifest["canonical_order"]["collation"]["database_collate"], "en_US.utf8")
        queries = [query for _name, query, _params in self.source.queries]
        canonical_position = next(i for i, query in enumerate(queries) if query.startswith("SELECT DISTINCT canon_qsar_smiles"))
        first_raw_position = next(i for i, query in enumerate(queries) if query.startswith("SELECT *"))
        self.assertLess(canonical_position, first_raw_position)
        repository = MongoProjectRepository(database=self.database)
        self.assertEqual([row["canon_qsar_smiles"] for row in repository.sort_canonical_rows(repository.rows("qsar_datasets.data_points"))], ["C", "C#C"])

    def test_write_does_not_activate_without_explicit_steps(self):
        result, output = self.run_main(["--write", "--version", "staged"])
        self.assertEqual(result, 0, output)
        manifest = self.database[PREFIX + "imports"].find_one({"_id": "staged"})
        self.assertEqual(manifest["state"], "importing")
        self.assertEqual(manifest["tables"][0]["count"], 2)
        self.assertEqual(manifest["source"]["snapshot"], "snapshot-1")
        self.assertIsNone(self.database[PREFIX + "active"].find_one({"_id": "active"}))
        self.assertTrue(all(query.lstrip().upper().startswith("SELECT") for _name, query, _params in self.source.queries))

    def test_staged_verify_activate_can_run_separately_without_source_access(self):
        self.assertEqual(self.run_main(["--write", "--version", "complete"])[0], 0)
        with patch.object(migration, "connect_source", side_effect=AssertionError("source must not reconnect")), patch.object(migration, "ProjectDataImporter", side_effect=lambda: ProjectDataImporter(database=self.database)), redirect_stdout(io.StringIO()):
            self.assertEqual(migration.main(["--verify", "--version", "complete"]), 0)
            self.assertEqual(migration.main(["--activate", "--version", "complete"]), 0)
        self.assertEqual(MongoProjectRepository(database=self.database).rows("qsar_datasets.datasets")[0]["name"], "dataset-one")

    def test_interrupted_stage_restart_requires_new_version(self):
        self.assertEqual(self.run_main(["--write", "--version", "same"])[0], 0)
        result, output = self.run_main(["--write", "--version", "same"])
        self.assertEqual(result, 1)
        self.assertIn("ProjectDataUnavailableError", output)
        self.assertEqual(len(self.database[table_collection_name("qsar_datasets.datasets")].documents), 2)

    def test_hash_failure_cannot_activate_and_diagnostic_hides_driver_details(self):
        self.assertEqual(self.run_main(["--write", "--version", "broken"])[0], 0)
        self.database[table_collection_name("qsar_datasets.datasets")].documents[0]["row"]["name"] = "altered"
        result, output = self.run_main(["--verify", "--activate", "--version", "broken"])
        self.assertEqual(result, 1)
        self.assertIsNone(self.database[PREFIX + "active"].find_one({"_id": "active"}))
        with patch.object(migration, "connect_source", side_effect=RuntimeError("secret-driver-detail")), redirect_stdout(io.StringIO()) as captured:
            self.assertEqual(migration.main([]), 1)
        self.assertNotIn("secret-driver-detail", captured.getvalue())

    def test_unsafe_flag_combinations_are_rejected_before_connecting(self):
        for arguments in (["--activate"], ["--verify"], ["--write", "--activate"], ["--batch-size", "0"]):
            with self.subTest(arguments=arguments), patch.object(migration, "connect_source") as connect, redirect_stdout(io.StringIO()), patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit):
                    migration.main(arguments)
                connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
