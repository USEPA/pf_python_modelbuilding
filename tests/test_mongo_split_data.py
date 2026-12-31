import copy
import io
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from db import mongo_split_data as splits
from db.project_data_store import ProjectDataImporter, MongoProjectRepository, ProjectDataUnavailableError, ProjectDataIntegrityError, table_collection_name
try:
    from tests.test_mongo_model_data import ModelDatabase
except ModuleNotFoundError:
    from test_mongo_model_data import ModelDatabase


def fixture(binary=False, clone_overlap=True):
    database = ModelDatabase()
    rows = {
        "qsar_datasets.datasets": [{"id": 1, "name": "primary"}, {"id": 2, "name": "clone"}],
        "qsar_datasets.data_points": [],
        "qsar_descriptors.descriptor_sets": [{"id": 1, "name": "test", "headers_tsv": "MW\tAMW"}],
        "qsar_descriptors.descriptor_values": [],
        "qsar_datasets.splittings": [{"id": 101, "name": "RND_REPRESENTATIVE"}] + [{"id": 200+i, "name": f"RND_REPRESENTATIVE_CV{i}"} for i in range(1, 6)],
        splits.TABLE: [],
    }
    for index in range(18):
        smiles = "C" * (index+1)
        target = index % 2 if binary else 0.7*index + index % 3
        rows["qsar_datasets.data_points"].append({"id": index+1, "fk_dataset_id": 1, "canon_qsar_smiles": smiles, "qsar_property_value": target})
        rows["qsar_descriptors.descriptor_values"].append({"id": index+1, "fk_descriptor_set_id": 1, "canon_qsar_smiles": smiles, "values_tsv": f"{index+1}\t{index%3+1}"})
        rows[splits.TABLE].append({"id": index+1, "fk_data_point_id": index+1, "fk_splitting_id": 101, "split_num": int(index >= 12)})
        if index < 8:
            clone_smiles = smiles if clone_overlap else "N" + smiles
            rows["qsar_datasets.data_points"].append({"id": index+100, "fk_dataset_id": 2, "canon_qsar_smiles": clone_smiles, "qsar_property_value": target})
            if not clone_overlap:
                rows["qsar_descriptors.descriptor_values"].append({"id": index+100, "fk_descriptor_set_id": 1, "canon_qsar_smiles": clone_smiles, "values_tsv": f"{index+1}\t{index%3+1}"})
    writer = ProjectDataImporter(database=database)
    writer.start("fixture", {}, list(rows))
    for table, records in rows.items():
        writer.write_table(table, records)
    writer.verify()
    return database, writer, MongoProjectRepository(database=database, version="fixture")


class MongoSplitStoreTests(unittest.TestCase):
    def setUp(self):
        self.database, self.writer, self.repo = fixture()

    def publish(self, rows, split_ids=(101,), dataset="primary", repository=None):
        return splits.publish_assignments(repository or self.repo, [{"dataset_name": dataset, "split_ids": split_ids, "rows": rows}], user="fixture")

    def test_publication_preserves_imported_source_and_other_readers_pin_base(self):
        old = self.repo.with_split_revision(None)
        original_manifest = copy.deepcopy(self.writer.manifest())
        original_rows = copy.deepcopy(self.database[table_collection_name(splits.TABLE)].documents)
        revision = self.publish([{"fk_data_point_id": 1, "fk_splitting_id": 101, "split_num": 1}])
        self.assertEqual(self.repo.split_revision, revision)
        self.assertEqual(len(self.repo.rows(splits.TABLE)), 1)
        self.assertEqual(len(old.rows(splits.TABLE)), 18)
        fresh = MongoProjectRepository(database=self.database, version="fixture")
        self.assertEqual(fresh.split_revision, revision)
        self.assertEqual(len(fresh.rows(splits.TABLE)), 1)
        self.assertEqual(self.writer.manifest(), original_manifest)
        self.assertEqual(self.database[table_collection_name(splits.TABLE)].documents, original_rows)
        self.writer.verify()

    def test_cumulative_groups_and_deletion_tombstones_preserve_unselected_groups(self):
        self.publish([{"fk_data_point_id": 1, "fk_splitting_id": 101, "split_num": 0}])
        self.publish([{"fk_data_point_id": 2, "fk_splitting_id": 201, "split_num": 1}], split_ids=[201])
        self.assertEqual(len(self.repo.rows(splits.TABLE)), 2)
        self.assertEqual(splits.delete_assignments(self.repo, "primary", [201]), 1)
        self.assertEqual(self.repo.rows(splits.TABLE), [{"fk_data_point_id": 1, "fk_splitting_id": 101, "split_num": 0}])
        self.assertEqual(len(self.repo.with_split_revision(None).rows(splits.TABLE)), 18)

    def test_concurrent_writer_cannot_discard_newer_revision(self):
        stale = self.repo.with_split_revision(None)
        winner = self.publish([{"fk_data_point_id": 1, "fk_splitting_id": 101, "split_num": 0}])
        with self.assertRaises(ProjectDataUnavailableError):
            self.publish([{"fk_data_point_id": 2, "fk_splitting_id": 101, "split_num": 1}], repository=stale)
        self.assertEqual(self.database[splits.HEADS].find_one({"_id": "fixture"})["revision"], winner)

    def test_foreign_point_unknown_splitting_and_corrupt_generated_rows_are_rejected(self):
        for row in ({"fk_data_point_id": 100, "fk_splitting_id": 101, "split_num": 0},
                    {"fk_data_point_id": 1, "fk_splitting_id": 101, "split_num": 2}):
            with self.assertRaises(ValueError):
                self.publish([row])
        with self.assertRaises(ValueError):
            self.publish([], split_ids=[999])
        self.publish([{"fk_data_point_id": 1, "fk_splitting_id": 101, "split_num": 0}])
        self.database[splits.ROWS].documents[-1]["row"]["split_num"] = 1
        with self.assertRaises(ProjectDataIntegrityError):
            self.repo.rows(splits.TABLE)

    def test_nonowning_base_view_does_not_close_parent_client(self):
        class Client:
            closed = False
            def close(self): self.closed = True
        client = Client()
        owner = MongoProjectRepository(database=self.database, version="fixture", client=client)
        owner.with_split_revision(None).close()
        self.assertFalse(client.closed)
        owner.close()
        self.assertTrue(client.closed)

    def test_filtered_read_prunes_unrelated_dataset_groups(self):
        splits.publish_assignments(self.repo, [
            {"dataset_name": "primary", "split_ids": [101], "rows": [{"fk_data_point_id": 1, "fk_splitting_id": 101, "split_num": 0}]},
            {"dataset_name": "clone", "split_ids": [101], "rows": [{"fk_data_point_id": 100, "fk_splitting_id": 101, "split_num": 1}]}])
        clone = next(row for row in self.database[splits.ROWS].documents if row["dataset_id"] == 2)
        clone["row"]["split_num"] = 0
        self.assertEqual(len(self.repo.rows(splits.TABLE, {"fk_data_point_id": {"$in": [1]}})), 1)
        with self.assertRaises(ProjectDataIntegrityError):
            self.repo.rows(splits.TABLE, {"fk_data_point_id": {"$in": [100]}})


class MongoSplitGeneratorTests(unittest.TestCase):
    def test_real_inner_generation_binary_uses_named_ids_and_visible_revision_without_sql(self):
        from models.db_utilities import splitting_generator_db as generator
        database, writer, repository = fixture(binary=True)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"PROJECT_ROOT": folder}), patch.object(generator, "getSession", side_effect=AssertionError("SQL/session factory used")), redirect_stdout(io.StringIO()):
            result = generator.make_inner_cv_splits("primary", "test", n_inner_splits=3, write_to_db=True, repository=repository)
            self.assertTrue(Path(result["excel_path"]).is_file())
        self.assertEqual(result["fold_to_splitting_id"], [201, 202, 203])
        self.assertEqual(result["n_training_points"], 12)
        self.assertEqual(result["split_revision"], repository.split_revision)
        self.assertEqual(len(repository.rows(splits.TABLE, {"fk_splitting_id": 101})), 18)
        self.assertEqual(len(repository.rows(splits.TABLE, {"fk_splitting_id": {"$in": [201, 202, 203]}})), 36)
        writer.verify()

    def test_real_representative_generation_dry_run_then_atomic_clone_publication(self):
        from models.db_utilities import splitting_generator_db as generator
        database, writer, repository = fixture()
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"PROJECT_ROOT": folder}), patch.object(generator, "getSession", side_effect=AssertionError("SQL/session factory used")), redirect_stdout(io.StringIO()):
            arguments = dict(datasetName="primary", datasetName2="clone", descriptorSetName="test", remove_log_p_descriptors=False, user="fixture", n_outer_splits=3, n_inner_splits=2, n_threads=1, repository=repository)
            dry = generator.make_representative_and_inner_cv_splits(**arguments, write_to_db=False)
            self.assertIsNone(repository.split_revision)
            self.assertIsNone(database[splits.HEADS].find_one({"_id": "fixture"}))
            self.assertEqual(set(dry["outer_assignments"]["fk_splitting_id"]), {101})
            result = generator.make_representative_and_inner_cv_splits(**arguments, write_to_db=True)
            self.assertTrue(Path(result["excel_path_dataset1"]).is_file())
            self.assertTrue(Path(result["excel_path_dataset2"]).is_file())
        revision = database[splits.REVISIONS].find_one({"_id": repository.split_revision})
        self.assertEqual({group["dataset_id"] for group in revision["groups"]}, {1, 2})
        self.assertEqual({group["split_id"] for group in revision["groups"]}, {101, 201, 202})
        self.assertEqual(len(splits.dataset_assignments(repository, "primary", [101])), 18)
        self.assertEqual(len(splits.dataset_assignments(repository, "clone", [101])), 8)
        writer.verify()

    def test_preview_dry_run_and_delete_do_not_modify_source(self):
        from models.db_utilities import splitting_generator_db as generator
        database, writer, repository = fixture()
        before = copy.deepcopy(writer.manifest())
        with redirect_stdout(io.StringIO()), patch.object(generator, "getSession", side_effect=AssertionError("SQL/session factory used")):
            preview = generator.preview_and_delete_splittings_by_dataset("primary", dry_run=True, repository=repository)
            self.assertEqual(preview["total_matching"], 18)
            self.assertIsNone(repository.split_revision)
            deleted = generator.preview_and_delete_splittings_by_dataset("primary", dry_run=False, repository=repository)
        self.assertEqual(deleted["deleted"], 18)
        self.assertEqual(repository.rows(splits.TABLE), [])
        self.assertEqual(writer.manifest(), before)
        self.assertEqual(len(repository.with_split_revision(None).rows(splits.TABLE)), 18)

    def test_standard_create_wrapper_publishes_replacement_without_early_deletion(self):
        from models.db_utilities import splitting_generator_db as generator
        _, _, repository = fixture()
        with patch.object(generator, "preview_and_delete_splittings_by_dataset", side_effect=AssertionError("Must not delete before fitting")), patch.object(generator, "make_representative_and_inner_cv_splits", return_value={"ok": True}) as build:
            self.assertEqual(generator.create_splittings("primary", repository=repository), {"ok": True})
        self.assertIs(build.call_args.kwargs["repository"], repository)
        self.assertTrue(build.call_args.kwargs["replace_all_splittings"])

    def test_owned_repository_is_closed_and_supplied_repository_stays_open(self):
        from models.db_utilities import splitting_generator_db as generator
        _, _, repository = fixture()
        with patch.object(repository, "close") as close, patch.object(generator, "getSession", return_value=repository), patch.object(generator, "make_representative_and_inner_cv_splits", return_value={}):
            generator.create_splittings("primary")
            close.assert_called_once()
            close.reset_mock()
            generator.create_splittings("primary", repository=repository)
            close.assert_not_called()

    def test_cold_training_uses_generated_split_but_imported_model_keeps_base(self):
        from models.RunDataset import RunDataset
        from db.mongo_model_data import load_model
        try:
            from tests.test_mongo_model_data import source_tables
        except ModuleNotFoundError:
            from test_mongo_model_data import source_tables
        database = ModelDatabase()
        writer = ProjectDataImporter(database=database)
        tables = source_tables()
        writer.start("model-fixture", {}, list(tables))
        for table, rows in tables.items():
            writer.write_table(table, rows)
        writer.verify()
        repository = MongoProjectRepository(database=database, version="model-fixture")
        splits.publish_assignments(repository, [{"dataset_name": "primary", "split_ids": [1], "rows": [
            {"fk_data_point_id": 10, "fk_splitting_id": 1, "split_num": 1},
            {"fk_data_point_id": 11, "fk_splitting_id": 1, "split_num": 0}]}])
        cold = MongoProjectRepository(database=database, version="model-fixture")
        with tempfile.TemporaryDirectory() as folder, patch("models.RunDataset.PROJECT_ROOT", folder), redirect_stdout(io.StringIO()):
            run = RunDataset("primary", "reg", embedding=["x"], descriptor_set_name="test-descriptors", splitting_name="main", cross_validate=False, run_AD=False, fs_previous_embedding=False, repository=cold)
            run.query_dataframes()
        self.assertEqual(run.df_training["ID"].tolist(), ["CC"])
        original = load_model(cold, 501)
        self.assertEqual(original.df_training["ID"].tolist(), ["C"])
        self.assertIsNone(original._project_split_revision)
        self.assertEqual(cold.split_revision, repository.split_revision)

    def test_replace_all_with_zero_clone_overlap_tombstones_old_clone_atomically(self):
        from models.db_utilities import splitting_generator_db as generator
        database, writer, repository = fixture(clone_overlap=False)
        splits.publish_assignments(repository, [{"dataset_name": "clone", "split_ids": [101], "rows": [
            {"fk_data_point_id": 100, "fk_splitting_id": 101, "split_num": 0}]}])
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"PROJECT_ROOT": folder}), redirect_stdout(io.StringIO()):
            result = generator.make_representative_and_inner_cv_splits("primary", "clone", "test", False, "fixture", n_outer_splits=3, n_inner_splits=2, n_threads=1, write_to_db=True, repository=repository, replace_all_splittings=True)
        self.assertEqual(splits.dataset_assignments(repository, "clone"), [])
        self.assertEqual(len(splits.dataset_assignments(repository, "primary", [101])), 18)
        self.assertEqual(result["split_revision"], repository.split_revision)
        writer.verify()


if __name__ == "__main__":
    unittest.main()
