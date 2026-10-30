import copy
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from db import mongo_training_data as data
from models.db_utilities import dataset_utilities_db as du


class FakeRepository:
    _is_project_repository = True
    version = "verified-fixture"

    def __init__(self, tables=None):
        self.tables = copy.deepcopy(tables or {})
        self.calls = []

    def rows(self, table, filters=None, sort=None):
        self.calls.append((table, filters, sort))
        def matches(row):
            return all(row.get(field) in value["$in"] if isinstance(value, dict) and "$in" in value else row.get(field) == value for field, value in (filters or {}).items())
        rows = [copy.deepcopy(row) for row in self.tables.get(table, []) if matches(row)]
        if sort:
            for field, direction in reversed(sort):
                rows.sort(key=lambda row: row[field], reverse=direction < 0)
        return rows

    def one(self, table, filters=None):
        return next(iter(self.rows(table, filters)), None)

    def close(self):
        pass

    def execute(self, *_args, **_kwargs):
        raise AssertionError("Mongo training must not execute SQL")


def fixture(targets=(1.25, 2.5, 3.75)):
    points = [{"id": i + 10, "fk_dataset_id": 1, "canon_qsar_smiles": smiles, "qsar_property_value": target,
               "qsar_dtxcid": f" CID{i} | OTHER", "qsar_exp_prop_property_values_id": f" {100+i} | 900"}
              for i, (smiles, target) in enumerate(zip(("CCC", "C", "CC"), targets))]
    return {
        "qsar_datasets.datasets": [{"id": 1, "name": "primary", "description": "fixture", "fk_unit_id": 1,
                                     "fk_unit_id_contributor": 2, "fk_property_id": 3,
                                     "dsstox_mapping_strategy": json.dumps({"omitSalts": False})},
                                    {"id": 2, "name": "external"}],
        "qsar_datasets.properties": [{"id": 3, "name_ccd": "A property", "description": "A description"}],
        "qsar_datasets.units": [{"id": 1, "abbreviation_ccd": "mol/L"}, {"id": 2, "abbreviation_ccd": "mg/L"}],
        "qsar_datasets.data_points": points,
        "qsar_descriptors.descriptor_sets": [{"id": 4, "name": "descriptors", "descriptor_service": "TEST", "headers_tsv": "z\ta"}],
        "qsar_descriptors.descriptor_values": [{"id": i, "canon_qsar_smiles": point["canon_qsar_smiles"],
                                                  "fk_descriptor_set_id": 4, "values_tsv": f"{i+1}\t{i+10}"}
                                                 for i, point in enumerate(points)],
        "qsar_datasets.splittings": [{"id": 5, "name": "main"}] + [{"id": 10+i, "name": f"RND_REPRESENTATIVE_CV{i}"} for i in range(1, 6)],
        "qsar_datasets.data_points_in_splittings": [{"fk_data_point_id": point["id"], "fk_splitting_id": 5,
                                                       "split_num": 1 if i == 2 else 0} for i, point in enumerate(points)] +
                                                      [{"fk_data_point_id": point["id"], "fk_splitting_id": 10+fold,
                                                        "split_num": int(i == (fold-1) % 3)}
                                                       for fold in range(1, 6) for i, point in enumerate(points)],
        "qsar_models.dsstox_records": [{"id": i, "dtxcid": f"CID{i}", "dtxsid": f"SID{i}", "fk_dsstox_snapshot_id": 4,
                                          "preferred_name": f"chemical {i}", "mol_weight": i+100}
                                         for i in range(3)],
    }


class MongoTrainingReaderTests(unittest.TestCase):
    def test_source_collation_controls_punctuation_order_for_every_ordered_reader(self):
        source_order = ["C(C)C", "C#N", "CC"]
        tables = fixture()
        replacements = dict(zip(("CCC", "C", "CC"), source_order))
        for table in ("qsar_datasets.data_points", "qsar_descriptors.descriptor_values"):
            for row in tables[table]:
                row["canon_qsar_smiles"] = replacements[row["canon_qsar_smiles"]]
        tables["qsar_datasets.data_points"] += [dict(row, id=row["id"]+100, fk_dataset_id=2)
                                                  for row in tables["qsar_datasets.data_points"]]

        class SourceCollatedRepository(FakeRepository):
            def sort_canonical_rows(self, points, field="canon_qsar_smiles"):
                ranks = {value: rank for rank, value in enumerate(source_order)}
                return sorted(points, key=lambda row: (row.get(field) is None, ranks.get(row.get(field), 0)))

        repo = SourceCollatedRepository(tables)
        self.assertNotEqual(source_order, sorted(source_order))
        train, test = du.get_training_prediction_instances(repo, "primary", "descriptors", "main")
        self.assertEqual(train["ID"].tolist(), source_order[:2])
        self.assertEqual(test["ID"].tolist(), source_order[2:])
        train_service, _ = du.get_training_prediction_instances2(repo, "primary", "TEST", "main")
        self.assertEqual(train_service["ID"].tolist(), source_order[:2])
        self.assertEqual(du.get_instances(repo, "primary", "descriptors")["ID"].tolist(), source_order)
        self.assertEqual(du.get_instances_excluding(repo, "primary", "absent", "descriptors")["ID"].tolist(), source_order)
        external = SimpleNamespace(external_dataset_name="external", descriptorSetName="descriptors")
        self.assertEqual(du.get_external_instances(repo, external)["ID"].tolist(), source_order)
        self.assertEqual(du.getDatapointsLookup(repo, "primary")["qsar_smiles"].tolist(), source_order)
        for fold, values in du.get_training_cv_instances(repo, "primary", "descriptors").items():
            selected = (fold-1) % 3
            self.assertEqual(values["train"]["ID"].tolist(), [value for index, value in enumerate(source_order) if index != selected])

    def test_targets_column_order_and_sorted_instances_for_all_target_types(self):
        for targets in ((1.25, 2.5, 3.75), (0, 1, 0), (0, 1, 2)):
            with self.subTest(targets=targets):
                repo = FakeRepository(fixture(targets))
                train, test = du.get_training_prediction_instances(repo, "primary", "descriptors", "main")
                self.assertEqual(list(train.columns), ["ID", "Property", "z", "a"])
                self.assertEqual(train["ID"].tolist(), ["C", "CCC"])
                self.assertEqual(train["Property"].tolist(), [targets[1], targets[0]])
                self.assertEqual(test["ID"].tolist(), ["CC"])
                self.assertEqual(test["Property"].tolist(), [targets[2]])
                self.assertEqual(train["z"].tolist(), [2, 1])

    def test_duplicate_descriptors_and_memberships_preserve_sql_join_multiplicity(self):
        tables = fixture()
        tables["qsar_descriptors.descriptor_values"].append(copy.deepcopy(tables["qsar_descriptors.descriptor_values"][0]))
        tables["qsar_datasets.data_points_in_splittings"].append(copy.deepcopy(tables["qsar_datasets.data_points_in_splittings"][0]))
        train, _ = data.get_training_prediction_instances(FakeRepository(tables), "primary", "descriptors", "main")
        self.assertEqual(train["ID"].tolist(), ["C", "CCC", "CCC", "CCC", "CCC"])

    def test_null_vectors_filtered_for_training_but_not_training_id_join(self):
        tables = fixture()
        tables["qsar_descriptors.descriptor_values"][0]["values_tsv"] = None
        repo = FakeRepository(tables)
        train, _ = du.get_training_prediction_instances(repo, "primary", "descriptors", "main")
        self.assertEqual(train["ID"].tolist(), ["C"])
        ids = du.get_training_ids(repo, "primary", "descriptors", "main")
        self.assertEqual(sorted(ids["fk_data_point_id"]), [10, 11])
        with self.assertRaisesRegex(ValueError, "expected 2, got 0"):
            du.get_instances(repo, "primary", "descriptors")

    def test_strict_vector_width_and_missing_headers_fail_clearly(self):
        tables = fixture()
        tables["qsar_descriptors.descriptor_values"][0]["values_tsv"] = "1\t2\t3"
        with self.assertRaisesRegex(ValueError, "expected 2, got 3"):
            data.get_instances(FakeRepository(tables), "primary", "descriptors")
        with self.assertRaisesRegex(ValueError, "No headers"):
            du.get_descriptor_headers(FakeRepository(tables), "missing")

    def test_all_five_original_cv_memberships_are_loaded(self):
        repo = FakeRepository(fixture())
        folds = du.get_training_cv_instances(repo, "primary", "descriptors")
        self.assertEqual(list(folds), [1, 2, 3, 4, 5])
        for fold, values in folds.items():
            self.assertEqual(len(values["train"]), 2)
            self.assertEqual(values["pred"]["ID"].tolist(), [("CCC", "C", "CC")[(fold-1) % 3]])

    def test_exclusion_uses_dataset_membership_even_without_primary_descriptors(self):
        tables = fixture()
        tables["qsar_datasets.data_points"] += [
            {"id": 20, "fk_dataset_id": 1, "canon_qsar_smiles": "CO", "qsar_property_value": 9},
            {"id": 21, "fk_dataset_id": 2, "canon_qsar_smiles": "CO", "qsar_property_value": 8},
            {"id": 22, "fk_dataset_id": 2, "canon_qsar_smiles": "CN", "qsar_property_value": 7},
        ]
        tables["qsar_descriptors.descriptor_values"] += [
            {"canon_qsar_smiles": "CO", "fk_descriptor_set_id": 4, "values_tsv": "4\t5"},
            {"canon_qsar_smiles": "CN", "fk_descriptor_set_id": 4, "values_tsv": "6\t7"},
        ]
        repo = FakeRepository(tables)
        result = du.get_instances_excluding(repo, datasetName="external", datasetName2="primary", descriptorSetName="descriptors")
        self.assertEqual(result["ID"].tolist(), ["CN"])
        external = du.get_external_instances(repo, SimpleNamespace(external_dataset_name="external", descriptorSetName="descriptors"))
        self.assertEqual(external["ID"].tolist(), ["CN", "CO"])

    def test_primary_cid_and_snapshot_mapping_preserve_left_join_rows(self):
        tables = fixture()
        tables["qsar_models.dsstox_records"] += [
            {"dtxcid": "CID0", "dtxsid": "wrong-snapshot", "fk_dsstox_snapshot_id": 3},
            {"dtxcid": "OTHER", "dtxsid": "secondary-cid", "fk_dsstox_snapshot_id": 4},
        ]
        tables["qsar_datasets.data_points"][2]["qsar_dtxcid"] = None
        result = du.getMappedDatapoints(FakeRepository(tables), "primary")
        self.assertEqual(result["dtxcid"].iloc[:2].tolist(), ["CID0", "CID1"])
        self.assertEqual(result["qsar_exp_prop_property_values_id_first"].tolist(), ["100", "101", "102"])
        self.assertEqual(result["dtxsid"].iloc[:2].tolist(), ["SID0", "SID1"])
        self.assertTrue(pd.isna(result["dtxsid"].iloc[2]))

    def test_metadata_optional_joins_and_lookup(self):
        repo = FakeRepository(fixture())
        metadata = du.get_dataset_details(repo, "primary")
        self.assertEqual(metadata["units_model"], "mol/L")
        self.assertEqual(metadata["units_display"], "mg/L")
        self.assertEqual(metadata["property_name"], "A property")
        self.assertIsNone(du.get_dataset_details(repo, "external")["units_model"])
        self.assertIsNone(du.get_dataset_details(repo, "absent"))
        lookup = du.getDatapointsLookup(repo, "primary")
        self.assertEqual(lookup["fk_data_point_id"].tolist(), [11, 12, 10])
        self.assertEqual(du.get_descriptor_headers(repo, "descriptors"), ["z", "a"])

    def test_descriptor_service_and_empty_split(self):
        repo = FakeRepository(fixture())
        by_name = du.get_training_prediction_instances(repo, "primary", "descriptors", "main")
        by_service = du.get_training_prediction_instances2(repo, "primary", "TEST", "main")
        for left, right in zip(by_name, by_service):
            pd.testing.assert_frame_equal(left, right)
        empty = du.get_training_prediction_instances(repo, "absent", "descriptors", "main")
        self.assertTrue(all(frame.empty for frame in empty))

    def test_derived_model_feature_loads_from_the_same_pinned_repository(self):
        repo = FakeRepository(fixture())
        frame = pd.DataFrame({"ID": ["C", "CC"], "Property": [1.0, 2.0]})
        model = object()
        with (
            patch("model_ws_db_utilities.ModelInitializer.init_model", return_value=model) as initialize,
            patch("model_ws_utilities.call_do_predictions_from_df", return_value=json.dumps([
                {"id": "C", "pred": 0.5}, {"id": "CC", "pred": 1.5},
            ])) as predict,
        ):
            result = du.add_model_prediction_to_df(frame, "1069", "LOGP_Martin", repository=repo)
        initialize.assert_called_once_with("1069", repository=repo)
        self.assertIs(predict.call_args.args[1], model)
        self.assertEqual(result["LOGP_Martin"].tolist(), [0.5, 1.5])
        self.assertEqual(result["LOGP_Martin2"].tolist(), [0.25, 2.25])

    def test_logp_uses_one_repository_for_training_test_external_and_cv(self):
        from models.case_studies import run_model_building_db as workflow
        repo = FakeRepository(fixture())
        frame = pd.DataFrame({"ID": ["C"], "Property": [1.0]})
        folds = {index: {"train": frame, "pred": frame} for index in range(1, 6)}
        with patch.object(du, "add_model_prediction_to_df", side_effect=lambda current, *_args, **_kwargs: current) as feature:
            workflow.add_log_p_martin_columns(frame, frame, True, folds, df_external=frame, repository=repo)
        self.assertEqual(feature.call_count, 13)
        self.assertTrue(all(call.kwargs["repository"] is repo for call in feature.call_args_list))

    def test_standalone_descriptor_helpers_default_to_mongo_and_reuse_injected_version(self):
        repo = FakeRepository(fixture())
        frame = pd.DataFrame({"ID": ["C"], "Property": [1.0]})
        for function, dataset in ((du.getLogKowPredictionsForDataset, "KOC v1 modeling"),
                                  (du.getBcfPredictionsForDataset, "exp_prop_BCF_v1_modeling")):
            with (
                self.subTest(dataset=dataset),
                patch("db.project_data_store.get_project_repository", return_value=repo) as open_repository,
                patch.object(du, "getSession", side_effect=AssertionError("PostgreSQL accessed")),
                patch.object(du, "get_training_prediction_instances", return_value=(frame, frame)) as source,
                patch.object(du, "add_model_prediction_to_df", side_effect=lambda current, *_args, **_kwargs: current) as feature,
            ):
                function()
                open_repository.assert_called_once_with(backend=None)
                source.assert_called_once_with(repo, dataset, "WebTEST-default", "RND_REPRESENTATIVE")
                self.assertTrue(all(call.kwargs["repository"] is repo for call in feature.call_args_list))
                open_repository.reset_mock()
                function(repository=repo)
                open_repository.assert_not_called()

    def test_embedding_evaluation_keeps_the_callers_repository(self):
        from models.case_studies import run_model_building_db as workflow
        tables = fixture()
        tables["qsar_descriptors.descriptor_sets"][0]["name"] = "WebTEST-default"
        tables["qsar_datasets.splittings"][0]["name"] = "RND_REPRESENTATIVE"
        tables["qsar_models.models"] = [{"id": 100, "fk_descriptor_embedding_id": 200}]
        tables["qsar_models.descriptor_embeddings"] = [{"id": 200, "embedding_tsv": "z\ta"}]
        repo = FakeRepository(tables)
        with (
            patch.object(workflow, "getSession", side_effect=AssertionError("Repository version was replaced")),
            patch.object(workflow.ModelBuilder, "build_and_test_model", return_value=(None, None, None, {"RMSE_Test": 0.1}, None)),
        ):
            self.assertEqual(workflow.run_model_embedding_as_knn(100, "primary", repo), ({"RMSE_Test": 0.1}, ["z", "a"]))
            self.assertEqual(workflow.run_model_embedding_as_knn_external(100, "primary", "external", repo), ({"RMSE_Test": 0.1}, ["z", "a"]))

    def test_published_model_embedding_is_loaded_without_a_mirrored_source_row(self):
        from models.case_studies import run_model_building_db as workflow
        repo = FakeRepository(fixture())
        with patch("db.mongo_model_data.load_model", return_value=SimpleNamespace(embedding=["z", "a"])) as load:
            self.assertEqual(workflow.get_embedding_tsv_by_model_id(repo, 9001), "z\ta")
            self.assertEqual(workflow.get_embedding_tsv_by_model_id(repo, 9001, parse=True), ["z", "a"])
        self.assertTrue(all(call.args == (repo, 9001) for call in load.call_args_list))

    def test_complete_native_training_crossvalidation_and_excel_without_postgres(self):
        from models import RunDataset as pipeline
        from models.ModelToExcel import DataQuerier
        tables = fixture()
        tables["qsar_datasets.datasets"][0]["name"] = "synthetic"
        tables["qsar_datasets.datasets"][0]["fk_unit_id_contributor"] = 1
        tables["qsar_datasets.properties"][0]["name_ccd"] = "Synthetic property"
        tables["qsar_descriptors.descriptor_sets"][0]["headers_tsv"] = "MW\tAMW"
        tables["qsar_datasets.splittings"][0]["name"] = "RND_REPRESENTATIVE"
        points, descriptors, memberships, contributors, chemicals, values = [], [], [], [], [], []
        for index in range(18):
            smiles = "C" * (index + 1)
            second = index % 4
            target = 10 + 2 * index + 0.5 * second
            points.append({"id": index, "fk_dataset_id": 1, "canon_qsar_smiles": smiles,
                           "qsar_property_value": target, "qsar_dtxcid": f"CID{index}",
                           "qsar_exp_prop_property_values_id": str(100+index)})
            descriptors.append({"id": index, "canon_qsar_smiles": smiles, "fk_descriptor_set_id": 4,
                                "values_tsv": f"{index}\t{second}"})
            memberships.append({"fk_data_point_id": index, "fk_splitting_id": 5, "split_num": int(index >= 12)})
            if index < 12:
                for fold in range(1, 6):
                    memberships.append({"fk_data_point_id": index, "fk_splitting_id": 10+fold,
                                        "split_num": int(index % 5 == fold-1)})
            contributors.append({"id": index, "fk_data_point_id": index, "exp_prop_property_values_id": 100+index,
                                 "dtxcid": f"CID{index}", "dtxsid": f"SID{index}", "property_value": target})
            chemicals.append({"id": index, "fk_dsstox_snapshot_id": 4, "dtxcid": f"CID{index}",
                              "dtxsid": f"SID{index}", "preferred_name": f"Chemical {index}",
                              "mol_weight": index+20.0, "smiles": smiles, "casrn": f"{index}-00-0"})
            values.append({"id": 100+index, "keep": True, "fk_source_chemical_id": 1,
                           "value_original": str(target), "fk_literature_source_id": 1})
        tables.update({
            "qsar_datasets.data_points": points, "qsar_descriptors.descriptor_values": descriptors,
            "qsar_datasets.data_points_in_splittings": memberships,
            "qsar_datasets.data_point_contributors": contributors, "qsar_models.dsstox_records": chemicals,
            "qsar_datasets.properties_in_categories": [], "qsar_datasets.property_categories": [],
            "exp_prop.property_values": values,
            "exp_prop.source_chemicals": [{"id": 1, "source_chemical_name": "Synthetic source"}],
            "exp_prop.parameters": [{"id": 1, "name": "Temperature", "description": "Measured temperature"}],
            "exp_prop.parameter_values": [{"fk_property_value_id": 100, "fk_parameter_id": 1, "fk_unit_id": 1,
                                             "value_point_estimate": 20.0}],
            "exp_prop.units": [{"id": 1, "abbreviation": "degC"}],
            "exp_prop.literature_sources": [{"id": 1, "citation": "Synthetic source citation"}],
            "exp_prop.public_sources": [],
        })
        repo = FakeRepository(tables)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, {"PROJECT_ROOT": str(Path(__file__).resolve().parents[1])}),
            patch.object(pipeline, "PROJECT_ROOT", folder),
            patch.object(pipeline.rmdb, "PROJECT_ROOT", folder),
            patch.object(pipeline.rmdb, "create_engine", side_effect=AssertionError("PostgreSQL accessed")),
            patch.object(pipeline.StaticHelpers, "getEngine", side_effect=AssertionError("PostgreSQL accessed")),
            patch.object(pipeline.StaticHelpers, "getSession", side_effect=AssertionError("PostgreSQL accessed")),
            patch.object(DataQuerier, "getEngine", side_effect=AssertionError("PostgreSQL accessed")),
            patch.object(DataQuerier, "getSession", side_effect=AssertionError("PostgreSQL accessed")),
            patch.object(pipeline.mtp, "generateHistogram2"),
            patch.object(pipeline.mtp, "generateScatterPlot2"),
        ):
            run = pipeline.RunDataset("synthetic", "reg", embedding=["MW", "AMW"],
                                      descriptor_set_name="descriptors", cross_validate=True, run_AD=False,
                                      fs_previous_embedding=False, repository=repo)
            model = run.run()
            self.assertEqual(model.num_training, 12)
            self.assertEqual(model.num_prediction, 6)
            self.assertEqual(set(model.df_preds_training_cv["cv_fold"]), {1, 2, 3, 4, 5})
            self.assertLess(model.modelStatistics["RMSE_Test"], 1e-9)
            self.assertTrue(Path(run.detailed_summary_path).is_file())
            with zipfile.ZipFile(run.detailed_summary_path) as workbook:
                names = workbook.read("xl/workbook.xml").decode()
                self.assertIn('name="Records"', names)
                self.assertIn('name="Training CV Predictions"', names)
                self.assertIn("Synthetic source citation", workbook.read("xl/sharedStrings.xml").decode())
            no_cv = pipeline.RunDataset("synthetic", "reg", embedding=["MW", "AMW"],
                                        descriptor_set_name="descriptors", cross_validate=False, run_AD=False,
                                        fs_previous_embedding=False, repository=repo, subfolder="without-cv")
            model_without_cv = no_cv.run()
            self.assertIsNone(model_without_cv.df_preds_training_cv)
            self.assertLess(model_without_cv.modelStatistics["RMSE_Test"], 1e-9)
            self.assertTrue(Path(no_cv.detailed_summary_path).is_file())
            for cross_validate in (True, False):
                legacy_model = pipeline.rmdb.run_dataset(
                    "synthetic", "reg", embedding=["MW", "AMW"], descriptor_set_name="descriptors",
                    cross_validate=cross_validate, run_AD=False, fs_previous_embedding=False,
                    repository=repo, subfolder=f"legacy-{cross_validate}",
                )
                self.assertIsNotNone(legacy_model)
                self.assertLess(legacy_model.modelStatistics["RMSE_Test"], 1e-9)
                self.assertTrue(Path(folder, "data", "models", "synthetic", f"legacy-{cross_validate}", "detailed_summary.xlsx").is_file())


if __name__ == "__main__":
    unittest.main()
