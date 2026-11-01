import copy
from datetime import datetime
from decimal import Decimal
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import pandas as pd

from db import mongo_case_study_data as data
from db.project_data_store import PREFIX, ProjectDataUnavailableError
try:
    from tests.test_mongo_model_data import ModelRepository
except ModuleNotFoundError:
    from test_mongo_model_data import ModelRepository


def tables():
    return {
        "qsar_datasets.datasets": [{"id": 1, "name": "primary"}, {"id": 2, "name": "other"}],
        "qsar_datasets.data_points": [{"id": 3, "fk_dataset_id": 1, "canon_qsar_smiles": "CC"},
            {"id": 1, "fk_dataset_id": 1, "canon_qsar_smiles": "C"},
            {"id": 2, "fk_dataset_id": 1, "canon_qsar_smiles": None}],
        "qsar_datasets.splittings": [{"id": 1, "name": "main"}, {"id": 2, "name": "inner"}],
        "qsar_datasets.data_points_in_splittings": [
            {"fk_data_point_id": 1, "fk_splitting_id": 1, "split_num": 0},
            {"fk_data_point_id": 1, "fk_splitting_id": 1, "split_num": 0},
            {"fk_data_point_id": 2, "fk_splitting_id": 1, "split_num": 0},
            {"fk_data_point_id": 3, "fk_splitting_id": 1, "split_num": 1},
            {"fk_data_point_id": 3, "fk_splitting_id": 2, "split_num": 0}],
        "qsar_descriptors.descriptor_sets": [{"id": 4, "name": "test"}],
        "qsar_descriptors.descriptor_values": [
            {"fk_descriptor_set_id": 4, "canon_qsar_smiles": "C", "values_tsv": None},
            {"fk_descriptor_set_id": 4, "canon_qsar_smiles": "C", "values_tsv": "1"},
            {"fk_descriptor_set_id": 4, "canon_qsar_smiles": "CC", "values_tsv": "2"},
            {"fk_descriptor_set_id": 4, "canon_qsar_smiles": None, "values_tsv": "3"}],
        "qsar_models.models": [{"id": 10, "dataset_name": "primary", "fk_method_id": 1, "fk_descriptor_embedding_id": 1, "created_at": datetime(2026, 1, 1)},
            {"id": 11, "dataset_name": "primary", "fk_method_id": 1, "fk_descriptor_embedding_id": 2},
            {"id": 12, "dataset_name": "primary", "fk_method_id": 999, "fk_descriptor_embedding_id": 1},
            {"id": 13, "dataset_name": "other", "fk_method_id": 1, "fk_descriptor_embedding_id": 1}],
        "qsar_models.methods": [{"id": 1, "name": "reg_regressor"}],
        "qsar_models.descriptor_embeddings": [{"id": 1, "embedding_tsv": "x\ty"}, {"id": 2, "embedding_tsv": None}],
        "qsar_models.statistics": [{"id": 1, "name": "RMSE_Test"}, {"id": 2, "name": "RMSE_CV_Training"}, {"id": 3, "name": "BA_Test"}],
        "qsar_models.model_statistics": [{"fk_model_id": 10, "fk_statistic_id": 1, "statistic_value": Decimal("0.2")},
            {"fk_model_id": 10, "fk_statistic_id": 1, "statistic_value": Decimal("0.3")},
            {"fk_model_id": 10, "fk_statistic_id": 2, "statistic_value": None},
            {"fk_model_id": 10, "fk_statistic_id": 3, "statistic_value": Decimal("0.8")}],
    }


class CaseStudyReaderTests(unittest.TestCase):
    def setUp(self):
        self.repo = ModelRepository(tables())

    def test_training_smiles_preserves_membership_duplicates_without_descriptor_join(self):
        self.assertEqual(data.training_smiles(self.repo, "primary"), [
            {"canon_qsar_smiles": "C"}, {"canon_qsar_smiles": "C"}, {"canon_qsar_smiles": None}])

    def test_split_smiles_preserves_sql_join_multiplicity_null_vectors_and_id_order(self):
        self.assertEqual(data.split_smiles(self.repo, "primary", 0, "test", "main"), [{"canon_qsar_smiles": "C"}] * 4)
        self.assertEqual(data.split_smiles(self.repo, "primary", 1, "test", "main"), [{"canon_qsar_smiles": "CC"}])
        self.assertEqual(data.split_smiles(self.repo, "primary", 0, "test", "inner"), [{"canon_qsar_smiles": "CC"}])
        self.assertEqual(data.split_smiles(self.repo, "absent", 0, "test", "main"), [])

    def test_native_case_study_facades_never_execute_sql(self):
        from models.case_studies import case_study_utilities as helpers
        from models.case_studies import compare_analog_performance as comparisons
        training = helpers._get_smiles_for_training_set(self.repo, "primary")["canon_qsar_smiles"]
        self.assertEqual(training.iloc[:2].tolist(), ["C", "C"])
        self.assertTrue(pd.isna(training.iloc[2]))
        self.assertEqual(helpers._fetch_set_qsar_smiles(self.repo, "primary", 0, "test", "main")["canon_qsar_smiles"].tolist(), ["C"] * 4)
        self.assertEqual(helpers._get_model_ids(self.repo, "primary"), [10, 11, 12])
        self.assertEqual(comparisons.fetch_continuous_model_metrics_by_dataset(self.repo, "primary")[1]["rmse_test"], Decimal("0.3"))
        self.assertEqual(comparisons.fetch_binary_model_metrics_by_dataset(self.repo, "primary")[1]["ba_test"], Decimal("0.8"))
        with self.assertRaises(ValueError):
            helpers._fetch_set_qsar_smiles(self.repo, "absent", 0, "test", "main")

    def test_metric_joins_maxima_and_null_sort_match_sql(self):
        result = data.model_metrics(self.repo, "primary")
        self.assertEqual([row["id"] for row in result], [11, 10])
        self.assertIsNone(result[0]["variables"])
        self.assertEqual(result[1]["variables"], 2)
        self.assertEqual(result[1]["rmse_test"], Decimal("0.3"))
        self.assertIsNone(result[1]["rmse_cv"])
        self.assertIsNone(result[1]["rmse_external"])
        self.assertEqual(result[1]["created_at"], datetime(2026, 1, 1))

    def test_published_model_ids_and_statistics_override_imported_metadata(self):
        publication = {"_id": "source-v1:10", "model_id": 10, "data_version": self.repo.version,
            "state": "complete", "statistics": {"RMSE_Test": Decimal("0.05")}}
        new = {**publication, "_id": "source-v1:20", "model_id": 20, "statistics": {"BA_Test": 0.9}}
        self.repo.database[PREFIX + "models"].documents.extend([publication, new,
            {**new, "model_id": 21, "data_version": "wrong-version"},
            {**new, "model_id": 22, "state": "writing"}])
        models = {10: SimpleNamespace(datasetName="primary", embedding=["only"], qsar_method="reg", is_binary=False),
                  20: SimpleNamespace(datasetName="primary", embedding=["x", "y", "z"], qsar_method="rf", is_binary=True)}
        with patch("db.mongo_model_data.load_model", side_effect=lambda _repo, model_id: models[model_id]):
            self.assertEqual(data.model_ids(self.repo, "primary"), [10, 11, 12, 20])
            metrics = {row["id"]: row for row in data.model_metrics(self.repo, "primary")}
            self.assertEqual(metrics[10]["variables"], 1)
            self.assertEqual(metrics[10]["rmse_test"], Decimal("0.05"))
            self.assertEqual(metrics[20]["method_name"], "rf_classifier")
            binary = {row["id"]: row for row in data.model_metrics(self.repo, "primary", binary=True)}
            self.assertEqual(binary[20]["ba_test"], 0.9)

    def test_publication_moved_to_another_dataset_removes_old_case_membership(self):
        self.repo.database[PREFIX + "models"].documents.append({"_id": "source-v1:10", "model_id": 10,
            "data_version": self.repo.version, "state": "complete", "dataset_name": "other"})
        with patch("db.mongo_model_data.load_model", side_effect=AssertionError("Unrelated snapshot should not load")):
            self.assertEqual(data.model_ids(self.repo, "primary"), [11, 12])

    def test_explicit_sql_session_compatibility_is_retained(self):
        from models.case_studies import case_study_utilities as helpers
        from models.case_studies import compare_analog_performance as comparisons
        result = SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [5]), mappings=lambda: SimpleNamespace(all=lambda: [{"id": 5}]))
        sql = SimpleNamespace(execute=lambda *_args, **_kwargs: result)
        self.assertEqual(helpers._get_model_ids(sql, "primary"), [5])
        self.assertEqual(comparisons.fetch_continuous_model_metrics_by_dataset(sql, "primary"), [{"id": 5}])

    def test_fragrance_statistics_load_models_from_the_same_repository(self):
        from models.case_studies import case_study_utilities as helpers
        model = SimpleNamespace(df_preds_training_cv=pd.DataFrame({"id": ["C"], "exp": [0], "pred": [0.0]}))
        initializer = SimpleNamespace(init_model=unittest.mock.Mock(return_value=model))
        with patch.object(helpers, "getSession", return_value=self.repo), patch.object(helpers, "ModelInitializer", return_value=initializer), patch.object(helpers, "_fetch_set_qsar_smiles", return_value=pd.DataFrame({"canon_qsar_smiles": ["C"]})), patch.object(helpers, "calculate_binary_statistics", return_value={"BA_Training_CV": 1.0}), patch("builtins.print"):
            helpers._calc_stats_training_cv_fragrances()
        self.assertEqual(initializer.init_model.call_count, 6)
        self.assertTrue(all(call.kwargs == {"repository": self.repo} for call in initializer.init_model.call_args_list))

    def test_case_study_comparison_uses_one_repository_for_frames_and_models(self):
        from models.case_studies import run_case_studies1 as cases
        model = SimpleNamespace(embedding=["x"], qsar_method="rf")
        initializer = SimpleNamespace(initModel=unittest.mock.Mock(return_value=model))
        frame = pd.DataFrame({"ID": ["C"], "Property": [0]})
        with patch.object(cases, "getSession", return_value=self.repo) as session, patch.object(cases.du, "get_training_prediction_instances", return_value=(frame, frame)) as inputs, patch.object(cases, "_get_model_ids", return_value=[10]), patch.object(cases, "ModelInitializer", return_value=initializer), patch.object(cases, "call_do_predictions_from_df", return_value='[{"id":"C","exp":0,"pred":0.0}]'), patch.object(cases, "calculate_binary_statistics", return_value={"BA_Test": 1.0}), patch("builtins.print"):
            cases.run_RIFM_model_on_ECHA_test_set()
            session.assert_called_once()
            self.assertIs(inputs.call_args.args[0], self.repo)
            initializer.initModel.assert_called_once_with(10, repository=self.repo)

    def test_other_test_set_restores_model_data_and_split_version(self):
        from models.case_studies import run_case_studies1 as cases
        from models.db_utilities import dataset_utilities_db as du
        model = SimpleNamespace(_project_data_version="original", _project_split_revision="split-original", descriptorService="TEST", splittingName="main")
        frame = pd.DataFrame({"ID": ["C"], "Property": [0]})
        with patch.object(cases, "getSession", return_value=self.repo) as session, patch.object(du, "get_training_prediction_instances2", return_value=(frame, frame)), patch.object(cases, "call_do_predictions_from_df", return_value='[{"id":"C","exp":0,"pred":0.0}]'), patch.object(cases, "calculate_binary_statistics", return_value={}), patch("builtins.print"):
            cases.run_other_test_set(model, "other")
        session.assert_called_once_with(version="original", split_revision="split-original")


if __name__ == "__main__":
    unittest.main()
