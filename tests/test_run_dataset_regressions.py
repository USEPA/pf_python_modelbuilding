import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from models import RunDataset as pipeline


class ReadOnlySession:
    def __init__(self):
        self.statements = []

    def execute(self, statement):
        sql = str(statement).strip()
        if sql != "SELECT 1":
            raise AssertionError(f"Unexpected database access: {sql}")
        self.statements.append(sql)


class RunDatasetRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.session = ReadOnlySession()
        self.engine = object()
        root_patch = patch.object(pipeline, "PROJECT_ROOT", self.temp.name)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        for name, value in [("getEngine", self.engine), ("getSession", self.session)]:
            helper_patch = patch.object(pipeline.StaticHelpers, name, return_value=value)
            helper_patch.start()
            self.addCleanup(helper_patch.stop)

    def make_dataset(self, **kwargs):
        options = dict(
            dataset_name="synthetic", qsar_method="reg", feature_selection=False,
            embedding=["a", "b"], fs_previous_embedding=False,
            cross_validate=False, run_AD=False,
        )
        options.update(kwargs)
        return pipeline.RunDataset(**options)

    @staticmethod
    def frame():
        a = np.arange(12, dtype=float)
        b = np.array([1, 0, 2, 1, 4, 2, 1, 3, 0, 2, 1, 4], dtype=float)
        return pd.DataFrame({
            "ID": [f"chemical-{i}" for i in range(12)],
            "Property": 0.5 + 2 * a - 3 * b, "a": a, "b": b,
        })

    def test_synthetic_workflow_without_cross_validation_or_database_writes(self):
        dataset = self.make_dataset()
        frame = self.frame()
        mapped = pd.DataFrame({
            "canon_qsar_smiles": frame["ID"],
            "qsar_exp_prop_property_values_id_first": np.arange(len(frame)),
        })
        details = {
            "property_name": "Synthetic property", "property_description": "Synthetic fixture",
            "units_model": "log mol/L", "units_display": "log mol/L",
            "dataset_description": "Synthetic fixture",
            "dsstox_mapping_strategy": json.dumps({"omitSalts": False}),
        }
        with (
            patch.object(pipeline.du, "get_training_prediction_instances", return_value=(frame, frame)),
            patch.object(pipeline.du, "get_dataset_details", return_value=details),
            patch.object(pipeline.du, "getMappedDatapoints", return_value=mapped),
            patch.object(pipeline.ExpDataGetter, "get_mapped_property_values", return_value=(mapped, [])),
            patch.object(pipeline, "ModelDataObjects"),
            patch.object(pipeline, "ModelToExcel") as excel,
            patch.object(pipeline.mtp, "generateHistogram2"),
            patch.object(pipeline.mtp, "generateScatterPlot2") as scatter,
        ):
            model = dataset.run()

        self.assertIs(model, dataset.model)
        self.assertEqual(model.propertyName, "Synthetic property")
        self.assertIs(model.df_preds_test, dataset.df_pred_test)
        self.assertIsNone(model.df_preds_training_cv)
        self.assertIsNone(dataset.cv_stats)
        np.testing.assert_allclose(dataset.df_pred_test["pred"], frame["Property"], atol=1e-10)
        self.assertTrue(Path(dataset.json_path).is_file())
        self.assertTrue(Path(dataset.folder_path, "test set predictions.csv").is_file())
        self.assertEqual(scatter.call_args.kwargs["seriesNameTrain"], "Training Set")
        excel.return_value.create_excel.assert_called_once_with()
        self.assertTrue(self.session.statements)

    def test_feature_selection_uses_helper_instead_of_boolean_option(self):
        dataset = self.make_dataset(embedding=None, feature_selection=True)
        dataset.df_training = dataset.df_prediction = self.frame()
        with patch.object(pipeline.StaticHelpers, "feature_selection", return_value=["a"]) as select:
            dataset.run_feature_selection()
        self.assertEqual(dataset.embedding, ["a"])
        select.assert_called_once_with(dataset.df_training, dataset.df_prediction, dataset.params, dataset.cv)

    def test_refinement_passes_cv_and_keeps_rebuilt_model(self):
        dataset = self.make_dataset(fs_previous_embedding=True)
        dataset.df_training = dataset.df_prediction = self.frame()
        dataset.is_binary = False
        dataset.model = SimpleNamespace(embedding=["a", "b"])
        dataset.params.run_rfe = dataset.params.run_sfs = False
        rebuilt = SimpleNamespace(embedding=["a"])
        outputs = (object(), object(), {}, {}, rebuilt)
        with patch.object(pipeline.ModelBuilder, "build_and_test_model", return_value=outputs) as build:
            dataset.run_post_build_feature_selection()
        self.assertIs(dataset.model, rebuilt)
        self.assertIs(dataset.df_pred_training, outputs[0])
        self.assertEqual(build.call_args.args[2], dataset.cv)

    def test_cross_validation_queries_supported_helper_and_predicts_each_fold(self):
        dataset = self.make_dataset(cross_validate=True)
        dataset.df_training = self.frame()
        folds = {i: {"train": self.frame(), "pred": self.frame()} for i in range(1, 6)}
        cv = object()
        with (
            patch.object(pipeline.du, "get_training_cv_instances", return_value=folds) as query,
            patch.object(pipeline.du, "make_cv_for_base_training", return_value=(None, None, cv, ["a", "b"])),
        ):
            dataset.setup_cross_validation()
        query.assert_called_once_with(self.session, "synthetic", "WebTEST-default")
        self.assertIs(dataset.cv, cv)
        predictions = pd.DataFrame({"id": ["one", "two"], "exp": [1.0, 2.0], "pred": [1.1, 1.9]})
        with patch.object(pipeline.rmdb.ModelBuilder, "build_and_test_model2", return_value=predictions) as predict:
            result, statistics = pipeline.ModelBuilder.crossvalidate(folds, dataset.params, ["a", "b"], False)
        self.assertEqual(predict.call_count, 5)
        self.assertEqual(set(result["cv_fold"]), set(range(1, 6)))
        self.assertIn("RMSE_CV_Training", statistics)

    def test_external_query_state_reaches_prediction(self):
        dataset = self.make_dataset(dataset_name="KOC v1 modeling")
        dataset.model = SimpleNamespace()
        dataset.is_binary = False
        frame = self.frame()
        with (
            patch.object(pipeline.du, "get_training_prediction_instances", return_value=(frame, frame)),
            patch.object(pipeline.du, "get_dataset_details", return_value={"dataset_description": "external fixture"}),
            patch.object(pipeline.du, "get_instances_excluding", return_value=frame),
        ):
            dataset.query_dataframes()
        with patch.object(pipeline.ModelBuilder, "predict", return_value=(frame, {"RMSE_External": 0.1})) as predict:
            dataset.generate_external_stats()
        self.assertIs(predict.call_args.args[1], dataset.df_prediction_ext)
        self.assertIs(dataset.df_external, dataset.df_prediction_ext)
        self.assertEqual(dataset.dataset_description_ext, "external fixture")

    def test_selected_applicability_domains_reach_consensus_statistics(self):
        measures = ["measure one", "measure two"]
        dataset = self.make_dataset(run_AD=True, descriptor_set_name="synthetic", ad_measure=measures)
        frame = self.frame()
        dataset.df_training = dataset.df_prediction = frame
        dataset.model = SimpleNamespace(embedding=["a", "b"])
        dataset.is_binary = False
        dataset.df_pred_test = pd.DataFrame({
            "id": frame["ID"], "exp": frame["Property"], "pred": frame["Property"] + 0.2,
        })
        dataset.dataset_name_ext = "external fixture"
        dataset.df_prediction_ext = frame
        dataset.df_pred_ext = dataset.df_pred_test.copy()
        ad_output = pd.DataFrame({"idTest": frame["ID"], "AD": [True] * 6 + [False] * 6})
        with patch.object(
            pipeline.adu, "generate_applicability_domain_with_preselected_descriptors_from_dfs",
            return_value=(ad_output, None),
        ) as evaluate:
            dataset.run_applicability_domain()
            dataset.extract_ad_stats()
        self.assertEqual(evaluate.call_count, 4)
        self.assertEqual(dataset.ad_stats["Coverage_Test"], 0.5)
        self.assertAlmostEqual(dataset.ad_stats["MAE_Test_inside_AD"], 0.2)
        self.assertEqual(dataset.external_ad_stats["Coverage_External"], 0.5)
        self.assertEqual(measures, ["measure one", "measure two"])


if __name__ == "__main__":
    unittest.main()
