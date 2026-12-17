from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
import json
import unittest
import zipfile
from unittest.mock import patch

import pandas as pd

from models.RunDataset import ModelBuilder, RunDataset, RunParams
from models.case_studies.ModelComparison import (
    ModelComparison,
    physchem_feature_set_comparisons,
    test_model_comparison as run_test_model_comparison,
)
from util import predict_constants as pc


class RunDatasetComparisonInputTests(unittest.TestCase):
    def setUp(self):
        self.training = pd.DataFrame({
            "ID": ["a", "b", "c", "d"],
            "Property": [0.0, 1.0, 0.0, 1.0],
            "descriptor": [0.1, 0.2, 0.3, 0.4],
        })

    def test_set_is_binary_accepts_ternary_labels_as_categorical(self):
        params = SimpleNamespace(
            df_training=pd.DataFrame({"ID": ["a", "b", "c"], "Property": [0, 1, 2]})
        )

        RunDataset().set_is_binary(params)

        self.assertTrue(params.is_binary)

    def test_predict_uses_ternary_recall_statistics(self):
        predictions_json = '[{"id":"a","exp":0,"pred":0},{"id":"b","exp":1,"pred":2},{"id":"c","exp":2,"pred":2}]'

        with patch("models.RunDataset.call_do_predictions_from_df", return_value=predictions_json):
            _, stats = ModelBuilder.predict(
                SimpleNamespace(num_categories=3), pd.DataFrame(), "_Test", is_binary=True
            )

        self.assertIn("RECALL_CLASS_0_Test", stats)
        self.assertIn("RECALL_CLASS_1_Test", stats)
        self.assertIn("RECALL_CLASS_2_Test", stats)
        self.assertNotIn("MAE_Test", stats)

    def test_generate_params_accepts_data_folds_and_output_controls(self):
        folds = {
            1: {"train": self.training.iloc[2:].copy(), "pred": self.training.iloc[:2].copy()},
            2: {"train": self.training.iloc[:2].copy(), "pred": self.training.iloc[2:].copy()},
        }
        runner = RunDataset()

        with patch.object(runner, "post_init"):
            params = runner.generate_params(
                dataset_name="test",
                qsar_method="svm",
                ad_measure=[],
                engine=object(),
                session=object(),
                df_training=self.training,
                df_prediction=self.training.copy(),
                df_cv_dict=folds,
                write_excel_files=False,
                write_results_dict=False,
            )

        self.assertIs(params.df_cv_dict, folds)
        self.assertTrue(params.df_training.equals(self.training))
        self.assertFalse(params.write_excel_files)
        self.assertFalse(params.write_results_dict)

    def test_prepare_params_accepts_hyperparameter_grid_override(self):
        grid = {"estimator__n_estimators": [10, 100]}
        configuration = {
            "dataset_name": "test",
            "qsar_method": "rf",
            "hyperparameters": {"hyperparameter_grid": grid},
        }
        runner = RunDataset()

        with patch.object(runner, "post_init"):
            params = ModelComparison()._prepare_params(runner, configuration)

        self.assertEqual(params.hyperparameters.hyperparameter_grid, grid)

    def test_generate_params_from_model_id_reuses_saved_configuration(self):
        stored_model = SimpleNamespace(
            qsar_method="rf",
            datasetName="KOC v1 modeling",
            descriptorSetName="WebTEST-default",
            splittingName="RND_REPRESENTATIVE",
            embedding=["descriptor_a", "LOGP_Martin"],
            applicabilityDomainName=(
                f"{pc.Applicability_Domain_TEST_Embedding_Euclidean} and "
                f"{pc.Applicability_Domain_TEST_Fragment_Counts}"
            ),
            hyperparameters={
                "estimator__max_features": "log2",
                "estimator__n_estimators": 250,
            },
            hyperparameter_grid={"estimator__max_features": ["sqrt", "log2"]},
            external_dataset_name="KOC v2 external",
        )
        runner = RunDataset()

        with patch("models.RunDataset.ModelInitializer") as initializer:
            initializer.return_value.initModel.return_value = stored_model
            with patch.object(runner, "post_init"):
                params = runner.generate_params_from_model_id(123)
        comparison_params = ModelComparison()._prepare_params(runner, params)

        self.assertEqual(params.hyperparameters.dataset_name, "KOC v1 modeling")
        self.assertEqual(params.hyperparameters.qsar_method, "rf")
        self.assertEqual(params.hyperparameters.descriptor_set_name, "WebTEST-default")
        self.assertEqual(params.hyperparameters.splitting_name, "RND_REPRESENTATIVE")
        self.assertEqual(
            params.hyperparameters.hyperparameter_grid,
            {
                "estimator__max_features": ["log2"],
                "estimator__n_estimators": [250],
            },
        )
        self.assertEqual(params.embedding, ["descriptor_a", "LOGP_Martin"])
        self.assertFalse(params.hyperparameters.feature_selection)
        self.assertFalse(params.hyperparameters.run_rfe)
        self.assertFalse(params.hyperparameters.run_sfs)
        self.assertTrue(params.add_LOGP_Martin)
        self.assertTrue(params.run_AD)
        self.assertEqual(params.dataset_name_ext, "KOC v2 external")
        self.assertFalse(comparison_params.cross_validate)
        self.assertFalse(comparison_params.write_to_db)
        self.assertIsNone(comparison_params.dataset_name_ext)

    def test_generate_params_from_model_id_raises_for_unknown_model(self):
        with patch("models.RunDataset.ModelInitializer") as initializer:
            initializer.return_value.initModel.return_value = None
            with self.assertRaisesRegex(LookupError, "Model 123"):
                RunDataset().generate_params_from_model_id(123)

    def test_query_dataframes_uses_supplied_frames_without_database(self):
        params = SimpleNamespace(
            df_training=self.training,
            df_prediction=self.training.copy(),
            df_external=None,
            dataset_name_ext=None,
            hyperparameters=SimpleNamespace(
                dataset_name="test",
                descriptor_set_name="descriptors",
                splitting_name="split",
            ),
        )
        runner = RunDataset()

        with patch.object(runner, "ensure_session", side_effect=AssertionError("database accessed")):
            runner.query_dataframes(params)

        self.assertTrue(params.df_training.equals(self.training))
        self.assertTrue(params.df_prediction.equals(self.training))

    def test_setup_cross_validation_preserves_supplied_folds(self):
        folds = {
            0: {"train": self.training.iloc[2:].copy(), "pred": self.training.iloc[:2].copy()},
            1: {"train": self.training.iloc[:2].copy(), "pred": self.training.iloc[2:].copy()},
        }
        params = SimpleNamespace(
            cross_validate=True,
            df_training=self.training,
            df_cv_dict=folds,
            hyperparameters=SimpleNamespace(dataset_name="test", descriptor_set_name="descriptors"),
        )

        with patch("models.RunDataset.du.get_training_cv_instances", side_effect=AssertionError("database accessed")):
            RunDataset().setup_cross_validation(params)

        self.assertIs(params.df_cv_dict, folds)
        self.assertEqual(params.cv.get_n_splits(), 2)

    def test_crossvalidate_uses_all_supplied_folds_and_one_based_labels(self):
        folds = {
            0: {"train": self.training.iloc[2:].copy(), "pred": self.training.iloc[:2].copy()},
            1: {"train": self.training.iloc[:2].copy(), "pred": self.training.iloc[2:].copy()},
        }

        def build_predictions(training, prediction, params, embedding):
            return pd.DataFrame({
                "ID": prediction["ID"],
                "exp": prediction["Property"],
                "pred": prediction["Property"],
            })

        params = SimpleNamespace(
            df_cv_dict=folds,
            hyperparameters=SimpleNamespace(),
            model=SimpleNamespace(embedding=None, num_categories=None),
            is_binary=True,
        )
        with patch.object(ModelBuilder, "build_and_test_model2", side_effect=build_predictions) as build:
            with patch("models.RunDataset.calculate_binary_statistics_sklearn", return_value={"metric": 1.0}):
                with patch("builtins.breakpoint"):
                    predictions, stats = ModelBuilder.crossvalidate(params)

        self.assertEqual(build.call_count, 2)
        self.assertEqual(predictions["cv_fold"].tolist(), [1, 1, 2, 2])
        self.assertEqual(stats, {"metric": 1.0})

    def test_comparison_fold_uses_run_dataset_stages_and_isolates_embedding(self):
        calls = []
        ad_indices = []
        external_state = []

        class FakeRunner:
            def apply_outlier_filtering(self, params):
                calls.append("outliers")

            def setup_logp_martin(self, params):
                calls.append("logp")

            def run_feature_selection(self, params):
                calls.append("selection")
                params.embedding = ["selected"]

            def run_model_building(self, params):
                calls.append("build")
                params.test_stats = {"score": 1.0}

            def run_post_build_feature_selection(self, params):
                calls.append("post-selection")

            def run_applicability_domain(self, params):
                calls.append("ad")
                ad_indices.append((params.df_training.index, params.df_prediction.index))
                external_state.append((params.dataset_name_ext, params.df_prediction_ext, params.df_external))
                params.ad_stats = {"AD_metric": 0.75}

            def extract_ad_stats(self, params):
                calls.append("extract-ad")

        params = RunParams(
            hyperparameters=SimpleNamespace(),
            embedding=["initial"],
            dataset_name_ext="auto-selected-external",
            df_prediction_ext=self.training.copy(),
            df_external=self.training.copy(),
        )
        comparison = ModelComparison()
        score = comparison._evaluate_fold(
            FakeRunner(),
            params,
            self.training.iloc[[2, 0]],
            self.training.iloc[[3, 1]],
            is_binary=True,
            n_splits=2,
        )

        self.assertEqual(score, {"score": 1.0, "AD_metric": 0.75})
        self.assertEqual(
            calls,
            ["outliers", "logp", "selection", "build", "post-selection", "ad", "extract-ad"],
        )
        self.assertEqual(list(ad_indices[0][0]), [0, 1])
        self.assertEqual(list(ad_indices[0][1]), [0, 1])
        self.assertEqual(external_state, [(None, None, None)])
        self.assertEqual(params.embedding, ["initial"])

    def test_prepare_params_clears_run_dataset_auto_external_selection(self):
        generated_params = RunParams(
            hyperparameters=SimpleNamespace(),
            dataset_name_ext="KOC v2 external",
            df_prediction_ext=self.training.copy(),
            df_external=self.training.copy(),
        )

        class FakeRunner:
            def generate_params(self, **configuration):
                return generated_params

        params = ModelComparison()._prepare_params(
            FakeRunner(), {"dataset_name": "KOC v1 modeling"}
        )

        self.assertIsNone(params.dataset_name_ext)
        self.assertIsNone(params.df_prediction_ext)
        self.assertIsNone(params.df_external)

    def test_paired_summary_names_models_and_reports_corrected_significance(self):
        results = pd.DataFrame([
            {"model": model, "repeat": repeat, "fold": 1, "training_size": 8, "test_size": 2, "MAE_Test": score}
            for repeat, scores in enumerate(((3.0, 1.0), (3.2, 1.2), (2.8, 0.8)), start=1)
            for model, score in zip(("Model A RF", "Model B GCM"), scores)
        ])
        comparison = ModelComparison()
        paired_differences = comparison._build_paired_differences(
            results, ["MAE_Test"], ("Model A RF", "Model B GCM")
        )
        paired_summary = comparison._build_paired_summary(
            results, paired_differences, ["MAE_Test"], ("Model A RF", "Model B GCM"), n_splits=5
        )

        self.assertIn("Score - Model A RF", paired_differences.columns)
        self.assertIn("Score - Model B GCM", paired_differences.columns)
        self.assertIn("Difference (Model B GCM - Model A RF)", paired_differences.columns)
        self.assertEqual(
            paired_differences["Difference (Model B GCM - Model A RF)"].round(6).tolist(),
            [-2.0, -2.0, -2.0],
        )
        self.assertEqual(paired_summary.at[0, "Conclusion"], "Model B GCM performs better")
        self.assertTrue(paired_summary.at[0, "Significant at alpha=0.05"])

    def test_save_results_writes_one_workbook_with_cover_first(self):
        results = pd.DataFrame([
            {"model": model, "repeat": repeat, "fold": fold, "random_state": repeat,
             "training_size": 8, "test_size": 2, "MAE_Test": mae, "PearsonRSQ_Test": score}
            for repeat in (1,)
            for fold, scores in enumerate(((3.0, 0.8, 0.4, 0.6), (2.5, 0.9, 0.5, 0.7)), start=1)
            for model, mae, score in zip(("RF", "GCM"), scores[:2], scores[2:])
        ])

        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            ModelComparison().save_results(
                results,
                output_dir,
                ("RF", "GCM"),
                "Test dataset",
                ("qsar_method='rf'", "qsar_method='gcm'"),
                n_repeats=1,
                n_splits=2,
            )
            workbook_path = output_dir / "model_comparison.xlsx"
            with zipfile.ZipFile(workbook_path) as workbook:
                workbook_xml = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
            namespace = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            sheet_names = [sheet.attrib["name"] for sheet in workbook_xml.findall("main:sheets/main:sheet", namespace)]

            self.assertEqual(
                sheet_names,
                ["Comparison Summary", "Paired Summary", "Paired Differences", "Model Summary", "Fold Results"],
            )
            self.assertFalse(any(path.suffix == ".csv" for path in output_dir.iterdir()))

    def test_get_dataset_average_std_uses_data_querier(self):
        df_pv = pd.DataFrame({"canon_qsar_smiles": ["C"], "prop_value": [1.0]})
        with (
            patch(
                "models.case_studies.ModelComparison.DataQuerier.getSession",
                return_value=object(),
            ),
            patch(
                "models.case_studies.ModelComparison.du.get_dataset_details",
                return_value={"property_name": "KOC"},
            ),
            patch(
                "models.case_studies.ModelComparison.ExpDataGetter.get_mapped_property_values",
                return_value=(df_pv, {}),
            ),
            patch(
                "models.case_studies.ModelComparison.DataQuerier.get_average_within_chemical_std",
                return_value=0.25,
            ) as average_std,
        ):
            result = ModelComparison._get_dataset_average_std("KOC v1 modeling")

        self.assertEqual(result, 0.25)
        average_std.assert_called_once_with(df_pv, property_name="KOC")

    def test_summarize_results_combines_completed_reports(self):
        results = pd.DataFrame([
            {"model": model, "repeat": 1, "fold": fold, "random_state": 1,
             "training_size": 8, "test_size": 2, "MAE_Test": score}
            for fold, scores in enumerate(((1.0, 2.0), (3.0, 4.0)), start=1)
            for model, score in zip(("RF", "GCM"), scores)
        ])

        with TemporaryDirectory() as temporary_directory:
            comparison = ModelComparison(output_root=Path(temporary_directory))
            dataset_dir = Path(temporary_directory) / "KOC v1 modeling" / "comparisons"
            baseline_dir = dataset_dir / "KOC_v1_RF_vs_GCM"
            hyperparameter_dir = dataset_dir / "KOC_v1_hyperparameters"
            for report_dir, configuration_details in (
                (
                    baseline_dir,
                    (
                    "qsar_method='rf'; descriptor_set_name='WebTEST-default'; "
                    "feature_selection=False; additional_hyperparameters=False",
                    "qsar_method='gcm'; descriptor_set_name='Mordred-default'; "
                    "feature_selection=False; additional_hyperparameters=False",
                    ),
                ),
                (
                    hyperparameter_dir,
                    (
                        "qsar_method='rf'; descriptor_set_name='WebTEST-default'; "
                        "feature_selection=True; additional_hyperparameters=False",
                        "qsar_method='rf'; descriptor_set_name='WebTEST-default'; "
                        "feature_selection=True; additional_hyperparameters=True",
                    ),
                ),
            ):
                comparison.save_results(
                    results,
                    report_dir,
                    ("RF", "GCM"),
                    "KOC v1 modeling",
                    configuration_details,
                    n_repeats=1,
                    n_splits=2,
                )

            fewer_folds_dir = dataset_dir / "KOC_v1_RF_vs_GCM_fewer_folds"
            fewer_folds_dir.mkdir(parents=True)
            with pd.ExcelFile(baseline_dir / "model_comparison.xlsx") as workbook:
                report_sheets = {
                    sheet_name: pd.read_excel(
                        workbook,
                        sheet_name=sheet_name,
                        header=None if sheet_name == "Comparison Summary" else 0,
                    )
                    for sheet_name in workbook.sheet_names
                }
                additional_metric = report_sheets["Model Summary"].copy()
                additional_metric["Metric"] = "R2_Test"
                report_sheets["Model Summary"] = pd.concat(
                    [report_sheets["Model Summary"], additional_metric],
                    ignore_index=True,
                )
                report_sheets["Model Summary"]["Available Fold Scores"] = 1
            with pd.ExcelWriter(
                fewer_folds_dir / "model_comparison.xlsx", engine="xlsxwriter"
            ) as writer:
                for sheet_name, dataframe in report_sheets.items():
                    dataframe.to_excel(
                        writer,
                        sheet_name=sheet_name,
                        index=False,
                        header=sheet_name != "Comparison Summary",
                    )

            incomplete_dir = dataset_dir / "unfinished"
            incomplete_dir.mkdir(parents=True)
            with pd.ExcelWriter(incomplete_dir / "model_comparison.xlsx", engine="xlsxwriter") as writer:
                pd.DataFrame({"partial": [1]}).to_excel(writer, index=False)

            second_dataset_dir = (
                Path(temporary_directory)
                / "KOC v2 modeling"
                / "comparisons"
                / "KOC_v2_RF_vs_GCM"
            )
            second_dataset_results = pd.DataFrame([
                {"model": model, "repeat": 1, "fold": fold, "random_state": 1,
                 "training_size": 8, "test_size": 2, "MAE_Test": score}
                for fold, scores in enumerate(((1.0, 4.0), (1.0, 4.0)), start=1)
                for model, score in zip(("RF", "GCM"), scores)
            ])
            comparison.save_results(
                second_dataset_results,
                second_dataset_dir,
                ("RF", "GCM"),
                "KOC v2 modeling",
                (
                    "qsar_method='rf'; descriptor_set_name='WebTEST-default'; "
                    "feature_selection=False; additional_hyperparameters=False",
                    "qsar_method='gcm'; descriptor_set_name='Mordred-default'; "
                    "feature_selection=False; additional_hyperparameters=False",
                ),
                n_repeats=1,
                n_splits=2,
            )
            with patch.object(comparison, "_get_dataset_average_std", return_value=0.25):
                summary = comparison.summarize_results()

            self.assertEqual(len(summary), 8)
            self.assertEqual(
                summary.columns.tolist(),
                [
                    "Dataset",
                    "Average Standard Deviation of Property Value",
                    "QSAR Method",
                    "Descriptor Set",
                    "Feature Selection",
                    "Additional Hyperparameter Set",
                    "Metric",
                    "Available Fold Scores",
                    "Mean Score",
                    "Normalized Mean Score",
                    "Standard Deviation",
                    "Median Score",
                    "Minimum Score",
                    "Maximum Score",
                ],
            )
            gcm_row = summary.loc[summary["QSAR Method"] == "gcm"].iloc[0]
            self.assertEqual(gcm_row["Descriptor Set"], "Mordred-default")
            self.assertFalse(gcm_row["Feature Selection"])
            self.assertFalse(gcm_row["Additional Hyperparameter Set"])
            additional_hyperparameter_rows = summary.loc[
                summary["Additional Hyperparameter Set"]
            ]
            self.assertEqual(len(additional_hyperparameter_rows), 1)
            self.assertEqual(set(summary["Dataset"]), {"KOC v1 modeling", "KOC v2 modeling"})
            self.assertEqual(set(summary["Metric"]), {"MAE_Test", "R2_Test"})
            baseline_row = summary.loc[
                (summary["QSAR Method"] == "rf")
                & (summary["Descriptor Set"] == "WebTEST-default")
                & ~summary["Feature Selection"]
                & ~summary["Additional Hyperparameter Set"]
            ].iloc[0]
            self.assertEqual(baseline_row["Available Fold Scores"], 2)
            self.assertEqual(baseline_row["Normalized Mean Score"], 1)
            self.assertAlmostEqual(gcm_row["Normalized Mean Score"], 1.5)

            summary_path = Path(temporary_directory) / "summary.xlsx"
            self.assertTrue(summary_path.is_file())
            with pd.ExcelFile(summary_path) as workbook:
                self.assertEqual(workbook.sheet_names[0], "Average Performance")
                self.assertEqual(
                    set(workbook.sheet_names),
                    {"MAE_Test", "R2_Test", "Average Performance"},
                )
                for metric in ("MAE_Test", "R2_Test"):
                    metric_summary = pd.read_excel(workbook, sheet_name=metric)
                    self.assertNotIn("Metric", metric_summary.columns)
                    self.assertEqual(
                        set(metric_summary["Dataset"]),
                        {"KOC v1 modeling"}
                        if metric == "R2_Test"
                        else {"KOC v1 modeling", "KOC v2 modeling"},
                    )
                self.assertEqual(
                    len(pd.read_excel(workbook, sheet_name="R2_Test")),
                    2,
                )
                average_performance = pd.read_excel(
                    workbook, sheet_name="Average Performance"
                )
                self.assertEqual(
                    average_performance.columns.tolist(),
                    [
                        "QSAR Method",
                        "Descriptor Set",
                        "Feature Selection",
                        "Additional Hyperparameter Set",
                        "Average Ranking",
                        "Best Dataset Count",
                        "Average MAE_Test",
                        "Median MAE_Test",
                    ],
                )
                self.assertTrue(
                    average_performance["Average Ranking"].is_monotonic_decreasing
                )
                same_ranking = average_performance["Average Ranking"].eq(
                    average_performance["Average Ranking"].shift()
                )
                self.assertTrue(
                    average_performance.loc[
                        same_ranking, "Best Dataset Count"
                    ].is_monotonic_decreasing
                )
                baseline_comparison = average_performance.loc[
                    (average_performance["QSAR Method"] == "rf")
                    & (average_performance["Descriptor Set"] == "WebTEST-default")
                    & ~average_performance["Feature Selection"]
                    & ~average_performance["Additional Hyperparameter Set"]
                ].iloc[0]
                self.assertAlmostEqual(baseline_comparison["Average Ranking"], 2.75)
                self.assertEqual(baseline_comparison["Best Dataset Count"], 2)
                self.assertAlmostEqual(baseline_comparison["Average MAE_Test"], 1.5)
                self.assertAlmostEqual(baseline_comparison["Median MAE_Test"], 1.5)
            namespace = {
                "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
            }
            with zipfile.ZipFile(summary_path) as workbook:
                sheet = ElementTree.fromstring(
                    workbook.read("xl/worksheets/sheet1.xml")
                )
            pane = sheet.find("main:sheetViews/main:sheetView/main:pane", namespace)
            self.assertEqual(pane.attrib["ySplit"], "1")
            self.assertIsNotNone(sheet.find("main:autoFilter", namespace))
            self.assertIsNotNone(sheet.find("main:cols/main:col", namespace))

            filtered_summary = comparison.summarize_results(
                filters={
                    "Dataset": ["KOC v2 modeling"],
                    "QSAR Method": "rf",
                    "Feature Selection": False,
                }
            )
            self.assertFalse(filtered_summary.empty)
            self.assertEqual(set(filtered_summary["Dataset"]), {"KOC v2 modeling"})
            self.assertEqual(set(filtered_summary["QSAR Method"]), {"rf"})
            self.assertEqual(set(filtered_summary["Feature Selection"]), {False})
            with self.assertRaises(ValueError):
                comparison.summarize_results(filters={"not a summary column": "value"})
            with patch.object(comparison, "_get_dataset_average_std", return_value=0.25):
                custom_statistic_summary = comparison.summarize_results(
                    summary_statistic="R2_Test"
                )
            self.assertTrue(custom_statistic_summary["Metric"].eq("R2_Test").any())
            with pd.ExcelFile(summary_path) as workbook:
                custom_comparison = pd.read_excel(
                    workbook, sheet_name="Average Performance"
                )
            self.assertIn("Average R2_Test", custom_comparison.columns)
            self.assertIn("Median R2_Test", custom_comparison.columns)
            self.assertTrue(
                custom_comparison["Average Ranking"].is_monotonic_decreasing
            )
            self.assertEqual(
                custom_comparison["Best Dataset Count"].max(),
                1,
            )
            self.assertEqual(
                set(
                    custom_comparison.loc[
                        custom_comparison["Best Dataset Count"] == 1,
                        "QSAR Method",
                    ]
                ),
                {"gcm"},
            )

    def test_build_configurations_populates_cache_for_later_comparison(self):
        build_calls = []
        built_ids = []
        training_a = pd.concat(
            [
                self.training,
                pd.DataFrame({"ID": ["e"], "Property": [0.0], "descriptor": [0.5]}),
            ],
            ignore_index=True,
        )
        training_frames = {
            "descriptor_a": training_a,
            "descriptor_b": self.training,
        }
        self_training = self.training

        class FakeRunner:
            def generate_params(self, **configuration):
                return RunParams(
                    hyperparameters=SimpleNamespace(
                        dataset_name="test dataset",
                        qsar_method=configuration["qsar_method"],
                        descriptor_set_name=configuration["descriptor_set_name"],
                        splitting_name="split",
                    )
                )

            def query_dataframes(self, params):
                params.df_training = training_frames[
                    params.hyperparameters.descriptor_set_name
                ].copy()

            def apply_outlier_filtering(self, params):
                pass

            def setup_logp_martin(self, params):
                pass

            def run_feature_selection(self, params):
                pass

            def run_model_building(self, params):
                build_calls.append(params.hyperparameters.qsar_method)
                built_ids.extend(params.df_training["ID"].tolist())
                params.test_stats = {"score": 1.0}

            def run_post_build_feature_selection(self, params):
                pass

            def run_applicability_domain(self, params):
                pass

            def extract_ad_stats(self, params):
                pass

        configuration_a = {
            "dataset_name": "test dataset",
            "qsar_method": "rf",
            "descriptor_set_name": "descriptor_a",
        }
        configuration_b = {
            "dataset_name": "test dataset",
            "qsar_method": "gcm",
            "descriptor_set_name": "descriptor_b",
        }
        with TemporaryDirectory() as temporary_directory:
            comparison = ModelComparison(output_root=Path(temporary_directory))
            with patch("models.case_studies.ModelComparison.RunDataset", FakeRunner):
                with patch.object(ModelComparison, "save_results"):
                    built_results = comparison.build_configurations(
                        [configuration_a, configuration_b], n_repeats=1, n_splits=2
                    )
                    self.assertEqual(len(build_calls), 4)
                    self.assertEqual(len(built_results), 4)
                    self.assertEqual(set(built_results["model"]), {"rf", "gcm"})
                    self.assertEqual(set(built_results["training_size"]), {2})
                    self.assertNotIn("e", built_ids)
                    cached_results = comparison.build_configurations(
                        [configuration_a, configuration_b], n_repeats=1, n_splits=2
                    )
                    self.assertEqual(len(cached_results), 4)
                    self.assertEqual(len(build_calls), 4)
                    comparison.compare(configuration_a, configuration_b, n_repeats=1, n_splits=2)
                    self.assertEqual(len(build_calls), 4)
                    comparison.compare(
                        configuration_a,
                        {
                            "dataset_name": "test dataset",
                            "qsar_method": "svm",
                            "descriptor_set_name": "descriptor_b",
                        },
                        n_repeats=1,
                        n_splits=2,
                    )

            cache_path = Path(temporary_directory) / "test dataset" / "model_comparison_runs.json"
            with cache_path.open(encoding="utf-8") as cache_file:
                cache = json.load(cache_file)

        self.assertEqual(len(build_calls), 6)
        self.assertEqual(cache["schema_version"], 1)
        self.assertEqual(len(cache["configurations"]), 3)
        for cached_configuration in cache["configurations"].values():
            self.assertEqual(cached_configuration["configuration"]["hyperparameters"]["dataset_name"], "test dataset")
            cached_run = cached_configuration["runs"]["42"]
            self.assertEqual(cached_run["n_splits"], 2)
            self.assertEqual(set(cached_run["folds"]), {"1", "2"})
            self.assertIn("score", cached_run["folds"]["1"]["statistics"])

    def test_store_cached_fold_retries_temporary_permission_errors(self):
        cache = {"schema_version": 1, "configurations": {}}
        replace_attempts: list[None] = []
        original_replace = Path.replace

        def replace_with_transient_lock(source: Path, target: Path) -> Path:
            replace_attempts.append(None)
            if len(replace_attempts) < 3:
                raise PermissionError(5, "Access is denied")
            return original_replace(source, target)

        with TemporaryDirectory() as temporary_directory:
            cache_path = Path(temporary_directory) / "model_comparison_runs.json"
            with patch(
                "models.case_studies.ModelComparison.Path.replace",
                side_effect=replace_with_transient_lock,
                autospec=True,
            ):
                with patch("models.case_studies.ModelComparison.time.sleep") as sleep:
                    ModelComparison._store_cached_fold(
                        cache,
                        cache_path,
                        "configuration",
                        {},
                        42,
                        1,
                        2,
                        "fingerprint",
                        3,
                        1,
                        {"score": 1.0},
                    )

            self.assertEqual(len(replace_attempts), 3)
            self.assertEqual(sleep.call_count, 2)
            with cache_path.open(encoding="utf-8") as cache_file:
                stored_cache = json.load(cache_file)
            self.assertEqual(
                stored_cache["configurations"]["configuration"]["runs"]["42"]["folds"]["1"]["statistics"]["score"],
                1.0,
            )
            self.assertEqual(list(Path(temporary_directory).glob("*.tmp")), [])

    def test_store_cached_fold_preserves_other_run_variants(self):
        cache = {"schema_version": 1, "configurations": {}}
        run_variants = [
            (2, "fingerprint_a", 1.0),
            (3, "fingerprint_a", 2.0),
            (2, "fingerprint_b", 3.0),
        ]

        with TemporaryDirectory() as temporary_directory:
            cache_path = Path(temporary_directory) / "model_comparison_runs.json"
            for n_splits, fingerprint, score in run_variants:
                ModelComparison._store_cached_fold(
                    cache,
                    cache_path,
                    "configuration",
                    {},
                    42,
                    1,
                    n_splits,
                    fingerprint,
                    3,
                    1,
                    {"score": score},
                )
            with cache_path.open(encoding="utf-8") as cache_file:
                stored_cache = json.load(cache_file)

        for n_splits, fingerprint, expected_score in run_variants:
            cached_statistics = ModelComparison._get_cached_fold(
                stored_cache,
                "configuration",
                42,
                1,
                n_splits,
                fingerprint,
                3,
                1,
            )
            self.assertEqual(cached_statistics, {"score": expected_score})

        self.assertEqual(
            set(stored_cache["configurations"]["configuration"]["runs"]),
            {"42", "42:3:fingerprint_a", "42:2:fingerprint_b"},
        )

    def test_compare_different_descriptor_sets_uses_shared_ids_and_cached_folds(self):
        descriptor_data = {
            "descriptor_a": pd.DataFrame({
                "ID": ["a", "b", "c", "d"],
                "Property": [1.0, 2.0, 3.0, 4.0],
                "descriptor_a": [0.1, 0.2, 0.3, 0.4],
            }),
            "descriptor_b": pd.DataFrame({
                "ID": ["c", "a", "d", "e"],
                "Property": [3.0, 1.0, 4.0, 5.0],
                "descriptor_b": [0.5, 0.6, 0.7, 0.8],
            }),
        }
        evaluated_folds = []

        class FakeRunner:
            def generate_params(self, **configuration):
                return RunParams(
                    hyperparameters=SimpleNamespace(
                        dataset_name="shared dataset",
                        qsar_method=configuration["qsar_method"],
                        descriptor_set_name=configuration["descriptor_set_name"],
                        splitting_name="split",
                    )
                )

            def query_dataframes(self, params):
                params.df_training = descriptor_data[
                    params.hyperparameters.descriptor_set_name
                ].copy()

        def evaluate_fold(runner, params, training, prediction, is_binary, n_splits):
            evaluated_folds.append((
                params.hyperparameters.descriptor_set_name,
                training["ID"].tolist(),
                prediction["ID"].tolist(),
                set(training.columns),
            ))
            return {"score": 1.0}

        configuration_a = {
            "dataset_name": "shared dataset",
            "qsar_method": "rf",
            "descriptor_set_name": "descriptor_a",
        }
        configuration_b = {
            "dataset_name": "shared dataset",
            "qsar_method": "gcm",
            "descriptor_set_name": "descriptor_b",
        }
        expected_ids = {"a", "c", "d"}
        with TemporaryDirectory() as temporary_directory:
            comparison = ModelComparison(output_root=Path(temporary_directory))
            with patch("models.case_studies.ModelComparison.RunDataset", FakeRunner):
                with patch.object(ModelComparison, "save_results"):
                    with patch.object(comparison, "_evaluate_fold", side_effect=evaluate_fold) as evaluate:
                        results = comparison.compare(
                            configuration_a,
                            configuration_b,
                            n_repeats=1,
                            n_splits=2,
                        )

                    self.assertEqual(evaluate.call_count, 4)
                    self.assertEqual(set(results["training_size"]), {1, 2})
                    self.assertEqual(set(results["test_size"]), {1, 2})
                    for first, second in zip(evaluated_folds[::2], evaluated_folds[1::2]):
                        self.assertEqual(first[0], "descriptor_a")
                        self.assertEqual(second[0], "descriptor_b")
                        self.assertEqual(first[1], second[1])
                        self.assertEqual(first[2], second[2])
                        self.assertEqual(set(first[1]) | set(first[2]), expected_ids)
                        self.assertTrue(set(first[1]).isdisjoint(first[2]))
                        self.assertIn("descriptor_a", first[3])
                        self.assertIn("descriptor_b", second[3])

                    evaluated_folds.clear()
                    with patch.object(comparison, "_evaluate_fold", side_effect=evaluate_fold) as evaluate:
                        comparison.compare(
                            configuration_a,
                            configuration_b,
                            n_repeats=1,
                            n_splits=2,
                        )
                    self.assertEqual(evaluate.call_count, 0)

            cache_path = (
                Path(temporary_directory)
                / "shared dataset"
                / "model_comparison_runs.json"
            )
            with cache_path.open(encoding="utf-8") as cache_file:
                cache = json.load(cache_file)

        self.assertEqual(len(cache["configurations"]), 2)
        cached_descriptor_sets = {
            configuration["configuration"]["hyperparameters"]["descriptor_set_name"]
            for configuration in cache["configurations"].values()
        }
        self.assertEqual(cached_descriptor_sets, {"descriptor_a", "descriptor_b"})
        expected_fingerprints = {
            ModelComparison._training_fingerprint(frame)
            for frame in ModelComparison._align_training_dataframes(
                list(descriptor_data.values())
            )
        }
        for configuration in cache["configurations"].values():
            cached_run = configuration["runs"]["42"]
            self.assertEqual(cached_run["n_splits"], 2)
            self.assertEqual(set(cached_run["folds"]), {"1", "2"})
            self.assertIn(cached_run["training_fingerprint"], expected_fingerprints)

    def test_physchem_feature_comparisons_use_one_shared_descriptor_cohort(self):
        observed_pairs = []

        class FakeRunner:
            def generate_params(self, **configuration):
                return RunParams(
                    hyperparameters=SimpleNamespace(
                        dataset_name=configuration["dataset_name"],
                        qsar_method=configuration["qsar_method"],
                        descriptor_set_name=configuration["descriptor_set_name"],
                        splitting_name="split",
                    )
                )

            def query_dataframes(self, params):
                available_ids = {
                    "WebTEST-default": ["a", "b", "c", "d"],
                    "Mordred-default": ["b", "c", "d", "e"],
                    "ToxPrints-default": ["b", "c", "f"],
                    "RDKit-default": ["a", "b", "c"],
                    "PaDEL-default": ["b", "c", "g"],
                }
                ids = available_ids[params.hyperparameters.descriptor_set_name]
                params.df_training = pd.DataFrame({
                    "ID": ids,
                    "Property": [float(ord(identifier)) for identifier in ids],
                    params.hyperparameters.descriptor_set_name: [0.1] * len(ids),
                })
                params.df_prediction = params.df_training.copy()

        def capture_comparison(configuration_a, configuration_b, **kwargs):
            ids_a = configuration_a.df_training["ID"].tolist()
            ids_b = configuration_b.df_training["ID"].tolist()
            observed_pairs.append((ids_a, ids_b))
            return pd.DataFrame()

        with patch("models.case_studies.ModelComparison.RunDataset", FakeRunner):
            with patch.object(ModelComparison, "compare", side_effect=capture_comparison):
                physchem_feature_set_comparisons()

        self.assertEqual(len(observed_pairs), 6 * 10)
        for ids_a, ids_b in observed_pairs:
            self.assertEqual(ids_a, ["b", "c"])
            self.assertEqual(ids_b, ["b", "c"])

    def test_test_model_comparison_uses_requested_configs_and_output_root(self):
        with patch.object(ModelComparison, "compare", autospec=True, return_value=pd.DataFrame()) as compare:
            run_test_model_comparison()

        comparison, configuration_rf, configuration_gcm = compare.call_args.args[:3]
        self.assertEqual(configuration_rf["dataset_name"], "KOC v1 modeling")
        self.assertEqual(configuration_rf["qsar_method"], "rf")
        self.assertEqual(configuration_gcm["qsar_method"], "gcm")
        self.assertFalse(configuration_rf["feature_selection"])
        self.assertTrue(configuration_rf["run_AD"])
        self.assertFalse(configuration_rf["write_to_db"])
        self.assertEqual(
            configuration_rf["ad_measure"],
            [
                pc.Applicability_Domain_TEST_Embedding_Euclidean,
                pc.Applicability_Domain_TEST_Fragment_Counts,
            ],
        )
        self.assertEqual(compare.call_args.kwargs["n_repeats"], 1)
        self.assertEqual(
            comparison._make_output_dir("KOC v1 modeling", "KOC_v1_RF_vs_GCM"),
            Path(__file__).resolve().parents[1]
            / "data"
            / "model_comparisons"
            / "KOC v1 modeling"
            / "comparisons"
            / "KOC_v1_RF_vs_GCM",
        )


if __name__ == "__main__":
    unittest.main()