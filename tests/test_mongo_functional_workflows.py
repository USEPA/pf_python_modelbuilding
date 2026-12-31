"""Bounded real algorithms over Mongo source rows, with SQL attempt counters."""
from contextlib import ExitStack, contextmanager
import importlib
import os
from pathlib import Path
import random
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from models import RunDataset as pipeline
from models import df_utilities
from models import EmbeddingFromImportance as importance
from models.case_studies import run_model_building_db as workflow
from db import mongo_model_data, model_cache
from model_ws_utilities import apply_outlier_filter, instantiateModel
try:
    from tests.test_mongo_training_data import FakeRepository
    from tests.test_mongo_model_data import ModelDatabase
except ModuleNotFoundError:
    from test_mongo_training_data import FakeRepository
    from test_mongo_model_data import ModelDatabase


FEATURES = ["f0", "f1", "noise0", "noise1", "noise2", "noise3"]


class FunctionalRepository(FakeRepository):
    def __init__(self, tables):
        super().__init__(tables)
        self.database = ModelDatabase()


class NoPostgres:
    """A swallowed connection/engine exception still fails the test at exit."""
    def __enter__(self):
        self.stack, self.attempts = ExitStack(), []
        def deny(name):
            def blocked(*_args, **_kwargs):
                self.attempts.append(name)
                raise AssertionError("PostgreSQL access forbidden")
            return blocked
        for name in ("POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB", "DEV_QSAR_HOST", "DEV_QSAR_PORT", "DEV_QSAR_USER", "DEV_QSAR_PASS", "DEV_QSAR_DATABASE", "PGHOST", "PGPORT", "PGUSER", "PGPASSWORD", "PGDATABASE"):
            self.stack.enter_context(patch.dict(os.environ, {name: ""}))
            os.environ.pop(name, None)
        self.stack.enter_context(patch.dict(os.environ, {"PREDICTOR_DATA_BACKEND": "mongo", "PREDICTOR_MODEL_ARTIFACT_CACHE_ENABLED": "false", "MODEL_ARTIFACT_CACHE_ENABLED": "false", "MONGO_CACHE_ENABLED": "false"}))
        for target in ("psycopg2.connect", "sqlalchemy.create_engine"):
            self.stack.enter_context(patch(target, side_effect=deny(target)))
        for module_name in ("models.RunDataset", "models.ModelToExcel", "models.case_studies.run_model_building_db", "model_ws_db_utilities", "util.database_utilities"):
            module = importlib.import_module(module_name)
            if hasattr(module, "create_engine"):
                self.stack.enter_context(patch.object(module, "create_engine", side_effect=deny(module_name+".create_engine")))
        original_connect, original_connect_ex = socket.socket.connect, socket.socket.connect_ex
        def guarded(original, sock, address):
            if (isinstance(address, tuple) and len(address) > 1 and address[1] == 5432) or (isinstance(address, str) and ".s.PGSQL." in address):
                return deny("socket5432")(sock, address)
            return original(sock, address)
        self.stack.enter_context(patch.object(socket.socket, "connect", lambda sock, address: guarded(original_connect, sock, address)))
        self.stack.enter_context(patch.object(socket.socket, "connect_ex", lambda sock, address: guarded(original_connect_ex, sock, address)))
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stack.close()
        if self.attempts:
            raise AssertionError("Forbidden SQL attempts occurred: " + ",".join(self.attempts)) from exc


def source_repository(kind="continuous", spike=False):
    rng = np.random.default_rng(12)
    tables = {
        "qsar_datasets.datasets": [{"id": 1, "name": "functional", "fk_property_id": 3, "fk_unit_id": 1, "fk_unit_id_contributor": 1, "description": "Bounded functional fixture", "dsstox_mapping_strategy": '{"omitSalts":false}'},
                                   {"id": 2, "name": "functional external", "fk_property_id": 3, "fk_unit_id": 1, "fk_unit_id_contributor": 1, "description": "External fixture"}],
        "qsar_datasets.properties": [{"id": 3, "name_ccd": "Functional property", "description": "Fixture"}],
        "qsar_datasets.units": [{"id": 1, "abbreviation_ccd": "mg/L"}],
        "qsar_datasets.properties_in_categories": [], "qsar_datasets.property_categories": [],
        "qsar_descriptors.descriptor_sets": [{"id": 4, "name": "functional", "headers_tsv": "\t".join(FEATURES), "descriptor_service": "fixture"}],
        "qsar_datasets.splittings": [{"id": 5, "name": "RND_REPRESENTATIVE"}] + [{"id": 10+fold, "name": f"RND_REPRESENTATIVE_CV{fold}"} for fold in range(1,6)],
        "qsar_datasets.data_points": [], "qsar_descriptors.descriptor_values": [], "qsar_datasets.data_points_in_splittings": [],
        "qsar_datasets.data_point_contributors": [], "qsar_models.dsstox_records": [],
        "exp_prop.property_values": [], "exp_prop.source_chemicals": [],
        "exp_prop.parameter_values": [], "exp_prop.parameters": [{"id": 1, "name": "Temperature", "description": "Temperature"}],
        "exp_prop.units": [{"id": 1, "abbreviation": "degC"}],
        "exp_prop.literature_sources": [{"id": 1, "citation": "Functional fixture source"}], "exp_prop.public_sources": [],
        "qsar_models.models": [], "qsar_models.model_statistics": [], "qsar_models.statistics": [],
    }
    for index in range(87):
        external = index >= 75
        label = index % (2 if kind == "binary" else 3)
        values = rng.normal(size=len(FEATURES))
        if kind != "continuous":
            values[0] = label*4.0 + rng.normal(scale=0.15)
        target = 5.5 + 2*values[0] - 1.3*values[1] if kind == "continuous" else label
        if spike and index == 59:
            target = 10000.0
        smiles = "C"*(index+1)
        tables["qsar_datasets.data_points"].append({"id": index, "fk_dataset_id": 2 if external else 1, "canon_qsar_smiles": smiles,
                                                  "qsar_property_value": float(target), "qsar_dtxcid": f"CID{index}", "qsar_exp_prop_property_values_id": str(5000+index)})
        tables["qsar_descriptors.descriptor_values"].append({"id": index, "canon_qsar_smiles": smiles, "fk_descriptor_set_id": 4, "values_tsv": "\t".join(map(str, values))})
        if index < 75:
            tables["qsar_datasets.data_points_in_splittings"].append({"fk_data_point_id": index, "fk_splitting_id": 5, "split_num": int(index >= 60)})
        if index < 60:
            for fold in range(1,6):
                tables["qsar_datasets.data_points_in_splittings"].append({"fk_data_point_id": index, "fk_splitting_id": 10+fold, "split_num": int(index%5 == fold-1)})
        tables["qsar_models.dsstox_records"].append({"id": index, "fk_dsstox_snapshot_id": 4, "dtxcid": f"CID{index}", "dtxsid": f"SID{index}", "casrn": f"{index}-00-0", "preferred_name": f"Fixture {index}", "smiles": smiles, "mol_weight": 12.0*(index+1)})
        tables["qsar_datasets.data_point_contributors"].append({"id": index, "fk_data_point_id": index, "exp_prop_property_values_id": 5000+index, "dtxcid": f"CID{index}", "property_value": float(target)})
        tables["exp_prop.property_values"].append({"id": 5000+index, "keep": True, "fk_source_chemical_id": index, "fk_literature_source_id": 1})
        tables["exp_prop.source_chemicals"].append({"id": index, "source_chemical_name": f"Fixture {index}", "source_smiles": smiles})
    return FunctionalRepository(tables)


def parameters(method="reg", feature_selection=False):
    params = workflow.set_hyper_parameters(method, feature_selection, "functional", "RND_REPRESENTATIVE", "functional", [])
    params.n_threads = params.num_jobs = 1
    params.run_rfe = params.run_sfs = False
    params.remove_fragment_descriptors = params.remove_acnt_descriptors = False
    params.hyperparameter_grid = {}
    params.outlier_filter_methods = []
    if method == "rf":
        params.hyperparameter_grid = {"estimator__n_estimators": [12], "estimator__max_features": [1.0]}
    elif method == "knn":
        params.hyperparameter_grid = {"estimator__n_neighbors": [3]}
    elif method == "xgb":
        params.hyperparameter_grid = {"estimator__n_estimators": [8], "estimator__max_depth": [2], "estimator__n_jobs": [1]}
    return params


class RecordingCV:
    def __init__(self, splitter):
        self.splitter, self.calls = splitter, 0
    def get_n_splits(self, *args, **kwargs): return self.splitter.get_n_splits(*args, **kwargs)
    def split(self, *args, **kwargs):
        self.calls += 1
        yield from self.splitter.split(*args, **kwargs)


class MongoFunctionalWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root_patch = patch.object(pipeline, "PROJECT_ROOT", self.temporary.name)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.guard = NoPostgres()
        self.guard.__enter__()
        self.addCleanup(self.guard.__exit__, None, None, None)
        random.seed(19)
        np.random.seed(19)

    def make_run(self, kind="continuous", method="reg", cross_validate=True, **options):
        repo = options.pop("repository", None) or source_repository(kind)
        params = options.pop("params", None) or parameters(method)
        return pipeline.RunDataset("functional", method, embedding=list(FEATURES), params=params, descriptor_set_name="functional",
                                   fs_previous_embedding=False, cross_validate=cross_validate, run_AD=False, repository=repo,
                                   external_dataset_name="functional external", **options)

    def prepare(self, run):
        run.query_dataframes()
        run.set_is_binary()
        run.setup_cross_validation()
        return run

    def test_real_methods_and_all_target_types_keep_correct_statistics(self):
        for kind in ("continuous", "binary", "ternary"):
            for method in ("reg", "rf", "knn", "xgb"):
                with self.subTest(kind=kind, method=method):
                    run = self.prepare(self.make_run(kind, method, cross_validate=False))
                    run.run_model_building()
                    run.generate_external_stats()
                    self.assertTrue(np.isfinite(run.df_pred_test["pred"]).all())
                    self.assertEqual(run.num_categories, {"continuous": None, "binary": 2, "ternary": 3}[kind])
                    if kind == "continuous":
                        self.assertIn("RMSE_Test", run.test_stats)
                    else:
                        self.assertIn("BA_Test", run.test_stats)
                        self.assertIn("BA_External", run.ext_stats)
                        self.assertNotIn("RMSE_Test", run.test_stats)
                    if kind == "ternary":
                        self.assertIn("RECALL_CLASS_2_Test", run.test_stats)
                        self.assertIn("RECALL_CLASS_2_External", run.ext_stats)
                        self.assertTrue(set(run.df_pred_test["pred"]).issubset({0,1,2}))
                    elif kind == "binary":
                        self.assertTrue(run.df_pred_test["pred"].between(0,1).all())

    def test_real_five_fold_cv_and_consensus_ad_include_ternary_metrics(self):
        for kind in ("continuous", "binary", "ternary"):
            with self.subTest(kind=kind):
                run = self.prepare(self.make_run(kind))
                run.run_model_building()
                run.run_cross_validation()
                run.generate_external_stats()
                run.run_AD = True
                run.ad_measure = [pipeline.pc.Applicability_Domain_TEST_Embedding_Euclidean, pipeline.pc.Applicability_Domain_TEST_All_Descriptors_Euclidean]
                run.run_applicability_domain()
                run.extract_ad_stats()
                self.assertEqual(len(run.df_pred_cv), 60)
                self.assertEqual(set(run.df_pred_cv["cv_fold"]), {1,2,3,4,5})
                self.assertTrue(run.df_pred_test.filter(like="AD_").notna().all().all())
                self.assertIn("Coverage_Test", run.ad_stats)
                if kind != "continuous":
                    self.assertIn("BA_Test_inside_AD", run.ad_stats)
                    self.assertIn("BA_CV_Training", run.cv_stats)
                if kind == "ternary":
                    self.assertIn("RECALL_CLASS_2_CV_Training", run.cv_stats)

    def test_real_ga_uses_the_source_splitter_and_thread_budget(self):
        run = self.prepare(self.make_run())
        cv = RecordingCV(run.cv)
        params = parameters("reg", True)
        params.num_optimizers, params.num_generations, params.max_features = 6, 1, 3
        from models import genetic_optimizer_sklearn as genetic
        actual_selector = genetic.ga
        configurations = []
        def create_selector(*args, **kwargs):
            configurations.append(kwargs)
            return actual_selector(*args, **kwargs)  # The real GA still fits.
        with patch.object(genetic, "ga", new=create_selector):
            embedding, _ = pipeline.call_build_embedding_ga_db(run.df_training, run.df_prediction, params, cv=cv)
        self.assertGreater(cv.calls, 0)
        self.assertEqual(len(configurations), 2)
        self.assertTrue(all(configuration["cv"] is cv and configuration["n_jobs"] == 1 for configuration in configurations))
        self.assertTrue(0 < len(embedding) <= 3)
        self.assertTrue(set(embedding).issubset(FEATURES))
        random.seed(19)
        np.random.seed(19)
        repeated, _ = pipeline.call_build_embedding_ga_db(run.df_training, run.df_prediction, params, cv=cv)
        self.assertEqual(list(embedding), list(repeated))
        selected, _ = pipeline.call_build_embedding_ga_db(run.df_training, run.df_prediction, params)
        self.assertGreater(len(selected), 0)

    def test_enabled_feature_selection_and_default_ad_execute_real_algorithms(self):
        params = parameters("reg", True)
        params.num_optimizers, params.num_generations, params.max_features = 6, 1, 3
        run = pipeline.RunDataset("functional", "reg", params=params, repository=source_repository(),
            descriptor_set_name="functional", cross_validate=True, feature_selection=True, run_AD=True)
        self.prepare(run)
        self.assertTrue(run.feature_selection)
        self.assertTrue(run.run_AD)
        run.run_feature_selection()
        self.assertTrue(0 < len(run.embedding) <= 3)
        run.run_model_building()
        run.run_applicability_domain()
        run.extract_ad_stats()
        self.assertEqual(run.df_pred_test.filter(like="AD_").shape[1], 2)
        self.assertIn("Coverage_Test", run.ad_stats)

    def test_legacy_ternary_workflow_runs_real_cv_ad_external_and_excel(self):
        repository = source_repository("ternary")
        measures = [pipeline.pc.Applicability_Domain_TEST_Embedding_Euclidean,
                    pipeline.pc.Applicability_Domain_TEST_All_Descriptors_Euclidean]
        with patch.object(workflow, "PROJECT_ROOT", self.temporary.name), patch.dict(
            os.environ, {"PROJECT_ROOT": str(Path(__file__).resolve().parents[1])}
        ):
            model = workflow.run_dataset("functional", "reg", embedding=FEATURES,
                params=parameters("reg"), descriptor_set_name="functional", cross_validate=True,
                run_AD=True, ad_measure_model=measures, fs_previous_embedding=False,
                repository=repository, external_dataset_name="functional external", write_to_db=False,
                subfolder="legacy-functional")
        self.assertIsNotNone(model)
        self.assertEqual(model.num_categories, 3)
        self.assertIn("RECALL_CLASS_2_Test", model.modelStatistics)
        self.assertIn("RECALL_CLASS_2_CV_Training", model.modelStatistics)
        self.assertIn("RECALL_CLASS_2_External", model.modelStatistics)
        self.assertIn("BA_Test_inside_AD", model.modelStatistics)
        self.assertTrue(Path(self.temporary.name, "data", "models", "functional", "legacy-functional", "detailed_summary.xlsx").is_file())

    def test_real_importance_rfe_and_sfs_use_numeric_mongo_frames(self):
        run = self.prepare(self.make_run())
        embedding, _ = pipeline.call_build_embedding_importance_from_df("rf", run.df_training, run.df_prediction,
            False, False, False, 1, 1, False, False, 0.1, 2, 4, False,
            hyperparameter_grid={"estimator__n_estimators": [12]}, cv=run.cv)
        self.assertTrue(2 <= len(embedding) <= 4)
        model = instantiateModel(run.df_training, 1, "reg", False)
        model.build_model(False, False, descriptor_names=FEATURES, cv=run.cv)
        rfe_cv = RecordingCV(run.cv)
        chosen, _ = importance.perform_iterative_recursive_feature_elimination(model, run.df_training, 1, cv=rfe_cv)
        self.assertGreater(rfe_cv.calls, 0)
        self.assertTrue(0 < len(chosen) < len(FEATURES))
        self.assertTrue({"f0", "f1"}.issubset(chosen))
        model.embedding = list(FEATURES)
        sfs_cv = RecordingCV(run.cv)
        chosen = importance.perform_iterative_sequential_feature_selection(model, run.df_training, cv=sfs_cv, n_min=1, n_max=3)
        self.assertGreater(sfs_cv.calls, 0)
        self.assertTrue(0 < len(chosen) <= 3)

    def test_ternary_importance_refinement_keeps_classification_scoring(self):
        run = self.prepare(self.make_run("ternary"))
        import model_ws_utilities
        create = model_ws_utilities.instantiateModel
        created = []
        def instantiate(*args, **kwargs):
            model = create(*args, **kwargs)
            created.append(model)
            return model
        with patch.object(model_ws_utilities, "instantiateModel", new=instantiate):
            embedding, _ = pipeline.call_build_embedding_importance_from_df("rf",run.df_training,run.df_prediction,
                False,False,False,1,1,False,True,0.1,2,4,False,
                hyperparameter_grid={"estimator__n_estimators":[12]},run_sfs=True,cv=run.cv,n_min=1,n_max=2)
        self.assertTrue(embedding)
        self.assertEqual(created[0].num_categories, 3)
        self.assertTrue(created[0].is_binary)
        self.assertGreaterEqual(created[0]._last_sfs_cv_score, 0.5)
        self.assertLessEqual(created[0]._last_sfs_cv_score, 1.0)

    def test_multiclass_coefficient_rfe_and_sfs_use_all_class_coefficients(self):
        run = self.prepare(self.make_run("ternary"))
        model = instantiateModel(run.df_training,1,"reg",False)
        model.build_model(False,False,descriptor_names=FEATURES,cv=run.cv)
        self.assertEqual(model.model_obj.named_steps["estimator"].coef_.shape, (3,6))
        selected,_ = importance.perform_iterative_recursive_feature_elimination(model,run.df_training,1,cv=run.cv)
        self.assertIn("f0",selected)
        self.assertLess(len(selected),len(FEATURES))
        model.embedding = list(FEATURES)
        importance.perform_iterative_sequential_feature_selection(model,run.df_training,cv=run.cv,n_min=1,n_max=2)
        self.assertGreater(model._last_sfs_cv_score,0.9)

    def test_cross_validation_rejects_missing_class_instead_of_binary_probabilities(self):
        run = self.prepare(self.make_run("ternary"))
        run.df_cv_dict[1]["train"] = run.df_cv_dict[1]["train"].query("Property != 2")
        for builder in (pipeline.ModelBuilder,workflow.ModelBuilder):
            with self.subTest(builder=builder.__module__), self.assertRaisesRegex(ValueError,"fold 1.*missing classes.*2"):
                builder.crossvalidate(run.df_cv_dict,run.params,FEATURES,True,3)

    def test_outlier_removals_are_not_reintroduced_in_final_cross_validation(self):
        run = self.make_run(repository=source_repository(spike=True))
        run.query_dataframes()
        run.set_is_binary()
        original = run.df_training.copy()
        run.params.outlier_filter_methods = ["iqr"]
        run.params.outlier_filter_columns,run.params.outlier_filter_trim_mode = ["Property"],"remove"
        run.apply_outlier_filtering()
        removed = set(original.ID)-set(run.df_training.ID)
        self.assertTrue(removed)
        run.setup_cross_validation()
        for fold in run.df_cv_dict.values():
            self.assertFalse(removed.intersection(fold["train"].ID))
            self.assertFalse(removed.intersection(fold["pred"].ID))
        run.run_model_building()
        run.run_cross_validation()
        self.assertEqual(len(run.df_pred_cv),len(run.df_training))

    def test_real_fragment_ranges_reject_a_count_absent_from_training(self):
        run = self.prepare(self.make_run())
        training, test = run.df_training.copy(), run.df_prediction.copy()
        start, stop = "As [+5 valence, one double bond]", "-N=S=O"
        for frame in (training, test):
            frame[start] = np.arange(len(frame)) % 3
            frame[stop] = 1
        test.loc[test.index[0], start] = 99
        result, _ = pipeline.adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
            training, test, False, FEATURES[:2], pipeline.pc.Applicability_Domain_TEST_Fragment_Counts,
            filterColumnsInBothSets=False)
        self.assertEqual(len(result), len(test))
        self.assertFalse(bool(result.iloc[0]["AD"]))
        self.assertTrue(result.iloc[1:]["AD"].all())

    def test_ternary_consensus_uses_three_class_balanced_accuracy(self):
        predictions = pd.DataFrame({"exp": [0,1,2,0,1,2], "pred": [0,1,0,0,1,2],
                                    "AD_first": [True,True,True,False,False,False],
                                    "AD_second": [True,True,True,False,False,False]})
        statistics = {}
        pipeline.adu.generate_consensus_ad(predictions, statistics, ["first", "second"],
                                           is_binary=True, num_categories=3)
        self.assertAlmostEqual(statistics["first and second"]["BA_Test_inside_AD"], 2/3)
        self.assertAlmostEqual(statistics["first and second"]["BA_Test_outside_AD"], 1.0)
        self.assertEqual(statistics["first and second"]["Coverage_Test"], 0.5)

    def test_each_real_outlier_method_changes_only_training_rows_or_flags(self):
        run = self.prepare(self.make_run(repository=source_repository(spike=True)))
        test, external = run.df_prediction.copy(deep=True), run.df_external.copy(deep=True)
        for method in ("iqr", "hampel", "robust_z", "esd"):
            with self.subTest(method=method):
                trimmed, report = apply_outlier_filter(run.df_training, methods=[method], trim_mode="remove")
                self.assertLess(len(trimmed), len(run.df_training))
                self.assertTrue(report["is_outlier"].any())
                flagged, _ = apply_outlier_filter(run.df_training, methods=[method], trim_mode="flag")
                self.assertEqual(len(flagged), len(run.df_training))
                self.assertTrue(flagged["is_outlier"].any())
                pd.testing.assert_frame_equal(run.df_prediction, test)
                pd.testing.assert_frame_equal(run.df_external, external)
        run.params.outlier_filter_methods = ["iqr"]
        run.params.outlier_filter_columns, run.params.outlier_filter_trim_mode = ["Property"], "remove"
        run.apply_outlier_filtering()
        self.assertTrue(run.outlier_report["is_outlier"].any())

    def test_real_pinned_logp_model_enriches_main_external_and_all_cv_frames(self):
        run = self.prepare(self.make_run())
        logp = instantiateModel(run.df_training, 1, "reg", False)
        logp.build_model(False, False, descriptor_names=FEATURES[:2], cv=None)
        logp.modelId, logp.datasetName, logp.descriptorSetName = "1069", "functional", "functional"
        with patch.object(model_cache, "model_artifact_cache_enabled", return_value=False):
            mongo_model_data.publish_model(run.repository, logp, {"model_details": {"embedding": logp.embedding}})
            expected = logp.do_predictions(run.df_prediction.copy())
            run.add_LOGP_Martin = True
            run.setup_logp_martin()
        np.testing.assert_allclose(run.df_prediction["LOGP_Martin"], expected)
        for frame in [run.df_training, run.df_prediction, run.df_external] + [frame for fold in run.df_cv_dict.values() for frame in fold.values()]:
            self.assertIn("LOGP_Martin", frame)
            np.testing.assert_allclose(frame["LOGP_Martin2"], frame["LOGP_Martin"]**2)


if __name__ == "__main__":
    unittest.main()
