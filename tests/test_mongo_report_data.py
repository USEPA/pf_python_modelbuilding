import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from db.mongo_report_data import query_experimental_api_rows, query_parameter_rows, query_raw_experimental_rows
from db.project_data_store import ProjectDataUnavailableError


class FixtureRepository:
    _is_project_repository = True
    version = "verified-fixture-v1"

    def __init__(self, tables):
        self.tables = copy.deepcopy(tables)
        self.queries = []

    def rows(self, table, filters=None, sort=None):
        self.queries.append((table, copy.deepcopy(filters)))
        rows = self.tables[table]
        for key, expected in (filters or {}).items():
            if isinstance(expected, dict):
                rows = [r for r in rows if r.get(key) in expected["$in"]]
            else:
                rows = [r for r in rows if r.get(key) == expected]
        return copy.deepcopy(rows)

    def one(self, table, filters=None):
        return next(iter(self.rows(table, filters)), None)


def fixture_tables():
    return {
        "qsar_datasets.datasets": [
            {"id": 10, "name": "model", "fk_property_id": 1, "fk_unit_id_contributor": 1, "fk_unit_id": 2},
            {"id": 11, "name": "hidden", "fk_property_id": 1, "fk_unit_id_contributor": 1, "fk_unit_id": 2},
        ],
        "qsar_datasets.datasets_in_dashboard": [{"id": 1, "fk_datasets_id": 10, "fk_property_id": 1}],
        "qsar_datasets.properties": [{"id": 1, "name_ccd": "Synthetic property"}],
        "qsar_datasets.units": [{"id": 1, "abbreviation_ccd": "mg/L"}, {"id": 2, "abbreviation_ccd": "log mol/L"}],
        "qsar_datasets.properties_in_categories": [{"id": 1, "fk_property_id": 1, "fk_property_category_id": 1}],
        "qsar_datasets.property_categories": [{"id": 1, "name": "Physchem"}],
        "qsar_datasets.data_points": [
            {"id": 100, "fk_dataset_id": 10, "canon_qsar_smiles": "CCO", "qsar_property_value": -2.5,
             "qsar_exp_prop_property_values_id": "200|201", "qsar_dtxcid": "PRIMARY|CONTRIBUTOR"},
            {"id": 101, "fk_dataset_id": 10, "canon_qsar_smiles": "CCC", "qsar_property_value": -1.5,
             "qsar_exp_prop_property_values_id": "202", "qsar_dtxcid": "UNMAPPED"},
            {"id": 102, "fk_dataset_id": 11, "canon_qsar_smiles": "CCCC", "qsar_property_value": 9},
        ],
        "qsar_datasets.data_point_contributors": [
            {"id": 1, "fk_data_point_id": 100, "exp_prop_property_values_id": 200, "dtxcid": "CONTRIBUTOR", "dtxsid": "SID1", "smiles": "CCO", "property_value": 0.0},
            {"id": 2, "fk_data_point_id": 100, "exp_prop_property_values_id": 201, "dtxcid": "CONTRIBUTOR", "dtxsid": "SID1", "smiles": "CCO", "property_value": 100.0},
            {"id": 3, "fk_data_point_id": 101, "exp_prop_property_values_id": 202, "dtxcid": "UNMAPPED", "dtxsid": "SID1", "smiles": "CCC", "property_value": 2.0},
            {"id": 4, "fk_data_point_id": 102, "exp_prop_property_values_id": 203, "dtxcid": "HIDDEN", "dtxsid": "SID1", "smiles": "CCCC", "property_value": 999.0},
        ],
        "exp_prop.property_values": [
            {"id": 200, "keep": True, "fk_source_chemical_id": 1, "value_original": "0 ug/ml", "value_text": "zero", "qc_flag": False,
             "keep_reason": "Reviewed", "page_url": "https://example.test/record/200", "document_name": "Brief citation",
             "fk_literature_source_id": 1, "fk_public_source_id": 1, "fk_public_source_original_id": 2},
            {"id": 201, "keep": False, "fk_source_chemical_id": 1, "value_original": "excluded"},
            {"id": 202, "keep": True, "fk_source_chemical_id": 1, "fk_literature_source_id": 1},
            {"id": 203, "keep": True, "fk_source_chemical_id": 1},
        ],
        "exp_prop.source_chemicals": [{"id": 1, "source_dtxsid": "SOURCE-SID", "source_dtxrid": "SOURCE-RID", "source_chemical_name": "Source chemical", "source_smiles": "OCC"}],
        "qsar_models.dsstox_records": [
            {"id": 1, "fk_dsstox_snapshot_id": 4, "dtxcid": "PRIMARY", "dtxsid": "PRIMARY-SID", "preferred_name": "Primary mapping"},
            {"id": 2, "fk_dsstox_snapshot_id": 4, "dtxcid": "CONTRIBUTOR", "dtxsid": "CONTRIBUTOR-SID", "preferred_name": "Contributor mapping", "mol_weight": 46.07},
            {"id": 3, "fk_dsstox_snapshot_id": 3, "dtxcid": "CONTRIBUTOR", "dtxsid": "OLD-SID"},
        ],
        "exp_prop.parameters": [{"id": 1, "name": "Temperature", "description": "Measured temperature"}],
        "exp_prop.units": [{"id": 1, "abbreviation": "degC"}],
        "exp_prop.parameter_values": [
            {"id": 1, "fk_property_value_id": 200, "fk_parameter_id": 1, "fk_unit_id": 1, "value_point_estimate": 20.0},
            {"id": 2, "fk_property_value_id": 200, "fk_parameter_id": 1, "fk_unit_id": 1, "value_point_estimate": 25.0},
            {"id": 3, "fk_property_value_id": 202, "fk_parameter_id": 1, "fk_unit_id": None, "value_text": "Ambient"},
        ],
        "exp_prop.literature_sources": [{"id": 1, "name": "Paper", "citation": "Source citation", "doi": "10.example/one"}],
        "exp_prop.public_sources": [{"id": 1, "name": "Curated source", "url": "https://example.test/curated"}, {"id": 2, "name": "Original source", "description": "Original provenance"}],
    }


class MongoReportJoinTests(unittest.TestCase):
    def setUp(self):
        self.repo = FixtureRepository(fixture_tables())

    def test_raw_rows_keep_source_provenance_and_contributor_mapping(self):
        base, parameters, sources = query_raw_experimental_rows(self.repo, "model", 4, True)
        self.assertEqual(len(base), 1)
        row = base[0]
        self.assertEqual(row["prop_value_id"], 200)
        self.assertEqual(row["mapped_dtxcid"], "CONTRIBUTOR")
        self.assertEqual(row["mapped_dtxsid"], "CONTRIBUTOR-SID")
        self.assertEqual(row["source_dtxsid"], "SOURCE-SID")
        self.assertEqual(row["prop_value"], 0)
        self.assertEqual(row["qsar_property_value"], -2.5)
        self.assertEqual(row["prop_value_original"], "0 ug/ml")
        self.assertFalse(row["qc_flag"])
        self.assertEqual(row["prop_unit"], "mg/L")
        self.assertEqual(row["qsar_property_unit"], "log mol/L")
        self.assertEqual([p["value_point_estimate"] for p in parameters], [20, 25])
        self.assertEqual(sources[0]["literature_source_citation"], "Source citation")
        self.assertEqual(sources[0]["public_source_original_name"], "Original source")

    def test_optional_snapshot_preserves_left_join_multiplicity_and_unmapped_rows(self):
        base, _, _ = query_raw_experimental_rows(self.repo, "model", None, True)
        self.assertEqual(len(base), 3)
        self.assertEqual({r["mapped_dtxsid"] for r in base}, {"CONTRIBUTOR-SID", "OLD-SID", None})
        all_rows, _, _ = query_raw_experimental_rows(self.repo, "model", 4, False)
        self.assertEqual({r["prop_value_id"] for r in all_rows}, {200, 201})

    def test_category_and_mapping_joins_retain_duplicates(self):
        self.repo.tables["qsar_datasets.properties_in_categories"].append({"id": 2, "fk_property_id": 1, "fk_property_category_id": None})
        base, parameters, _ = query_raw_experimental_rows(self.repo, "model", 4, True)
        self.assertEqual(len(base), 2)
        self.assertEqual({r["prop_category"] for r in base}, {"Physchem", None})
        self.assertEqual(len(parameters), 2)

    def test_raw_parameter_left_join_differs_from_api_inner_join(self):
        self.assertEqual(query_parameter_rows(self.repo, [202])[0]["value_text"], "Ambient")
        self.assertEqual(query_parameter_rows(self.repo, [202], require_unit=True), [])

    def test_api_uses_dashboard_membership_and_sid_without_snapshot_filter(self):
        rows = query_experimental_api_rows(self.repo, ["SID1"])
        self.assertEqual({r["prop_value_id"] for r in rows}, {200, 202})
        self.assertTrue(all(r["dataset"] == "model" for r in rows))
        self.assertEqual(rows[0]["literature_source_citation"], "Source citation")
        self.assertIn(("qsar_datasets.data_point_contributors", {"dtxsid": {"$in": ["SID1"]}}), self.repo.queries)
        self.repo.tables["qsar_datasets.datasets_in_dashboard"][0]["fk_property_id"] = 999
        self.assertEqual(query_experimental_api_rows(self.repo, ["SID1"]), [])


class MongoReportRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.repo = FixtureRepository(fixture_tables())

    def test_public_report_session_factories_use_mongo_without_constructing_sql(self):
        from models import ModelToExcel as report
        with patch.dict(os.environ, {"PREDICTOR_DATA_BACKEND": "mongo"}), patch.object(
            report, "get_project_repository", return_value=self.repo
        ) as repository, patch.object(report, "create_engine", side_effect=AssertionError("PostgreSQL accessed")), patch.object(
            report, "sessionmaker", side_effect=AssertionError("PostgreSQL accessed")
        ):
            self.assertIsNone(report.DataQuerier.getEngine())
            self.assertIs(report.DataQuerier.getSession(), self.repo)
            self.assertIs(report.DataQuerier.getSession(self.repo), self.repo)
        repository.assert_called_once_with()

    def test_report_session_factories_preserve_explicit_postgres_compatibility(self):
        from models import ModelToExcel as report
        from models import ModelToExcelRefactor as legacy
        engine, session = object(), object()
        for module in (report, legacy):
            with self.subTest(module=module.__name__), patch.dict(os.environ, {"PREDICTOR_DATA_BACKEND": "postgres"}), patch.object(
                module, "create_engine", return_value=engine
            ) as create_engine, patch.object(module, "sessionmaker", return_value=lambda: session):
                self.assertIs(module.DataQuerier.getEngine(), engine)
                self.assertIs(module.DataQuerier.getSession(engine), session)
                create_engine.assert_called_once()

    def test_incompatible_legacy_report_schema_fails_before_sql_in_mongo_mode(self):
        from models import ModelToExcelRefactor as legacy
        with patch.dict(os.environ, {"PREDICTOR_DATA_BACKEND": "mongo"}), patch.object(
            legacy, "create_engine", side_effect=AssertionError("PostgreSQL accessed")
        ), patch.object(legacy, "sessionmaker", side_effect=AssertionError("PostgreSQL accessed")):
            for operation in (legacy.DataQuerier.getEngine, legacy.DataQuerier.getSession,
                              lambda: legacy.DataQuerier(model_id=501),
                              lambda: legacy.ModelDataObjects(model_id=501)):
                with self.subTest(operation=operation), self.assertRaisesRegex(RuntimeError, "models.ModelToExcel"):
                    operation()

    def test_raw_dataframe_preserves_repeated_parameters(self):
        from models.db_utilities.raw_exp_data_db import ExpDataGetter
        frame, names = ExpDataGetter().get_mapped_property_values(self.repo, "model", 4)
        self.assertEqual(names, ["Temperature"])
        self.assertEqual(frame.iloc[0]["exp_details_temperature_1_value_point_estimate"], 20)
        self.assertEqual(frame.iloc[0]["exp_details_temperature_2_value_point_estimate"], 25)
        self.assertEqual(frame.iloc[0]["literature_source_citation"], "Source citation")

    def test_complete_report_frames_and_excel_records_never_construct_postgres(self):
        import pandas as pd
        from models.ModelToExcel import DataQuerier, ModelDataObjects, ModelToExcel
        from models.db_utilities.raw_exp_data_db import ExpDataGetter

        raw, _ = ExpDataGetter().get_mapped_property_values(self.repo, "model", 4)
        mapped = pd.DataFrame({
            "canon_qsar_smiles": ["CCO", "CCC"], "qsar_exp_prop_property_values_id_first": ["200", "202"],
            "dtxcid": ["PRIMARY", "UNMAPPED"], "dtxsid": ["PRIMARY-SID", "SID1"], "casrn": ["1", "2"],
            "preferred_name": ["Primary mapping", "Other chemical"], "smiles": ["CCO", "CCC"], "mol_weight": [46.07, 44.1],
        })
        train = pd.DataFrame({"ID": ["CCO"], "Property": [0.0], "MW": [46.07]})
        test = pd.DataFrame({"ID": ["CCC"], "Property": [2.0], "MW": [44.1]})
        predictions = pd.DataFrame({"canon_qsar_smiles": ["CCO", "CCC"], "exp": [0.0, 2.0], "pred": [0.1, 2.1], "cv_fold": [1, 2]})
        predictions["dtxcid"] = "STORED-IDENTITY"
        predictions["preferred_name"] = "Stored source identity"
        model = SimpleNamespace(
            modelId=None, modelName="Fixture", propertyName="Synthetic property", propertyDescription="Fixture",
            unitsModel="mg/L", datasetName="model", datasetDescription="Fixture", descriptorSetName="WebTEST-default",
            num_training=1, num_prediction=1, modelMethod="rf", modelMethodDescription="Fixture", embedding=["MW"],
            applicabilityDomainName=None, modelStatistics={"MAE_Training": 0.1}, is_binary=False,
            model_obj=SimpleNamespace(named_steps={"estimator": SimpleNamespace(fit_intercept=False)}), qsar_method="rf",
            df_training=train, df_prediction=test, df_preds_training_cv=predictions.iloc[:1], df_preds_test=predictions.iloc[1:],
        )
        with patch.object(DataQuerier, "getEngine", side_effect=AssertionError("PostgreSQL accessed")), patch.object(
            DataQuerier, "getSession", side_effect=AssertionError("PostgreSQL accessed")
        ), patch.dict(os.environ, {"PROJECT_ROOT": str(Path(__file__).resolve().parents[1])}):
            objects = ModelDataObjects(model=model, df_pv=raw, df_gmd=mapped, repository=self.repo)
            self.assertIs(objects.data_querier.ensure_session(), self.repo)
            self.assertIn("Temperature", objects.experimental_parameters["Field"].tolist())
            self.assertEqual(objects.training_cv_predictions_df.iloc[0]["DTXCID"], "PRIMARY")
            self.assertEqual(objects.records_df.iloc[0]["Mapped DTXCID"], "CONTRIBUTOR")
            output = io.BytesIO()
            excel = ModelToExcel(objects)
            with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
                excel.records(writer, objects.records_df, add_subtotals=False)
            with zipfile.ZipFile(output) as workbook:
                strings = workbook.read("xl/sharedStrings.xml").decode()
                self.assertIn("Source citation", strings)
                self.assertIn("Original source", strings)
                self.assertIn("20 degC", strings)
                self.assertIn("25 degC", strings)
            model.df_preds_training_cv = None
            without_cv = ModelDataObjects(model=model, df_pv=raw, df_gmd=mapped, repository=self.repo)
            self.assertIsNone(without_cv.training_cv_predictions_df)
            training_rows = without_cv.model_descriptor_values_df.query("Set == 'Training'")
            self.assertEqual(training_rows.iloc[0]["Observed (mg/L)"], 0)

    def test_supplied_external_frames_skip_all_report_database_queries(self):
        import pandas as pd
        from models.ModelToExcel import DataQuerier
        raw = pd.DataFrame({"canon_qsar_smiles": ["CCO"]})
        external = pd.DataFrame({"canon_qsar_smiles": ["CCC"]})
        model = SimpleNamespace(datasetName="model", external_dataset_name="external")
        with patch.object(DataQuerier, "getEngine", side_effect=AssertionError("PostgreSQL accessed")), patch.object(
            self.repo, "rows", side_effect=AssertionError("Supplied frames queried storage")
        ):
            querier = DataQuerier(model=model, df_pv=raw, df_pv_external=external, df_gmd=raw,
                                 df_gmd_external=external, experimental_parameters=pd.DataFrame(columns=["Field", "Description"]),
                                 repository=self.repo)
        self.assertIs(querier.df_pv_external, external)

    def test_missing_raw_external_source_preserves_embedded_predictions_vectors_and_identities(self):
        import pandas as pd
        from models.ModelToExcel import DataQuerier, ModelDataObjects, ModelToExcel
        from models.db_utilities.raw_exp_data_db import ExpDataGetter

        raw, _ = ExpDataGetter().get_mapped_property_values(self.repo, "model", 4)
        mapped = pd.DataFrame({
            "canon_qsar_smiles": ["CCO", "CCC"], "qsar_exp_prop_property_values_id_first": ["200", "202"],
            "dtxcid": ["PRIMARY", "UNMAPPED"], "dtxsid": ["PRIMARY-SID", "SID1"], "casrn": ["1", "2"],
            "preferred_name": ["Primary mapping", "Other chemical"], "smiles": ["CCO", "CCC"], "mol_weight": [46.07, 44.1],
        })
        model = SimpleNamespace(
            modelId=None, modelName="Fixture", propertyName="Synthetic property", propertyDescription="Fixture",
            unitsModel="mg/L", datasetName="model", datasetDescription="Fixture", descriptorSetName="WebTEST-default",
            num_training=1, num_prediction=1, modelMethod="rf", modelMethodDescription="Fixture", embedding=["MW"],
            applicabilityDomainName=None, modelStatistics={"MAE_Training": 0.1}, is_binary=False,
            model_obj=SimpleNamespace(named_steps={"estimator": SimpleNamespace(fit_intercept=False)}), qsar_method="rf",
            df_training=pd.DataFrame({"ID": ["CCO"], "Property": [0.0], "MW": [46.07]}),
            df_prediction=pd.DataFrame({"ID": ["CCC"], "Property": [2.0], "MW": [44.1]}),
            df_preds_training_cv=pd.DataFrame({"id": ["CCO"], "exp": [0.0], "pred": [0.1], "cv_fold": [1]}),
            df_preds_test=pd.DataFrame({"id": ["CCC"], "exp": [2.0], "pred": [2.1]}),
            external_dataset_name="KOC v2 external", external_dataset_description="Stored external description", num_external=3,
            _external_source_records_unavailable=True,
            df_external=pd.DataFrame({"ID": ["CCN", "CCCN", "CCCCN"], "Property": [3.0, 4.0, 5.0], "MW": [45.0, 59.0, 73.0]}),
            df_preds_external=pd.DataFrame({"id": ["CCN", "CCCN"], "exp": [3.0, 4.0], "pred": [3.1, 4.2]}),
            df_dsstoxRecords_external=pd.DataFrame({"canonicalSmiles": ["CCN"], "cid": ["EXTERNAL-CID"], "sid": ["EXTERNAL-SID"],
                                                     "casrn": ["3"], "name": ["Stored external chemical"], "smiles": ["CCN"]}),
        )
        model.modelStatistics["PearsonRSQ_External"] = 0.9
        original_frames = {name: getattr(model, name).copy(deep=True) for name in
                           ("df_external", "df_preds_external", "df_dsstoxRecords_external")}
        with (
            patch.object(DataQuerier, "getEngine", side_effect=AssertionError("PostgreSQL accessed")),
            patch.object(DataQuerier, "getSession", side_effect=AssertionError("PostgreSQL accessed")),
            patch.dict(os.environ, {"PROJECT_ROOT": str(Path(__file__).resolve().parents[1])}),
            tempfile.TemporaryDirectory() as folder,
        ):
            objects = ModelDataObjects(model=model, df_pv=raw, df_gmd=mapped, repository=self.repo)
            self.assertIsNone(objects.df_pv_external)
            self.assertIsNone(objects.external_records_df)
            self.assertEqual(objects.cover_sheet_df.iloc[0]["External Experimental Records"], "Unavailable")
            vectors = objects.model_descriptor_values_df.query("Set == 'External'")
            self.assertEqual(vectors["MW"].tolist(), [45.0, 59.0, 73.0])
            self.assertEqual(vectors["Observed (mg/L)"].tolist(), [3.0, 4.0, 5.0])
            self.assertTrue(pd.isna(vectors.iloc[-1]["Predicted (mg/L)"]))
            self.assertTrue(vectors["Exp Prop ID"].isna().all())
            self.assertEqual(len(objects.external_predictions_df), 2)
            self.assertEqual(objects.external_predictions_df["Predicted (mg/L)"].tolist(), [3.1, 4.2])
            self.assertEqual(objects.external_predictions_df.iloc[0]["DTXCID"], "EXTERNAL-CID")
            self.assertTrue(pd.isna(objects.external_predictions_df.iloc[1]["DTXCID"]))
            output = Path(folder) / "external-summary.xlsx"
            ModelToExcel(objects, output).create_excel()
            with zipfile.ZipFile(output) as workbook:
                names = workbook.read("xl/workbook.xml").decode()
                strings = workbook.read("xl/sharedStrings.xml").decode()
                self.assertIn('name="External Predictions"', names)
                self.assertIn('name="Model Descriptor Values"', names)
                self.assertNotIn('name="External Records"', names)
                self.assertIn("Unavailable", strings)
                self.assertIn("Stored external chemical", strings)
        for name, frame in original_frames.items():
            pd.testing.assert_frame_equal(getattr(model, name), frame)
        self.assertFalse(any(filters == {"name": "KOC v2 external"} for _, filters in self.repo.queries))

    def test_existing_model_selects_its_original_data_version_for_reports(self):
        import pandas as pd
        from models.ModelToExcel import DataQuerier
        frame = pd.DataFrame({"canon_qsar_smiles": ["CCO"]})
        model = SimpleNamespace(datasetName="model", _project_data_version="original-v1", _project_split_revision="split-v1")
        with patch("models.ModelToExcel.get_project_repository", return_value=self.repo) as get_repository, patch.object(
            DataQuerier, "getEngine", side_effect=AssertionError("PostgreSQL accessed")
        ):
            querier = DataQuerier(model=model, df_pv=frame, df_gmd=frame,
                                 experimental_parameters=pd.DataFrame(columns=["Field", "Description"]))
        get_repository.assert_called_once_with(version="original-v1", split_revision="split-v1")
        self.assertIs(querier.repository, self.repo)

    def test_model_lookup_uses_the_reports_pinned_repository(self):
        from models.ModelToExcel import DataQuerier
        querier = object.__new__(DataQuerier)
        querier.model, querier.model_id, querier.repository = None, 42, self.repo
        model = SimpleNamespace()
        with patch("models.ModelToExcel.ModelInitializer") as initializer:
            initializer.return_value.initModel.return_value = model
            self.assertIs(querier.query_model(), model)
        initializer.return_value.initModel.assert_called_once_with(42, repository=self.repo)

    def test_statistics_comparison_and_upload_use_mongo_without_count_updates(self):
        import pandas as pd
        from models.ModelToExcel import DataQuerier, ModelToExcel
        objects = SimpleNamespace(model=SimpleNamespace(modelId=42),
                                  statistics_df=pd.DataFrame({"nTraining": [12], "MAE_Test": [0.2], "Coverage_Test": [0.0]}),
                                  data_querier=SimpleNamespace(repository=self.repo))
        excel = ModelToExcel(objects)
        with patch.object(DataQuerier, "getEngine", side_effect=AssertionError("PostgreSQL accessed")), patch(
            "db.mongo_model_data.get_model_statistics", return_value={"MAE_Test": 0.0}
        ), patch("db.mongo_model_data.update_model_statistics") as update:
            compared = excel.update_statistics()
            self.assertEqual(compared["MAE_Test"], {"old": 0.0, "new": 0.2})
            self.assertNotIn("nTraining", compared)
            update.assert_not_called()
            excel.update_statistics(upload_to_db=True)
            update.assert_called_once_with(self.repo, 42, {"MAE_Test": 0.2, "Coverage_Test": 0.0})

    def test_experimental_json_and_html_use_resolved_sid_without_sql(self):
        from util import helpers
        with patch.object(helpers.SearchAPI, "call_resolver_get", return_value=([{"chemical": {"sid": "SID1"}}], 200)), patch(
            "db.project_data_store.get_project_repository", return_value=self.repo
        ), patch.dict(sys.modules, {"sqlalchemy": None, "sqlalchemy.exc": None}):
            response = helpers.make_experimental_db_response("chemical")
            self.assertEqual(response.status_code, 200)
            payload = json.loads(response.body)
            prop = payload["SID1"]["properties"]["Synthetic property"]
            self.assertEqual(prop["median_prop_value"], 1)
            self.assertEqual(len(prop["records"]), 2)
            self.assertEqual(prop["records"][0]["parameters"]["Temperature"]["value_point_estimate"], 25)
            html = helpers.make_experimental_db_response("chemical", "html")
            self.assertEqual(html.status_code, 200)
            self.assertIn("Source citation", html.body.decode())

    def test_unavailable_project_import_returns_generic_503(self):
        from util import helpers
        with patch.object(helpers.SearchAPI, "call_resolver_get", return_value=([{"chemical": {"sid": "SID1"}}], 200)), patch(
            "db.project_data_store.get_project_repository", side_effect=ProjectDataUnavailableError("private connection detail")
        ):
            response = helpers.make_experimental_db_response("chemical")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private connection detail", response.body.decode())


if __name__ == "__main__":
    unittest.main()
