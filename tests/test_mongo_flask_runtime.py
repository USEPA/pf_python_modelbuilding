"""Public Flask workflows must restore numeric models without PostgreSQL."""
import io
import json
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import app_flask as web
from db import model_cache
from db.project_data_store import ProjectDataUnavailableError
import model_ws_db_utilities as service
from model_registry import models
from model_ws_utilities import call_build_model_with_preselected_descriptors
from util import helpers
from util.serialization_compat import serialize_model

try:
    from tests.test_mongo_model_data import ModelRepository, source_tables
    from tests import test_report_creator_dict as report_fixtures
except ModuleNotFoundError:
    from test_mongo_model_data import ModelRepository, source_tables
    import test_report_creator_dict as report_fixtures


class MongoFlaskRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x = np.arange(12, dtype=float)
        z = np.array([0, 1, 3, 1, 5, 2, 1, 4, 6, 0, 2, 5], dtype=float)
        cls.frame = pd.DataFrame({"ID": [f"fixture-{i}" for i in range(12)],
                                  "Property": 0.5 + 2 * x - 3 * z, "x": x, "z": z})
        cls.tsv = cls.frame.to_csv(sep="\t", index=False)
        cls.trained = call_build_model_with_preselected_descriptors(
            "reg", cls.tsv, cls.tsv, False, False, False,
            descriptor_names_tsv=["x", "z"], n_jobs=1, filterColumnsInBothSets=False,
        )
        cls.snapshot = serialize_model(cls.trained)

    def setUp(self):
        self.tables = source_tables()
        details = json.loads(self.tables["qsar_models.models"][0]["details"])
        details["embedding"] = ["x", "z"]
        self.tables["qsar_models.models"][0]["details"] = json.dumps(details).encode()
        self.tables["qsar_models.models"][0]["external_dataset_name"] = None
        self.tables["qsar_models.model_bytes"] = [{"id": 1, "fk_model_id": 501, "bytes": self.snapshot}]
        self.tables["qsar_descriptors.descriptor_sets"][0]["headers_tsv"] = "x\tz"
        self.tables["qsar_datasets.data_points"] = [
            {"id": i + 100, "fk_dataset_id": 1, "canon_qsar_smiles": row.ID,
             "qsar_property_value": row.Property, "qsar_dtxcid": "CID1"}
            for i, row in enumerate(self.frame.itertuples())
        ]
        self.tables["qsar_descriptors.descriptor_values"] = [
            {"id": i, "fk_descriptor_set_id": 1, "canon_qsar_smiles": row.ID,
             "values_tsv": f"{row.x}\t{row.z}"}
            for i, row in enumerate(self.frame.itertuples())
        ]
        self.tables["qsar_datasets.data_points_in_splittings"] = [
            {"fk_data_point_id": i + 100, "fk_splitting_id": 1, "split_num": int(i >= 8)}
            for i in range(len(self.frame))
        ]
        self.tables["qsar_models.predictions"] = []
        self.repositories = []

        def repository(**options):
            result = ModelRepository(self.tables, version=options.get("version") or "source-v1")
            self.repositories.append(result)
            return result

        for current in (
            patch.dict(os.environ, {"PREDICTOR_DATA_BACKEND": "mongo", "PREDICTOR_DATA_VERSION": ""}),
            patch.dict(models, {}, clear=True),
            patch("db.project_data_store.get_project_repository", side_effect=repository),
            patch.object(model_cache, "model_artifact_cache_enabled", return_value=False),
            patch.object(service, "getEngine", side_effect=AssertionError("PostgreSQL accessed")),
            patch.object(service, "getSession", side_effect=AssertionError("PostgreSQL accessed")),
            patch("util.database_utilities.DatabaseUtilities.__init__", side_effect=AssertionError("PostgreSQL accessed")),
            patch("requests.sessions.Session.request", side_effect=AssertionError("External service accessed")),
        ):
            current.start()
            self.addCleanup(current.stop)
        self.client = web.app.test_client()

    def assert_predictions(self, response):
        self.assertEqual(response.status_code, 200, response.data[:300])
        values = json.loads(response.data)
        np.testing.assert_allclose([row["pred"] for row in values], self.frame.Property, atol=1e-9)

    def test_named_training_prediction_details_and_object_round_trip(self):
        trained = self.client.post("/api/predictor_models/reg/train", data={
            "training_tsv": self.tsv, "prediction_tsv": self.tsv,
            "use_pmml": "false", "scale_features": "false", "model_id": "reg_1",
            "embedding_tsv": "x\tz", "num_jobs": "1",
        })
        self.assertEqual(trained.status_code, 201)
        restored = pickle.loads(trained.data)
        np.testing.assert_allclose(restored.do_predictions(self.frame), self.frame.Property, atol=1e-9)
        self.assert_predictions(self.client.post("/api/predictor_models/predict", data={
            "model_id": "reg_1", "prediction_tsv": self.tsv,
        }))
        self.assertEqual(self.client.get("/api/predictor_models/reg_1").status_code, 200)
        artifact = self.client.get("/api/predictor_models/reg_1/object")
        self.assertEqual(artifact.status_code, 200)
        self.assertEqual(artifact.mimetype, "application/octet-stream")
        self.assertIn("attachment", artifact.headers["Content-Disposition"])
        estimator = pickle.loads(artifact.data)
        np.testing.assert_allclose(estimator.predict(self.frame[["x", "z"]]), self.frame.Property, atol=1e-9)
        self.assertEqual(self.repositories, [])

    def test_pickle_upload_is_rejected_without_deserialization(self):
        with patch.object(web.pickle, "loads", side_effect=AssertionError("Upload was deserialized")) as load:
            response = self.client.post("/api/predictor_models/initPickle", data={
                "model_id": "upload", "model": (io.BytesIO(b"test upload"), "model.pkl"),
            })
        self.assertEqual(response.status_code, 410)
        self.assertEqual(response.get_json(), {"error": "Python pickle uploads are disabled."})
        self.assertNotIn("upload", models)
        load.assert_not_called()

    def test_model_file_errors_do_not_return_storage_details(self):
        cases = (
            (FileNotFoundError, 404, "Model file not found"),
            (ValueError, 400, "Invalid model file request"),
            (RuntimeError, 500, "Could not retrieve model file"),
        )
        for failure, status, message in cases:
            with self.subTest(failure=failure), patch.object(
                web.gmf, "fetch_model_file", side_effect=failure("private storage details")
            ):
                response = self.client.get("/api/predictor_models/model/file/?type_id=2&model_id=1")
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.get_json(), {"error": message})

    def test_training_without_optional_registry_id_returns_a_working_model(self):
        response = self.client.post("/api/predictor_models/reg/train", data={
            "training_tsv": self.tsv, "prediction_tsv": self.tsv,
            "use_pmml": "false", "scale_features": "false", "embedding_tsv": "x\tz", "num_jobs": "1",
        })
        self.assertEqual(response.status_code, 200)
        np.testing.assert_allclose(pickle.loads(response.data).do_predictions(self.frame), self.frame.Property, atol=1e-9)
        self.assertEqual(models, {})

    def test_importance_endpoint_runs_real_permutation_selection_without_postgres(self):
        response = self.client.post("/api/predictor_models/reg/embedding_importance", data={
            "training_tsv": self.tsv, "prediction_tsv": self.tsv,
            "remove_log_p": "false", "use_wards": "false", "run_rfe": "false",
            "use_permutative": "true", "num_generations": "1", "n_threads": "1",
            "fraction_of_max_importance": "0.1", "min_descriptor_count": "2", "max_descriptor_count": "2",
        })
        self.assertEqual(response.status_code, 200, response.data[:300])
        result = json.loads(response.data)
        self.assertEqual(set(result["embedding"]), {"x", "z"})
        self.assertGreaterEqual(result["timeMin"], 0)
        self.assertEqual(self.repositories, [])

    @staticmethod
    def tiny_forest_pmml(binary):
        target = '<Value value="0"/><Value value="1"/>' if binary else ''
        function = 'classification' if binary else 'regression'
        optype = 'categorical' if binary else 'continuous'
        datatype = 'string' if binary else 'double'
        score = '1' if binary else '3.25'
        distribution = '<ScoreDistribution value="0" recordCount="1"/><ScoreDistribution value="1" recordCount="3"/>' if binary else ''
        mining_schema = '<MiningSchema><MiningField name="x" usageType="active"/><MiningField name="Property" usageType="target"/></MiningSchema>'
        return f'''<PMML version="4.4" xmlns="http://www.dmg.org/PMML-4_4">
          <Header/><DataDictionary numberOfFields="2">
            <DataField name="x" optype="continuous" dataType="double"/>
            <DataField name="Property" optype="{optype}" dataType="{datatype}">{target}</DataField>
          </DataDictionary>
          <MiningModel functionName="{function}">{mining_schema}
            <Segmentation multipleModelMethod="average"><Segment id="1"><True/>
              <TreeModel functionName="{function}" splitCharacteristic="binarySplit">{mining_schema}
                <Node id="1" score="{score}" recordCount="4"><True/>{distribution}</Node>
              </TreeModel>
            </Segment></Segmentation>
          </MiningModel></PMML>'''

    def test_real_pmml_upload_normalizes_string_booleans_and_predicts_both_endpoint_types(self):
        for binary in (False, True):
            with self.subTest(binary=binary):
                name = f"rf_pmml_{binary}"
                response = self.client.post("/api/predictor_models/initPMML", json={
                    "model_id": name, "model": self.tiny_forest_pmml(binary), "qsar_method": "rf",
                    "is_binary": str(binary).lower(), "use_sklearn2pmml": "true", "embedding": ["x"],
                })
                self.assertEqual(response.status_code, 201, response.data[:300])
                self.assertIs(models[name].is_binary, binary)
                self.assertIs(models[name].use_sklearn2pmml, True)
                frame = pd.DataFrame({"ID": ["first", "second"], "Property": [0, 1], "x": [2, 5]})
                prediction = self.client.post("/api/predictor_models/predict", data={
                    "model_id": name, "prediction_tsv": frame.to_csv(sep="\t", index=False),
                })
                self.assertEqual(prediction.status_code, 200, prediction.data[:300])
                expected = 0.75 if binary else 3.25
                np.testing.assert_allclose([row["pred"] for row in json.loads(prediction.data)], expected)
        self.assertEqual(self.repositories, [])

    def test_cold_numeric_prediction_details_coefficients_and_object_use_permanent_mongo(self):
        self.assert_predictions(self.client.post("/api/predictor_models/predict", data={
            "model_id": "501", "prediction_tsv": self.tsv,
        }))
        for suffix in ("501", "reg_coeff/501", "501/object"):
            models.clear()  # Each public reader must work after a fresh process.
            response = self.client.get(f"/api/predictor_models/{suffix}")
            self.assertEqual(response.status_code, 200, response.data[:300])
            if suffix.endswith("object"):
                estimator = pickle.loads(response.data)
                np.testing.assert_allclose(estimator.predict(self.frame[["x", "z"]]), self.frame.Property, atol=1e-9)
        self.assertEqual(len(self.repositories), 4)
        self.assertTrue(all(repo.closed for repo in self.repositories))

    def test_numeric_version_pin_bypasses_stale_ram_but_preserves_named_ram(self):
        models["501"] = object()
        models["reg_1"] = self.trained
        with patch.dict(os.environ, {"PREDICTOR_DATA_VERSION": "source-v2"}):
            self.assert_predictions(self.client.post("/api/predictor_models/predict", data={
                "model_id": "501", "prediction_tsv": self.tsv,
            }))
            self.assert_predictions(self.client.post("/api/predictor_models/predict", data={
                "model_id": "reg_1", "prediction_tsv": self.tsv,
            }))
        self.assertEqual([repo.version for repo in self.repositories], ["source-v2"])

    def test_cold_plot_reads_both_uploaded_frames_and_generates_a_real_png(self):
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as destination:
            try:
                os.chdir(destination)
                response = self.client.post("/api/predictor_models/plot", data={
                    "model_id": "501", "model_name": "fixture", "plot_type": "PCA",
                    "training_tsv": (io.BytesIO(self.tsv.encode()), "training.tsv"),
                    "prediction_tsv": (io.BytesIO(self.tsv.encode()), "prediction.tsv"),
                })
                self.assertEqual(response.status_code, 200, response.data[:300])
                paths = list(Path(destination).rglob("*.png"))
                self.assertEqual(len(paths), 1)
                self.assertTrue(paths[0].read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            finally:
                os.chdir(old_cwd)

    def test_identifier_and_html_routes_preserve_shared_response_contract(self):
        report = report_fixtures.TestReportCreatorDict._cached_report()
        with patch.object(helpers, "_get_request_predictor") as predictor, patch.object(
            helpers.SearchAPI, "call_resolver_get", return_value=([{"chemical": {"smiles": "CCO"}}], 200)
        ):
            predictor.return_value.predictFromDB.return_value = report
            response = self.client.get("/api/predictor_models/predict_identifier", query_string={
                "model_id": "501", "identifier": "fixture-id",
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, "application/json")
            self.assertEqual(response.get_json()["result"]["result"]["predictionValueUnitsModel"], 0.6)
            html = self.client.get("/api/predictor_models/predictDB", query_string={
                "model_id": "501", "smiles": "CCO", "report_format": "html",
            })
            self.assertEqual(html.status_code, 200)
            self.assertEqual(html.mimetype, "text/html")
            self.assertIn(b"Model Test Set Statistics", html.data)

    def test_missing_models_and_unavailable_storage_have_public_error_statuses(self):
        self.assertEqual(self.client.post("/api/predictor_models/predict", data={
            "model_id": "missing_named", "prediction_tsv": self.tsv,
        }).status_code, 400)
        self.assertEqual(self.repositories, [])
        self.assertEqual(self.client.get("/api/predictor_models/999/object").status_code, 404)
        with patch("db.project_data_store.get_project_repository", side_effect=ProjectDataUnavailableError("private secret")):
            unavailable = self.client.get("/api/predictor_models/501")
        self.assertEqual(unavailable.status_code, 503)
        self.assertNotIn(b"private", unavailable.data)


if __name__ == "__main__":
    unittest.main()
