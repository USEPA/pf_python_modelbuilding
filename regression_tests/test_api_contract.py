"""Exercise the public ASGI routes without network, databases or model inference."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

from db.model_cache import ModelArtifactCacheUnavailableError
from db.project_data_store import ProjectDataUnavailableError


class PublicApiContractTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from app import app
        from util import helpers

        self.helpers = helpers
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    def predictor(self, missing=False):
        def predict(model_id, smiles, **options):
            def row(value):
                chemical = {"chemId": value, "smiles": value}
                if missing or value == "bad-smiles":
                    return {
                        "chemicalIdentifiers": chemical,
                        "modelResults": None,
                        "error": {
                            "code": "prediction_error",
                            "message": f"Invalid model_id: {model_id}" if missing else "Invalid SMILES",
                        },
                    }
                return {
                    "chemicalIdentifiers": chemical,
                    "modelResults": {"predictionValueUnitsModel": 2.0},
                }
            return row(smiles) if isinstance(smiles, str) else [row(value) for value in smiles]

        return SimpleNamespace(
            predictFromDB=Mock(side_effect=predict),
            get_model_details_dict_for_model_id=Mock(return_value=(
                (None, "Invalid model_id: 2147483647") if missing else ({"modelId": 1065}, None)
            )),
        )

    async def test_unknown_model_returns_400_for_get_and_post(self):
        predictor = self.predictor(missing=True)
        with patch.object(self.helpers, "_get_request_predictor", return_value=predictor):
            get_response = await self.client.get(
                "/api/predictor_models/predict", params={"model_id": 2147483647, "smiles": "CCO"}
            )
            post_response = await self.client.post(
                "/api/predictor_models/predict",
                json={"model_id": 2147483647, "chemicals": [{"id": "ethanol", "smiles": "CCO"}]},
            )
        self.assertEqual(get_response.status_code, 400, get_response.text)
        self.assertEqual(post_response.status_code, 400, post_response.text)
        body = post_response.json()
        self.assertIsNone(body["modelDetails"])
        self.assertEqual(body["results"][0]["chemical"]["id"], "ethanol")
        self.assertIsNone(body["results"][0]["result"])
        self.assertEqual(body["results"][0]["error"]["code"], "prediction_error")

    async def test_unknown_model_returns_400_in_process_batch_mode(self):
        predictor = self.predictor(missing=True)
        executor = Mock()
        executor.__enter__ = Mock(return_value=executor)
        executor.__exit__ = Mock(return_value=False)
        executor.map.side_effect = lambda function, values: map(function, values)
        def worker(arguments):
            return predictor.predictFromDB(arguments[0], arguments[1], include_model_details=False)
        with patch.dict(os.environ, {"PREDICT_BATCH_MODE": "process"}), patch.object(
            self.helpers, "_get_request_predictor", return_value=predictor
        ), patch.object(self.helpers, "ProcessPoolExecutor", return_value=executor), patch.object(
            self.helpers, "predict_smiles_in_process", side_effect=worker
        ):
            response = await self.client.post(
                "/api/predictor_models/predict", json={"model_id": 2147483647, "smiles": ["CCO"]}
            )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(len(response.json()["results"]), 1)

    async def test_valid_model_preserves_mixed_errors_duplicate_ids_and_order(self):
        predictor = self.predictor()
        with patch.dict(os.environ, {"PREDICT_BATCH_MODE": "thread"}), patch.object(
            self.helpers, "_get_request_predictor", return_value=predictor
        ):
            response = await self.client.post("/api/predictor_models/predict", json={
                "model_id": 1065,
                "chemicals": [
                    {"id": "first", "smiles": "CCO"},
                    {"id": "invalid", "smiles": "bad-smiles"},
                    {"id": "duplicate", "smiles": "CCO"},
                ],
            })
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["modelDetails"], {"modelId": 1065})
        self.assertEqual([row["chemical"]["id"] for row in body["results"]], ["first", "invalid", "duplicate"])
        self.assertEqual(body["results"][0]["result"]["predictionValueUnitsModel"], 2.0)
        self.assertIsNone(body["results"][1]["result"])
        self.assertEqual(body["results"][1]["error"]["code"], "prediction_error")
        self.assertEqual(body["results"][2]["result"], body["results"][0]["result"])
        predictor.predictFromDB.assert_called_once_with(1065, ["CCO", "bad-smiles"], include_model_details=False)

    async def test_valid_model_all_chemical_failures_still_return_200(self):
        with patch.object(self.helpers, "_get_request_predictor", return_value=self.predictor()):
            response = await self.client.post(
                "/api/predictor_models/predict", json={"model_id": 1065, "smiles": ["bad-smiles"]}
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["results"][0]["error"]["message"], "Invalid SMILES")

    async def test_model_storage_outage_remains_503(self):
        predictor = self.predictor()
        predictor.predictFromDB.side_effect = ModelArtifactCacheUnavailableError("private connection secret")
        with patch.object(self.helpers, "_get_request_predictor", return_value=predictor):
            response = await self.client.post(
                "/api/predictor_models/predict", json={"model_id": 1065, "smiles": ["CCO"]}
            )
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(response.json()["error"]["code"], "model_storage_unavailable")
        self.assertNotIn("private connection secret", response.text)

    async def test_experimental_canonical_and_legacy_routes_return_mongo_json(self):
        data = {"DTXSID3039242": {"properties": {"Boiling point": {"median_prop_value": 80.1, "prop_unit": "C"}}}}
        repository = Mock(spec=["close"])
        with patch.object(self.helpers.SearchAPI, "call_resolver_get", return_value=(
            [{"chemical": {"sid": "DTXSID3039242"}}], 200
        )), patch("db.project_data_store.get_project_repository", return_value=repository), patch(
            "util.exp_prop.fetch_property_values_grouped_by_chemical", return_value=data
        ) as fetch:
            for path in ("/api/predictor_models/experimental", "/api/experimental"):
                response = await self.client.get(path, params={"identifier": "benzene"})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertTrue(response.headers["content-type"].startswith("application/json"))
                self.assertEqual(response.json(), data)
        self.assertEqual(fetch.call_count, 2)
        fetch.assert_called_with(repository, ["DTXSID3039242"])
        self.assertEqual(repository.close.call_count, 2)

    async def test_experimental_html_contains_report_data(self):
        data = {"DTXSID3039242": {"properties": {"Boiling point": {"median_prop_value": 80.1, "prop_unit": "C", "records": []}}}}
        repository = Mock(spec=["close"])
        with patch.object(self.helpers.SearchAPI, "call_resolver_get", return_value=(
            [{"chemical": {"sid": "DTXSID3039242"}}], 200
        )), patch("db.project_data_store.get_project_repository", return_value=repository), patch(
            "util.exp_prop.fetch_property_values_grouped_by_chemical", return_value=data
        ):
            response = await self.client.get(
                "/api/predictor_models/experimental", params={"identifier": "benzene", "report_format": "html"}
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.headers["content-type"].startswith("text/html"))
        self.assertIn('id="propertyTable"', response.text)
        self.assertIn("DTXSID3039242", response.text)
        self.assertIn("Boiling point", response.text)
        self.assertNotIn('<div id="app">', response.text)
        repository.close.assert_called_once()

    async def test_experimental_invalid_identifier_is_404_and_missing_identifier_400(self):
        with patch.object(self.helpers.SearchAPI, "call_resolver_get", return_value=([], 404)):
            missing = await self.client.get("/api/predictor_models/experimental")
            unknown = await self.client.get("/api/predictor_models/experimental", params={"identifier": "unknown"})
        self.assertEqual(missing.status_code, 400, missing.text)
        self.assertEqual(unknown.status_code, 404, unknown.text)
        self.assertEqual(unknown.json()["error"]["code"], "not_found")

    async def test_experimental_storage_outage_is_503(self):
        with patch.object(self.helpers.SearchAPI, "call_resolver_get", return_value=(
            [{"chemical": {"sid": "DTXSID3039242"}}], 200
        )), patch("db.project_data_store.get_project_repository", side_effect=ProjectDataUnavailableError("private storage secret")):
            response = await self.client.get("/api/predictor_models/experimental", params={"identifier": "benzene"})
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(response.json()["error"]["code"], "experimental_storage_unavailable")
        self.assertNotIn("private storage secret", response.text)

    async def test_swagger_uses_gateway_route_and_documents_legacy_alias(self):
        response = await self.client.get("/api/predictor_models/swagger.yaml")
        self.assertEqual(response.status_code, 200, response.text)
        paths = response.json()["paths"]
        canonical = paths["/api/predictor_models/experimental"]["get"]
        legacy = paths["/api/experimental"]["get"]
        self.assertFalse(canonical.get("deprecated", False))
        self.assertTrue(legacy["deprecated"])
        self.assertNotEqual(canonical["operationId"], legacy["operationId"])
        parameter = next(item for item in canonical["parameters"] if item["name"] == "report_format")
        self.assertEqual(parameter["schema"]["default"], "json")
        self.assertIn("503", canonical["responses"])
