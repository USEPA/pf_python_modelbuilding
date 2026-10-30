"""Exercise API startup with the production image's dependencies and no services."""
import unittest

import httpx


class ApiStartupRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from app import app

        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_version_route_starts_without_database_or_model_storage(self):
        response = await self.client.get("/api/predictor_models/version")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["id"], "predictor_models")

    async def test_openapi_contract_is_available(self):
        response = await self.client.get("/api/predictor_models/swagger.yaml")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("/predict", response.text)

    async def test_prediction_route_rejects_missing_chemical_without_services(self):
        response = await self.client.get(
            "/api/predictor_models/predict", params={"model_id": 1065}
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["error"]["code"], "bad_request")

