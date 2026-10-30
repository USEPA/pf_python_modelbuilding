import importlib
import json
import os
import sys
from types import ModuleType
from unittest import TestCase
from unittest.mock import Mock, patch

from util import exp_prop, helpers


class FakeSQLAlchemyError(Exception):
    pass


class ExperimentalDataTests(TestCase):
    def setUp(self):
        patch.dict(os.environ, {"PREDICTOR_DATA_BACKEND": "postgres"}).start()
        self.resolver = patch.object(
            helpers.SearchAPI, "call_resolver_get",
            return_value=([{"chemical": {"sid": "DTXSID9020584"}}], 200),
        ).start()
        self.addCleanup(patch.stopall)
        self.session = Mock()
        self.data = {
            "DTXSID9020584": {
                "smiles": "CCO",
                "properties": {"Boiling Point": {"prop_unit": "degC", "median_prop_value": 78.4, "records": []}},
            }
        }
        exceptions = ModuleType("sqlalchemy.exc")
        exceptions.SQLAlchemyError = FakeSQLAlchemyError
        self.optional_db = patch.dict(sys.modules, {"sqlalchemy.exc": exceptions})

    def test_rendering_import_needs_no_optional_db_packages_or_project_root(self):
        with patch.dict(os.environ, {"PROJECT_ROOT": ""}), patch.dict(
            sys.modules, {"sqlalchemy": None, "sqlalchemy.exc": None, "dotenv": None, "fontTools.t1Lib": None}
        ):
            module = importlib.reload(exp_prop)
            with patch.object(module.os, "makedirs") as makedirs:
                html = module.write_results_to_html(self.data, write_to_file=False)
                makedirs.assert_not_called()

        self.assertIn("Boiling Point", html)
        self.assertIn("DTXSID9020584", html)

    def test_json_response_fetches_resolved_sid_and_closes_session(self):
        with self.optional_db, patch("model_ws_db_utilities.getSession", return_value=self.session), patch.object(
            exp_prop, "fetch_property_values_grouped_by_chemical", return_value=self.data
        ) as fetch:
            response = helpers.make_experimental_db_response("CCO")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.loads(response.body), self.data)
        fetch.assert_called_once_with(self.session, ["DTXSID9020584"])
        self.session.close.assert_called_once_with()

    def test_html_response_renders_without_files_or_project_root(self):
        with self.optional_db, patch("model_ws_db_utilities.getSession", return_value=self.session), patch.object(
            exp_prop, "fetch_property_values_grouped_by_chemical", return_value=self.data
        ), patch.object(exp_prop, "PROJECT_ROOT", None), patch.object(exp_prop.os, "makedirs") as makedirs:
            response = helpers.make_experimental_db_response("CCO", "html")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.media_type, "text/html")
        self.assertIn("Boiling Point", response.body.decode())
        makedirs.assert_not_called()
        self.session.close.assert_called_once_with()

    def test_resolved_chemical_without_sid_returns_not_found_before_db_access(self):
        self.resolver.return_value = ([{"chemical": {"smiles": "CCO"}}], 200)
        with patch("model_ws_db_utilities.getSession") as get_session:
            response = helpers.make_experimental_db_response("CCO")
        self.assertEqual(response.status_code, 404)
        get_session.assert_not_called()

    def test_missing_optional_database_dependency_returns_service_unavailable(self):
        with patch.dict(sys.modules, {"sqlalchemy": None, "sqlalchemy.exc": None}):
            response = helpers.make_experimental_db_response("CCO")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(json.loads(response.body)["error"]["code"], "experimental_storage_unavailable")

    def test_missing_database_driver_returns_service_unavailable(self):
        with self.optional_db, patch("model_ws_db_utilities.getSession", side_effect=ModuleNotFoundError("psycopg2")):
            response = helpers.make_experimental_db_response("CCO")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("psycopg2", response.body.decode())

    def test_database_failure_closes_session_and_returns_generic_service_unavailable(self):
        with self.optional_db, patch("model_ws_db_utilities.getSession", return_value=self.session), patch.object(
            exp_prop, "fetch_property_values_grouped_by_chemical", side_effect=FakeSQLAlchemyError("private connection detail")
        ):
            response = helpers.make_experimental_db_response("CCO")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private connection detail", response.body.decode())
        self.session.close.assert_called_once_with()

    def test_non_database_errors_are_not_hidden_as_unavailable(self):
        with self.optional_db, patch("model_ws_db_utilities.getSession", return_value=self.session), patch.object(
            exp_prop, "fetch_property_values_grouped_by_chemical", side_effect=ValueError("bad data")
        ):
            with self.assertRaisesRegex(ValueError, "bad data"):
                helpers.make_experimental_db_response("CCO")
        self.session.close.assert_called_once_with()
