import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from util import missing_dsstox_records


class MissingDsstoxRecordsTests(unittest.TestCase):
    def test_bundled_identities_are_available_without_local_export(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"PROJECT_ROOT": root}):
            records = missing_dsstox_records._load_missing_dsstox_records_from_resources()
        self.assertEqual(len(records), 7)
        self.assertEqual(records["DTXCID201784601"]["sid"], "DTXSID2075055")
        self.assertEqual(records["DTXCID601783831"]["name"], "Endosulfan I")
        self.assertEqual(records["DTXCID501782911"]["smiles"], "CN1C[C@@]2(C=C)[C@@H]3C[C@H]4OC[C@@H]3[C@@H]1[C@@H]2[C@@]41C(=O)NC2=CC=CC=C12")

    def test_default_resource_is_relative_to_module_without_project_root(self):
        with tempfile.TemporaryDirectory() as root:
            resources = Path(root) / "resources"
            resources.mkdir()
            (resources / "dict_missing_dsstox_records.json").write_text(json.dumps({"custom-cid": {"sid": "custom-sid"}}))
            with patch.dict(os.environ, {}, clear=True), patch.object(missing_dsstox_records, "__file__", str(Path(root) / "util" / "missing_dsstox_records.py")):
                records = missing_dsstox_records._load_missing_dsstox_records_from_resources()
        self.assertEqual(records["custom-cid"]["sid"], "custom-sid")
        self.assertIn("DTXCID201784601", records)

    def test_project_root_export_can_update_identity(self):
        with tempfile.TemporaryDirectory() as root:
            resources = Path(root) / "resources"
            resources.mkdir()
            (resources / "dict_missing_dsstox_records.json").write_text(json.dumps({"DTXCID201784601": {"sid": "updated-sid"}}))
            with patch.dict(os.environ, {"PROJECT_ROOT": root}):
                records = missing_dsstox_records._load_missing_dsstox_records_from_resources()
        self.assertEqual(records["DTXCID201784601"]["sid"], "updated-sid")
        self.assertIn("DTXCID601783831", records)

    def test_invalid_exports_retain_bundled_identities(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"PROJECT_ROOT": root}):
            resources = Path(root) / "resources"
            resources.mkdir()
            resource = resources / "dict_missing_dsstox_records.json"
            for payload in ("invalid json", "null", "[]", '{"cid": null}'):
                with self.subTest(payload=payload):
                    resource.write_text(payload)
                    with self.assertLogs(level="WARNING"):
                        records = missing_dsstox_records._load_missing_dsstox_records_from_resources()
                    self.assertEqual(records["DTXCID601783831"]["sid"], "DTXSID9037539")

    def test_loading_identities_does_not_import_database_packages(self):
        root = Path(__file__).resolve().parents[1]
        script = """
import importlib.abc
import sys
class NoDatabasePackages(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'sqlalchemy', 'psycopg2', 'pymysql'}:
            raise AssertionError('Database import during identity loading: ' + fullname)
sys.meta_path.insert(0, NoDatabasePackages())
from util.missing_dsstox_records import _load_missing_dsstox_records_from_resources
assert _load_missing_dsstox_records_from_resources()['DTXCID201784601']['sid'] == 'DTXSID2075055'
"""
        result = subprocess.run([sys.executable, "-c", script], cwd=root, text=True, capture_output=True, env={**os.environ, "PROJECT_ROOT": str(root)})
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
