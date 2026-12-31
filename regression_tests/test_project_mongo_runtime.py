"""Run the synthetic permanent-Mongo suites in the production regression gate."""
import importlib
from pathlib import Path
import sys
import unittest


def load_tests(loader, _tests, _pattern):
    # Import by module name: an installed ``tests`` package can shadow this
    # repository's test directory, which intentionally has no __init__.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    suite = unittest.TestSuite()
    for name in ("test_project_data_store", "test_mongo_model_data", "test_mongo_runtime_fallback"):
        suite.addTests(loader.loadTestsFromModule(importlib.import_module(name)))
    return suite
