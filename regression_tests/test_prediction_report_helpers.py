"""Run input-policy and deterministic report-repair tests in the CI image."""
import importlib
from pathlib import Path
import sys
import unittest


def load_tests(loader, _tests, _pattern):
    # The Docker context explicitly includes these modules and their CAS fakes.
    # Import directly because unrelated installed packages may own ``tests``.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    suite = unittest.TestSuite()
    for name in ("test_prediction_input_eligibility", "test_prediction_report_repair"):
        suite.addTests(loader.loadTestsFromModule(importlib.import_module(name)))
    return suite
