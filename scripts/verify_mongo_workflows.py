#!/usr/bin/env python3
"""Run bounded Mongo-only workflows offline, one clean process per suite.
Requires requirements_app_flask.txt. No credentials or live database are used.
"""
import contextlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SUITES = ('project_data_store', 'mongo_model_data', 'mongo_training_data',
          'mongo_report_data', 'mongo_runtime_fallback', 'mongo_initializer_readers',
          'mongo_case_study_data', 'mongo_split_data', 'training_cv_cohort', 'mongo_functional_workflows',
          'mongo_flask_runtime')


def child(suite):
    sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
    def denied(*args, **kwargs):
        raise AssertionError('Network forbidden in Mongo workflow regression tests')
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = denied
    with contextlib.redirect_stdout(sys.stderr):
        tests = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern=f'test_{suite}.py')
        result = unittest.TextTestRunner(verbosity=2).run(tests)
    record = dict(suite=suite, tests=result.testsRun, failures=len(result.failures),
                  errors=len(result.errors), skips=len(result.skipped))
    print(json.dumps(record), flush=True)
    return 0 if result.wasSuccessful() and result.testsRun and not result.skipped else 1


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--suite':
        if sys.argv[2] not in SUITES:
            raise ValueError('Unknown workflow suite')
        return child(sys.argv[2])
    failed = False
    for suite in SUITES:
        result = subprocess.run([sys.executable, __file__, '--suite', suite], cwd=ROOT)
        failed = failed or result.returncode != 0
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
