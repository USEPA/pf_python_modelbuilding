"""Offline regression gate. XML goes to stdout; diagnostics go to stderr.
Run from the repository root: python regression_tests/run.py > regression.xml
"""
import contextlib
import os
from pathlib import Path
import socket
import sys
import time
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

def deny_network(*args, **kwargs):
    raise AssertionError('Network access is forbidden in the isolated regression gate')

socket.socket.connect = deny_network
socket.socket.connect_ex = deny_network
socket.create_connection = deny_network

class Result(unittest.TextTestResult):
    def startTest(self, test):
        super().startTest(test)
        self.started = time.monotonic()
        self.case = ET.SubElement(report, 'testcase', classname=test.__class__.__module__ + '.' + test.__class__.__name__, name=test._testMethodName)
    def stopTest(self, test):
        self.case.set('time', str(time.monotonic() - self.started))
        super().stopTest(test)
    def addFailure(self, test, err):
        super().addFailure(test, err)
        ET.SubElement(self.case, 'failure').text = self._exc_info_to_string(err, test)
    def addError(self, test, err):
        super().addError(test, err)
        ET.SubElement(self.case, 'error').text = self._exc_info_to_string(err, test)
    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        ET.SubElement(self.case, 'skipped', message=reason)
    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err:
            tag = 'failure' if issubclass(err[0], test.failureException) else 'error'
            problem = self.case.find(tag)
            if problem is None:
                problem = ET.SubElement(self.case, tag)
            problem.text = (problem.text or '') + str(subtest) + '\n' + self._exc_info_to_string(err, test)

report = ET.Element('testsuite', name='models-regressions')
started = time.monotonic()
with contextlib.redirect_stdout(sys.stderr):
    suite = unittest.defaultTestLoader.discover('regression_tests', pattern='test_*.py')
    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=2, resultclass=Result).run(suite)
report.set('time', str(time.monotonic() - started))
report.set('tests', str(result.testsRun))
report.set('failures', str(len(report.findall('testcase/failure'))))
report.set('errors', str(len(report.findall('testcase/error'))))
report.set('skipped', str(len(result.skipped)))
print(ET.tostring(report, encoding='unicode'))
sys.exit(0 if result.wasSuccessful() and result.testsRun > 0 and not result.skipped else 1)
