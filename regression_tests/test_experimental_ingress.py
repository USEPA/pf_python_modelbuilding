"""The development legacy alias must not intercept other public API paths."""
from pathlib import Path
import re
import unittest
from urllib.parse import urlsplit

import yaml


class ExperimentalIngressTests(unittest.TestCase):
    def test_alias_matches_only_the_legacy_endpoint_and_preserves_its_path(self):
        manifest = Path(__file__).resolve().parents[1] / "deployment" / "experimental-dev-ingress.yaml"
        ingress, = list(yaml.safe_load_all(manifest.read_text()))
        self.assertEqual(ingress["kind"], "Ingress")
        self.assertEqual(ingress["metadata"]["namespace"], "models-dev")
        self.assertEqual(ingress["spec"]["ingressClassName"], "kong")
        rule, = ingress["spec"]["rules"]
        self.assertEqual(rule["host"], "cim-dev.sciencedataexperts.com")
        route, = rule["http"]["paths"]
        self.assertEqual(route["pathType"], "ImplementationSpecific")
        self.assertTrue(route["path"].startswith("/~/"))
        # Kong's URI regex matcher uses ngx.re's anchored "a" option;
        # re.match mirrors that start-of-path behavior without a literal ^.
        pattern = re.compile(route["path"][2:])
        for url in ("/api/experimental", "/api/experimental/", "/api/experimental?identifier=benzene&report_format=html"):
            with self.subTest(url=url):
                self.assertIsNotNone(pattern.match(urlsplit(url).path))
        for path in ("/", "/api/experimental-data", "/api/experimental/test", "/api/predictor_models/experimental", "/other/api/experimental"):
            with self.subTest(path=path):
                self.assertIsNone(pattern.match(path))
        self.assertEqual(route["backend"]["service"], {"name": "predictor-models", "port": {"number": 8080}})
        annotations = ingress["metadata"]["annotations"]
        self.assertEqual(annotations["konghq.com/strip-path"], "false")
        self.assertEqual(annotations["konghq.com/preserve-host"], "true")
        self.assertNotIn("konghq.com/rewrite", annotations)
