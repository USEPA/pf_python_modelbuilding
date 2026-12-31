import builtins
import runpy
import unittest
from unittest.mock import patch


class RuntimeOptionalDependencyTests(unittest.TestCase):
    def test_model_builder_import_does_not_require_pmml_reader(self):
        original_import = builtins.__import__

        def without_pmml_reader(name, *args, **kwargs):
            if name == "sklearn_pmml_model" or name.startswith("sklearn_pmml_model."):
                raise ModuleNotFoundError("Optional sklearn_pmml_model is not installed")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=without_pmml_reader):
            namespace = runpy.run_module("models.ModelBuilder", run_name="_model_builder_without_pmml")

        self.assertIn("Model", namespace)


if __name__ == "__main__":
    unittest.main()
