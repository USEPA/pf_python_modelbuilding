import ast
import importlib
import inspect
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from model_ws_utilities import call_build_model_with_preselected_descriptors, instantiateModel
from util.serialization_compat import deserialize_model, refresh_legacy_serialized_model, serialize_model


class ModelBuildingRegressionTests(unittest.TestCase):
    def build_model(self, frame):
        model = instantiateModel(frame.copy(), 1, "reg", False)
        model.build_model(False, False, cv=None, descriptor_names=["a", "b"])
        return model

    def test_continuous_model_builds_and_predicts(self):
        a = np.arange(8, dtype=float)
        b = np.array([1, 0, 2, 1, 4, 2, 1, 3], dtype=float)
        expected = 0.5 + 2 * a - 3 * b
        frame = pd.DataFrame({"id": np.arange(8), "Property": expected, "a": a, "b": b})

        tsv = frame.to_csv(index=False, sep="\t")
        model = call_build_model_with_preselected_descriptors(
            "reg", tsv, tsv, False, False, False,
            descriptor_names_tsv=["a", "b"], n_jobs=1, filterColumnsInBothSets=False,
        )

        self.assertFalse(model.is_binary)
        self.assertIsNone(model.num_categories)
        np.testing.assert_allclose(model.do_predictions(frame), expected, atol=1e-10)

    def test_binary_model_keeps_probability_predictions(self):
        labels = np.repeat([0, 1], 6)
        frame = pd.DataFrame({
            "id": np.arange(12), "Property": labels,
            "a": np.where(labels == 0, -3.0, 3.0), "b": np.tile([0, 1, 2], 4),
        })

        model = self.build_model(frame)
        predictions = model.do_predictions(frame)

        self.assertTrue(model.is_binary)
        self.assertEqual(model.num_categories, 2)
        self.assertTrue(np.all((predictions > 0) & (predictions < 1)))
        np.testing.assert_array_equal(np.rint(predictions), labels)

        del model.num_categories
        restored, _ = refresh_legacy_serialized_model(deserialize_model(serialize_model(model)))
        self.assertFalse(hasattr(restored, "num_categories"))
        np.testing.assert_allclose(restored.do_predictions(frame), predictions)

    def test_ternary_regression_model_uses_multiclass_solver(self):
        labels = np.repeat([0, 1, 2], 6)
        frame = pd.DataFrame({
            "id": np.arange(18), "Property": labels,
            "a": (labels - 1) * 3.0, "b": np.tile([0, 1, 2], 6),
        })

        model = self.build_model(frame)

        self.assertTrue(model.is_binary)
        self.assertEqual(model.num_categories, 3)
        np.testing.assert_array_equal(model.do_predictions(frame), labels)

    def test_database_statistics_import_does_not_require_tk(self):
        with patch.dict(sys.modules, {"_tkinter": None, "tkinter": None}):
            module = importlib.import_module("models.db_utilities.model_statistics_db")
            importlib.reload(module)
        self.assertTrue(callable(module.update_statistic_value))

    def test_dataset_helper_call_sites_match_signatures(self):
        from models.case_studies import run_model_building_db

        tree = ast.parse(Path(run_model_building_db.__file__).read_text())
        checked = 0
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "ModelBuilder"
                and node.func.attr in {"build_and_test_model", "crossvalidate"}
            ):
                continue
            signature = inspect.signature(getattr(run_model_building_db.ModelBuilder, node.func.attr))
            with self.subTest(method=node.func.attr, line=node.lineno):
                signature.bind(*[None for _ in node.args], **{kw.arg: None for kw in node.keywords})
            checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
