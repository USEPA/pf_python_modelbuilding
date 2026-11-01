import copy
import unittest
import pandas as pd

from models.db_utilities.dataset_utilities_db import filter_training_cv_cohort, make_cv_for_base_training


class TrainingCohortCVTests(unittest.TestCase):
    def test_every_duplicate_identifier_is_held_out_together(self):
        base = pd.DataFrame({"ID": ["A", "A", "B", "C"], "Property": [1., 1., 2., 3.], "x": [4., 4., 5., 6.]})
        folds = {i: {"pred": base[base.ID == identifier].copy(), "train": base[base.ID != identifier].copy()} for i, identifier in enumerate(("A", "B", "C"), 1)}
        _, _, cv, _ = make_cv_for_base_training(base, folds)
        self.assertEqual(cv.test_fold.tolist(), [0, 0, 1, 2])
        for training, validation in cv.split():
            self.assertTrue(set(base.iloc[training].ID).isdisjoint(set(base.iloc[validation].ID)))

    def test_outlier_with_same_id_but_different_target_is_not_reintroduced(self):
        original = pd.DataFrame({"ID": ["A", "A", "B"], "Property": [1., 1000., 2.], "x": [4., 4., 5.]})
        base = original.iloc[[0, 2]].copy()
        folds = {1: {"train": original.copy(), "pred": original.copy(), "description": "original membership"}}
        filtered = filter_training_cv_cohort(base, folds)
        self.assertEqual(filtered[1]["train"].Property.tolist(), [1., 2.])
        self.assertEqual(filtered[1]["pred"].Property.tolist(), [1., 2.])
        self.assertEqual(filtered[1]["description"], "original membership")
        self.assertEqual(folds[1]["train"].Property.tolist(), [1., 1000., 2.])

    def test_descriptor_identity_and_retained_duplicate_counts_are_exact(self):
        base = pd.DataFrame({"ID": ["A", "A", " B"], "Property": [1., 1., 2.], "x": [4., 4., 5.]})
        supplied = pd.DataFrame({"ID": ["A", "A", "A", "A", "B", " B"], "Property": [1., 1., 1., 1., 2., 2.], "x": [99., 4., 4., 4., 5., 5.], "fold_only": [0, 1, 2, 3, 4, 5]})
        folds = {1: {"train": supplied.copy(), "pred": supplied.copy()}}
        filtered = filter_training_cv_cohort(base, folds)
        self.assertEqual(filtered[1]["train"].fold_only.tolist(), [1, 2, 5])
        self.assertEqual(filtered[1]["train"].ID.tolist(), ["A", "A", " B"])
        self.assertEqual(filtered[1]["train"].dtypes.tolist(), supplied.dtypes.tolist())

    def test_missing_descriptors_match_without_changing_the_original_frames(self):
        base = pd.DataFrame({"ID": ["A", "B"], "Property": [1., 2.], "x": [float("nan"), 5.]})
        folds = {1: {"train": base.iloc[[1, 0]].copy(), "pred": base.iloc[[0]].copy()}}
        before = copy.deepcopy(folds)
        filtered = filter_training_cv_cohort(base, folds)
        pd.testing.assert_frame_equal(filtered[1]["train"], folds[1]["train"])
        filtered[1]["train"].loc[0, "Property"] = 99.
        pd.testing.assert_frame_equal(folds[1]["train"], before[1]["train"])

    def test_missing_target_column_fails_instead_of_weakening_matching_to_id(self):
        base = pd.DataFrame({"ID": ["A"], "Property": [1.]})
        with self.assertRaises(ValueError):
            filter_training_cv_cohort(base, {1: {"train": pd.DataFrame({"ID": ["A"]}), "pred": base}})


if __name__ == "__main__":
    unittest.main()
