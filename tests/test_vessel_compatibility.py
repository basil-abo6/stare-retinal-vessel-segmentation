"""Cross-check the installed tool with STARE's existing evaluation function."""
import unittest

import numpy as np
from src.utils import compute_segmentation_metrics
from vessel_eval import evaluate


class Regression(unittest.TestCase):
    def test_compare_defined_metrics(self):
        random = np.random.default_rng(881)
        for i in range(250):
            p, g, field = random.integers(0, 2, size=(3, 20, 16)).astype(bool)
            # Ensure that all denominators are positive, including precision.
            p[0, :2] = g[0, :2] = [True, False]
            field[0, :2] = True
            original = compute_segmentation_metrics(p, g, field)
            new = evaluate(p, g, field)
            for key, value in original.items():
                with self.subTest(example=i, metric=key):
                    self.assertAlmostEqual(value, new[key.lower()], places=10)

    def test_zero_denominator_documented_difference(self):
        mask = np.zeros((4, 5), dtype=bool)
        field = ~mask
        self.assertEqual(compute_segmentation_metrics(mask, mask, field)["Dice"], 0)
        self.assertIsNone(evaluate(mask, mask, field)["dice"])
