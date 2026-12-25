"""Small, deterministic tests for the public STARE implementation."""
import gzip
from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src import utils as u
from src.check_stare_data import check_case, main


class EvaluationTests(unittest.TestCase):
    def test_asymmetric_counts_and_ratios(self):
        # Inside the field, TP=2, FN=1, FP=2, TN=3. The final pixel is outside.
        pred = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]])
        gt = np.array([[1, 1, 1], [0, 0, 0], [0, 0, 0]])
        mask = np.ones_like(gt, dtype=bool)
        mask[2, 2] = False
        expected = dict(TP=2, FN=1, FP=2, TN=3, Sensitivity=2/3,
                        Specificity=3/5, Accuracy=5/8, Precision=1/2,
                        Dice=4/7, IoU=2/5)
        scores = u.compute_segmentation_metrics(pred, gt, mask)
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(scores[key], value, places=9)

    def test_roc_ignores_misleading_pixels_outside_field(self):
        truth = np.array([[1, 0, 1], [0, 1, 0]], dtype=bool)
        scores = np.array([[.9, .1, 0.], [.3, .7, 1.]])
        field = np.array([[1, 1, 0], [1, 1, 0]], dtype=bool)
        _, _, area = u.compute_roc_inside_fov(scores, truth, field)
        self.assertAlmostEqual(area, 1.0)

    def test_no_detected_vessels(self):
        truth = np.eye(3, dtype=bool)
        result = u.compute_segmentation_metrics(np.zeros_like(truth), truth, np.ones_like(truth))
        self.assertEqual(result["FN"], 3)
        self.assertEqual(result["Dice"], 0.0)
        self.assertAlmostEqual(result["Specificity"], 1.0)


class FieldTests(unittest.TestCase):
    def test_aperture_erosion(self):
        y, x = np.ogrid[:160, :160]
        rgb = np.zeros((160, 160, 3), dtype=np.uint8)
        rgb[(x-80)**2 + (y-80)**2 < 50**2] = 190
        original = u.generate_fov_mask(rgb, erode_radius=0)
        eroded = u.generate_fov_mask(rgb)
        self.assertTrue(eroded[80, 80])
        self.assertFalse(eroded[0, 0])
        self.assertFalse((eroded & ~original).any())
        self.assertLess(eroded.sum(), original.sum())

    def test_padding_preserves_interior(self):
        img = np.arange(144, dtype=float).reshape(12, 12)
        field = np.zeros_like(img, dtype=bool)
        field[3:9, 3:9] = True
        img[~field] = 0
        result = u.pad_fov_border(img, field)
        np.testing.assert_array_equal(result[field], img[field])
        self.assertTrue(np.all(result[~field] > 0))

    def test_empty_and_full_fields(self):
        img = np.arange(16).reshape(4, 4)
        for value in (True, False):
            result = u.pad_fov_border(img, np.full(img.shape, value))
            np.testing.assert_array_equal(result, img)
            self.assertFalse(np.shares_memory(result, img))


class CaseTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.case = u.SELECTED_IMAGES[0][0]
        self.rgb = np.full((9, 9, 3), (130, 70, 30), dtype=np.uint8)
        self.mask = np.eye(9, dtype=np.uint8) * 255
        self.save("images", "", self.rgb)
        self.save("labels-ah", ".ah", self.mask)
        self.save("labels-vk", ".vk", self.mask[:, ::-1])

    def save(self, folder, suffix, array):
        path = self.root / folder / f"{self.case}{suffix}.ppm.gz"
        path.parent.mkdir(exist_ok=True)
        data = io.BytesIO()
        Image.fromarray(array).save(data, format="PPM")
        path.write_bytes(gzip.compress(data.getvalue()))

    def test_rgb_and_observers_are_distinct(self):
        rgb, ah, vk = u.load_stare_case(self.case, self.root)
        np.testing.assert_array_equal(rgb, self.rgb)
        np.testing.assert_array_equal(ah, self.mask > 0)
        np.testing.assert_array_equal(vk, self.mask[:, ::-1] > 0)
        self.assertEqual(check_case(self.case, self.root), [])

    def test_wrong_shape(self):
        self.save("labels-ah", ".ah", self.mask[:-1])
        self.assertIn("ah mask shape", check_case(self.case, self.root)[0])

    def test_constant_mask(self):
        self.save("labels-vk", ".vk", np.zeros_like(self.mask))
        self.assertIn("vk mask needs", check_case(self.case, self.root)[0])

    def test_corrupt_gzip(self):
        next((self.root / "images").iterdir()).write_bytes(b"broken file")
        self.assertIn("cannot load", check_case(self.case, self.root)[0])

    def test_exit_status_for_one_valid_case_and_missing_cases(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            args = ["--data-dir", str(self.root)]
            self.assertEqual(main(args + ["--case", self.case]), 0)
            self.assertEqual(main(args), 1)
            self.assertIn(u.SELECTED_IMAGES[1][0], errors.getvalue())


if __name__ == "__main__":
    unittest.main()
