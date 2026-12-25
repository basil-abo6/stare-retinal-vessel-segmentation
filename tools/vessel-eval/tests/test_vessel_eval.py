import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image
from vessel_eval import evaluate, read_mask, summarize
from vessel_eval.cli import main


class Metrics(unittest.TestCase):
    def test_reference_counts(self):
        score = evaluate([[1, 1, 1, 0, 0, 0]], [[1, 0, 0, 1, 0, 0]], [[1] * 6])
        self.assertEqual([score[k] for k in ("tp", "tn", "fp", "fn")], [1, 2, 2, 1])
        for key, expected in {
            "dice": 2 / 5,
            "iou": 1 / 4,
            "sensitivity": 1 / 2,
            "specificity": 1 / 2,
            "precision": 1 / 3,
            "accuracy": 1 / 2,
        }.items():
            self.assertAlmostEqual(score[key], expected)

    def test_outside_field(self):
        self.assertEqual(evaluate([[1, 0]], [[255, 255]], [[255, 0]])["dice"], 1)

    def test_undefined(self):
        r = evaluate([[0]], [[0]], [[1]])
        self.assertIsNone(r["dice"])
        self.assertIsNone(r["precision"])
        self.assertEqual(r["accuracy"], 1.0)

    def test_empty_field(self):
        with self.assertRaisesRegex(ValueError, "no pixels"):
            evaluate([[0]], [[0]], [[0]])

    def test_reject_invalid(self):
        for bad in (
            [[1, 255]],
            [[0, 0.2]],
            [[np.nan, 1]],
            [[0, -1]],
            [[1]],
            [[[0, 1]]],
            [],
            [["0", "1"]],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate(bad, [[0, 1]], [[1, 1]])

    def test_pooled_and_mean_are_distinct(self):
        sm = summarize(
            [
                evaluate([[1]], [[1]], [[1]]),
                evaluate([[0, 0, 0]], [[1, 1, 1]], [[1, 1, 1]]),
            ]
        )
        self.assertEqual(sm["case_mean"]["accuracy"], 0.5)
        self.assertEqual(sm["pooled"]["accuracy"], 0.25)
        self.assertEqual(sm["defined_cases"]["precision"], 1)
        self.assertIsNone(sm["case_mean"]["specificity"])

    def test_empty_batch(self):
        with self.assertRaises(ValueError):
            summarize([])

    def test_reject_negative_counts(self):
        with self.assertRaises(ValueError):
            summarize([{"tp": 0, "tn": 1, "fp": -1, "fn": 1}])

    def test_reference_loop(self):
        rng = np.random.default_rng(42)
        for _ in range(100):
            p, r, m = rng.integers(0, 2, size=(3, 8, 9))
            m[0, 0] = 1
            vals = [(x, y) for x, y, v in zip(p.flat, r.flat, m.flat) if v]
            scores = evaluate(p, r, m)
            self.assertEqual(
                [scores[k] for k in ("tp", "tn", "fp", "fn")],
                [vals.count(pair) for pair in ((1, 1), (0, 0), (1, 0), (0, 1))],
            )


class CLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "samples.csv"
        self.im = Image.fromarray(np.array([[255, 0], [0, 255]], dtype="uint8"))
        self.im.save(self.root / "v.png")
        Image.new("L", (2, 2), 255).save(self.root / "f.png")

    def run_cmd(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main([str(x) for x in args])
        return rc, out.getvalue(), err.getvalue()

    def test_demo(self):
        rc, out, _ = self.run_cmd("demo")
        self.assertEqual(rc, 0)
        self.assertAlmostEqual(json.loads(out)["dice"], 2 / 3)

    def test_single(self):
        v = self.root / "v.png"
        rc, out, _ = self.run_cmd("score", v, v, self.root / "f.png")
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["tn"], 2)

    def test_gzip(self):
        payload = io.BytesIO()
        self.im.save(payload, format="PPM")
        target = self.root / "im.ah.ppm.gz"
        target.write_bytes(gzip.compress(payload.getvalue()))
        np.testing.assert_array_equal(read_mask(target), np.eye(2, dtype=bool))

    def test_multi_frame(self):
        path = self.root / "frames.tif"
        self.im.save(path, save_all=True, append_images=[self.im])
        with self.assertRaises(ValueError):
            read_mask(path)

    def test_color(self):
        p = self.root / "color.png"
        self.im.convert("RGB").save(p)
        with self.assertRaisesRegex(ValueError, "single-channel"):
            read_mask(p)

    def test_missing(self):
        rc, out, err = self.run_cmd("score", self.path, self.path, self.path)
        self.assertEqual(rc, 2)
        self.assertFalse(out)
        self.assertIn("samples.csv", err)

    def test_csv(self):
        self.path.write_text(
            "id,prediction,reference,fov\na,v.png,v.png,f.png\nb,f.png,v.png,f.png\n"
        )
        rc, out, _ = self.run_cmd("batch", self.path)
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["summary"]["pooled"]["fp"], 2)

    def test_bad_csv(self):
        row = "a,v.png,v.png,f.png\n"
        for data in ("", row + row, "a,,,\n", row + "b,v.png,v.png,f.png,other\n"):
            self.path.write_text("id,prediction,reference,fov\n" + data)
            rc, out, err = self.run_cmd("batch", self.path)
            self.assertEqual(rc, 2)
            self.assertFalse(out)
            self.assertTrue(err)
