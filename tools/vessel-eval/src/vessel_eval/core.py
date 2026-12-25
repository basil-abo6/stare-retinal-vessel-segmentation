"""Image input and field-restricted segmentation metrics."""

import gzip
from pathlib import Path

import numpy as np
from PIL import Image

KEYS = ("tp", "tn", "fp", "fn")


def _binary(value, name):
    arr = np.asarray(value)
    if arr.ndim != 2 or not arr.size:
        raise ValueError(f"{name} must be a nonempty 2D mask")
    if arr.dtype.kind not in "buif":
        raise ValueError(f"{name} must be a numeric or boolean mask")
    if arr.dtype.kind == "b":
        return arr
    if not (np.all((arr == 0) | (arr == 1)) or np.all((arr == 0) | (arr == 255))):
        raise ValueError(
            f"{name} must use 0/1 or 0/255. Threshold score maps explicitly."
        )
    return arr != 0


def read_mask(path):
    """Read one binary L, 1 or integer image. Accept a gzip wrapper such as .ppm.gz."""
    path = Path(path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rb") as stream, Image.open(stream) as im:
        if im.mode not in ("1", "L", "I", "I;16", "I;16B", "I;16L"):
            raise ValueError(
                f"{path.name} has mode {im.mode}. Supply a single-channel mask."
            )
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError(f"{path.name} must have one frame")
        data = np.array(im)
    return _binary(data, path.name)


def _ratio(num, den):
    return num / den if den else None


def _score(tp, tn, fp, fn):
    n = tp + tn + fp + fn
    if n == 0:
        raise ValueError("field of view contains no pixels")
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "pixels": n,
        "dice": _ratio(2 * tp, 2 * tp + fp + fn),
        "iou": _ratio(tp, tp + fp + fn),
        "sensitivity": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "precision": _ratio(tp, tp + fp),
        "accuracy": (tp + tn) / n,
    }


def evaluate(prediction, reference, fov):
    """Return pixel counts and metrics. Undefined ratios are None."""
    p = _binary(prediction, "prediction")
    r = _binary(reference, "reference")
    m = _binary(fov, "fov")
    if p.shape != r.shape or m.shape != r.shape:
        raise ValueError(
            f"shapes differ: prediction={p.shape}, reference={r.shape}, fov={m.shape}"
        )
    p, r = p[m], r[m]
    tp = int(np.count_nonzero(p & r))
    fp = int(np.count_nonzero(p)) - tp
    fn = int(np.count_nonzero(r)) - tp
    return _score(tp, int(p.size) - tp - fp - fn, fp, fn)


def summarize(results):
    """Report pooled counts and per-case means with valid denominators per metric."""
    rows = list(results)
    if not rows:
        raise ValueError("at least one case is required")
    counts = [tuple(row[k] for k in KEYS) for row in rows]
    for row in counts:
        if any(type(n) is not int or n < 0 for n in row):
            raise ValueError("counts must be nonnegative integers")
    scores = [_score(*row) for row in counts]
    pooled = _score(*(sum(col) for col in zip(*counts)))
    means, valid = {}, {}
    for metric in (
        "dice",
        "iou",
        "sensitivity",
        "specificity",
        "precision",
        "accuracy",
    ):
        vals = [r[metric] for r in scores if r[metric] is not None]
        valid[metric] = len(vals)
        means[metric] = _ratio(sum(vals), len(vals))
    return {
        "cases": len(rows),
        "pooled": pooled,
        "case_mean": means,
        "defined_cases": valid,
    }
