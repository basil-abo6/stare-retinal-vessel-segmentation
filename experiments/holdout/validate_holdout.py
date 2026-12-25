"""Run the classical STARE baseline and a development-tuned alternative on disjoint images."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# This repository's original modules import one another directly from src.
SOURCE = Path(__file__).resolve().parents[2] / "src"
if not (SOURCE / "step4_spatial_filters.py").is_file():
    raise ImportError("Run inside the STARE project, with the original src directory.")
sys.path.insert(0, str(SOURCE))

from step2_preprocessing import preprocess_green_step2
from step3_histogram import apply_clahe_fov
from step4_spatial_filters import gabor_filter_bank, multiscale_line_detector
from step5_binarization_postproc import postprocess_vessel_mask, threshold_response
from utils import (
    DATA_DIR,
    SELECTED_IMAGES,
    compute_segmentation_metrics,
    generate_fov_mask,
    load_stare_case,
)

DEV = tuple(row[0] for row in SELECTED_IMAGES)
HOLDOUT = (
    "im0004",
    "im0077",
    "im0082",
    "im0236",
    "im0239",
    "im0291",
    "im0319",
    "im0324",
)
WEIGHTS = (0.0, 0.25, 0.5, 0.75)
FRACTIONS = (0.075, 0.09, 0.105, 0.12, 0.135)
METRICS = ("Dice", "IoU", "Sensitivity", "Specificity", "Precision", "Accuracy", "AUC")


def validate_split(dev, held):
    if len(dev) != 12 or len(held) != 8 or len(set(dev) | set(held)) != 20:
        raise ValueError("Expected 12 development images and 8 disjoint holdout images")


def features(rgb, use_gabor=True):
    field = generate_fov_mask(rgb)
    if not field.any():
        raise ValueError("Empty field of view")
    prepared = np.clip(np.rint(preprocess_green_step2(rgb, field)), 0, 255).astype(
        np.uint8
    )
    enhanced = apply_clahe_fov(prepared, field, 2.0, (4, 4))
    line = multiscale_line_detector(enhanced, field)
    gabor = gabor_filter_bank(enhanced, field) if use_gabor else None
    return field, line, gabor


def combine(field, line, gabor, weight):
    def zscore(response):
        pixels = response[field]
        return (response - pixels.mean()) / max(float(pixels.std()), 1e-8)

    if weight == 0:
        return zscore(line)
    return (1 - weight) * zscore(line) + weight * zscore(gabor)


def segment(score, field, fraction):
    values = score[field]
    if np.ptp(values) == 0:
        return np.zeros_like(field, dtype=bool)
    threshold = np.quantile(values, 1.0 - fraction)
    return postprocess_vessel_mask((score >= threshold) & field, field)


def choose(frame, dev):
    if (
        set(frame.case) != set(dev)
        or frame.duplicated(["case", "weight", "fraction"]).any()
    ):
        raise ValueError(
            "Tuning table must contain unique development cases per candidate"
        )
    if not np.isfinite(frame["Dice"]).all() or not frame["Dice"].between(0, 1).all():
        raise ValueError("Dice scores must be finite and between zero and one")
    grid = frame.groupby(["weight", "fraction"], as_index=False).agg(
        mean_dice=("Dice", "mean"), n=("Dice", "count")
    )
    if set(zip(grid.weight, grid.fraction)) != {
        (w, f) for w in WEIGHTS for f in FRACTIONS
    }:
        raise ValueError("Incomplete or unexpected search grid")
    if (grid.n != len(dev)).any():
        raise ValueError("Missing development score")
    return grid.sort_values(
        ["mean_dice", "weight", "fraction"], ascending=[False, True, True]
    ).reset_index(drop=True)


def tune(data_dir, out):
    rows = []
    for case in DEV:
        rgb, ah, _ = load_stare_case(case, data_dir)
        field, line, gabor = features(rgb)
        for w in WEIGHTS:
            response = combine(field, line, gabor, w)
            for frac in FRACTIONS:
                mask = segment(response, field, frac)
                scores = compute_segmentation_metrics(mask, ah, field)
                rows.append(
                    dict(case=case, weight=w, fraction=frac, Dice=scores["Dice"])
                )
        print("Development", case, flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "tuning_per_case.csv", index=False)
    grid = choose(scores, DEV)
    grid.to_csv(out / "tuning.csv", index=False)
    return float(grid.weight[0]), float(grid.fraction[0])


def paired_interval(differences):
    values = np.array(differences, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Expected at least two finite paired differences")
    rng = np.random.default_rng(42)
    means = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def evaluate(data_dir, out, weight, fraction):
    rows = []
    for split, ids in (("development", DEV), ("holdout", HOLDOUT)):
        for case in ids:
            rgb, ah, vk = load_stare_case(case, data_dir)
            field, line, gabor = features(rgb, use_gabor=weight != 0)
            score = combine(field, line, gabor, weight)
            baseline = postprocess_vessel_mask(
                threshold_response(line, field, "Triangle"), field
            )
            candidate = segment(score, field, fraction)
            for reference, truth in (("ah", ah), ("vk", vk)):
                for method, mask, response in (
                    ("baseline", baseline, line),
                    ("candidate", candidate, score),
                ):
                    metrics = compute_segmentation_metrics(mask, truth, field)
                    metrics["AUC"] = roc_auc_score(truth[field], response[field])
                    rows.append(
                        dict(
                            split=split,
                            case=case,
                            reference=reference,
                            method=method,
                            **metrics,
                        )
                    )
            print("Scored", split, case, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "per_image.csv", index=False)
    summary = frame.groupby(["split", "reference", "method"])[list(METRICS)].mean()
    summary.to_csv(out / "means.csv")
    print(summary.round(5).to_string())
    test = frame.query("split == 'holdout' and reference == 'ah'").pivot(
        index="case", columns="method", values="Dice"
    )
    delta = test.candidate - test.baseline
    report = {
        "mean_paired_Dice_change": float(delta.mean()),
        "improved_images": int((delta > 0).sum()),
        "total_images": len(delta),
        "paired_image_bootstrap_95_percent": paired_interval(delta),
    }
    (out / "paired.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory for this run"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    validate_split(DEV, HOLDOUT)
    for case in DEV + HOLDOUT:
        for directory, suffix in [
            ("images", ""),
            ("labels-ah", ".ah"),
            ("labels-vk", ".vk"),
        ]:
            path = args.data_dir / directory / f"{case}{suffix}.ppm.gz"
            if not path.is_file():
                parser.error(f"Missing input {path}")
    args.out.mkdir(exist_ok=False, parents=True)
    weight, fraction = tune(args.data_dir, args.out)
    params = {
        "development": DEV,
        "holdout": HOLDOUT,
        "gabor_weight": weight,
        "fraction": fraction,
        "versions": {
            p: version(p)
            for p in [
                "numpy",
                "pandas",
                "scikit-image",
                "scikit-learn",
                "scipy",
                "Pillow",
            ]
        },
        "opencv": cv2.__version__,
    }
    (args.out / "locked_config.json").write_text(
        json.dumps(params, indent=2) + "\n", encoding="utf-8"
    )
    print("Locked before holdout", params, flush=True)
    evaluate(args.data_dir, args.out, weight, fraction)


if __name__ == "__main__":
    main()
