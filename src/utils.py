"""Core utilities for STARE retinal vessel segmentation."""

from __future__ import annotations

import gzip
import io
import pathlib
import random
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from sklearn.metrics import auc, roc_curve

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = PROJECT_ROOT / "figures"
RES_DIR = PROJECT_ROOT / "results"

# 12 curated STARE images: 6 Healthy (code 0) + 6 diverse Pathological cases.
# Excluded im0077 because STARE all-mg-codes.txt marks it with conflicting
# annotation: "0 10 Normal AND Hypertensive Retinopathy [V: How could it be?]".
SELECTED_IMAGES: List[Tuple[str, str, str, str]] = [
    ("im0081", "0",    "Normal",                                                      "Healthy"),
    ("im0162", "0",    "Normal",                                                      "Healthy"),
    ("im0163", "0",    "Normal",                                                      "Healthy"),
    ("im0235", "0",    "Normal",                                                      "Healthy"),
    ("im0240", "0",    "Normal",                                                      "Healthy"),
    ("im0255", "0",    "Normal",                                                      "Healthy"),
    ("im0001", "7",    "Background Diabetic Retinopathy",                             "Pathological"),
    ("im0002", "13 9", "Choroidal Neovascularization & Arteriosclerotic Retinopathy", "Pathological"),
    ("im0003", "14",   "Large Drusen & Geographic Atrophy (RPE)",                     "Pathological"),
    ("im0005", "3 5",  "Central Retinal Artery & Vein Occlusion",                     "Pathological"),
    ("im0044", "14",   "Retinitis (Chorioretinal Lesion)",                            "Pathological"),
    ("im0139", "7",    "Background Diabetic Retinopathy",                             "Pathological"),
]


def load_stare_case(img_id: str, data_dir: pathlib.Path = DATA_DIR) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load RGB fundus image, primary GT (ah), and secondary observer (vk)."""
    img_path = data_dir / "images" / f"{img_id}.ppm.gz"
    ah_path = data_dir / "labels-ah" / f"{img_id}.ah.ppm.gz"
    vk_path = data_dir / "labels-vk" / f"{img_id}.vk.ppm.gz"

    with gzip.open(img_path, "rb") as f:
        rgb = np.array(Image.open(io.BytesIO(f.read())), dtype=np.uint8)
    with gzip.open(ah_path, "rb") as f:
        ah = np.array(Image.open(io.BytesIO(f.read()))) > 0
    with gzip.open(vk_path, "rb") as f:
        vk = np.array(Image.open(io.BytesIO(f.read()))) > 0
    return rgb, ah, vk


def generate_fov_mask(rgb: np.ndarray, erode_radius: int = 6) -> np.ndarray:
    """Automatically generate an eroded Field-of-View (FOV) mask from RGB image.

    Pipeline:
      1. Grayscale conversion + 7x7 Gaussian smoothing.
      2. Bounded adaptive threshold max(38, 0.48 * Otsu) to separate dark
         digitization margins from the retinal aperture.
      3. Morphological opening (19x19 ellipse) to break thin scanner bridges.
      4. Largest connected component selection + closing (25x25) + hole fill.
      5. Border erosion (radius=6 px) to exclude FOV rim transition artifacts.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    otsu_t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(38.0, 0.48 * float(otsu_t))

    mask = (blur > thresh).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest).astype(np.uint8)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = binary_fill_holes(mask).astype(np.uint8)

    k_erode = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * erode_radius + 1, 2 * erode_radius + 1)
    )
    mask = cv2.erode(mask, k_erode, iterations=1)
    return mask.astype(bool)


def pad_fov_border(image: np.ndarray, fov_mask: np.ndarray, iterations: int = 35) -> np.ndarray:
    """Fast FOV boundary extrapolation to eliminate step-edge filter artifacts.

    Uses nearest-boundary Euclidean distance extension followed by exterior-only
    Gaussian smoothing so interior pixels are untouched while the perimeter transitions
    smoothly outward.
    """
    img_f = image.astype(np.float64)
    mask = fov_mask.astype(bool)
    if mask.all() or not mask.any():
        return img_f.copy()
    _, indices = distance_transform_edt(~mask, return_indices=True)
    extrap = img_f[indices[0], indices[1]]
    if iterations > 0:
        # Smooth only the extrapolated exterior while preserving exact FOV interior
        sigma = max(2.0, min(8.0, iterations / 5.0))
        blurred = cv2.GaussianBlur(extrap, (0, 0), sigmaX=sigma)
        out = np.where(mask, img_f, blurred)
        return out
    return extrap


def compute_segmentation_metrics(pred: np.ndarray, gt: np.ndarray, fov_mask: np.ndarray) -> Dict[str, float]:
    """Compute pixel-level binary segmentation metrics strictly inside fov_mask."""
    p = pred[fov_mask].astype(bool)
    g = gt[fov_mask].astype(bool)

    tp = int(np.sum(p & g))
    tn = int(np.sum((~p) & (~g)))
    fp = int(np.sum(p & (~g)))
    fn = int(np.sum((~p) & g))

    eps = 1e-12
    sens = tp / (tp + fn + eps)
    spec = tn / (tn + fp + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    prec = tp / (tp + fp + eps)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Sensitivity": float(sens),
        "Specificity": float(spec),
        "Accuracy": float(acc),
        "Precision": float(prec),
        "Dice": float(dice),
        "IoU": float(iou),
    }


def compute_roc_inside_fov(score_map: np.ndarray, gt: np.ndarray, fov_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute ROC curve (FPR, TPR) and AUC strictly inside fov_mask."""
    y_true = gt[fov_mask].astype(np.uint8)
    y_score = score_map[fov_mask].astype(np.float64)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = float(auc(fpr, tpr))
    return fpr, tpr, roc_auc
