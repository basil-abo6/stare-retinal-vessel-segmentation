"""Step 5: Binarization (Otsu, Isodata, Triangle, Hysteresis) and morphological post-processing."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2
from skimage.filters import (
    apply_hysteresis_threshold,
    threshold_isodata,
    threshold_otsu,
    threshold_triangle,
)
from skimage.measure import label, regionprops
from skimage.morphology import closing, disk

from step2_preprocessing import preprocess_green_step2
from step3_histogram import apply_clahe_fov
from step4_spatial_filters import multiscale_line_detector
from utils import (
    FIG_DIR,
    RES_DIR,
    SELECTED_IMAGES,
    compute_segmentation_metrics,
    generate_fov_mask,
    load_stare_case,
)


def remove_small_cc(mask: np.ndarray, min_area: int = 80) -> np.ndarray:
    """Version-safe connected-component area filter using OpenCV."""
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = np.zeros_like(mask, dtype=bool)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lbl == i] = True
    return out


def fill_small_holes(mask: np.ndarray, max_hole_area: int = 15) -> np.ndarray:
    """Fill tiny interior vessel holes (e.g. central light reflex gaps) cleanly."""
    inv = (~mask).astype(np.uint8)
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    out = mask.copy()
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] <= max_hole_area:
            # Avoid filling exterior background
            x, y, w, h, _ = stats[i]
            if x > 0 and y > 0 and (x + w) < mask.shape[1] and (y + h) < mask.shape[0]:
                out[lbl == i] = True
    return out


def remove_compact_blobs(mask: np.ndarray, max_blob_area: int = 400, min_ecc: float = 0.80, min_sol: float = 0.65) -> np.ndarray:
    """Remove compact round false-positive blobs (e.g. exudate/drusen clusters) while keeping elongated vessels."""
    lbl = label(mask)
    out = mask.copy()
    for reg in regionprops(lbl):
        if reg.area < max_blob_area and reg.eccentricity < min_ecc and reg.solidity > min_sol:
            out[lbl == reg.label] = False
    return out


def postprocess_vessel_mask(raw_binary: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """Full morphological cleaning pipeline strictly masked to FOV."""
    b = raw_binary & fov
    b = remove_small_cc(b, min_area=80)
    b = closing(b, disk(1)) & fov
    b = fill_small_holes(b, max_hole_area=15) & fov
    b = remove_compact_blobs(b, max_blob_area=400, min_ecc=0.80, min_sol=0.65) & fov
    return b


def threshold_response(resp: np.ndarray, fov: np.ndarray, method: str) -> np.ndarray:
    """Apply thresholding strictly using intensity distribution inside fov."""
    vals = resp[fov]
    if method == "Otsu":
        t = float(threshold_otsu(vals))
        return (resp >= t) & fov
    elif method == "Isodata":
        t = float(threshold_isodata(vals))
        return (resp >= t) & fov
    elif method == "Triangle":
        t = float(threshold_triangle(vals))
        return (resp >= t) & fov
    elif method == "Hysteresis":
        med = float(np.median(vals))
        t_otsu = float(threshold_otsu(vals))
        th = t_otsu + 0.03 * (1.0 - t_otsu)
        tl = med + 0.65 * (th - med)
        return apply_hysteresis_threshold(resp, tl, th) & fov
    else:
        raise ValueError(f"Unknown thresholding method: {method}")


def run_step5(clip_limit: float = 2.0, tile_grid: tuple[int, int] = (4, 4)) -> tuple[pd.DataFrame, pd.DataFrame]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    thresh_methods = ["Otsu", "Isodata", "Triangle", "Hysteresis"]
    thresh_rows = []
    clean_ablation_rows = []

    cache = []
    for img_id, _, _, group in SELECTED_IMAGES:
        rgb, ah, _ = load_stare_case(img_id)
        fov = generate_fov_mask(rgb)
        corr_u8 = np.clip(np.rint(preprocess_green_step2(rgb, fov)), 0, 255).astype(np.uint8)
        clahe_img = apply_clahe_fov(corr_u8, fov, clip_limit, tile_grid)
        resp = multiscale_line_detector(clahe_img, fov)
        cache.append((img_id, group, rgb, ah, fov, resp))

        for tm in thresh_methods:
            raw_b = threshold_response(resp, fov, tm)
            clean_b = postprocess_vessel_mask(raw_b, fov)
            m = compute_segmentation_metrics(clean_b, ah, fov)
            m.update({"image_id": img_id, "group": group, "threshold": tm})
            thresh_rows.append(m)

        # Before/after morphological cleaning ablation on chosen Triangle threshold
        b0 = threshold_response(resp, fov, "Triangle")
        b1 = remove_small_cc(b0, min_area=80)
        b2 = closing(b1, disk(1)) & fov
        b2 = fill_small_holes(b2, max_hole_area=15) & fov
        b3 = remove_compact_blobs(b2, max_blob_area=400, min_ecc=0.80, min_sol=0.65) & fov

        for stage_name, mask_stage in [
            ("Raw_Triangle", b0),
            ("+SmallCC_Remove", b1),
            ("+Closing_HoleFill", b2),
            ("+BlobFilter_Final", b3),
        ]:
            ms = compute_segmentation_metrics(mask_stage, ah, fov)
            ms.update({"image_id": img_id, "group": group, "stage": stage_name})
            clean_ablation_rows.append(ms)

    df_th = pd.DataFrame(thresh_rows)
    df_th.to_csv(RES_DIR / "step5_threshold_comparison_per_image.csv", index=False)

    df_cl = pd.DataFrame(clean_ablation_rows)
    df_cl.to_csv(RES_DIR / "step5_cleaning_ablation_per_image.csv", index=False)

    print("=== STEP 5A: THRESHOLDING COMPARISON ON MSLD (n=12, AFTER CLEANING, INSIDE FOV) ===")
    for tm in thresh_methods:
        sub = df_th[df_th["threshold"] == tm]
        print(
            f"{tm:11s} | Sens={sub['Sensitivity'].mean():.3f}+/-{sub['Sensitivity'].std():.3f} | "
            f"Spec={sub['Specificity'].mean():.3f}+/-{sub['Specificity'].std():.3f} | "
            f"Acc={sub['Accuracy'].mean():.3f}+/-{sub['Accuracy'].std():.3f} | "
            f"Prec={sub['Precision'].mean():.3f} | "
            f"Dice={sub['Dice'].mean():.3f}+/-{sub['Dice'].std():.3f} | "
            f"IoU={sub['IoU'].mean():.3f}"
        )

    print("\n=== STEP 5B: MORPHOLOGICAL POST-PROCESSING ABLATION (MSLD + TRIANGLE, n=12) ===")
    for st in ["Raw_Triangle", "+SmallCC_Remove", "+Closing_HoleFill", "+BlobFilter_Final"]:
        sub = df_cl[df_cl["stage"] == st]
        print(
            f"{st:18s} | FP={sub['FP'].mean():.0f} | FN={sub['FN'].mean():.0f} | "
            f"Sens={sub['Sensitivity'].mean():.3f} | Spec={sub['Specificity'].mean():.3f} | "
            f"Prec={sub['Precision'].mean():.3f} | Dice={sub['Dice'].mean():.3f} | IoU={sub['IoU'].mean():.3f}"
        )

    # Figure 5: Binarization comparison & before/after morphological cleaning on im0001 (BDR with exudates)
    # Using im0001 clearly showcases removal of exudate/noise false positives!
    ex = [c for c in cache if c[0] == "im0001"][0]
    img_id, _, rgb_ex, ah_ex, fov_ex, resp_ex = ex
    b_otsu = postprocess_vessel_mask(threshold_response(resp_ex, fov_ex, "Otsu"), fov_ex)
    b_hyst = postprocess_vessel_mask(threshold_response(resp_ex, fov_ex, "Hysteresis"), fov_ex)
    b_tri_raw = threshold_response(resp_ex, fov_ex, "Triangle")
    b_tri_clean = postprocess_vessel_mask(b_tri_raw, fov_ex)
    removed_fp = b_tri_raw & (~b_tri_clean)

    # Color visualization of before/after cleaning: kept in white, removed artifacts in red, added gap-fills in cyan
    added_px = b_tri_clean & (~b_tri_raw)
    clean_vis = np.zeros((*fov_ex.shape, 3), dtype=np.uint8)
    clean_vis[b_tri_clean] = [255, 255, 255]
    clean_vis[removed_fp] = [255, 60, 60]
    clean_vis[added_px] = [0, 220, 255]

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.8))
    panels = [
        ("RGB Fundus (im0001, BDR Exudates)", rgb_ex, None),
        ("MSLD Continuous Response", np.where(fov_ex, resp_ex, 0.0), "inferno"),
        ("Ground Truth (ah)", ah_ex.astype(float), "gray"),
        ("Otsu + Post-Processing", b_otsu.astype(float), "gray"),
        ("Hysteresis + Post-Processing", b_hyst.astype(float), "gray"),
        ("Triangle Cleaning (White=Kept, Red=Removed)", clean_vis, None),
    ]
    for ax, (title, im_d, cmap) in zip(axes.ravel(), panels):
        if cmap is None:
            ax.imshow(im_d)
        else:
            ax.imshow(im_d, cmap=cmap)
        ax.set_title(title, fontsize=10.2, pad=5)
        ax.axis("off")

    fig.suptitle("Binarization Strategies & Morphological Artifact Removal on STARE im0001", fontsize=12.5, y=0.97)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02, wspace=0.05, hspace=0.14)
    plt.savefig(FIG_DIR / "fig5_binarization_postproc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return df_th, df_cl


if __name__ == "__main__":
    run_step5()
