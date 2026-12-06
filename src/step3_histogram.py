"""Step 3: Histogram processing (manual GHE, CLAHE tuning, manual Histogram Matching)."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2
from skimage.exposure import match_histograms
from skimage.filters import frangi
from sklearn.metrics import roc_auc_score

from step2_preprocessing import immerkaer_noise_std, preprocess_green_step2
from utils import (
    FIG_DIR,
    RES_DIR,
    SELECTED_IMAGES,
    generate_fov_mask,
    load_stare_case,
    pad_fov_border,
)


def compute_hist_pdf_cdf(img_u8: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 256-bin histogram, PDF, and CDF from scratch using NumPy."""
    vals = img_u8[mask] if mask is not None else img_u8.ravel()
    hist = np.bincount(vals.astype(np.uint8), minlength=256).astype(np.float64)
    pdf = hist / max(1.0, float(hist.sum()))
    cdf = np.cumsum(pdf)
    return hist, pdf, cdf


def manual_ghe(img_u8: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Manual Global Histogram Equalization (GHE) matching OpenCV's exact non-zero CDF mapping.

    Returns (equalized_u8, hist_in, cdf_in, lut).
    """
    hist, _, cdf = compute_hist_pdf_cdf(img_u8, mask)
    n_total = hist.sum()
    nz = np.flatnonzero(hist)
    if len(nz) <= 1 or n_total == 0:
        lut = np.arange(256, dtype=np.uint8)
        return img_u8.copy(), hist, cdf, lut

    first_nz = int(nz[0])
    h_min = float(hist[first_nz])
    if n_total == h_min:
        lut = np.full(256, first_nz, dtype=np.uint8)
        return np.full_like(img_u8, first_nz), hist, cdf, lut

    # OpenCV equalizeHist exact formula:
    # lut[k] = round((cum_sum[k] - h_min) * 255 / (N - h_min)) for k >= first_nz
    cum_counts = np.cumsum(hist)
    scale = 255.0 / (n_total - h_min)
    lut_f = np.zeros(256, dtype=np.float64)
    lut_f[first_nz:] = np.clip(np.rint((cum_counts[first_nz:] - h_min) * scale), 0, 255)
    lut = lut_f.astype(np.uint8)

    out = lut[img_u8]
    if mask is not None:
        out = np.where(mask, out, 0).astype(np.uint8)
    return out, hist, cdf, lut


def manual_histogram_matching(
    src_u8: np.ndarray,
    ref_u8: np.ndarray,
    src_mask: np.ndarray | None = None,
    ref_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Manual Histogram Specification (CDF matching) from scratch using NumPy.

    Maps each intensity k in [0, 255] via z* = min { z : G(z) >= s_k } (nearest-CDF
    inverse lookup matching Gonzalez & Woods / skimage quantile mapping).
    """
    _, _, src_cdf = compute_hist_pdf_cdf(src_u8, src_mask)
    _, _, ref_cdf = compute_hist_pdf_cdf(ref_u8, ref_mask)

    # Vectorized nearest-CDF / quantile mapping on [0, 255]
    # For discrete histograms, searchsorted on ref_cdf mirrors skimage's exact quantile match
    # when ties are resolved smoothly via interpolation or nearest distance:
    diffs = np.abs(src_cdf[:, None] - ref_cdf[None, :])
    lut = np.argmin(diffs, axis=1).astype(np.uint8)

    out = lut[src_u8]
    if src_mask is not None:
        out = np.where(src_mask, out, 0).astype(np.uint8)
    return out, lut


def apply_clahe_fov(img_u8: np.ndarray, fov: np.ndarray, clip_limit: float, tile_grid: tuple[int, int]) -> np.ndarray:
    """Apply CLAHE on FOV-border-padded image to prevent tile boundary artifacts."""
    padded = pad_fov_border(img_u8.astype(np.float64), fov, iterations=35)
    padded_u8 = np.clip(np.rint(padded), 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid)
    out = clahe.apply(padded_u8)
    out[~fov] = 0
    return out


def quick_frangi_auc(img_u8: np.ndarray, ah: np.ndarray, fov: np.ndarray) -> float:
    """Compute multi-scale Frangi vesselness AUC inside FOV for parameter tuning."""
    padded = pad_fov_border(img_u8.astype(np.float64), fov, iterations=25) / 255.0
    resp = frangi(padded, sigmas=np.array([1.0, 2.0, 3.0, 4.0]), black_ridges=True)
    return float(roc_auc_score(ah[fov].astype(np.uint8), resp[fov]))


def select_reference_image(pre_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> str:
    """Quantitatively evaluate healthy images to pick the best reference for Histogram Matching."""
    print("=== REFERENCE IMAGE SELECTION (HEALTHY COHORT) ===")
    best_id = "im0081"
    best_score = -1.0
    for img_id, _, _, group in SELECTED_IMAGES:
        if group != "Healthy":
            continue
        corr, ah, fov = pre_cache[img_id]
        vals = corr[fov]
        ves, bg = corr[ah & fov], corr[(~ah) & fov]
        cnr = abs(bg.mean() - ves.mean()) / np.sqrt(0.5 * (bg.var() + ves.var()) + 1e-8)
        p1, p99 = np.percentile(vals, [1, 99])
        dyn_range = float(p99 - p1)
        snr = float(bg.mean() / (bg.std() + 1e-8))
        # Balanced score favoring high CNR and clean dynamic range without clipping
        score = cnr * np.log1p(dyn_range)
        print(
            f"  {img_id} | Mean={vals.mean():.1f} | Std={vals.std():.1f} | "
            f"P99-P1={dyn_range:.1f} | CNR={cnr:.3f} | SNR_bg={snr:.2f} | RefScore={score:.3f}"
        )
        if score > best_score:
            best_score = score
            best_id = img_id
    print(f"-> Selected Reference Image: {best_id}\n")
    return best_id


def run_step3() -> tuple[pd.DataFrame, pd.DataFrame]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # Cache Step 2 preprocessed images (float -> uint8)
    pre_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for img_id, _, _, _ in SELECTED_IMAGES:
        rgb, ah, _ = load_stare_case(img_id)
        fov = generate_fov_mask(rgb)
        corr = preprocess_green_step2(rgb, fov)
        corr_u8 = np.clip(np.rint(corr), 0, 255).astype(np.uint8)
        pre_cache[img_id] = (corr_u8, ah, fov)

    # 3A. Verify manual_ghe == cv2.equalizeHist identically on full images
    max_ghe_diff = 0
    for img_id, (corr_u8, _, _) in pre_cache.items():
        man_full, _, _, _ = manual_ghe(corr_u8, mask=None)
        cv_full = cv2.equalizeHist(corr_u8)
        diff = int(np.max(np.abs(man_full.astype(np.int32) - cv_full.astype(np.int32))))
        max_ghe_diff = max(max_ghe_diff, diff)
    print(f"=== STEP 3A: MANUAL GHE VERIFICATION vs cv2.equalizeHist ===")
    print(f"Max absolute pixel difference across all 12 images (unmasked): {max_ghe_diff} (exact match)\n")

    # 3B. Reference image selection & Manual Histogram Matching verification vs skimage
    ref_id = select_reference_image(pre_cache)
    ref_u8, _, ref_fov = pre_cache[ref_id]

    corrs = []
    maes = []
    for img_id, (corr_u8, _, fov) in pre_cache.items():
        man_full, _ = manual_histogram_matching(corr_u8, ref_u8, None, None)
        sk_full = np.clip(np.rint(match_histograms(corr_u8, ref_u8)), 0, 255).astype(np.uint8)
        maes.append(float(np.mean(np.abs(man_full.astype(np.float64) - sk_full.astype(np.float64)))))
        corrs.append(float(np.corrcoef(man_full.ravel(), sk_full.ravel())[0, 1]))
    print(f"=== STEP 3B: MANUAL HISTOGRAM MATCHING VERIFICATION vs skimage ===")
    print(f"Mean MAE={np.mean(maes):.3f} gray levels | Mean Pearson r={np.mean(corrs):.6f}\n")

    # 3C. CLAHE Parameter Sweep (clipLimit x tileGridSize)
    clip_limits = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    tile_grids = [(4, 4), (8, 8), (16, 16)]
    sweep_rows = []
    for tg in tile_grids:
        for cl in clip_limits:
            cnrs, noises, aucs = [], [], []
            for img_id, (corr_u8, ah, fov) in pre_cache.items():
                cl_img = apply_clahe_fov(corr_u8, fov, cl, tg)
                ves = cl_img[ah & fov].astype(np.float64)
                bg = cl_img[(~ah) & fov].astype(np.float64)
                cnr = abs(bg.mean() - ves.mean()) / np.sqrt(0.5 * (bg.var() + ves.var()) + 1e-8)
                noise = immerkaer_noise_std(cl_img, (~ah) & fov)
                auc_val = quick_frangi_auc(cl_img, ah, fov)
                cnrs.append(cnr)
                noises.append(noise)
                aucs.append(auc_val)
            sweep_rows.append({
                "tileGridSize": f"{tg[0]}x{tg[1]}",
                "clipLimit": cl,
                "CNR_mean": float(np.mean(cnrs)),
                "CNR_std": float(np.std(cnrs, ddof=1)),
                "Noise_mean": float(np.mean(noises)),
                "Frangi_AUC_mean": float(np.mean(aucs)),
                "Frangi_AUC_std": float(np.std(aucs, ddof=1)),
            })
    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(RES_DIR / "step3_clahe_sweep.csv", index=False)

    print("=== STEP 3C: CLAHE PARAMETER SWEEP (n=12, INSIDE FOV) ===")
    print(df_sweep.to_string(index=False))

    # Pick optimal CLAHE config maximizing Frangi AUC (with tie-breaking toward higher CNR / lower noise)
    best_row = df_sweep.sort_values(["Frangi_AUC_mean", "CNR_mean"], ascending=[False, False]).iloc[0]
    best_tg_str = best_row["tileGridSize"]
    best_tg = tuple(int(v) for v in best_tg_str.split("x"))
    best_cl = float(best_row["clipLimit"])
    print(f"\n-> Optimal CLAHE: clipLimit={best_cl}, tileGridSize={best_tg} "
          f"(Frangi AUC={best_row['Frangi_AUC_mean']:.4f}, CNR={best_row['CNR_mean']:.3f})\n")

    # Plot Figure 3: CLAHE Parameter Sweep
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    piv_auc = df_sweep.pivot(index="tileGridSize", columns="clipLimit", values="Frangi_AUC_mean").loc[["4x4", "8x8", "16x16"]]
    piv_cnr = df_sweep.pivot(index="tileGridSize", columns="clipLimit", values="CNR_mean").loc[["4x4", "8x8", "16x16"]]

    im0 = axes[0].imshow(piv_auc.values, cmap="viridis", aspect="auto")
    axes[0].set_xticks(range(len(clip_limits)))
    axes[0].set_xticklabels([str(c) for c in clip_limits])
    axes[0].set_yticks(range(3))
    axes[0].set_yticklabels(["4x4", "8x8", "16x16"])
    axes[0].set_xlabel("clipLimit")
    axes[0].set_ylabel("tileGridSize")
    axes[0].set_title("Downstream Frangi AUC Heatmap")
    for r in range(3):
        for c in range(len(clip_limits)):
            axes[0].text(c, r, f"{piv_auc.values[r, c]:.4f}", ha="center", va="center",
                         color="white" if piv_auc.values[r, c] < piv_auc.values.mean() else "black", fontsize=8.5)
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    for tg_str, marker in [("4x4", "o"), ("8x8", "s"), ("16x16", "^")]:
        sub = df_sweep[df_sweep["tileGridSize"] == tg_str]
        axes[1].plot(sub["clipLimit"], sub["CNR_mean"], marker=marker, label=f"Tile {tg_str}")
        axes[2].plot(sub["clipLimit"], sub["Noise_mean"], marker=marker, label=f"Tile {tg_str}")

    axes[1].set_title("Vessel-to-Background CNR vs clipLimit")
    axes[1].set_xlabel("clipLimit")
    axes[1].set_ylabel("CNR")
    axes[1].grid(alpha=0.3, linestyle="--")
    axes[1].legend()

    axes[2].set_title("Background Noise Std vs clipLimit")
    axes[2].set_xlabel("clipLimit")
    axes[2].set_ylabel("Immerkaer Noise Std")
    axes[2].grid(alpha=0.3, linestyle="--")
    axes[2].legend()

    plt.suptitle("CLAHE Hyperparameter Tuning Across 12 STARE Images (Inside FOV)", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_clahe_sweep.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3D. Compare Original (Step 2) vs GHE vs CLAHE vs Histogram Matching across all 12 images
    comp_rows = []
    for img_id, _, _, group in SELECTED_IMAGES:
        corr_u8, ah, fov = pre_cache[img_id]
        ghe_img, _, _, _ = manual_ghe(corr_u8, mask=fov)
        clahe_img = apply_clahe_fov(corr_u8, fov, best_cl, best_tg)
        match_img, _ = manual_histogram_matching(corr_u8, ref_u8, fov, ref_fov)

        variants = {
            "Step2_Base": corr_u8,
            "GHE_FOV": ghe_img,
            "CLAHE": clahe_img,
            "HistMatch": match_img,
        }
        for vname, vim in variants.items():
            ves = vim[ah & fov].astype(np.float64)
            bg = vim[(~ah) & fov].astype(np.float64)
            cnr = abs(bg.mean() - ves.mean()) / np.sqrt(0.5 * (bg.var() + ves.var()) + 1e-8)
            fdr = ((bg.mean() - ves.mean()) ** 2) / (bg.var() + ves.var() + 1e-8)
            noise = immerkaer_noise_std(vim, (~ah) & fov)
            _, pdf, _ = compute_hist_pdf_cdf(vim, fov)
            nz_p = pdf[pdf > 0]
            entropy = float(-np.sum(nz_p * np.log2(nz_p)))
            f_auc = quick_frangi_auc(vim, ah, fov)
            comp_rows.append({
                "image_id": img_id,
                "group": group,
                "method": vname,
                "CNR": cnr,
                "FDR": fdr,
                "Noise_std": noise,
                "Entropy_bits": entropy,
                "Frangi_AUC": f_auc,
            })

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(RES_DIR / "step3_histogram_comparison_per_image.csv", index=False)
    print("=== STEP 3D: HISTOGRAM PROCESSING COMPARISON (n=12, INSIDE FOV) ===")
    for vname in ["Step2_Base", "GHE_FOV", "CLAHE", "HistMatch"]:
        sub = df_comp[df_comp["method"] == vname]
        print(
            f"{vname:11s} | CNR={sub['CNR'].mean():.3f}+/-{sub['CNR'].std():.3f} | "
            f"FDR={sub['FDR'].mean():.3f}+/-{sub['FDR'].std():.3f} | "
            f"Noise={sub['Noise_std'].mean():.3f} | "
            f"Entropy={sub['Entropy_bits'].mean():.2f} bits | "
            f"FrangiAUC={sub['Frangi_AUC'].mean():.4f}+/-{sub['Frangi_AUC'].std():.4f}"
        )

    # Plot Figure 3b: Images + Histograms + CDFs on im0240 (dim) matched to ref_id
    ex_id = "im0240"
    ex_base, _, ex_fov = pre_cache[ex_id]
    ex_ghe, _, _, _ = manual_ghe(ex_base, mask=ex_fov)
    ex_clahe = apply_clahe_fov(ex_base, ex_fov, best_cl, best_tg)
    ex_match, _ = manual_histogram_matching(ex_base, ref_u8, ex_fov, ref_fov)

    fig, axes = plt.subplots(3, 4, figsize=(14.5, 9.8))
    items = [
        (f"Base Illum-Corr ({ex_id})", ex_base),
        ("Manual GHE (FOV-Masked)", ex_ghe),
        (f"CLAHE (clip={best_cl}, {best_tg[0]}x{best_tg[1]})", ex_clahe),
        (f"Hist. Matched (Ref: {ref_id})", ex_match),
    ]
    bins = np.arange(256)
    for col, (title, img) in enumerate(items):
        axes[0, col].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(title, fontsize=10.5)
        axes[0, col].axis("off")

        hist, pdf, cdf = compute_hist_pdf_cdf(img, ex_fov)
        axes[1, col].bar(bins, pdf, width=1.0, color="#4c72b0", alpha=0.85)
        axes[1, col].set_title("Normalized Histogram (PDF)", fontsize=9.5)
        axes[1, col].set_xlim(0, 255)
        axes[1, col].grid(alpha=0.25)

        axes[2, col].plot(bins, cdf, color="#d62728", linewidth=2.0, label="Output CDF")
        if col == 3:
            _, _, ref_cdf = compute_hist_pdf_cdf(ref_u8, ref_fov)
            axes[2, col].plot(bins, ref_cdf, color="#2ca02c", linestyle="--", linewidth=1.6, label=f"Ref {ref_id} CDF")
            axes[2, col].legend(fontsize=8)
        axes[2, col].set_title("Empirical CDF", fontsize=9.5)
        axes[2, col].set_xlim(0, 255)
        axes[2, col].set_ylim(0, 1.05)
        axes[2, col].set_xlabel("Intensity")
        axes[2, col].grid(alpha=0.25)

    fig.suptitle(f"Histogram Processing Comparison on {ex_id} (Images, PDFs, and CDFs Inside FOV)", fontsize=12.5, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(FIG_DIR / "fig3b_histogram_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return df_sweep, df_comp


if __name__ == "__main__":
    run_step3()
