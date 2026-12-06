"""Step 2: Noise reduction, background illumination correction, and FOV border handling."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2
from scipy.ndimage import convolve
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import roc_auc_score

from utils import (
    FIG_DIR,
    RES_DIR,
    SEED,
    SELECTED_IMAGES,
    generate_fov_mask,
    load_stare_case,
    pad_fov_border,
)


def immerkaer_noise_std(img: np.ndarray, mask: np.ndarray) -> float:
    """Estimate additive high-frequency noise std inside mask via Immerkaer's 3x3 Laplacian."""
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    resp = convolve(img.astype(np.float64), kernel, mode="reflect")
    # Erode mask by 2 px so mask boundary doesn't pollute Laplacian
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    vals = np.abs(resp[eroded])
    return float(np.sqrt(np.pi / 2.0) * (vals.mean() / 6.0))


def apply_denoiser(green: np.ndarray, fov: np.ndarray, method: str) -> np.ndarray:
    """Apply Gaussian, Median, or Bilateral denoising on FOV-padded Green channel."""
    padded = pad_fov_border(green, fov, iterations=12)
    padded_u8 = np.clip(np.rint(padded), 0, 255).astype(np.uint8)
    if method == "None":
        out = green.astype(np.float64)
    elif method == "Gaussian":
        out = cv2.GaussianBlur(padded, (5, 5), sigmaX=1.0)
    elif method == "Median":
        out = cv2.medianBlur(padded_u8, 3).astype(np.float64)
    elif method == "Bilateral":
        out = cv2.bilateralFilter(padded_u8, d=5, sigmaColor=15.0, sigmaSpace=2.0).astype(np.float64)
    else:
        raise ValueError(f"Unknown denoiser: {method}")
    return out


def estimate_background(img: np.ndarray, fov: np.ndarray, method: str = "Gaussian_Norm") -> np.ndarray:
    """Estimate smooth retinal illumination field B(x,y) without FOV border artifacts."""
    img_f = img.astype(np.float64)
    if method == "Gaussian_Norm":
        m = fov.astype(np.float64)
        num = cv2.GaussianBlur(img_f * m, (0, 0), sigmaX=30.0)
        den = cv2.GaussianBlur(m, (0, 0), sigmaX=30.0)
        bg = num / np.maximum(den, 1e-6)
        bg[~fov] = float(img_f[fov].mean())
        return bg
    elif method == "Median_Large":
        padded = pad_fov_border(img_f, fov, iterations=40)
        padded_u8 = np.clip(np.rint(padded), 0, 255).astype(np.uint8)
        bg = cv2.medianBlur(padded_u8, 55).astype(np.float64)
        return bg
    elif method == "Morph_Closing":
        padded = pad_fov_border(img_f, fov, iterations=35)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        bg = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, k)
        bg = cv2.GaussianBlur(bg, (15, 15), sigmaX=5.0)
        return bg
    elif method == "Gaussian_Naive":
        # Intentionally NO FOV border handling, to demonstrate border artifact
        return cv2.GaussianBlur(img_f, (0, 0), sigmaX=30.0)
    else:
        raise ValueError(f"Unknown bg estimator: {method}")


def correct_illumination(img: np.ndarray, bg: np.ndarray, fov: np.ndarray, mode: str = "subtract") -> np.ndarray:
    """Correct uneven illumination using subtraction or division, preserving dynamic range inside FOV."""
    img_f = img.astype(np.float64)
    target_mean = float(img_f[fov].mean())
    if mode == "subtract":
        corr = img_f - bg + target_mean
    elif mode == "divide":
        corr = (img_f / np.maximum(bg, 1.0)) * target_mean
    else:
        raise ValueError(f"Unknown mode: {mode}")
    corr = np.clip(corr, 0.0, 255.0)
    corr[~fov] = 0.0
    return corr


def preprocess_green_step2(rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """Best Step 2 preprocessing: Green -> Median 3x3 -> Padded Median k=55 shade correction."""
    green = rgb[:, :, 1].astype(np.float64)
    smooth = apply_denoiser(green, fov, "Median")
    bg = estimate_background(smooth, fov, "Median_Large")
    corr = correct_illumination(smooth, bg, fov, "subtract")
    return corr


def run_step2() -> tuple[pd.DataFrame, pd.DataFrame]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Denoising evaluation: real FOV background noise + CNR (12 images)
    #    and synthetic Gaussian + Impulse PSNR/SSIM benchmark
    denoise_methods = ["None", "Gaussian", "Median", "Bilateral"]
    denoise_rows = []
    for img_id, _, _, group in SELECTED_IMAGES:
        rgb, ah, _ = load_stare_case(img_id)
        fov = generate_fov_mask(rgb)
        green = rgb[:, :, 1].astype(np.float64)
        ves_mask = ah & fov
        bg_mask = (~ah) & fov
        y = ah[fov].astype(np.uint8)

        # Synthetic corrupted copy (Gaussian sigma=8 + 0.5% salt&pepper inside FOV)
        noisy = green.copy()
        noisy = noisy + rng.normal(0.0, 8.0, size=green.shape)
        sp_mask = rng.random(green.shape) < 0.005
        noisy[sp_mask] = rng.choice([0.0, 255.0], size=int(sp_mask.sum()))
        noisy = np.clip(noisy, 0.0, 255.0)
        noisy[~fov] = 0.0

        # Bounding box of FOV for SSIM computation
        ys, xs = np.where(fov)
        r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

        for m in denoise_methods:
            den_real = apply_denoiser(green, fov, m)
            noise_est = immerkaer_noise_std(den_real, bg_mask)
            v_vals, b_vals = den_real[ves_mask], den_real[bg_mask]
            cnr = abs(b_vals.mean() - v_vals.mean()) / np.sqrt(0.5 * (b_vals.var() + v_vals.var()) + 1e-8)
            raw_auc = max(roc_auc_score(y, -den_real[fov]), roc_auc_score(y, den_real[fov]))

            den_syn = apply_denoiser(noisy, fov, m)
            psnr_val = peak_signal_noise_ratio(
                green[fov], den_syn[fov], data_range=255.0
            )
            # SSIM inside FOV bounding box (zero outside FOV identically for both)
            ref_crop = np.where(fov[r0:r1, c0:c1], green[r0:r1, c0:c1], 0.0)
            est_crop = np.where(fov[r0:r1, c0:c1], den_syn[r0:r1, c0:c1], 0.0)
            ssim_val = structural_similarity(ref_crop, est_crop, data_range=255.0)

            denoise_rows.append({
                "image_id": img_id,
                "group": group,
                "method": m,
                "bg_noise_std": noise_est,
                "CNR": cnr,
                "raw_AUC": raw_auc,
                "syn_PSNR": psnr_val,
                "syn_SSIM": ssim_val,
            })

    df_den = pd.DataFrame(denoise_rows)
    df_den.to_csv(RES_DIR / "step2_denoising_per_image.csv", index=False)
    sum_den = df_den.groupby("method")[["bg_noise_std", "CNR", "raw_AUC", "syn_PSNR", "syn_SSIM"]].agg(["mean", "std"])
    sum_den.to_csv(RES_DIR / "step2_denoising_summary.csv")

    print("=== STEP 2A: DENOISING COMPARISON (n=12, INSIDE FOV) ===")
    for m in denoise_methods:
        sub = df_den[df_den["method"] == m]
        print(
            f"{m:10s} | NoiseStd={sub['bg_noise_std'].mean():.3f}+/-{sub['bg_noise_std'].std():.3f} | "
            f"CNR={sub['CNR'].mean():.3f}+/-{sub['CNR'].std():.3f} | "
            f"RawAUC={sub['raw_AUC'].mean():.3f}+/-{sub['raw_AUC'].std():.3f} | "
            f"PSNR={sub['syn_PSNR'].mean():.2f}+/-{sub['syn_PSNR'].std():.2f} dB | "
            f"SSIM={sub['syn_SSIM'].mean():.4f}+/-{sub['syn_SSIM'].std():.4f}"
        )

    # 2. Background illumination correction comparison (using Bilateral denoised Green)
    illum_configs = [
        ("Raw_NoCorr",         None,            None),
        ("Gaussian_Naive_Sub", "Gaussian_Norm_CHECK_NAIVE", "subtract"),
        ("Gaussian_Norm_Sub",  "Gaussian_Norm", "subtract"),
        ("Gaussian_Norm_Div",  "Gaussian_Norm", "divide"),
        ("Median_Large_Sub",   "Median_Large",  "subtract"),
        ("Morph_Closing_Sub",  "Morph_Closing", "subtract"),
    ]
    illum_rows = []
    for img_id, _, _, group in SELECTED_IMAGES:
        rgb, ah, _ = load_stare_case(img_id)
        fov = generate_fov_mask(rgb)
        green = rgb[:, :, 1].astype(np.float64)
        smooth = apply_denoiser(green, fov, "Median")
        ves_mask = ah & fov
        bg_mask = (~ah) & fov
        y = ah[fov].astype(np.uint8)

        for cname, bg_m, corr_m in illum_configs:
            if bg_m is None:
                out = smooth.copy()
            elif bg_m == "Gaussian_Norm_CHECK_NAIVE":
                # Naive blur WITHOUT masking black border on original green (masked to 0 outside FOV)
                g_masked = np.where(fov, smooth, 0.0)
                bg = estimate_background(g_masked, fov, "Gaussian_Naive")
                out = correct_illumination(g_masked, bg, fov, corr_m)
            else:
                bg = estimate_background(smooth, fov, bg_m)
                out = correct_illumination(smooth, bg, fov, corr_m)

            v_vals, b_vals = out[ves_mask], out[bg_mask]
            cnr = abs(b_vals.mean() - v_vals.mean()) / np.sqrt(0.5 * (b_vals.var() + v_vals.var()) + 1e-8)
            fdr = ((b_vals.mean() - v_vals.mean()) ** 2) / (b_vals.var() + v_vals.var() + 1e-8)
            bg_std = float(b_vals.std())
            raw_auc = max(roc_auc_score(y, -out[fov]), roc_auc_score(y, out[fov]))

            # Also check rim artifact: outer 12-pixel ring inside FOV vs interior
            inner_fov = cv2.erode(fov.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
            rim_fov = fov & (~inner_fov) & (~ah)
            rim_bias = abs(float(out[rim_fov].mean()) - float(out[inner_fov & (~ah)].mean()))

            illum_rows.append({
                "image_id": img_id,
                "group": group,
                "config": cname,
                "bg_std": bg_std,
                "rim_bias": rim_bias,
                "CNR": cnr,
                "FDR": fdr,
                "raw_AUC": raw_auc,
            })

    df_ill = pd.DataFrame(illum_rows)
    df_ill.to_csv(RES_DIR / "step2_illumination_per_image.csv", index=False)
    sum_ill = df_ill.groupby("config")[["bg_std", "rim_bias", "CNR", "FDR", "raw_AUC"]].agg(["mean", "std"])
    sum_ill.to_csv(RES_DIR / "step2_illumination_summary.csv")

    print("\n=== STEP 2B: ILLUMINATION CORRECTION COMPARISON (n=12, INSIDE FOV) ===")
    for cname, _, _ in illum_configs:
        sub = df_ill[df_ill["config"] == cname]
        print(
            f"{cname:20s} | BG_Std={sub['bg_std'].mean():.2f}+/-{sub['bg_std'].std():.2f} | "
            f"RimBias={sub['rim_bias'].mean():.2f} | "
            f"CNR={sub['CNR'].mean():.3f}+/-{sub['CNR'].std():.3f} | "
            f"FDR={sub['FDR'].mean():.3f}+/-{sub['FDR'].std():.3f} | "
            f"RawAUC={sub['raw_AUC'].mean():.3f}+/-{sub['raw_AUC'].std():.3f}"
        )

    # Figure 2: Illumination correction + FOV border artifact comparison on im0240 (dim/uneven)
    rgb_ex, _, _ = load_stare_case("im0240")
    fov_ex = generate_fov_mask(rgb_ex)
    g_ex = rgb_ex[:, :, 1].astype(np.float64)
    sm_ex = apply_denoiser(g_ex, fov_ex, "Median")

    bg_naive = estimate_background(np.where(fov_ex, sm_ex, 0.0), fov_ex, "Gaussian_Naive")
    corr_naive = correct_illumination(np.where(fov_ex, sm_ex, 0.0), bg_naive, fov_ex, "subtract")

    bg_norm = estimate_background(sm_ex, fov_ex, "Gaussian_Norm")
    corr_norm = correct_illumination(sm_ex, bg_norm, fov_ex, "subtract")

    bg_med = estimate_background(sm_ex, fov_ex, "Median_Large")
    corr_med = correct_illumination(sm_ex, bg_med, fov_ex, "subtract")

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.8))
    panels = [
        ("Raw Green Channel (im0240)", np.where(fov_ex, g_ex, 0.0)),
        ("Median 3x3 Denoised Green", np.where(fov_ex, sm_ex, 0.0)),
        ("Naive Blur Background (Border Leak!)", np.where(fov_ex, corr_naive, 0.0)),
        ("Large Median Background B(x,y) [k=55]", np.where(fov_ex, bg_med, 0.0)),
        ("Corrected: Norm. Gaussian Sub.", corr_norm),
        ("Corrected: Padded Median [k=55]", np.where(fov_ex, corr_med, 0.0)),
    ]
    for ax, (title, im_disp) in zip(axes.ravel(), panels):
        ax.imshow(im_disp, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10.5, pad=6)
        ax.axis("off")
    fig.suptitle("Denoising, Background Estimation & FOV Border Artifact Prevention (im0240)", fontsize=12.5, y=0.97)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02, wspace=0.06, hspace=0.14)
    plt.savefig(FIG_DIR / "fig2_denoising_illumination.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return df_den, df_ill


if __name__ == "__main__":
    run_step2()
