"""Step 4: Classical spatial filters for retinal blood vessel detection."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2
from skimage.filters import frangi

from step2_preprocessing import preprocess_green_step2
from step3_histogram import apply_clahe_fov
from utils import (
    FIG_DIR,
    RES_DIR,
    SELECTED_IMAGES,
    compute_roc_inside_fov,
    generate_fov_mask,
    load_stare_case,
    pad_fov_border,
)


def _normalize_in_fov(resp: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """Min-max normalize response map to [0, 1] strictly using FOV values."""
    out = np.zeros_like(resp, dtype=np.float64)
    vals = resp[fov]
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax > vmin + 1e-12:
        out[fov] = (vals - vmin) / (vmax - vmin)
    return out


def matched_filter_chaudhuri(
    img: np.ndarray,
    fov: np.ndarray,
    sigma: float = 1.8,
    length: int = 9,
    n_orientations: int = 12,
) -> np.ndarray:
    """Chaudhuri et al. (1989) Gaussian-profile Matched Filter bank.

    For orientation theta_k = k * pi / N:
      u =  x cos(theta) + y sin(theta)
      v = -x sin(theta) + y cos(theta)
      K_theta(x, y) = -exp(-u^2 / (2 sigma^2)) - m_theta,  |u| <= 3*sigma, |v| <= L/2
    where m_theta centers the active support to zero mean.
    Returns max positive response over all orientations, normalized in [0, 1] inside FOV.
    """
    padded = pad_fov_border(img.astype(np.float64), fov, iterations=25)
    half = int(np.ceil(max(3.0 * sigma, length / 2.0))) + 1
    coords = np.arange(-half, half + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    max_resp = np.zeros_like(padded, dtype=np.float64)
    for k in range(n_orientations):
        theta = k * np.pi / n_orientations
        u = xx * np.cos(theta) + yy * np.sin(theta)
        v = -xx * np.sin(theta) + yy * np.cos(theta)
        support = (np.abs(u) <= 3.0 * sigma) & (np.abs(v) <= length / 2.0)
        kernel = np.zeros_like(u)
        vals = -np.exp(-(u[support] ** 2) / (2.0 * sigma ** 2))
        vals = vals - vals.mean()  # zero-mean over template support
        # L2 normalization for consistent scale
        norm = np.linalg.norm(vals) + 1e-12
        kernel[support] = vals / norm
        resp = cv2.filter2D(padded, cv2.CV_64F, kernel, borderType=cv2.BORDER_REPLICATE)
        max_resp = np.maximum(max_resp, resp)

    return _normalize_in_fov(max_resp, fov)


def gabor_filter_bank(
    img: np.ndarray,
    fov: np.ndarray,
    sigmas: tuple[float, ...] = (1.5, 2.5, 3.5),
    n_orientations: int = 12,
    gamma: float = 0.5,
) -> np.ndarray:
    """Multi-scale, multi-orientation even-symmetric 2D Gabor filter bank.

    Applied to inverted intensity I_inv = 255 - I so dark vessels act as bright ridges.
    Kernel: g(x, y) = exp(-(u^2 + gamma^2 v^2)/(2 sigma^2)) * cos(2 pi u / lambda),
    with wavelength lambda = 3.5 * sigma and zero-mean normalization per filter.
    """
    padded = 255.0 - pad_fov_border(img.astype(np.float64), fov, iterations=25)
    max_resp = np.zeros_like(padded, dtype=np.float64)

    for sigma in sigmas:
        lambd = 3.5 * sigma
        half = int(np.ceil(3.0 * sigma / gamma))
        coords = np.arange(-half, half + 1, dtype=np.float64)
        yy, xx = np.meshgrid(coords, coords, indexing="ij")

        for k in range(n_orientations):
            theta = k * np.pi / n_orientations
            u = xx * np.cos(theta) + yy * np.sin(theta)
            v = -xx * np.sin(theta) + yy * np.cos(theta)
            env = np.exp(-(u ** 2 + (gamma ** 2) * (v ** 2)) / (2.0 * sigma ** 2))
            g = env * np.cos(2.0 * np.pi * u / lambd)
            g = g - g.mean()
            g = g / (np.sum(np.abs(g)) + 1e-12)
            resp = cv2.filter2D(padded, cv2.CV_64F, g, borderType=cv2.BORDER_REPLICATE)
            max_resp = np.maximum(max_resp, resp)

    return _normalize_in_fov(max_resp, fov)


def frangi_vesselness(
    img: np.ndarray,
    fov: np.ndarray,
    sigmas: np.ndarray | None = None,
) -> np.ndarray:
    """Frangi et al. (1998) multi-scale Hessian vesselness filter (black_ridges=True)."""
    if sigmas is None:
        sigmas = np.arange(1.0, 4.5, 0.5)
    padded = pad_fov_border(img.astype(np.float64), fov, iterations=25) / 255.0
    resp = frangi(padded, sigmas=sigmas, beta=0.5, black_ridges=True)
    return _normalize_in_fov(resp, fov)


def sobel_edge_detector(img: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude baseline (demonstrates double-edge hollow vessel response)."""
    padded = pad_fov_border(img.astype(np.float64), fov, iterations=15)
    smooth = cv2.GaussianBlur(padded, (5, 5), sigmaX=1.0)
    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    return _normalize_in_fov(mag, fov)


def log_edge_detector(img: np.ndarray, fov: np.ndarray, sigma: float = 1.8) -> np.ndarray:
    """Laplacian of Gaussian (LoG) isotropic second-derivative detector for comparison."""
    padded = pad_fov_border(img.astype(np.float64), fov, iterations=15)
    smooth = cv2.GaussianBlur(padded, (0, 0), sigmaX=sigma)
    lap = cv2.Laplacian(smooth, cv2.CV_64F, ksize=3)
    # Dark vessels have positive Laplacian peak at centerline, plus negative side lobes
    pos = np.maximum(lap, 0.0)
    return _normalize_in_fov(pos, fov)


def multiscale_line_detector(
    img: np.ndarray,
    fov: np.ndarray,
    window_size: int = 15,
    lengths: tuple[int, ...] = (5, 9, 13, 15),
    n_orientations: int = 12,
) -> np.ndarray:
    """Nguyen et al. (2013) Multi-Scale Line Detector (MSLD).

    At each scale L <= W, computes S_L(x,y) = max_theta L_theta(I_inv) - N_W(I_inv),
    where L_theta is the mean intensity along an oriented line of length L and N_W
    is the mean intensity over the W x W square neighborhood. Scales are averaged
    with standardized responses alongside original inverted intensity to form
    a robust vesselness score resistant to central vessel reflex and exudates.
    """
    inv = 255.0 - pad_fov_border(img.astype(np.float64), fov, iterations=25)
    n_w = cv2.boxFilter(inv, ddepth=cv2.CV_64F, ksize=(window_size, window_size),
                        normalize=True, borderType=cv2.BORDER_REPLICATE)

    acc = np.zeros_like(inv, dtype=np.float64)
    center = window_size // 2

    for L in lengths:
        half_l = L // 2
        max_line = np.full_like(inv, -1e9, dtype=np.float64)
        for k in range(n_orientations):
            theta = k * np.pi / n_orientations
            kernel = np.zeros((window_size, window_size), dtype=np.float64)
            dx = int(round(half_l * np.cos(theta)))
            dy = int(round(half_l * np.sin(theta)))
            cv2.line(kernel, (center - dx, center - dy), (center + dx, center + dy), 1.0, thickness=1)
            kernel /= max(1.0, float(kernel.sum()))
            resp = cv2.filter2D(inv, cv2.CV_64F, kernel, borderType=cv2.BORDER_REPLICATE)
            max_line = np.maximum(max_line, resp)

        s_l = max_line - n_w
        # Zero-mean unit-std standardization inside FOV per scale (Nguyen et al. 2013)
        vals = s_l[fov]
        s_std = (s_l - vals.mean()) / (vals.std() + 1e-8)
        acc += s_std

    # Combine multi-scale line responses with standardized inverted green intensity
    inv_vals = inv[fov]
    inv_std = (inv - inv_vals.mean()) / (inv_vals.std() + 1e-8)
    combined = (acc + inv_std) / (len(lengths) + 1.0)
    return _normalize_in_fov(combined, fov)


def apply_all_filters(pre_img: np.ndarray, fov: np.ndarray) -> dict[str, np.ndarray]:
    """Run all 5 classical spatial vessel detectors on preprocessed image."""
    return {
        "Matched_Filter": matched_filter_chaudhuri(pre_img, fov),
        "Gabor_Bank": gabor_filter_bank(pre_img, fov),
        "Frangi_Hessian": frangi_vesselness(pre_img, fov),
        "Sobel_Edge": sobel_edge_detector(pre_img, fov),
        "MultiScale_Line": multiscale_line_detector(pre_img, fov),
    }


def run_step4(clip_limit: float = 2.0, tile_grid: tuple[int, int] = (4, 4)) -> pd.DataFrame:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for img_id, _, _, group in SELECTED_IMAGES:
        rgb, ah, _ = load_stare_case(img_id)
        fov = generate_fov_mask(rgb)
        corr = preprocess_green_step2(rgb, fov)
        corr_u8 = np.clip(np.rint(corr), 0, 255).astype(np.uint8)
        clahe_img = apply_clahe_fov(corr_u8, fov, clip_limit, tile_grid)

        responses = apply_all_filters(clahe_img, fov)
        for mname, rmap in responses.items():
            _, _, roc_auc = compute_roc_inside_fov(rmap, ah, fov)
            ves = rmap[ah & fov]
            bg = rmap[(~ah) & fov]
            cnr = abs(ves.mean() - bg.mean()) / np.sqrt(0.5 * (ves.var() + bg.var()) + 1e-12)
            rows.append({
                "image_id": img_id,
                "group": group,
                "method": mname,
                "AUC": roc_auc,
                "Response_CNR": float(cnr),
            })

    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "step4_filter_responses_per_image.csv", index=False)

    print("=== STEP 4: SPATIAL FILTER RESPONSE AUC & CNR (n=12, INSIDE FOV) ===")
    for mname in ["Matched_Filter", "Gabor_Bank", "Frangi_Hessian", "Sobel_Edge", "MultiScale_Line"]:
        sub = df[df["method"] == mname]
        print(
            f"{mname:16s} | AUC={sub['AUC'].mean():.4f}+/-{sub['AUC'].std():.4f} | "
            f"ResponseCNR={sub['Response_CNR'].mean():.3f}+/-{sub['Response_CNR'].std():.3f}"
        )

    # Figure 4: Filter response maps on im0081 (Healthy) + zoom/Canny comparison
    rgb_ex, ah_ex, _ = load_stare_case("im0081")
    fov_ex = generate_fov_mask(rgb_ex)
    corr_ex = np.clip(np.rint(preprocess_green_step2(rgb_ex, fov_ex)), 0, 255).astype(np.uint8)
    clahe_ex = apply_clahe_fov(corr_ex, fov_ex, clip_limit, tile_grid)
    resps_ex = apply_all_filters(clahe_ex, fov_ex)
    canny_ex = cv2.Canny(clahe_ex, 30, 90)
    canny_ex[~fov_ex] = 0

    fig, axes = plt.subplots(2, 4, figsize=(15.2, 7.6))
    panels = [
        ("Preprocessed CLAHE (im0081)", clahe_ex, "gray"),
        ("Ground Truth (ah)", ah_ex.astype(float), "gray"),
        ("Chaudhuri Matched Filter", resps_ex["Matched_Filter"], "inferno"),
        ("Multi-Scale Gabor Bank", resps_ex["Gabor_Bank"], "inferno"),
        ("Frangi Hessian Vesselness", resps_ex["Frangi_Hessian"], "inferno"),
        ("Multi-Scale Line Detector", resps_ex["MultiScale_Line"], "inferno"),
        ("Sobel Gradient Magnitude", resps_ex["Sobel_Edge"], "inferno"),
        ("Canny Binary Edges", canny_ex.astype(float), "gray"),
    ]
    for ax, (title, img, cmap) in zip(axes.ravel(), panels):
        disp = np.where(fov_ex, img, 0.0)
        ax.imshow(disp, cmap=cmap)
        ax.set_title(title, fontsize=10, pad=5)
        ax.axis("off")

    fig.suptitle("Spatial Filter Response Maps on STARE Image im0081 (Inside FOV)", fontsize=12.5, y=0.97)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02, wspace=0.05, hspace=0.14)
    plt.savefig(FIG_DIR / "fig4_filter_responses.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return df


if __name__ == "__main__":
    run_step4()
