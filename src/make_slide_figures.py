"""Generate wide, slide-friendly 300-dpi panels from the exact verified STARE pipeline."""

from __future__ import annotations

import pathlib
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from step1_colorspace import extract_channels
from step2_preprocessing import preprocess_green_step2
from step3_histogram import (
    apply_clahe_fov,
    compute_hist_pdf_cdf,
    manual_ghe,
    manual_histogram_matching,
)
from step4_spatial_filters import (
    frangi_vesselness,
    gabor_filter_bank,
    matched_filter_chaudhuri,
    multiscale_line_detector,
    sobel_edge_detector,
)
from step5_binarization_postproc import postprocess_vessel_mask, threshold_response
from utils import FIG_DIR, generate_fov_mask, load_stare_case

SLIDE_FIG_DIR = FIG_DIR / "slides"


def make_all_slide_figures() -> None:
    SLIDE_FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Slide 5: R, G, B, L* side by side on im0081
    rgb81, ah81, _ = load_stare_case("im0081")
    fov81 = generate_fov_mask(rgb81)
    ch81 = extract_channels(rgb81)

    fig, axes = plt.subplots(1, 5, figsize=(16.0, 3.3))
    panels5 = [
        ("RGB Fundus (im0081)", rgb81, None),
        ("Red (R)", ch81["R"], "gray"),
        ("Green (G) [Selected]", ch81["G"], "gray"),
        ("Blue (B)", ch81["B"], "gray"),
        ("CIE LAB (L*)", ch81["L*"], "gray"),
    ]
    for ax, (t, im, cmap) in zip(axes, panels5):
        ax.imshow(im, cmap=cmap)
        ax.set_title(t, fontsize=11.5, fontweight="bold" if "Green" in t else "normal")
        ax.axis("off")
    plt.tight_layout(pad=0.6)
    plt.savefig(SLIDE_FIG_DIR / "slide5_channels.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # 2. Slide 7 (GHE) & Slide 9 (HistMatch) on im0240 (ref im0163)
    rgb240, _, _ = load_stare_case("im0240")
    fov240 = generate_fov_mask(rgb240)
    base240 = np.clip(np.rint(preprocess_green_step2(rgb240, fov240)), 0, 255).astype(np.uint8)
    ghe240, _, _, _ = manual_ghe(base240, mask=fov240)

    rgb163, _, _ = load_stare_case("im0163")
    fov163 = generate_fov_mask(rgb163)
    ref163 = np.clip(np.rint(preprocess_green_step2(rgb163, fov163)), 0, 255).astype(np.uint8)
    match240, _ = manual_histogram_matching(base240, ref163, fov240, fov163)

    bins = np.arange(256)
    # Slide 7 GHE strip
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    axes[0].imshow(base240, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Illum-Corrected Base (im0240)", fontsize=11.5)
    axes[0].axis("off")
    axes[1].imshow(ghe240, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Manual GHE (Noise=8.661)", fontsize=11.5)
    axes[1].axis("off")
    _, pdf_b, cdf_b = compute_hist_pdf_cdf(base240, fov240)
    _, pdf_g, cdf_g = compute_hist_pdf_cdf(ghe240, fov240)
    axes[2].plot(bins, cdf_b, lw=2.2, label="Base CDF", color="#0F2942")
    axes[2].plot(bins, cdf_g, lw=2.2, label="GHE CDF (Staircase)", color="#0D9488")
    axes[2].set_title("Empirical CDFs Inside FOV", fontsize=11.5)
    axes[2].set_xlim(0, 255)
    axes[2].set_ylim(0, 1.03)
    axes[2].set_xlabel("Intensity")
    axes[2].legend(fontsize=10)
    axes[2].grid(alpha=0.3)
    plt.tight_layout(pad=0.8)
    plt.savefig(SLIDE_FIG_DIR / "slide7_ghe.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # Slide 9 HistMatch strip
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.8))
    axes[0].imshow(base240, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Source Base (im0240)", fontsize=11)
    axes[0].axis("off")
    axes[1].imshow(ref163, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Reference (im0163, Healthy)", fontsize=11)
    axes[1].axis("off")
    axes[2].imshow(match240, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Matched Output (im0240)", fontsize=11)
    axes[2].axis("off")
    _, _, cdf_r = compute_hist_pdf_cdf(ref163, fov163)
    _, _, cdf_m = compute_hist_pdf_cdf(match240, fov240)
    axes[3].plot(bins, cdf_b, lw=2.0, ls=":", color="#64748B", label="Source CDF")
    axes[3].plot(bins, cdf_r, lw=2.4, color="#0D9488", label="Ref im0163 CDF")
    axes[3].plot(bins, cdf_m, lw=2.0, ls="--", color="#DC2626", label="Matched CDF")
    axes[3].set_title("CDF Specification Alignment", fontsize=11)
    axes[3].set_xlim(0, 255)
    axes[3].set_ylim(0, 1.03)
    axes[3].legend(fontsize=9.5)
    axes[3].grid(alpha=0.3)
    plt.tight_layout(pad=0.7)
    plt.savefig(SLIDE_FIG_DIR / "slide9_histmatch.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # 3. Slide 11 & Slide 12: Spatial Filter strips on im0081
    base81 = np.clip(np.rint(preprocess_green_step2(rgb81, fov81)), 0, 255).astype(np.uint8)
    cl81 = apply_clahe_fov(base81, fov81, 2.0, (4, 4))
    mf81 = matched_filter_chaudhuri(cl81, fov81)
    gb81 = gabor_filter_bank(cl81, fov81)
    fr81 = frangi_vesselness(cl81, fov81)
    ms81 = multiscale_line_detector(cl81, fov81)
    sb81 = sobel_edge_detector(cl81, fov81)
    cn81 = cv2.Canny(cl81, 30, 90).astype(float)
    cn81[~fov81] = 0.0

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6))
    for ax, (t, im, cm) in zip(axes, [
        ("CLAHE Input (im0081)", cl81, "gray"),
        ("Ground Truth (ah)", ah81.astype(float), "gray"),
        ("Matched Filter (AUC=0.9441)", mf81, "inferno"),
        ("Gabor Bank (AUC=0.9579)", gb81, "inferno"),
    ]):
        ax.imshow(np.where(fov81, im, 0.0), cmap=cm)
        ax.set_title(t, fontsize=11)
        ax.axis("off")
    plt.tight_layout(pad=0.6)
    plt.savefig(SLIDE_FIG_DIR / "slide11_mf_gabor.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6))
    for ax, (t, im, cm) in zip(axes, [
        ("Frangi Vesselness (AUC=0.9269)", fr81, "inferno"),
        ("Multi-Scale Line (AUC=0.9596)", ms81, "inferno"),
        ("Sobel Edge (AUC=0.7446)", sb81, "inferno"),
        ("Canny Binary Edges", cn81, "gray"),
    ]):
        ax.imshow(np.where(fov81, im, 0.0), cmap=cm)
        ax.set_title(t, fontsize=11)
        ax.axis("off")
    plt.tight_layout(pad=0.6)
    plt.savefig(SLIDE_FIG_DIR / "slide12_frangi_edge.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # 4. Slide 13: Binarization & Cleaning strip on im0001
    rgb01, ah01, _ = load_stare_case("im0001")
    fov01 = generate_fov_mask(rgb01)
    base01 = np.clip(np.rint(preprocess_green_step2(rgb01, fov01)), 0, 255).astype(np.uint8)
    cl01 = apply_clahe_fov(base01, fov01, 2.0, (4, 4))
    ms01 = multiscale_line_detector(cl01, fov01)
    b_otsu = postprocess_vessel_mask(threshold_response(ms01, fov01, "Otsu"), fov01)
    b_tri_raw = threshold_response(ms01, fov01, "Triangle")
    b_tri_clean = postprocess_vessel_mask(b_tri_raw, fov01)
    vis_clean = np.zeros((*fov01.shape, 3), dtype=np.uint8)
    vis_clean[b_tri_clean] = [255, 255, 255]
    vis_clean[b_tri_raw & (~b_tri_clean)] = [240, 55, 55]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6))
    for ax, (t, im, cm) in zip(axes, [
        ("RGB Fundus (im0001, BDR)", rgb01, None),
        ("Ground Truth (ah)", ah01.astype(float), "gray"),
        ("Otsu + Cleaning", b_otsu.astype(float), "gray"),
        ("Triangle Clean (Red=Removed)", vis_clean, None),
    ]):
        ax.imshow(im, cmap=cm)
        ax.set_title(t, fontsize=11)
        ax.axis("off")
    plt.tight_layout(pad=0.6)
    plt.savefig(SLIDE_FIG_DIR / "slide13_binarization.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print("Generated all wide slide figures cleanly in", SLIDE_FIG_DIR)


if __name__ == "__main__":
    make_all_slide_figures()
