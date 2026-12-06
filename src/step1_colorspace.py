"""Step 1: Color space decomposition and channel selection analysis."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2
from sklearn.metrics import roc_auc_score

from utils import (
    FIG_DIR,
    RES_DIR,
    SELECTED_IMAGES,
    generate_fov_mask,
    load_stare_case,
)


def extract_channels(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Return R, G, B, H, S, V, L*, a*, b* as float64 2D arrays."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    return {
        "R": rgb[:, :, 0].astype(np.float64),
        "G": rgb[:, :, 1].astype(np.float64),
        "B": rgb[:, :, 2].astype(np.float64),
        "H": hsv[:, :, 0].astype(np.float64),
        "S": hsv[:, :, 1].astype(np.float64),
        "V": hsv[:, :, 2].astype(np.float64),
        "L*": lab[:, :, 0].astype(np.float64),
        "a*": lab[:, :, 1].astype(np.float64),
        "b*": lab[:, :, 2].astype(np.float64),
    }


def run_step1() -> pd.DataFrame:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    df_sel = pd.DataFrame(
        SELECTED_IMAGES, columns=["image_id", "stare_code", "diagnosis", "group"]
    )
    df_sel.to_csv(RES_DIR / "dataset_selection.csv", index=False)

    rows = []
    for img_id, _, _, group in SELECTED_IMAGES:
        rgb, ah, _ = load_stare_case(img_id)
        fov = generate_fov_mask(rgb)
        channels = extract_channels(rgb)
        y = ah[fov].astype(np.uint8)
        ves_mask = ah & fov
        bg_mask = (~ah) & fov

        for cname, ch in channels.items():
            v_vals = ch[ves_mask]
            b_vals = ch[bg_mask]
            mu_v, sd_v = float(v_vals.mean()), float(v_vals.std()) + 1e-8
            mu_b, sd_b = float(b_vals.mean()), float(b_vals.std()) + 1e-8

            weber = abs(mu_b - mu_v) / (abs(mu_b) + 1e-8)
            cnr = abs(mu_b - mu_v) / np.sqrt(0.5 * (sd_b ** 2 + sd_v ** 2))
            fdr = ((mu_b - mu_v) ** 2) / (sd_b ** 2 + sd_v ** 2)
            snr_bg = mu_b / sd_b
            auc_neg = roc_auc_score(y, -ch[fov])
            auc_best = max(auc_neg, 1.0 - auc_neg)

            rows.append({
                "image_id": img_id,
                "group": group,
                "channel": cname,
                "mu_vessel": mu_v,
                "mu_bg": mu_b,
                "weber_contrast": weber,
                "CNR": cnr,
                "FDR": fdr,
                "SNR_bg": snr_bg,
                "raw_AUC": auc_best,
            })

    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "step1_channel_metrics_per_image.csv", index=False)

    order = ["R", "G", "B", "H", "S", "V", "L*", "a*", "b*"]
    summary_rows = []
    for cname in order:
        sub = df[df["channel"] == cname]
        summary_rows.append({
            "channel": cname,
            "Weber_mean": sub["weber_contrast"].mean(),
            "Weber_std": sub["weber_contrast"].std(ddof=1),
            "CNR_mean": sub["CNR"].mean(),
            "CNR_std": sub["CNR"].std(ddof=1),
            "FDR_mean": sub["FDR"].mean(),
            "FDR_std": sub["FDR"].std(ddof=1),
            "SNR_bg_mean": sub["SNR_bg"].mean(),
            "SNR_bg_std": sub["SNR_bg"].std(ddof=1),
            "raw_AUC_mean": sub["raw_AUC"].mean(),
            "raw_AUC_std": sub["raw_AUC"].std(ddof=1),
        })
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(RES_DIR / "step1_channel_summary.csv", index=False)

    print("=== STEP 1: COLOR CHANNEL QUANTITATIVE COMPARISON (n=12, INSIDE FOV) ===")
    for _, r in df_sum.iterrows():
        print(
            f"{r['channel']:3s} | Weber={r['Weber_mean']:.3f}+/-{r['Weber_std']:.3f} | "
            f"CNR={r['CNR_mean']:.3f}+/-{r['CNR_std']:.3f} | "
            f"FDR={r['FDR_mean']:.3f}+/-{r['FDR_std']:.3f} | "
            f"SNR={r['SNR_bg_mean']:.2f}+/-{r['SNR_bg_std']:.2f} | "
            f"RawAUC={r['raw_AUC_mean']:.3f}+/-{r['raw_AUC_std']:.3f}"
        )

    # Figure 1: Side-by-side color channels on im0162 (normal) and im0001 (BDR)
    rgb_sample, _, _ = load_stare_case("im0081")
    fov_sample = generate_fov_mask(rgb_sample)
    ch_sample = extract_channels(rgb_sample)

    fig, axes = plt.subplots(2, 4, figsize=(14, 6.8))
    panels = [
        ("RGB Original", rgb_sample, None),
        ("Red (R)", ch_sample["R"], "gray"),
        ("Green (G) [Selected]", ch_sample["G"], "gray"),
        ("Blue (B)", ch_sample["B"], "gray"),
        ("HSV Hue (H)", ch_sample["H"], "hsv"),
        ("HSV Saturation (S)", ch_sample["S"], "gray"),
        ("HSV Value (V)", ch_sample["V"], "gray"),
        ("CIE LAB Lightness (L*)", ch_sample["L*"], "gray"),
    ]
    for ax, (title, img, cmap) in zip(axes.ravel(), panels):
        if cmap is None:
            ax.imshow(img)
        else:
            disp = img.copy()
            disp[~fov_sample] = np.nan if cmap == "gray" else 0
            ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10.5, fontweight="bold" if "Green" in title else "normal")
        ax.axis("off")
    plt.suptitle("Color Space Decomposition on STARE Image im0081 (Healthy Retina)", fontsize=12, y=0.98)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_colorspaces.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 1b: Quantitative bar chart comparing CNR, FDR, Raw AUC across channels
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    x = np.arange(len(order))
    colors = ["#2ca02c" if c == "G" else "#4c72b0" for c in order]

    for ax, metric, title in zip(
        axes,
        ["CNR", "FDR", "raw_AUC"],
        ["Contrast-to-Noise Ratio (CNR)", "Fisher Discriminant Ratio (FDR)", "Single-Channel ROC AUC"],
    ):
        means = df_sum[f"{metric}_mean"].values
        stds = df_sum[f"{metric}_std"].values
        bars = ax.bar(x, means, yerr=stds, capsize=3, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(order, fontsize=9.5)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        if metric == "raw_AUC":
            ax.set_ylim(0.45, 0.92)
        else:
            ax.set_ylim(bottom=0.0)
        bars[order.index("G")].set_hatch("//")

    plt.suptitle("Quantitative Channel Justification Inside FOV (Mean ± Std across 12 Images)", fontsize=11.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1b_channel_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return df_sum


if __name__ == "__main__":
    run_step1()
