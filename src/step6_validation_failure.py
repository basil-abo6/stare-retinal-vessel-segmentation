"""Step 6: Full quantitative validation, ROC curves, ablations, inter-observer & failure analysis."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from step2_preprocessing import preprocess_green_step2
from step3_histogram import apply_clahe_fov, manual_ghe, manual_histogram_matching
from step4_spatial_filters import apply_all_filters, multiscale_line_detector
from step5_binarization_postproc import postprocess_vessel_mask, threshold_response
from utils import (
    FIG_DIR,
    RES_DIR,
    SELECTED_IMAGES,
    compute_roc_inside_fov,
    compute_segmentation_metrics,
    generate_fov_mask,
    load_stare_case,
)


def run_step6(clip_limit: float = 2.0, tile_grid: tuple[int, int] = (4, 4)) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # Load all 12 images + generate Step 2 & CLAHE inputs
    data_cache = {}
    for img_id, stare_code, diag, group in SELECTED_IMAGES:
        rgb, ah, vk = load_stare_case(img_id)
        fov = generate_fov_mask(rgb)
        raw_green = rgb[:, :, 1].astype(np.uint8)
        step2_u8 = np.clip(np.rint(preprocess_green_step2(rgb, fov)), 0, 255).astype(np.uint8)
        clahe_u8 = apply_clahe_fov(step2_u8, fov, clip_limit, tile_grid)
        data_cache[img_id] = {
            "stare_code": stare_code,
            "diagnosis": diag,
            "group": group,
            "rgb": rgb,
            "ah": ah,
            "vk": vk,
            "fov": fov,
            "raw_green": raw_green,
            "step2_u8": step2_u8,
            "clahe_u8": clahe_u8,
        }

    # Reference image for HistMatch ablation (chosen in Step 3: im0163)
    ref_id = "im0163"
    ref_u8 = data_cache[ref_id]["step2_u8"]
    ref_fov = data_cache[ref_id]["fov"]

    # 1. All 5 spatial filters on Final CLAHE preprocessing + ROC curves
    fpr_grid = np.linspace(0.0, 1.0, 1001)
    methods_order = ["Matched_Filter", "Gabor_Bank", "Frangi_Hessian", "Sobel_Edge", "MultiScale_Line"]

    method_configs = [
        ("Matched_Filter",  "Otsu",       "Matched Filter (Otsu)"),
        ("Matched_Filter",  "Hysteresis", "Matched Filter (Hysteresis)"),
        ("Gabor_Bank",      "Otsu",       "Gabor Filter Bank (Otsu)"),
        ("Frangi_Hessian",  "Otsu",       "Frangi Vesselness (Otsu)"),
        ("Frangi_Hessian",  "Triangle",   "Frangi Vesselness (Triangle)"),
        ("Sobel_Edge",      "Otsu",       "Sobel Edge Baseline (Otsu)"),
        ("MultiScale_Line", "Otsu",       "Multi-Scale Line (Otsu)"),
        ("MultiScale_Line", "Triangle",   "Multi-Scale Line (Triangle, Final)"),
    ]

    all_method_rows = []
    roc_curves_by_method: dict[str, list[tuple[str, str, np.ndarray, float]]] = {m: [] for m in methods_order}
    final_preds: dict[str, np.ndarray] = {}
    vk_rows = []

    for img_id, _, _, _ in SELECTED_IMAGES:
        d = data_cache[img_id]
        rgb, ah, vk, fov, clahe_u8 = d["rgb"], d["ah"], d["vk"], d["fov"], d["clahe_u8"]

        # Human second observer vk vs ah
        mvk = compute_segmentation_metrics(vk, ah, fov)
        mvk.update({"image_id": img_id, "group": d["group"], "diagnosis": d["diagnosis"]})
        vk_rows.append(mvk)

        resps = apply_all_filters(clahe_u8, fov)
        aucs = {}
        for mname in methods_order:
            fpr, tpr, roc_auc = compute_roc_inside_fov(resps[mname], ah, fov)
            aucs[mname] = roc_auc
            tpr_interp = np.interp(fpr_grid, fpr, tpr)
            tpr_interp[0] = 0.0
            tpr_interp[-1] = 1.0
            roc_curves_by_method[mname].append((img_id, d["group"], tpr_interp, roc_auc))

        for mname, tname, label in method_configs:
            raw_b = threshold_response(resps[mname], fov, tname)
            clean_b = postprocess_vessel_mask(raw_b, fov)
            if label == "Multi-Scale Line (Triangle, Final)":
                final_preds[img_id] = clean_b
            m = compute_segmentation_metrics(clean_b, ah, fov)
            m.update({
                "image_id": img_id,
                "group": d["group"],
                "diagnosis": d["diagnosis"],
                "filter": mname,
                "threshold": tname,
                "config_label": label,
                "AUC": aucs[mname],
            })
            all_method_rows.append(m)

    df_all = pd.DataFrame(all_method_rows)
    df_all.to_csv(RES_DIR / "step6_all_methods_per_image.csv", index=False)

    df_vk = pd.DataFrame(vk_rows)
    df_vk.to_csv(RES_DIR / "table_interobserver_vk_per_image.csv", index=False)

    # Table I: Final Pipeline Per-Image Results
    df_t1 = df_all[df_all["config_label"] == "Multi-Scale Line (Triangle, Final)"].copy()
    cols_t1 = [
        "image_id", "group", "diagnosis", "TP", "TN", "FP", "FN",
        "Sensitivity", "Specificity", "Accuracy", "Precision", "Dice", "IoU", "AUC"
    ]
    df_t1 = df_t1[cols_t1]
    df_t1.to_csv(RES_DIR / "table1_per_image_final.csv", index=False)

    print("=== TABLE I: FINAL PIPELINE PER-IMAGE RESULTS (MSLD + TRIANGLE + CLEAN, INSIDE FOV) ===")
    for _, r in df_t1.iterrows():
        print(
            f"{r['image_id']} ({r['group'][:4]}) | TP={r['TP']:5d} FP={r['FP']:5d} FN={r['FN']:5d} | "
            f"Sens={r['Sensitivity']:.3f} Spec={r['Specificity']:.3f} Acc={r['Accuracy']:.3f} "
            f"Prec={r['Precision']:.3f} Dice={r['Dice']:.3f} IoU={r['IoU']:.3f} AUC={r['AUC']:.4f}"
        )
    print(
        f"MEAN+/-STD     | Sens={df_t1['Sensitivity'].mean():.3f}+/-{df_t1['Sensitivity'].std():.3f} "
        f"Spec={df_t1['Specificity'].mean():.3f}+/-{df_t1['Specificity'].std():.3f} "
        f"Acc={df_t1['Accuracy'].mean():.3f}+/-{df_t1['Accuracy'].std():.3f} "
        f"Prec={df_t1['Precision'].mean():.3f}+/-{df_t1['Precision'].std():.3f} "
        f"Dice={df_t1['Dice'].mean():.3f}+/-{df_t1['Dice'].std():.3f} "
        f"IoU={df_t1['IoU'].mean():.3f}+/-{df_t1['IoU'].std():.3f} "
        f"AUC={df_t1['AUC'].mean():.4f}+/-{df_t1['AUC'].std():.4f}"
    )

    # Table II: Mean +/- Std per method + Second Observer vk
    t2_rows = []
    metric_cols = ["Sensitivity", "Specificity", "Accuracy", "Precision", "Dice", "IoU", "AUC"]
    for _, _, label in method_configs:
        sub = df_all[df_all["config_label"] == label]
        row = {"Method": label}
        for mc in metric_cols:
            row[f"{mc}_mean"] = float(sub[mc].mean())
            row[f"{mc}_std"] = float(sub[mc].std(ddof=1))
        t2_rows.append(row)
    vk_row = {"Method": "Human Observer 2 (vk vs ah)"}
    for mc in ["Sensitivity", "Specificity", "Accuracy", "Precision", "Dice", "IoU"]:
        vk_row[f"{mc}_mean"] = float(df_vk[mc].mean())
        vk_row[f"{mc}_std"] = float(df_vk[mc].std(ddof=1))
    vk_row["AUC_mean"] = np.nan
    vk_row["AUC_std"] = np.nan
    t2_rows.append(vk_row)

    df_t2 = pd.DataFrame(t2_rows)
    df_t2.to_csv(RES_DIR / "table2_method_comparison.csv", index=False)

    print("\n=== TABLE II: MEAN +/- STD PER METHOD (n=12, INSIDE FOV) ===")
    for _, r in df_t2.iterrows():
        auc_str = f"{r['AUC_mean']:.4f}+/-{r['AUC_std']:.4f}" if pd.notna(r["AUC_mean"]) else "   N/A (binary)   "
        print(
            f"{r['Method']:35s} | Sens={r['Sensitivity_mean']:.3f}+/-{r['Sensitivity_std']:.3f} | "
            f"Spec={r['Specificity_mean']:.3f}+/-{r['Specificity_std']:.3f} | "
            f"Acc={r['Accuracy_mean']:.3f}+/-{r['Accuracy_std']:.3f} | "
            f"Dice={r['Dice_mean']:.3f}+/-{r['Dice_std']:.3f} | AUC={auc_str}"
        )

    # Table III: Healthy vs Pathological Group Comparison
    t3_rows = []
    key_labels = [
        "Matched Filter (Otsu)",
        "Gabor Filter Bank (Otsu)",
        "Frangi Vesselness (Triangle)",
        "Sobel Edge Baseline (Otsu)",
        "Multi-Scale Line (Triangle, Final)",
    ]
    for label in key_labels:
        for grp in ["Healthy", "Pathological"]:
            sub = df_all[(df_all["config_label"] == label) & (df_all["group"] == grp)]
            row = {"Method": label, "Group": grp}
            for mc in metric_cols:
                row[f"{mc}_mean"] = float(sub[mc].mean())
                row[f"{mc}_std"] = float(sub[mc].std(ddof=1))
            t3_rows.append(row)
    for grp in ["Healthy", "Pathological"]:
        sub = df_vk[df_vk["group"] == grp]
        row = {"Method": "Human Observer 2 (vk vs ah)", "Group": grp}
        for mc in ["Sensitivity", "Specificity", "Accuracy", "Precision", "Dice", "IoU"]:
            row[f"{mc}_mean"] = float(sub[mc].mean())
            row[f"{mc}_std"] = float(sub[mc].std(ddof=1))
        row["AUC_mean"] = np.nan
        row["AUC_std"] = np.nan
        t3_rows.append(row)

    df_t3 = pd.DataFrame(t3_rows)
    df_t3.to_csv(RES_DIR / "table3_healthy_vs_pathological.csv", index=False)

    print("\n=== TABLE III: HEALTHY (n=6) vs PATHOLOGICAL (n=6) ===")
    for _, r in df_t3.iterrows():
        auc_s = f"{r['AUC_mean']:.4f}" if pd.notna(r["AUC_mean"]) else "  N/A "
        print(
            f"{r['Method']:35s} | {r['Group']:12s} | "
            f"Sens={r['Sensitivity_mean']:.3f}+/-{r['Sensitivity_std']:.3f} | "
            f"Spec={r['Specificity_mean']:.3f}+/-{r['Specificity_std']:.3f} | "
            f"Dice={r['Dice_mean']:.3f}+/-{r['Dice_std']:.3f} | AUC={auc_s}"
        )

    # Table IV: Preprocessing Ablation (None / Step2 Only / GHE / CLAHE / HistMatch) on Final Detector
    pre_rows = []
    for img_id, _, _, _ in SELECTED_IMAGES:
        d = data_cache[img_id]
        fov, ah = d["fov"], d["ah"]
        raw_g = d["raw_green"]
        step2_u8 = d["step2_u8"]
        ghe_u8, _, _, _ = manual_ghe(step2_u8, mask=fov)
        clahe_u8 = d["clahe_u8"]
        match_u8, _ = manual_histogram_matching(step2_u8, ref_u8, fov, ref_fov)

        pre_variants = [
            ("None (Raw Green)", raw_g),
            ("Denoise + IllumCorr (Base)", step2_u8),
            ("Base + Manual GHE (FOV)", ghe_u8),
            ("Base + CLAHE (2.0, 4x4)", clahe_u8),
            ("Base + HistMatch (im0163)", match_u8),
        ]
        for pname, pimg in pre_variants:
            resp = multiscale_line_detector(pimg, fov)
            _, _, auc_v = compute_roc_inside_fov(resp, ah, fov)
            pred = postprocess_vessel_mask(threshold_response(resp, fov, "Triangle"), fov)
            m = compute_segmentation_metrics(pred, ah, fov)
            m.update({"image_id": img_id, "group": d["group"], "preprocessing": pname, "AUC": auc_v})
            pre_rows.append(m)

    df_pre_img = pd.DataFrame(pre_rows)
    df_pre_img.to_csv(RES_DIR / "step6_preprocessing_ablation_per_image.csv", index=False)

    t4_rows = []
    for pname in [
        "None (Raw Green)",
        "Denoise + IllumCorr (Base)",
        "Base + Manual GHE (FOV)",
        "Base + CLAHE (2.0, 4x4)",
        "Base + HistMatch (im0163)",
    ]:
        sub = df_pre_img[df_pre_img["preprocessing"] == pname]
        row = {"Preprocessing": pname}
        for mc in metric_cols:
            row[f"{mc}_mean"] = float(sub[mc].mean())
            row[f"{mc}_std"] = float(sub[mc].std(ddof=1))
        t4_rows.append(row)
    df_t4 = pd.DataFrame(t4_rows)
    df_t4.to_csv(RES_DIR / "table4_preprocessing_ablation.csv", index=False)

    print("\n=== TABLE IV: PREPROCESSING ABLATION ON FINAL MSLD PIPELINE (n=12, INSIDE FOV) ===")
    for _, r in df_t4.iterrows():
        print(
            f"{r['Preprocessing']:28s} | AUC={r['AUC_mean']:.4f}+/-{r['AUC_std']:.4f} | "
            f"Sens={r['Sensitivity_mean']:.3f}+/-{r['Sensitivity_std']:.3f} | "
            f"Spec={r['Specificity_mean']:.3f}+/-{r['Specificity_std']:.3f} | "
            f"Dice={r['Dice_mean']:.3f}+/-{r['Dice_std']:.3f}"
        )

    # Figure 6: ROC Curves (Left: Per-image ROC for Final MSLD; Right: Mean ROC across all 5 methods + vk star)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6))

    # Left panel: Per-image ROC for MultiScale_Line
    healthy_cmap = plt.cm.Blues(np.linspace(0.45, 0.9, 6))
    path_cmap = plt.cm.OrRd(np.linspace(0.45, 0.9, 6))
    h_idx, p_idx = 0, 0
    for img_id, grp, tpr_i, auc_i in roc_curves_by_method["MultiScale_Line"]:
        if grp == "Healthy":
            col = healthy_cmap[h_idx]
            ls = "-"
            h_idx += 1
        else:
            col = path_cmap[p_idx]
            ls = "--"
            p_idx += 1
        axes[0].plot(fpr_grid, tpr_i, color=col, linestyle=ls, linewidth=1.6,
                     label=f"{img_id} ({grp[0]}): {auc_i:.3f}")
    axes[0].plot([0, 1], [0, 1], "k:", linewidth=1.0, alpha=0.6)
    axes[0].set_title("Per-Image ROC Curves: Final MSLD Pipeline", fontsize=11)
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].legend(fontsize=7.6, loc="lower right", ncol=2)
    axes[0].grid(alpha=0.3, linestyle="--")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.02)

    # Right panel: Multi-method Mean ROC (+/- 1 std band for top method) + vk operating point
    method_styles = [
        ("MultiScale_Line", "Multi-Scale Line (MSLD)", "#1f77b4", "-"),
        ("Gabor_Bank",      "Multi-Scale Gabor Bank",  "#2ca02c", "-."),
        ("Matched_Filter",  "Chaudhuri Matched Filter", "#ff7f0e", "--"),
        ("Frangi_Hessian",  "Frangi Hessian Vesselness", "#9467bd", ":"),
        ("Sobel_Edge",      "Sobel Edge Baseline",     "#d62728", (0, (3, 1, 1, 1))),
    ]
    for mkey, mlabel, col, ls in method_styles:
        tprs = np.array([x[2] for x in roc_curves_by_method[mkey]])
        aucs = [x[3] for x in roc_curves_by_method[mkey]]
        mean_tpr = tprs.mean(axis=0)
        std_tpr = tprs.std(axis=0, ddof=1)
        mean_auc, std_auc = float(np.mean(aucs)), float(np.std(aucs, ddof=1))
        axes[1].plot(fpr_grid, mean_tpr, color=col, linestyle=ls, linewidth=2.1,
                     label=f"{mlabel} (AUC={mean_auc:.3f}±{std_auc:.3f})")
        if mkey == "MultiScale_Line":
            axes[1].fill_between(fpr_grid, np.clip(mean_tpr - std_tpr, 0, 1),
                                 np.clip(mean_tpr + std_tpr, 0, 1), color=col, alpha=0.14)

    vk_fpr = 1.0 - float(df_vk["Specificity"].mean())
    vk_tpr = float(df_vk["Sensitivity"].mean())
    axes[1].scatter([vk_fpr], [vk_tpr], marker="*", s=180, color="black", zorder=10,
                    label=f"Observer 2 (vk): Sens={vk_tpr:.3f}, Spec={1-vk_fpr:.3f}")
    axes[1].plot([0, 1], [0, 1], "k:", linewidth=1.0, alpha=0.6)
    axes[1].set_title("Mean ROC Comparison Across Methods (n=12, Inside FOV)", fontsize=11)
    axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[1].set_ylabel("True Positive Rate (Sensitivity)")
    axes[1].legend(fontsize=8.2, loc="lower right")
    axes[1].grid(alpha=0.3, linestyle="--")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.02)

    fig.suptitle("Receiver Operating Characteristic (ROC) Evaluation Inside FOV", fontsize=12.5, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(FIG_DIR / "fig6_roc_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 7: Best vs Worst (Failure-Case) Error Maps (TP=Green, FP=Red, FN=Blue)
    df_sorted = df_t1.sort_values("Dice", ascending=True).reset_index(drop=True)
    worst3 = df_sorted.iloc[:3]["image_id"].tolist()
    best1 = df_sorted.iloc[-1:]["image_id"].tolist()
    selected_vis = best1 + worst3  # 1 Best + 3 Worst = 4 rows x 4 cols

    print("\n=== FAILURE-CASE RANKING (SORTED BY DICE) ===")
    for _, r in df_sorted.iterrows():
        print(f"  {r['image_id']} ({r['group']} - {r['diagnosis']}): Dice={r['Dice']:.3f}, Sens={r['Sensitivity']:.3f}, Spec={r['Specificity']:.3f}, AUC={r['AUC']:.4f}")

    short_diag = {
        "im0255": "Normal (Healthy)",
        "im0002": "CNV & Arteriosclerotic Retin.",
        "im0003": "Large Drusen & Geog. Atrophy",
        "im0001": "Background Diabetic Retin.",
        "im0005": "CRAO & CRVO",
        "im0044": "Retinitis (Chorioretinal)",
        "im0139": "Background Diabetic Retin.",
    }
    fig, axes = plt.subplots(len(selected_vis), 4, figsize=(14.5, 3.3 * len(selected_vis)))
    for row_idx, img_id in enumerate(selected_vis):
        d = data_cache[img_id]
        rgb, ah, fov = d["rgb"], d["ah"], d["fov"]
        pred = final_preds[img_id]
        m_row = df_t1[df_t1["image_id"] == img_id].iloc[0]
        tag = "BEST" if row_idx == 0 else f"WORST #{row_idx}"

        err_map = np.zeros((*fov.shape, 3), dtype=np.uint8)
        tp_m = pred & ah & fov
        fp_m = pred & (~ah) & fov
        fn_m = (~pred) & ah & fov
        err_map[tp_m] = [40, 210, 80]    # Green = TP
        err_map[fp_m] = [235, 50, 50]    # Red = FP
        err_map[fn_m] = [55, 135, 245]   # Blue = FN

        row_axes = axes[row_idx]
        row_axes[0].imshow(rgb)
        row_axes[0].set_title(f"[{tag}] {img_id} ({d['group']})\n{short_diag.get(img_id, d['diagnosis'])}", fontsize=9.2)
        row_axes[1].imshow(ah & fov, cmap="gray")
        row_axes[1].set_title("Ground Truth (ah)", fontsize=9.2)
        row_axes[2].imshow(pred, cmap="gray")
        row_axes[2].set_title(f"Prediction (Dice={m_row['Dice']:.3f}, AUC={m_row['AUC']:.3f})", fontsize=9.2)
        row_axes[3].imshow(err_map)
        row_axes[3].set_title(f"Error Map (TP=G, FP=R, FN=B)\nSens={m_row['Sensitivity']:.2f}, Spec={m_row['Specificity']:.3f}", fontsize=9.2)
        for ax in row_axes:
            ax.axis("off")

    fig.suptitle("Best Case vs Failure-Case Analysis: RGB, Ground Truth, Prediction & TP/FP/FN Error Maps", fontsize=12.5, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(FIG_DIR / "fig7_failure_cases.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_step6()
