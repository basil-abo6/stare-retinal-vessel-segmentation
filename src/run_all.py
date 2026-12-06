"""End-to-end runner executing Steps 1-6 of the STARE retinal vessel segmentation pipeline."""

from __future__ import annotations

import step1_colorspace
import step2_preprocessing
import step3_histogram
import step4_spatial_filters
import step5_binarization_postproc
import step6_validation_failure


def main() -> None:
    print(">>> Running Step 1: Color Space & Channel Selection")
    step1_colorspace.run_step1()

    print("\n>>> Running Step 2: Denoising & Illumination Correction")
    step2_preprocessing.run_step2()

    print("\n>>> Running Step 3: Histogram Processing (GHE, CLAHE Sweep, HistMatch)")
    df_sweep, _ = step3_histogram.run_step3()
    best_row = df_sweep.sort_values(["Frangi_AUC_mean", "CNR_mean"], ascending=[False, False]).iloc[0]
    best_cl = float(best_row["clipLimit"])
    best_tg = tuple(int(v) for v in best_row["tileGridSize"].split("x"))

    print(f"\n>>> Running Step 4: Spatial Vessel Filtering (CLAHE clip={best_cl}, tile={best_tg})")
    step4_spatial_filters.run_step4(clip_limit=best_cl, tile_grid=best_tg)

    print("\n>>> Running Step 5: Binarization & Morphological Post-Processing")
    step5_binarization_postproc.run_step5(clip_limit=best_cl, tile_grid=best_tg)

    print("\n>>> Running Step 6: Quantitative Validation, ROC Curves, Ablations & Failure Analysis")
    step6_validation_failure.run_step6(clip_limit=best_cl, tile_grid=best_tg)

    print("\n>>> Pipeline completed successfully. Figures saved in figures/, tables in results/.")


if __name__ == "__main__":
    main()
