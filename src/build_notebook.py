"""Generate a clean, self-contained VS Code-ready Jupyter notebook (.ipynb) from the verified pipeline."""

from __future__ import annotations

import pathlib
import nbformat as nbf

ROOT = pathlib.Path(__file__).resolve().parent.parent


def build_colab_notebook() -> pathlib.Path:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str) -> None:
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md(
        """
# Retinal Blood Vessel Segmentation from Color Fundus Images (STARE Dataset)
**Classical Image Processing Pipeline (No Deep Learning) — VS Code Local Edition**

**Authors:** Basil Hassan Ahmed, Hassan Hashim Bayomi, Mohamed Sharif Ahmed

This notebook runs locally in **VS Code** on the STARE (*Structured Analysis of the Retina*) dataset:
1. **Data Acquisition & Automatic FOV Masking** (`stare-images.tar`, `labels-ah.tar`, `labels-vk.tar`, `all-mg-codes.txt`)
2. **Color Space & Channel Selection** (RGB, HSV, CIE $L^*a^*b^*$ quantitative justification)
3. **Denoising, Illumination Correction & FOV Border Handling** (Gaussian, Median, Bilateral; padded large-median shade subtraction)
4. **Histogram Processing** (Manual NumPy GHE, CLAHE parameter sweep, Manual NumPy Histogram Matching)
5. **Spatial Filtering for Vessel Detection** (Chaudhuri Matched Filter, Multi-Scale Gabor Bank, Frangi Vesselness, Sobel/Canny Edge Detector, Nguyen Multi-Scale Line Detector)
6. **Binarization & Morphological Post-Processing** (Otsu, Isodata, Triangle, Hysteresis; connected-component & compact-blob artifact removal)
7. **Quantitative Validation, ROC Analysis, Ablations & Failure-Case Analysis** (all metrics strictly inside the FOV)
"""
    )

    md("## 0. Environment Setup, Reproducibility & Local STARE Data Check")
    code(
        """
import gzip
import io
import os
import pathlib
import random
import shutil
import subprocess
import tarfile
import warnings

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_fill_holes, convolve, distance_transform_edt
from skimage.exposure import match_histograms
from skimage.filters import (
    apply_hysteresis_threshold,
    frangi,
    threshold_isodata,
    threshold_otsu,
    threshold_triangle,
)
from skimage.measure import label, regionprops
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.morphology import closing, disk
from sklearn.metrics import auc, roc_auc_score, roc_curve

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT_DIR = pathlib.Path.cwd()
if ROOT_DIR.name == "src":
    ROOT_DIR = ROOT_DIR.parent
DATA_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"
RES_DIR = ROOT_DIR / "results"
for d in (DATA_DIR, FIG_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

print("VS Code Local Workspace:", ROOT_DIR)
print("Environment ready. Seed =", SEED)
"""
    )

    code(
        """
# Cross-platform STARE Download & Extraction (Windows / VS Code & Linux compatible)
URLS = {
    "stare-images.tar": "https://cecas.clemson.edu/~ahoover/stare/probing/stare-images.tar",
    "labels-ah.tar": "https://cecas.clemson.edu/~ahoover/stare/probing/labels-ah.tar",
    "labels-vk.tar": "https://cecas.clemson.edu/~ahoover/stare/probing/labels-vk.tar",
    "all-mg-codes.txt": "https://cecas.clemson.edu/~ahoover/stare/diagnoses/all-mg-codes.txt",
}

def download_and_extract_stare(data_dir: pathlib.Path = DATA_DIR) -> None:
    for fname, url in URLS.items():
        out_path = data_dir / fname
        if out_path.exists() and out_path.stat().st_size > 0:
            print(f"[OK] Found existing {fname}")
            continue
        print(f"Downloading {fname} ...")
        downloaded = False
        if shutil.which("wget"):
            res = subprocess.run(["wget", "-q", "--tries=3", "-O", str(out_path), url], check=False)
            downloaded = res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0
        if not downloaded:
            try:
                import truststore
                truststore.inject_into_ssl()
            except Exception:
                pass
            try:
                import requests
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                out_path.write_bytes(r.content)
                downloaded = True
            except Exception as exc:
                raise RuntimeError(
                    f"Automatic download failed for {fname} ({exc}).\\n"
                    f"MANUAL UPLOAD INSTRUCTIONS -> Place these 4 files inside {data_dir}:\\n"
                    "  1. stare-images.tar (https://cecas.clemson.edu/~ahoover/stare/probing/index.html)\\n"
                    "  2. labels-ah.tar    (https://cecas.clemson.edu/~ahoover/stare/probing/index.html)\\n"
                    "  3. labels-vk.tar    (https://cecas.clemson.edu/~ahoover/stare/probing/index.html)\\n"
                    "  4. all-mg-codes.txt (https://cecas.clemson.edu/~ahoover/stare/diagnoses/)"
                ) from exc

    for tar_name, sub_dir in [
        ("stare-images.tar", "images"),
        ("labels-ah.tar", "labels-ah"),
        ("labels-vk.tar", "labels-vk"),
    ]:
        target = data_dir / sub_dir
        target.mkdir(parents=True, exist_ok=True)
        if not any(target.glob("*.ppm.gz")):
            with tarfile.open(data_dir / tar_name, "r:*") as tf:
                tf.extractall(target, filter="data")
        print(f"[OK] {sub_dir}: {len(list(target.glob('*.ppm.gz')))} files")

download_and_extract_stare(DATA_DIR)
"""
    )

    md(
        """
### Selected Cohort (12 STARE Images: 6 Healthy + 6 Pathological) & Automatic FOV Masking
We select 12 images from the STARE probing dataset with unambiguous clinical diagnoses from `all-mg-codes.txt`: 6 Healthy (`0 Normal`) and 6 Pathological covering Background Diabetic Retinopathy (`7`), Choroidal Neovascularization & Arteriosclerotic Retinopathy (`13 9`), Large Drusen & Geographic Atrophy (`14`), CRAO & CRVO (`3 5`), and Retinitis (`14`). `im0077` is excluded due to its conflicting annotation (`0 10 Normal AND Hypertensive Retinopathy [V: How could it be?]`).

Because STARE lacks official FOV masks, we automatically construct an eroded FOV mask for each image and compute **all metrics strictly inside the FOV**.
"""
    )

    code(
        """
SELECTED_IMAGES = [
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

df_sel = pd.DataFrame(SELECTED_IMAGES, columns=["image_id", "stare_code", "diagnosis", "group"])
df_sel.to_csv(RES_DIR / "dataset_selection.csv", index=False)
display(df_sel) if "display" in globals() else print(df_sel.to_string(index=False))

def load_stare_case(img_id: str, data_dir: pathlib.Path = DATA_DIR):
    with gzip.open(data_dir / "images" / f"{img_id}.ppm.gz", "rb") as f:
        rgb = np.array(Image.open(io.BytesIO(f.read())), dtype=np.uint8)
    with gzip.open(data_dir / "labels-ah" / f"{img_id}.ah.ppm.gz", "rb") as f:
        ah = np.array(Image.open(io.BytesIO(f.read()))) > 0
    with gzip.open(data_dir / "labels-vk" / f"{img_id}.vk.ppm.gz", "rb") as f:
        vk = np.array(Image.open(io.BytesIO(f.read()))) > 0
    return rgb, ah, vk

def generate_fov_mask(rgb: np.ndarray, erode_radius: int = 6) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    otsu_t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(38.0, 0.48 * float(otsu_t))
    mask = (blur > thresh).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        mask = (labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    mask = binary_fill_holes(mask).astype(np.uint8)
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_radius + 1, 2 * erode_radius + 1))
    return cv2.erode(mask, k_erode, iterations=1).astype(bool)

def pad_fov_border(image: np.ndarray, fov_mask: np.ndarray, iterations: int = 35) -> np.ndarray:
    img_f = image.astype(np.float64)
    mask = fov_mask.astype(bool)
    if mask.all() or not mask.any():
        return img_f.copy()
    _, indices = distance_transform_edt(~mask, return_indices=True)
    extrap = img_f[indices[0], indices[1]]
    if iterations > 0:
        sigma = max(2.0, min(8.0, iterations / 5.0))
        blurred = cv2.GaussianBlur(extrap, (0, 0), sigmaX=sigma)
        return np.where(mask, img_f, blurred)
    return extrap

def compute_segmentation_metrics(pred: np.ndarray, gt: np.ndarray, fov_mask: np.ndarray) -> dict:
    p = pred[fov_mask].astype(bool)
    g = gt[fov_mask].astype(bool)
    tp = int(np.sum(p & g))
    tn = int(np.sum((~p) & (~g)))
    fp = int(np.sum(p & (~g)))
    fn = int(np.sum((~p) & g))
    eps = 1e-12
    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Sensitivity": float(tp / (tp + fn + eps)),
        "Specificity": float(tn / (tn + fp + eps)),
        "Accuracy": float((tp + tn) / (tp + tn + fp + fn + eps)),
        "Precision": float(tp / (tp + fp + eps)),
        "Dice": float((2.0 * tp) / (2.0 * tp + fp + fn + eps)),
        "IoU": float(tp / (tp + fp + fn + eps)),
    }

def compute_roc_inside_fov(score_map: np.ndarray, gt: np.ndarray, fov_mask: np.ndarray):
    fpr, tpr, _ = roc_curve(gt[fov_mask].astype(np.uint8), score_map[fov_mask].astype(np.float64))
    return fpr, tpr, float(auc(fpr, tpr))
"""
    )

    # Read verified functions/runners directly from src/step1..step6?
    # Better: extract clean inline code from src/step1..step6 stripping module import boilerplate
    # so the notebook is 100% self-contained AND strictly identical to the tested Python scripts!
    def read_step_body(filename: str, skip_prefixes: tuple[str, ...]) -> str:
        lines = (ROOT / "src" / filename).read_text(encoding="utf-8").splitlines()
        out = []
        skip_import_block = False
        for ln in lines:
            if ln.startswith('"""Step '):
                continue
            if ln.startswith("from __future__"):
                continue
            if ln.startswith("import matplotlib") or ln.startswith("matplotlib.use"):
                continue
            if (
                ln.startswith("from utils import")
                or ln.startswith("from step")
                or any(ln.startswith(p) for p in skip_prefixes)
            ):
                if "(" in ln and ")" not in ln:
                    skip_import_block = True
                continue
            if skip_import_block:
                if ")" in ln:
                    skip_import_block = False
                continue
            if ln.strip() == 'if __name__ == "__main__":':
                break
            if ln.strip() == "plt.close(fig)":
                out.append("    plt.show()")
            out.append(ln)
        body = "\n".join(out).strip()
        # Syntax-check every generated cell before writing
        compile(body, filename, "exec")
        return body

    common_skips = (
        "import matplotlib", "import numpy", "import pandas", "import cv2",
        "from scipy", "from skimage", "from sklearn",
    )

    md("## 1. Color Space and Channel Selection\nDecompose into RGB, HSV, and CIE $L^*a^*b^*$ and quantify Weber contrast, CNR, Fisher Discriminant Ratio (FDR), background SNR, and raw single-channel ROC AUC inside the FOV.")
    code(read_step_body("step1_colorspace.py", common_skips) + "\n\nrun_step1()")

    md("## 2. Noise Reduction, Illumination Correction & FOV Border Handling\nCompare Gaussian, Median ($3\\times 3$), and Bilateral denoising using real background Immerkaer noise, CNR, and synthetic Gaussian+impulse PSNR/SSIM, then evaluate background estimation and FOV border extrapolation.")
    code(read_step_body("step2_preprocessing.py", common_skips) + "\n\nrun_step2()")

    md("## 3. Histogram Processing (Manual GHE, CLAHE Sweep, Manual Histogram Matching)\nVerify manual NumPy GHE against `cv2.equalizeHist` (0-pixel difference), sweep CLAHE `(clipLimit, tileGridSize)`, select the optimal healthy reference (`im0163`), and verify manual CDF Histogram Matching against `skimage.exposure.match_histograms`.")
    code(read_step_body("step3_histogram.py", common_skips) + "\n\ndf_sweep, df_hist_comp = run_step3()")

    md("## 4. Spatial Filtering for Vessel Detection\nImplement and compare 5 classical detectors: Chaudhuri Matched Filter, Multi-Scale 2D Gabor Bank, Frangi Multi-Scale Hessian Vesselness (`black_ridges=True`), Sobel/Canny Edge Baseline, and Nguyen Multi-Scale Line Detector (MSLD).")
    code(read_step_body("step4_spatial_filters.py", common_skips) + "\n\nrun_step4(clip_limit=2.0, tile_grid=(4, 4))")

    md("## 5. Binarization and Morphological Post-Processing\nCompare Global Otsu, Isodata, Triangle, and Hysteresis thresholding inside the FOV, followed by connected-component removal, morphological closing/hole-filling, and compact-blob artifact suppression.")
    code(read_step_body("step5_binarization_postproc.py", common_skips) + "\n\nrun_step5(clip_limit=2.0, tile_grid=(4, 4))")

    md("## 6 & 7. Quantitative Validation, ROC Curves, Ablations, Inter-Observer (`vk`) & Failure-Case Analysis\nCompute all pixel-level metrics strictly inside the FOV, generate Tables I–IV CSVs, plot per-image & multi-method mean ROC curves alongside observer `vk`, and inspect Best vs Worst error maps (TP=Green, FP=Red, FN=Blue).")
    code(read_step_body("step6_validation_failure.py", common_skips) + "\n\nrun_step6(clip_limit=2.0, tile_grid=(4, 4))")

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3.13 (STARE)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.13.2",
        },
    }
    nbf.validate(nb)
    out_nb = ROOT / "STARE_Retinal_Vessel_Segmentation.ipynb"
    with open(out_nb, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("Wrote validated notebook:", out_nb)
    return out_nb


if __name__ == "__main__":
    build_colab_notebook()
