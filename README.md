# Retinal Blood Vessel Segmentation on STARE (Classical Image Processing)

**Authors:** Basil Hassan Ahmed, Hassan Hashim Bayomi, Mohamed Sharif Ahmed

## Project Structure
* `STARE_Retinal_Vessel_Segmentation.ipynb` — Executed, self-contained **VS Code Jupyter Notebook** (with live cell outputs, inline 300-dpi figures, and tables).
* `src/` — Modular Python implementation (`utils.py`, `step1_colorspace.py` through `step6_validation_failure.py`, `run_all.py`, `build_notebook.py`).
* `.vscode/` — Preconfigured VS Code interpreter (`settings.json`) and one-click `F5` run configuration (`launch.json`).
* `data/` — Downloaded and extracted STARE dataset archives (`stare-images.tar`, `labels-ah.tar`, `labels-vk.tar`, `all-mg-codes.txt`, `diagnoses.html`).
* `figures/` — All 300-dpi publication figures generated directly by the pipeline.
* `results/` — All per-image, per-method, group breakdown, ablation, and inter-observer CSV tables.
* `report/` — IEEE conference format LaTeX report (`main.tex`, `refs.bib`) and Overleaf-ready bundle (`overleaf_stare_report.zip`).
* `VIVA_CHEATSHEET.md` — Top 10 expected viva questions with concise, evidence-grounded answers.

## Running in VS Code
1. Open the project folder in VS Code:
   ```powershell
   code "C:\Users\LAPTOP SHOP\.gemini\antigravity\scratch\stare-vessel-segmentation"
   ```
2. **Option A (Interactive Notebook):** Open `STARE_Retinal_Vessel_Segmentation.ipynb` and select the `Python 3.13 (STARE)` kernel (`C:\Users\LAPTOP SHOP\AppData\Local\Programs\Python\Python313\python.exe`). All outputs are already populated and every cell runs locally.
3. **Option B (Python Script / Debugger):** Press `F5` in VS Code (uses `.vscode/launch.json`) or run:
   ```powershell
   python src/run_all.py
   ```

## Compiling the IEEE Report in Overleaf
Upload `report/overleaf_stare_report.zip` directly via **New Project -> Upload Project** in Overleaf (compiler: `pdfLaTeX`).
