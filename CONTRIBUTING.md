# Contributing to STARE retinal vessel segmentation

Start at the root of the repository, next to requirements.txt. For a fresh copy, run

```sh
git clone https://github.com/basil-abo6/stare-retinal-vessel-segmentation.git
cd stare-retinal-vessel-segmentation
```

If reviewing a proposed change, switch to its branch or copy its files into the working tree before running the checks below. Use Python 3.12 in a virtual environment.

## Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install ./tools/vessel-eval
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src/check_stare_data.py
```

## Linux and macOS

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install ./tools/vessel-eval
python -m unittest discover -s tests -v
python src/check_stare_data.py
```

## What the checks mean

The tests create temporary synthetic examples. They check count-based evaluation, the ROC calculation inside the field of view, border handling, observer order, and input errors. These tests need no retinal dataset. They do not establish performance on real images.

The separate data check reads the cases selected in `src/utils.py` using the existing loader. For example, `python src/check_stare_data.py --case im0081` expects these three paths under the data directory.

- `images/im0081.ppm.gz`
- `labels-ah/im0081.ah.ppm.gz`
- `labels-vk/im0081.vk.ppm.gz`

Use `--data-dir PATH` to check another local copy. The check reads files without changing them. Exit code 1 means at least one case failed. Check file names, compression, RGB channels, mask dimensions and whether each mask contains both classes. The checker cannot detect a swapped or misregistered label of the right dimensions. The main pipeline uses its own default data path.

## Proposing a change

Describe the problem and give a minimal example. Add a test using a synthetic image if possible. For algorithm changes, document parameters and explain how you compared the same cases, reference observer and field of view. Keep personal paths, private images, downloads and virtual environments out of the change. Discuss dataset redistribution and code licensing with the authors before adding third-party material.

## Evaluation tool

The standalone evaluator lives in tools/vessel-eval. Run its tests from the repository root after installation.

```sh
python -m vessel_eval demo
python -m unittest discover -s tools/vessel-eval/tests -v
```

The integration suite checks 250 deterministic predictions against the original evaluation utility. When a denominator is zero, the command reports null to distinguish an undefined ratio from an observed score of zero.
