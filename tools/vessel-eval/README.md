# STARE Vessel Eval

Evaluate vessel predictions against an observer mask inside a supplied field of view (FOV). The command reads local images and prints JSON. No network access or retinal data is required for the demo.

## Quick start

Run these commands in the directory containing pyproject.toml with Python 3.10 or newer, ideally in a fresh virtual environment.

```sh
python -m pip install .
python -m vessel_eval demo
python -m unittest discover -s tests -v
```

The demo evaluates five pixels. Two true positives, one true negative, one false positive and one false negative give Dice 0.6667 and IoU 0.5.

## Evaluate an image

```sh
vessel-eval score pred.png im0081.ah.ppm.gz fov.png
```

Use single-channel binary images with identical dimensions and pixel alignment. Masks accept values 0 and 1, or 0 and 255. Save palette images as grayscale first. Choose a threshold for probability maps before running the command and record that choice. Only pixels with a nonzero FOV value count. Use the same field for all methods being compared. A single observer is the reference for each row.

## Evaluate several cases

Save a manifest such as the following in cases.csv. Paths are relative to the CSV file.

```csv
id,prediction,reference,fov
im0081,pred/81.png,labels-ah/im0081.ah.ppm.gz,fov/81.png
im0162,pred/162.png,labels-ah/im0162.ah.ppm.gz,fov/162.png
```

```sh
vessel-eval batch cases.csv > scores.json
```

Every ID must be unique. Results include counts, Dice, IoU, sensitivity, specificity, precision and accuracy. The pooled summary combines pixel counts before computing each ratio. The case mean weights each case equally among cases with a defined value. A zero denominator produces JSON null. The defined_cases field reports each denominator for the means. An empty FOV, invalid masks or unreadable files cause exit code 2. A failed batch emits no partial JSON.

## Python example

```python
from vessel_eval import evaluate, summarize

one = evaluate([[1, 0]], [[1, 1]], [[1, 1]])
two = evaluate([[0, 1]], [[0, 1]], [[1, 1]])
print(summarize([one, two])["case_mean"]["dice"])
```

For the linked STARE project, pass the arrays returned by its loader, predicted mask and FOV directly to evaluate. Undefined ratios differ from implementations that add a small constant to the denominator. Preserve the original experiment settings when comparing outputs.

This research utility does not train a model, assess clinical performance or distribute the STARE dataset.
