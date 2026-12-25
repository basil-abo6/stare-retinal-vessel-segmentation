# STARE evaluation on eight additional images

The original project chose preprocessing and threshold settings using twelve selected images. This separate experiment keeps the existing six-step pipeline intact. It estimates how well the original method and one alternative transfer to the eight remaining STARE images.

## Run from the repository root

Use a virtual environment with the project dependencies. Choose a new output directory for each run. The first test command needs no images. The last command needs all twenty STARE triplets.

```sh
python -m pip install -r requirements.txt
python experiments/holdout/test_protocol.py
python experiments/holdout/validate_holdout.py --out results/holdout_run_01
```

Pass `--data-dir PATH` for a separate STARE folder containing images, labels-ah and labels-vk. Keep the original compressed files and names. The script does not modify the input files. The same commands work in VS Code and Antigravity terminals when the virtual environment is active.

## Protocol

- Development uses the original 12 image IDs. The holdout uses im0004, im0077, im0082, im0236, im0239, im0291, im0319 and im0324. Case im0077 contributes to segmentation only. Its ambiguous diagnostic category is irrelevant to the overall segmentation metrics.
- Both arms use the original field of view, green-channel preprocessing, CLAHE with clip 2 and a 4 by 4 tile grid, and morphological cleanup.
- The baseline uses the multiscale line detector and Triangle threshold. The alternative combines standardized line and Gabor responses, then thresholds by an upper pixel fraction within the field. The fraction describes a target before cleanup. Pixel ties can change the selected count.
- The search compares four Gabor weights and five fractions on development images only. It maximizes mean image Dice against observer AH. Ties favor lower Gabor weight, then smaller fraction. The parameters are saved before scoring the remaining images. VK is the secondary reference.
- The primary comparison is the paired difference in mean image Dice against AH on the eight extra images. A percentile bootstrap uses 10,000 paired image resamples and seed 42. This small, retrospective split is from one dataset. Patient independence is unverified. The estimates are exploratory and cannot establish clinical performance.

## Observed results

The original 12-image baseline reproduced all saved confusion counts. The alternative selected zero Gabor weight and a 12% upper fraction. It used the same ordering of pixels as the baseline, which explains their equal ROC AUC.

| Eight images, AH reference | Baseline | Alternative |
| --- | ---: | ---: |
| Mean Dice | 0.7683 | 0.7550 |
| Mean IoU | 0.6260 | 0.6102 |
| Sensitivity | 0.7885 | 0.8211 |
| Specificity | 0.9712 | 0.9652 |
| Precision | 0.7579 | 0.7103 |
| Accuracy | 0.9544 | 0.9501 |
| ROC AUC | 0.9620 | 0.9620 |

The alternative improved Dice on four images and reduced it on four. The mean change was −0.0133 with a 95% bootstrap interval of [−0.0427, 0.0101]. Mean Dice against VK was 0.7303 for the baseline and 0.7181 for the alternative. Keep the original method as the default. The interval includes zero. Future tuning should use a new independent evaluation set.

## Outputs

The script creates tuning_per_case.csv, tuning.csv, locked_config.json, per_image.csv, means.csv and paired.json. The means give equal weight to each image. The scores reflect the algorithm and the reference masks inside the chosen field of view. A different field or observer changes the comparison.
