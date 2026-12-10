# Top-k cell selection from microscopy images

Yuntian Yang and Yiyang Zhang | MIT 9.520, Group 6, Project 48

[Open in Colab](https://colab.research.google.com/drive/1e6-4E_McmEdzK5ZQs_-oN_ipZmKjDCPG) | [Data and weights](https://github.com/yyttim/top-k-cell-selection/releases/tag/v1.0.0) | [Figures](figures) | [Results](results)

Which training objective finds the most high-expressing cells for a 96-well plate? We rank white blood cells using transmitted-light images alone. A hit is a cell in the brightest 10% of its slide by measured fluorescence.

[Field-adjusted upper-tail regression](screening/regression.py) preserves intensity differences among the brightest 20% of training cells and reduces shifts shared within each microscope field. We fit this target by ridge regression on frozen CNN–ViT features.

With 64 training fields per marker and 128 principal components, our model averaged **49.09 hits per 96 selections** across eight markers, compared with [45.87 for ListNet and 45.39 for intensity MSE](results/comparisons.csv). Intensity MSE had the highest [whole-slide rank correlation](results/metrics.csv).

![Mean precision across eight marker slides for quotas from 1 to 384 cells. Field-adjusted upper-tail regression leads the five baselines throughout.](figures/field-benchmark.png)

With all eligible training fields and eight components, fitting [four brightness grades](results/label_loss.csv) under squared loss closed 79% of ListNet’s lead over intensity regression. In the [cutoff experiment](figures/graded-cutoff-sweep.pdf), grading the brightest 20% outperformed a binary target at the same cutoff. Restricting grades to the brightest 1% reversed the effect.

## Reproduce the study

In Colab, run Section 1 for the CD3 experiment or choose **Runtime → Run all** to fit all six methods on eight markers. The notebook downloads the frozen image features and cell measurements from the release and fits the readouts on CPU.

To refit all readouts, download [cell-screening-features.zip](https://github.com/yyttim/top-k-cell-selection/releases/download/v1.0.0/cell-screening-features.zip) into `inputs/`. Run from the repository root with Python 3.13.

```sh
python -m pip install -r requirements.txt
python reproduce.py inputs/cell-screening-features.zip --jobs 8
python plot.py reproduced/results
```

For the main comparison and [ablation](figures/field-ablation.pdf) alone, append `--only screen` to both scripts. To redraw the five figures from the included tables, run `python plot.py`. All outputs go to `reproduced/`.

<details>
<summary>Experiments and results</summary>

| Report | Experiment | Results |
|---|---|---|
| §4 | [Features and labels](experiments/features.py) | [Components](results/features.csv), [grades](results/ordinal_levels.csv), [label vs. loss](results/label_loss_contrasts.csv) |
| §5.1 | [Training cutoffs](experiments/cutoffs.py) | [Sweep](results/cutoffs.csv), [paired effects](results/cutoff_effects.csv) |
| §5.2–5.3 | [Grading](experiments/grading.py) | [Shortlist changes](results/grading.csv), [within-field permutations](results/within_field.csv) |
| §6.1–6.2 | [Main screen](experiments/screen.py) | [Precision curves](results/precision.csv), [metrics](results/metrics.csv), [contrasts](results/comparisons.csv) |
| §6.2, §7 | [Field controls](experiments/fields.py) | [Shrinkage](results/field_controls.csv), [leave-one-marker-out](results/leave_one_out.csv) |
| §6.3 | [Decision losses](experiments/decision.py) | [Hit-label MSE, ramp and SPO+](results/matched_losses.csv) |

The main screen averages 40 draws per marker, then weights all eight markers equally. The curves show percentages. The metrics table stores precision and recall as proportions.

The cutoff sweep re-estimates thresholds in each training fold. The paired comparisons fix them within a draw. Table 1 uses integer grades. Table 2 uses mean log excess in each bin.

Two controls, the [training-defined hit threshold](results/training_threshold.csv) and within-field permutations, use [bootstrap maxima](screening/calibration.npz) calibrated jointly over both transfer directions. The code checks the resamples before reusing them. All other intervals come directly from the current fits.

</details>

<details>
<summary>Fitted models and tests</summary>

The main screen also writes [screening-readouts.npz](https://github.com/yyttim/top-k-cell-selection/releases/download/v1.0.0/screening-readouts.npz). Its `slopes` array is indexed by marker, training draw, principal component and method. For marker `m` and draw `j`, rank the cells by each column of `X[:, :128] @ slopes[m, j]`. Intercepts cancel within a slide.

```sh
python -m pip install pytest
python -m pytest -q
```

</details>

## Data and model

The [BSCCM dataset](https://doi.org/10.5061/dryad.sxksn038s) provides the BSCCMNIST image crops and fluorescence measurements. The [encoder](encoder) uses the CNN–ViT architecture of [Nazir and Behera](https://doi.org/10.1007/978-3-032-31666-0_41). The [upstream implementation](encoder/vendor/reference_model.py) retains its [MIT license](encoder/vendor/LICENSE).

## AI Usage Statement

We used OpenAI Codex to help identify relevant literature, organize and debug our code, and prepare figures. We also used it to polish the manuscript and refine its LaTeX formatting.
