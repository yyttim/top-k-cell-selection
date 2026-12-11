# Training Objectives for Top-k Cell Selection

Yuntian Yang and Yiyang Zhang<br>
MIT 9.520, Project 48, Group 6<br>
Colab notebook: <https://colab.research.google.com/drive/1e6-4E_McmEdzK5ZQs_-oN_ipZmKjDCPG>

We use transmitted-light images to select 96 white blood cells for follow-up, one per well. A hit is a cell in the brightest 10% of its slide by measured fluorescence.

Across eight markers, field-adjusted upper-tail regression averaged **49.09 hits per plate**, compared with 45.87 for ListNet and 45.39 for intensity regression. Intensity regression had the highest [whole-slide Spearman correlation](results/metrics.csv).

![Mean precision for six methods over 1 to 384 selections per slide.](figures/field-benchmark.png)

## Training targets

ListNet’s advantage over intensity regression was largest with low-dimensional image features. At eight principal components, fitting ListNet’s four brightness grades under squared loss closed [79% of the gap](results/label_loss.csv). At 96 components the two methods were nearly tied.

Grading the brightest 20% of training cells outperformed a binary target at the [same cutoff](figures/graded-cutoff-sweep.pdf). This range includes cells just below the hit threshold. Restricting grades to the brightest 1% reversed the effect.

Our [regression target](screening/regression.py) measures log excess above the cutoff for the brightest 20%. We shrink each microscope field’s mean log excess toward the overall training mean, preserving differences between cells imaged together. The fitted model scores new cells from images alone.

## Reproduce the results

The [Colab notebook](https://colab.research.google.com/drive/1e6-4E_McmEdzK5ZQs_-oN_ipZmKjDCPG) fits all six methods across eight markers from frozen CNN–ViT features. In the main comparison, you can vary the number of cells selected per slide from 1 to 384 and compare precision and hit counts.

For a local run, save [cell-screening-features.zip](https://github.com/yyttim/top-k-cell-selection/releases/download/v1.0.0/cell-screening-features.zip) in `inputs/`. The commands below use Python 3.13 and write results to `reproduced/`.

```sh
python -m pip install -r requirements.txt
python reproduce.py inputs/cell-screening-features.zip --jobs 8
python plot.py reproduced/results
```

Append `--only screen` to both scripts for the main comparison and ablation. To redraw all five figures from the [included tables](results), run `python plot.py`.

## Experimental setup

We train on one BSCCMNIST preparation and evaluate one slide per marker from a second preparation. The main screen uses 128 principal components and 40 draws of 64 training fields per marker. We average over draws on each test slide, then weight the eight markers equally. The [feature sweep](experiments/features.py) uses all eligible training fields.

The [cutoff sweep](experiments/cutoffs.py) re-estimates thresholds in each training fold. The paired comparisons at 20% and 1% hold them fixed within each draw.

The training-defined hit threshold and the within-field permutation test use [bootstrap intervals](screening/calibration.npz) calibrated jointly across both transfer directions.

The images and fluorescence measurements come from [BSCCM](https://doi.org/10.5061/dryad.sxksn038s). The [encoder instructions](encoder) cover pretraining and feature extraction with the CNN–ViT architecture of [Nazir and Behera](https://doi.org/10.1007/978-3-032-31666-0_41).

## AI Usage Statement

We used OpenAI Codex to help identify relevant literature, organize and debug our code, and prepare figures. We also used it to polish the manuscript and refine its LaTeX formatting.
