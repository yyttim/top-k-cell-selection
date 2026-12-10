# Training Objectives for Top-k Cell Selection

Yuntian Yang and Yiyang Zhang<br>
MIT 9.520, Project 48, Group 6

We rank white blood cells using transmitted-light images and select 96 for follow-up, one per well. A hit is a cell in the brightest 10% of its slide by measured fluorescence.

Across eight markers, **field-adjusted upper-tail regression** recovered an average of 49.09 hits per plate, compared with 45.87 for ListNet. Regressing directly on fluorescence gave the highest [whole-slide Spearman correlation](results/metrics.csv) but recovered 45.39 hits per plate.

![Mean precision as the number of selected cells increases from 1 to 384. Field-adjusted upper-tail regression leads all five baselines.](figures/field-benchmark.png)

We fit a ridge model to a [target](screening/regression.py) that preserves intensity differences among the brightest 20% of training cells. This lets the model distinguish cells just below the hit threshold from much dimmer cells. We also shrink each microscope field’s mean toward the training mean, preserving differences between cells imaged together.

## Reproduce the results

The [Colab notebook](https://colab.research.google.com/drive/1e6-4E_McmEdzK5ZQs_-oN_ipZmKjDCPG) starts with a CD3 example and fits all six methods on eight markers. It downloads the frozen CNN–ViT features automatically.

For a local run, save [cell-screening-features.zip](https://github.com/yyttim/top-k-cell-selection/releases/download/v1.0.0/cell-screening-features.zip) in `inputs/`. These commands use Python 3.13 and write results to `reproduced/`.

```sh
python -m pip install -r requirements.txt
python reproduce.py inputs/cell-screening-features.zip --jobs 8
python plot.py reproduced/results
```

Append `--only screen` to both scripts for the main comparison and ablation. To redraw all five figures from the [included tables](results), run `python plot.py`.

<details>
<summary>Notes on the experiments</summary>

The main screen uses 128 principal components and 40 draws of 64 training fields per marker. In the [feature sweep](experiments/features.py) we use all eligible fields. At eight components, switching from intensity to four brightness grades under squared loss closed 79% of the gap between intensity regression and ListNet.

The [cutoff sweep](experiments/cutoffs.py) estimates thresholds within each training fold. The paired comparisons fix them within a draw. Table 1 uses integer grades, while Table 2 uses the mean log excess in each bin.

For the training-defined hit threshold and the within-field permutation test, we calibrated the [bootstrap intervals](screening/calibration.npz) jointly across both transfer directions. New resamples use only the current contrasts.

</details>

## Data and encoder

The images and fluorescence measurements come from [BSCCM](https://doi.org/10.5061/dryad.sxksn038s). The [encoder instructions](encoder) cover pretraining and feature extraction using the CNN–ViT architecture of [Nazir and Behera](https://doi.org/10.1007/978-3-032-31666-0_41).

## AI Usage Statement

We used OpenAI Codex to help identify relevant literature, organize and debug our code, and prepare figures. We also used it to polish the manuscript and refine its LaTeX formatting.
