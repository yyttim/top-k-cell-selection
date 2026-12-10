"""Training cutoffs, grading effects and the training-defined hit threshold."""

import numpy as np
import pandas as pd
from numba import njit

from screening.data import SEEDS, WIDTHS, field_draw, read_marker
from screening.evaluation import (
    family_bounds,
    hits_from_order,
    paired_resamples,
    rank_cells,
    shortlist_hits,
)
from screening.regression import cutoff, fit_ridge, log_excess, ridge_readouts

GATES = np.array([1, 2, 3, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100])
COMPONENTS = tuple(w for w in WIDTHS if w <= 128)


def slopes(x, y, folds):
    def build(fit):
        cuts = cutoff(y[fit], GATES)
        labels = np.column_stack((y[:, None] >= cuts, log_excess(y[:, None], cuts), y))
        return labels[fit], labels[~fit]

    return fit_ridge(x, folds, build)[0]


@njit
def fixed_gate_hits(orders, high, blocks, copies):
    out = np.zeros((len(copies), len(orders)), np.uint8)
    for i, weights in enumerate(copies):
        for j, ranking in enumerate(orders):
            free = 96
            for cell in ranking:
                count = min(weights[blocks[cell]], free)
                if high[cell]:
                    out[i, j] += count
                free -= count
                if not free:
                    break
            if free:
                raise ValueError("The resampled candidate pool cannot fill the list")
    return out


def run(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    test, held = read_marker(root, 0, marker)
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    block, draws, weights = paired_resamples(held, marker, len(SEEDS))
    hit = hits_from_order(gold)
    panel = np.zeros((len(draws), len(COMPONENTS), 4))
    fixed = np.zeros((len(draws), 4))
    sweep, support = [], []
    for i, seed in enumerate(SEEDS):
        take, folds = field_draw(train, seed, marker)
        design, y = x[take], train["fluorescence"][take]
        # Only the sweep re-estimates its cutoffs in each fitting fold.
        scores = test @ slopes(design, y, folds)
        orders = rank_cells(scores, held["ids"])
        counts = hit[orders[:, :96]].sum(axis=1).astype(np.float32)
        counts[np.ptp(scores, axis=0) == 0] = 96 * ((len(test) + 9) // 10) / len(test)
        sweep.append(counts)

        cuts = cutoff(y, [20, 1])
        grades = log_excess(y[:, None], cuts)
        support.append([len(y), *(grades > 0).sum(axis=0)])
        labels = np.column_stack((y >= cuts[0], grades[:, 0], y >= cuts[1], grades[:, 1]))
        for j, width in enumerate(COMPONENTS):
            coef, _ = ridge_readouts(design[:, :width], labels, folds)
            orders = rank_cells(test[:, :width] @ coef, held["ids"])
            panel[:, j] += weights[:, i, None] * shortlist_hits(gold, orders, block, draws)
            if width == 128:
                high = held["fluorescence"] >= cutoff(y, 10)
                fixed += weights[:, i, None] * fixed_gate_hits(orders, high, block, draws)
    return np.mean(sweep, axis=0, dtype=np.float64), panel, fixed, support


def effects(fits):
    precision = 100 * np.mean(fits, axis=0) / 96
    binary20, excess20, binary1, excess1 = np.moveaxis(precision, -1, 0)
    gain20 = excess20 - binary20
    gain1 = excess1 - binary1
    contrasts = np.stack((gain20, gain1, gain20 - gain1), axis=-1)
    lower, upper = (
        bound.reshape(contrasts.shape[1:])
        for bound in family_bounds(contrasts.reshape(len(precision), -1))
    )
    table = pd.DataFrame(
        {
            "components": COMPONENTS,
            "binary20_pct": binary20[0],
            "excess20_pct": excess20[0],
            "binary1_pct": binary1[0],
            "excess1_pct": excess1[0],
        }
    )
    for i, name in enumerate(("gain20", "gain1", "interaction")):
        table[name + "_pp"] = contrasts[0, :, i]
        table[name + "_lo_pp"] = lower[:, i]
        table[name + "_hi_pp"] = upper[:, i]
    return table


def summarize(fits, markers, out):
    sweeps, panels, fixed, support = zip(*fits)
    values = np.mean(sweeps, axis=0)
    q = len(GATES)
    pd.DataFrame(
        {
            "fields": 64,
            "components": 128,
            "upper_percent": GATES,
            "binary_hits": values[:q],
            "graded_hits": values[q : 2 * q],
            "raw_hits": values[-1],
        }
    ).to_csv(out / "cutoffs.csv", index=False, float_format="%.8g")
    effects(panels).to_csv(out / "cutoff_effects.csv", index=False, float_format="%.8g")

    gains = np.stack(panels)[:, 0, COMPONENTS.index(128)]
    table = pd.DataFrame(
        {
            "marker": markers,
            "gain20_pp": (gains[:, 1] - gains[:, 0]) / 0.96,
            "gain1_pp": (gains[:, 3] - gains[:, 2]) / 0.96,
        }
    )
    table.to_csv(out / "marker_effects.csv", index=False, float_format="%.9g")
    pd.DataFrame(
        np.concatenate(support), columns=["cells", "positive20", "positive1"]
    ).median().to_frame("median_per_draw").to_csv(
        out / "training_support.csv", index_label="measure"
    )

    binary20, graded20, binary1, graded1 = np.mean(fixed, axis=0).T
    wide, narrow = graded20 - binary20, graded1 - binary1
    paired = np.column_stack((wide, narrow, wide - narrow))
    lo, hi = family_bounds(paired, calibration="training_threshold")
    pd.DataFrame(
        {
            "contrast": ["graded_minus_binary_20", "graded_minus_binary_1", "wide_minus_narrow"],
            "hits": paired[0],
            "lo": lo,
            "hi": hi,
        }
    ).to_csv(out / "training_threshold.csv", index=False, float_format="%.10g")
