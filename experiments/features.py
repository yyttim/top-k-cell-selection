"""Vary feature dimension, then separate the label and loss at eight components."""

from functools import partial

import numpy as np
import pandas as pd

from screening.baselines import BASELINES, fit_baselines
from screening.data import WIDTHS, field_draw, read_marker
from screening.evaluation import (
    family_bounds,
    hits_from_order,
    paired_resamples,
    rank_cells,
    shortlist_hits,
)
from screening.listnet import relevance_levels
from screening.regression import PENALTIES, graded_ridge_readout, ridge_readouts

LEVEL_COUNTS = range(2, 17)
METHODS = ("intensity_mse", *BASELINES)


def broad_gate(y, reference):
    return relevance_levels(y, reference) > 0


def ordinal_hits(design, y, folds, held_x, ids, gold):
    # Bisect the upper fifth successively, starting with its brighter half.
    cuts = [20.0] + [20 * j / parts for parts in (2, 4, 8, 16) for j in range(1, parts, 2)]
    hits = hits_from_order(gold)
    counts = []
    for levels in LEVEL_COUNTS:
        encode = partial(relevance_levels, upper_percent=cuts[: levels - 1])
        slope, _ = graded_ridge_readout(design, y, folds, PENALTIES, encode)
        selected = np.lexsort((ids, -(held_x @ slope)))[:96]
        counts.append(hits[selected].sum())
    return counts


def label_loss_contrasts(steps):
    """Compare the two gains and their difference on the same eight-component screens."""
    raw, _, graded, listnet = (steps * (100 / 96)).T
    label_gain = graded - raw
    loss_gain = listnet - graded
    paired = np.column_stack((label_gain, loss_gain, label_gain - loss_gain))
    lower, upper = family_bounds(paired)
    return pd.DataFrame(
        {
            "contrast": ("label_gain", "loss_gain", "label_gain_minus_loss_gain"),
            "estimate_pp": paired[0],
            "lo_pp": lower,
            "hi_pp": upper,
        }
    )


def run(task):
    root, marker = task
    x, train = read_marker(root, 1, marker, width=max(WIDTHS))
    test, held = read_marker(root, 0, marker, width=max(WIDTHS))
    if min(x.shape[1], test.shape[1]) < max(WIDTHS):
        raise ValueError("The feature sweep requires cell-screening-features.zip")
    keep, folds = field_draw(train, 103, marker, fields=None)
    y, ids = train["fluorescence"][keep], train["ids"][keep]
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    hits = hits_from_order(gold)
    counts = []
    for width in WIDTHS:
        design = x[keep, :width]
        raw, _ = ridge_readouts(design, y[:, None], folds)
        baselines = fit_baselines(design, y, ids, folds)
        scores = test[:, :width] @ np.column_stack((raw, baselines))
        orders = rank_cells(scores, held["ids"])
        counts.append(hits[orders[:, :96]].sum(axis=1))
        if width == 8:
            ordinal = ordinal_hits(design, y, folds, test[:, :8], held["ids"], gold)
            binary, _ = graded_ridge_readout(design, y, folds, PENALTIES, broad_gate)
            grades, _ = graded_ridge_readout(design, y, folds, PENALTIES, relevance_levels)
            matched = test[:, :8] @ np.column_stack((binary, grades))
            steps = np.column_stack((scores[:, 0], matched, scores[:, METHODS.index("listnet")]))
            block, draws, _ = paired_resamples(held, marker, 1)
            bridge = shortlist_hits(gold, rank_cells(steps, held["ids"]), block, draws)
    return counts, bridge, ordinal


def summarize(fits, markers, out):
    counts, bridge, ordinal = (np.mean(part, axis=0) for part in zip(*fits))
    pd.DataFrame(
        [
            (width, method, hits)
            for width, row in zip(WIDTHS, counts)
            for method, hits in zip(METHODS, row)
        ],
        columns=["components", "method", "hits"],
    ).to_csv(out / "features.csv", index=False)
    labels = ("intensity_mse", "binary_mse", "four_grade_mse", "four_grade_listnet")
    pd.DataFrame(
        {"method": labels, "hits_per_96": bridge[0], "precision_pct": bridge[0] / 0.96}
    ).to_csv(out / "label_loss.csv", index=False, float_format="%.9g")
    label_loss_contrasts(bridge).to_csv(
        out / "label_loss_contrasts.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(
        {"total_levels": LEVEL_COUNTS, "hits_per_96": ordinal, "precision_pct": ordinal / 0.96}
    ).to_csv(out / "ordinal_levels.csv", index=False, float_format="%.10g")
