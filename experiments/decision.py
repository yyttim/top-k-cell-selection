"""Compare three losses on the same binary labels and image features."""

import numpy as np
import pandas as pd

from screening.data import SEEDS, field_draw, read_marker
from screening.decision import spo
from screening.decision.loss import capacity, fit_ramp, initializer, ramp_loss
from screening.evaluation import (
    family_bounds,
    paired_resamples,
    rank_cells,
    shortlist_hits,
)
from screening.regression import PENALTIES, cutoff, graded_ridge_readout

METHODS = ("binary_10", "ramp_topk", "spo_uniform")
DECISION_PENALTIES = (1000.0, 100.0, 10.0, 1.0, 0.1, 0.01)


def hit_labels(y, reference):
    return (y >= cutoff(reference, 10)).astype(float)


def fit_readouts(x, y, folds, pool_size):
    """Tune each loss on the same spatial folds, then refit on all sampled fields."""
    mse, _ = graded_ridge_readout(x, y, folds, PENALTIES, hit_labels)
    errors = np.zeros((2, len(DECISION_PENALTIES)))
    for fold in np.unique(folds):
        train = folds != fold
        labels = hit_labels(y, y[train])
        design, high = x[train], labels[train]
        valid, truth = x[~train], labels[~train]
        k = capacity(len(design), pool_size)
        k_val = capacity(len(valid), pool_size)
        start = initializer(design, high)
        for j, penalty in enumerate(DECISION_PENALTIES):
            ramp, _, _ = fit_ramp(design, high, k, penalty, start)
            spo_weights, _, _ = spo.fit(design, high, k, penalty)
            errors[0, j] += len(valid) * ramp_loss(valid @ ramp, truth, k_val)
            errors[1, j] += len(valid) * spo.loss(valid @ spo_weights, truth, k_val)

    high = hit_labels(y, y)
    k = capacity(len(x), pool_size)
    ramp_penalty, spo_penalty = np.asarray(DECISION_PENALTIES)[errors.argmin(axis=1)]
    ramp, _, _ = fit_ramp(x, high, k, ramp_penalty, initializer(x, high))
    spo_weights, _, _ = spo.fit(x, high, k, spo_penalty)
    return np.column_stack((mse, ramp, spo_weights))


def run(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    test, held = read_marker(root, 0, marker)
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    blocks, draws, weights = paired_resamples(held, marker, len(SEEDS))
    sizes = draws @ np.bincount(blocks)
    tied_hits = 96 * ((sizes + 9) // 10) / sizes
    counts = np.zeros((len(draws), len(METHODS)))
    for i, seed in enumerate(SEEDS):
        take, folds = field_draw(train, seed, marker, fields=64)
        slopes = fit_readouts(x[take], train["fluorescence"][take], folds, len(test))
        scores = test @ slopes
        orders = rank_cells(scores, held["ids"])
        hits = shortlist_hits(gold, orders, blocks, draws).astype(float)
        # Constant scores select a uniform random shortlist in each resample.
        hits[:, np.ptp(scores, axis=0) == 0] = tied_hits[:, None]
        counts += weights[:, i, None] * hits
    return counts


def write_results(out, counts):
    out.mkdir(parents=True, exist_ok=True)
    precision = counts * (100 / 96)
    gains = precision[:, 1:] - precision[:, :1]
    lower, upper = family_bounds(gains)
    results = pd.DataFrame(
        {
            "method": METHODS,
            "hits_per_96": counts[0],
            "precision_pct": precision[0],
            "gain_pp": np.r_[0, gains[0]],
            "lo_pp": np.r_[0, lower],
            "hi_pp": np.r_[0, upper],
        }
    )
    results.to_csv(out / "matched_losses.csv", index=False, float_format="%.10g")


def summarize(fits, markers, out):
    write_results(out, np.mean(fits, axis=0))
