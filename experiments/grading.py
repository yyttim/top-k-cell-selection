"""Study score changes at a fixed binary-target penalty."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from screening.data import SEEDS, field_draw, read_marker
from screening.evaluation import (
    family_bounds,
    hits_from_order,
    paired_resamples,
    rank_cells,
    shortlist_hits,
)
from screening.regression import cutoff, log_excess, ridge_readouts

GATES = (20, 1)


def band_targets(y, percent):
    """Binary, four-bin and continuous targets with equal mass above the cutoff."""
    c = cutoff(y, percent)
    high = y >= c
    excess = log_excess(y, c)
    if not np.any(excess):
        raise ValueError("Grading requires positive fluorescence excess")
    grades = excess / excess[high].mean()
    readings = y[high]
    rank = np.searchsorted(np.sort(readings), readings, side="left")
    bins = 4 * rank // len(rank)
    means = np.bincount(bins, weights=grades[high])[bins] / np.bincount(bins)[bins]
    binned = np.zeros(len(y))
    binned[high] = means
    return np.column_stack((high, binned, grades))


def grade_fits(design, fluorescence, folds, *, shuffle=None):
    """Fit each cutoff's controls with the same binary-target ridge penalty."""
    targets = [band_targets(fluorescence, gate) for gate in GATES]
    binary = np.column_stack([labels[:, 0] for labels in targets])
    _, penalties = ridge_readouts(design, binary, folds)
    centered = design - design.mean(0)
    gram = centered.T @ centered / len(design)
    top_decile = fluorescence >= np.sort(fluorescence)[-int(np.ceil(len(design) / 10))]
    slopes = []
    for percent, labels, penalty in zip(GATES, targets, penalties):
        # Within each side of the hit cutoff, preserve the sum of the exact grades.
        member = labels[:, 0] > 0
        hit_group_means = np.zeros(len(labels))
        for group in (member & top_decile, member & ~top_decile):
            if group.any():
                hit_group_means[group] = labels[group, -1].mean()
        labels = np.column_stack((labels, hit_group_means))
        if shuffle is not None:
            permutations = shuffle(percent, member, labels[:, 2])
            labels = np.column_stack((labels, permutations))
        system = cho_factor(gram + penalty * np.eye(len(gram)))
        slopes.append(cho_solve(system, centered.T @ labels / len(design)))
    return slopes


def update_correlation(first, second, i, j):
    centered = []
    for scores in (first, second):
        delta = scores[:, j] - scores[:, i]
        delta -= delta.mean()
        norm = np.linalg.norm(delta)
        # A constant score change has no defined correlation.
        if norm <= 1e-12 * max(np.linalg.norm(scores[:, i]), np.linalg.norm(scores[:, j])):
            return np.nan
        centered.append(delta / norm)
    return centered[0] @ centered[1]


def shuffled_targets(percent, binary, grades, *, fields, marker, seed):
    """Permute above-cutoff grades within each field, preserving the field mean."""
    rng = np.random.default_rng([19831, 1, marker, seed, percent])
    labels = np.tile(grades[:, None], (1, 96))
    high = np.flatnonzero(binary)
    for field in np.unique(fields[high]):
        group = high[fields[high] == field]
        if len(group) > 1:
            order = np.argsort(rng.random((96, len(group))), axis=1)
            labels[group] = grades[group][order].T
    return labels


def run(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    test, held = read_marker(root, 0, marker)
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    hit = hits_from_order(gold)
    block, draws, weights = paired_resamples(held, marker, len(SEEDS))
    shuffled = np.zeros((len(draws), 2, 3))
    pairs = []
    for i, seed in enumerate(SEEDS):
        take, folds = field_draw(train, seed, marker)
        y, fields = train["fluorescence"][take], train["field"][take]

        shuffle = partial(shuffled_targets, fields=fields, marker=marker, seed=seed)
        first = grade_fits(x[take], y, folds, shuffle=shuffle)
        available = train["fit"] & ~np.isin(train["field"], fields)
        other, other_folds = field_draw({**train, "fit": available}, seed + 190955, marker)
        second = grade_fits(x[other], train["fluorescence"][other], other_folds)
        for j, (percent, a, b) in enumerate(zip(GATES, first, second)):
            scores = test @ a
            correlation = update_correlation(scores, test @ b, 0, 1)
            orders = rank_cells(scores, held["ids"])
            selected = orders[:4, :96]
            before, after = selected[:2]
            entered = np.setdiff1d(after, before, assume_unique=True)
            left = np.setdiff1d(before, after, assume_unique=True)
            pairs.append(
                [
                    percent,
                    *hit[selected].sum(axis=1),
                    len(entered),
                    hit[entered].sum(),
                    hit[left].sum(),
                    correlation,
                ]
            )

            counts = shortlist_hits(gold, orders, block, draws)
            shuffled[:, j] += weights[:, i, None] * np.column_stack(
                (counts[:, 0], counts[:, 2], counts[:, 4:].mean(1))
            )
    return pairs, shuffled


def summarize(fits, markers, out):
    pairs, shuffled = zip(*fits)
    panel = pd.DataFrame(
        np.concatenate(pairs),
        columns=[
            "upper_percent",
            "binary_hits",
            "four_bin_hits",
            "exact_hits",
            "group_mean_hits",
            "exchanged",
            "entered_hits",
            "displaced_hits",
            "score_change_correlation",
        ],
    )
    panel["upper_percent"] = panel.upper_percent.astype(int)
    table = panel.groupby("upper_percent", sort=False).mean()
    table["entering_hit_fraction"] = table.pop("entered_hits") / table.exchanged
    table["leaving_hit_fraction"] = table.pop("displaced_hits") / table.exchanged
    table.to_csv(out / "grading.csv", float_format="%.10g")

    binary, exact, permuted = np.moveaxis(np.mean(shuffled, axis=0), -1, 0)
    contrasts = np.stack((exact - binary, exact - permuted, permuted - binary), axis=-1)
    lo, hi = family_bounds(contrasts.reshape(len(contrasts), -1), calibration="within_field")
    pd.DataFrame(
        {
            "upper_percent": GATES,
            "observed_hits": exact[0],
            "shuffled_hits": permuted[0],
            "gain": exact[0] - permuted[0],
            "lo": lo[1::3],
            "hi": hi[1::3],
        }
    ).to_csv(out / "within_field.csv", index=False, float_format="%.10g")
