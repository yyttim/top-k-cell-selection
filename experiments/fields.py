"""Compare field shrinkage with full centering and size-matched random groups."""

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from screening.data import SEEDS, field_draw, read_marker
from screening.evaluation import (
    family_bounds,
    paired_resamples,
    rank_cells,
    shortlist_hits,
)
from screening.listnet import relevance_levels
from screening.regression import (
    adjust_field_means,
    field_adjusted_upper_tail,
    fit_ridge,
    known_icc,
    upper_tail,
)

REPEAT_SEEDS = (
    np.random.default_rng(20261203).choice(10_000_000, len(SEEDS), replace=False) + 100000
)

N_PERMUTATIONS = 40
METHODS = (
    "raw",
    "raw_adjusted",
    "four_grade",
    "four_grade_adjusted",
    "upper_tail",
    "adjusted",
    "fully_centered",
)
CONTROLS = (*METHODS, "permuted_reestimated_icc", "permuted_matched_icc")
COMPARISONS = (
    ("adjusted", "upper_tail"),
    ("adjusted", "fully_centered"),
    ("adjusted", "four_grade_adjusted"),
    ("adjusted", "raw_adjusted"),
    ("adjusted", "permuted_reestimated_icc"),
    ("adjusted", "permuted_matched_icc"),
    ("raw_adjusted", "raw"),
    ("four_grade_adjusted", "four_grade"),
)


def control_slopes(x, y, fields, folds, seed, marker, primary):
    def build(fit):
        ids = fields[fit]
        _, group, counts = np.unique(ids, return_inverse=True, return_counts=True)
        adjusted, tail = field_adjusted_upper_tail(y, fields, fit)
        ref = np.column_stack((y, tail, relevance_levels(y, y[fit])))
        raw, excess, grade = ref[fit].T
        response = np.column_stack(
            (
                raw,
                adjust_field_means(raw, ids)[0],
                grade,
                adjust_field_means(grade, ids)[0],
                excess,
                adjusted,
                known_icc(excess, group, counts, 1.0),
            )
        )
        return response, ref[~fit][:, [0, 0, 2, 2, 1, 1, 1]]

    w, penalties = fit_ridge(x, folds, build)
    excess = upper_tail(y, y)
    _, rho = adjust_field_means(excess, fields)
    _, group, counts = np.unique(fields, return_inverse=True, return_counts=True)
    if not primary:
        return w[:, [METHODS.index("upper_tail"), METHODS.index("adjusted")]], rho, counts

    # Reuse the recorded-field penalty for each size-matched permutation.
    rng = np.random.default_rng([107667, int(seed), marker])
    placebo = []
    for _ in range(N_PERMUTATIONS):
        perm = rng.permutation(group)
        placebo.extend((adjust_field_means(excess, perm)[0], known_icc(excess, perm, counts, rho)))
    design = x - x.mean(0)
    gram = design.T @ design / len(x)
    matrix = cho_factor(gram + penalties[METHODS.index("adjusted")] * np.eye(len(gram)))
    random_slopes = cho_solve(matrix, design.T @ np.column_stack(placebo) / len(x))
    return np.column_stack((w, random_slopes)), rho, counts


def run(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    xt, held = read_marker(root, 0, marker)
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    groups, draws, weights = paired_resamples(held, marker, len(SEEDS))
    shrinkage, panels = [], []
    for primary, seeds in [(True, SEEDS), (False, REPEAT_SEEDS)]:
        totals = np.zeros((len(draws), len(CONTROLS) if primary else 2))
        for j, seed in enumerate(seeds):
            fit, folds = field_draw(train, seed, marker)
            w, rho, sizes = control_slopes(
                x[fit],
                train["fluorescence"][fit],
                train["field"][fit],
                folds,
                seed,
                marker,
                primary,
            )
            result = shortlist_hits(gold, rank_cells(xt @ w, held["ids"]), groups, draws)
            if primary:
                shrinkage.extend(sizes * rho / (1 + (sizes - 1) * rho))
                start = len(METHODS)
                result = np.column_stack(
                    (
                        result[:, :start],
                        result[:, start::2].mean(1),
                        result[:, start + 1 :: 2].mean(1),
                    )
                )
            totals += weights[:, j, None] * result
        panels.append(totals)
    return *panels, shrinkage


def summarize(fits, markers, out):
    original, fresh, shrinkage = zip(*fits)
    rows = []
    # The original family includes all eight contrasts when setting the joint interval.
    for name, runs in (("original", original), ("fresh", fresh)):
        mean = np.mean(runs, axis=0)
        names = CONTROLS if name == "original" else ("upper_tail", "adjusted")
        pairs = COMPARISONS if name == "original" else (("adjusted", "upper_tail"),)
        differences = np.column_stack(
            [mean[:, names.index(a)] - mean[:, names.index(b)] for a, b in pairs]
        )
        lo, hi = family_bounds(differences)
        for i, (a, b) in enumerate(pairs):
            if name == "original" and b not in ("fully_centered", "permuted_matched_icc"):
                continue
            comparison = {
                "fully_centered": "upper_tail_full_centering",
                "permuted_matched_icc": "upper_tail_random_fields",
                "upper_tail": "upper_tail",
            }[b]
            rows.append(
                (
                    name,
                    comparison,
                    mean[0, names.index(a)],
                    mean[0, names.index(b)],
                    differences[0, i],
                    lo[i],
                    hi[i],
                )
            )
    pd.DataFrame(
        rows, columns=["draws", "reference", "adjusted_hits", "reference_hits", "gain", "lo", "hi"]
    ).to_csv(out / "field_controls.csv", index=False, float_format="%.9g")

    gains = np.stack(
        [a[:, METHODS.index("adjusted")] - a[:, METHODS.index("upper_tail")] for a in original],
        axis=1,
    )
    leave_one_out = (gains.sum(axis=1, keepdims=True) - gains) / (len(markers) - 1)
    lo, hi = family_bounds(leave_one_out)
    pd.DataFrame(
        {
            "omitted_marker": markers,
            "gain": leave_one_out[0],
            "lo": lo,
            "hi": hi,
        }
    ).to_csv(out / "leave_one_out.csv", index=False, float_format="%.9g")
    print(f"Median field shrinkage {np.median(np.concatenate(shrinkage)):.3f}")
