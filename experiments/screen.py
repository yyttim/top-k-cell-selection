"""Main screen, component ablations and paired comparisons at 96 selections."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from screening.baselines import BASELINES, fit_baselines
from screening.data import SEEDS, field_draw, read_marker
from screening.evaluation import (
    METRICS,
    family_bounds,
    hits_from_order,
    metrics,
    paired_resamples,
    precision_curve,
    rank_cells,
    shortlist_hits,
)
from screening.regression import ABLATIONS, field_ablation_slopes

METHODS = (*ABLATIONS, *BASELINES)
PROPOSED = "field_adjusted_upper_tail"
BENCHMARK = (PROPOSED, "intensity_mse", *BASELINES)
QUOTAS = np.arange(1, 385)


def run(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    test, held = read_marker(root, 0, marker)
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    hit = hits_from_order(gold)
    ranks = rankdata(held["fluorescence"])
    block, draws, weights = paired_resamples(held, marker, len(SEEDS))
    curve = np.zeros((len(METHODS), len(QUOTAS)))
    samples = np.zeros((len(draws), len(METHODS)))
    panel = np.zeros((len(BENCHMARK), len(METRICS)))
    coefficients = np.empty((len(SEEDS), x.shape[1], len(METHODS)))
    for j, seed in enumerate(SEEDS):
        take, folds = field_draw(train, seed, marker)
        y = train["fluorescence"][take]
        ridge = field_ablation_slopes(x[take], y, train["field"][take], folds)
        baselines = fit_baselines(x[take], y, train["ids"][take], folds)
        coefficients[j] = np.column_stack((ridge, baselines))
        scores = test @ coefficients[j]
        orders = rank_cells(scores, held["ids"])
        curve += precision_curve(orders, hit, QUOTAS[-1])
        samples += weights[:, j, None] * shortlist_hits(gold, orders, block, draws)
        for row, method in enumerate(BENCHMARK):
            panel[row] += metrics(scores[:, METHODS.index(method)], held["ids"], hit, ranks)
    return curve / len(SEEDS), samples, panel / len(SEEDS), coefficients


def summarize(fits, markers, out):
    curves, samples, panel, coefficients = zip(*fits)
    curves = np.mean(curves, axis=0)
    samples = np.mean(samples, axis=0)
    panel = np.mean(panel, axis=0)
    np.testing.assert_allclose(curves[:, 95] * 0.96, samples[0])
    # Within a slide, the intercept is the same for every cell.
    np.savez_compressed(
        out / "screening-readouts.npz",
        markers=markers,
        seeds=SEEDS,
        methods=METHODS,
        slopes=np.stack(coefficients),
    )
    precision = pd.DataFrame(curves.T, columns=METHODS, index=pd.Index(QUOTAS, name="k"))
    precision.to_csv(out / "precision.csv", float_format="%.10g")
    pd.DataFrame(panel, columns=METRICS, index=pd.Index(BENCHMARK, name="method")).to_csv(
        out / "metrics.csv", float_format="%.10g"
    )

    def contrasts(pairs, path):
        first, second = zip(*pairs)
        a = samples[:, [METHODS.index(m) for m in first]]
        b = samples[:, [METHODS.index(m) for m in second]]
        lo, hi = family_bounds(a - b)
        pd.DataFrame(
            {
                "method": first,
                "reference": second,
                "method_hits": a[0],
                "reference_hits": b[0],
                "gain": a[0] - b[0],
                "lo": lo,
                "hi": hi,
            }
        ).to_csv(out / path, index=False, float_format="%.10g")

    contrasts([(PROPOSED, m) for m in (*BENCHMARK[1:], "upper_tail")], "comparisons.csv")
    contrasts(
        [
            ("full_centering", "intensity_mse"),
            ("field_only", "full_centering"),
            ("field_only", "intensity_mse"),
        ],
        "centering.csv",
    )
