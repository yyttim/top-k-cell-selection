"""Checks for cutoff ties and the matched screening protocols."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata, spearmanr

from screening.evaluation import (
    N_BOOT,
    family_bounds,
    hit_labels,
    metrics,
    precision_curve,
)


def test_rank_metrics_and_shortlist_ties():
    score = np.array([3, 2, 2, 1, 0.0])
    ids = np.array([4, 1, 0, 2, 3])
    fluorescence = np.array([5, 2, 4, 3, 1.0])
    hit = fluorescence >= 4
    values = metrics(score, ids, hit, rankdata(fluorescence), k=2)
    np.testing.assert_allclose(
        values, [spearmanr(score, fluorescence).statistic, 11 / 12, 5 / 6, 1, 1, 1]
    )
    ids[1], ids[2] = 0, 1
    new = metrics(score, ids, hit, rankdata(fluorescence), k=2)
    np.testing.assert_allclose(new[:3], values[:3])
    np.testing.assert_allclose(new[3:], [1 / (1 + 1 / np.log2(3)), 0.5, 0.5])


def test_recall_uses_the_hit_count_of_each_slide():
    precisions, recalls = [], []
    for n in (20, 40):
        y = np.arange(n, dtype=float)
        ids = np.arange(n)
        hit = hit_labels(y, ids)
        result = metrics(y, ids, hit, rankdata(y), k=2)
        precisions.append(result[-2])
        recalls.append(result[-1])
    np.testing.assert_allclose(precisions, [1, 1])
    np.testing.assert_allclose(recalls, [1, 0.5])
    assert np.mean(recalls) == 0.75


def test_decile_is_counted_per_slide_with_an_id_tie_break():
    y = np.array([4, 4, 4, *([1] * 8)])
    ids = np.arange(len(y))[::-1]
    np.testing.assert_array_equal(np.flatnonzero(hit_labels(y, ids)), [1, 2])


def test_each_point_uses_all_hits_in_exactly_k_places():
    hits = np.array([False, True, False, True, True])
    orders = np.array([[1, 3, 4, 2, 0], [2, 4, 0, 1, 3]])
    curve = precision_curve(orders, hits, max_k=4)
    for i, order in enumerate(orders):
        for k in range(1, 5):
            assert curve[i, k - 1] == 100 * np.count_nonzero(hits[order[:k]]) / k


def test_new_draws_use_their_own_simultaneous_intervals():
    values = np.random.default_rng(17).normal(size=(2000, 3))
    with pytest.warns(UserWarning, match="current contrasts"):
        actual = family_bounds(values, calibration="training_threshold")
    np.testing.assert_allclose(actual, family_bounds(values))


def test_joint_calibration_covers_each_local_resample():
    path = Path(__file__).resolve().parents[1] / "screening/calibration.npz"
    with np.load(path) as archive:
        for control in ("training_threshold", "within_field"):
            local, joint = archive[control + "_local"], archive[control]
            assert local.shape == joint.shape == (N_BOOT,)
            assert np.isfinite(joint).all() and np.isfinite(local).all()
            assert np.all(joint >= local - 1e-7)


def test_main_metrics_and_paired_gains_match_the_curves():
    results = Path(__file__).resolve().parents[1] / "results"
    curve = pd.read_csv(results / "precision.csv").set_index("k")
    panel = pd.read_csv(results / "metrics.csv").set_index("method")
    pairs = pd.read_csv(results / "comparisons.csv")
    np.testing.assert_array_equal(curve.index, np.arange(1, 385))
    at96 = curve.loc[96] / 100
    np.testing.assert_allclose(at96[panel.index], panel.precision_at_96)
    np.testing.assert_allclose(at96[pairs.reference] * 96, pairs.reference_hits)
    np.testing.assert_allclose(at96[pairs.method] * 96, pairs.method_hits)
    np.testing.assert_allclose(pairs.method_hits - pairs.reference_hits, pairs.gain)
    hits = curve.mul(curve.index, axis=0) / 100
    increments = np.diff(hits.to_numpy(), axis=0)
    assert np.all((increments >= -1e-6) & (increments <= 1 + 1e-6))


def test_full_centering_uses_the_named_target():
    results = Path(__file__).resolve().parents[1] / "results"
    hits = pd.read_csv(results / "precision.csv").set_index("k").loc[96] * 0.96
    intensity = pd.read_csv(results / "centering.csv")
    tail = pd.read_csv(results / "field_controls.csv").set_index("reference")
    np.testing.assert_allclose(hits[intensity.method], intensity.method_hits)
    np.testing.assert_allclose(hits[intensity.reference], intensity.reference_hits)
    assert "full_centering" not in tail.index
    assert "upper_tail_full_centering" in tail.index
    original = tail.loc[tail.draws == "original"]
    np.testing.assert_allclose(original.adjusted_hits, hits.field_adjusted_upper_tail)
