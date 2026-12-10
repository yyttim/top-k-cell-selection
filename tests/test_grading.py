"""Check the score update and the training-hit group control at a fixed penalty."""

import numpy as np
import pytest

from experiments.grading import band_targets, grade_fits, shuffled_targets
from screening.regression import ridge_readouts


def test_group_mean_target_is_the_between_group_ridge_update():
    rng = np.random.default_rng(122)
    x = rng.normal(size=(200, 5))
    y = np.exp(0.5 * x[:, 1] + rng.normal(size=len(x)))
    folds = np.arange(len(x)) % 3
    slopes = grade_fits(x, y, folds)
    x_centered = x - x.mean(axis=0)
    gram = x_centered.T @ x_centered / len(x)
    hits = y >= np.sort(y)[-20]

    for j, gate in enumerate([20, 1]):
        labels = band_targets(y, gate)
        member = labels[:, 0] > 0
        _, penalties = ridge_readouts(x, member[:, None].astype(float), folds)
        system = gram + penalties[0] * np.eye(x.shape[1])
        grades = labels[member, -1]
        group_avg = np.empty_like(grades)
        for group in (hits[member], ~hits[member]):
            if group.any():
                group_avg[group] = grades[group].mean()
        for col, target in ((2, grades), (3, group_avg)):
            contrast = x_centered[member].T @ (target - 1) / len(x)
            np.testing.assert_allclose(
                system @ (slopes[j][:, col] - slopes[j][:, 0]), contrast, atol=1e-12
            )
    np.testing.assert_allclose(slopes[1][:, 3], slopes[1][:, 0], atol=1e-12)


def test_undefined_mean_one_control_is_reported():
    with pytest.raises(ValueError, match="positive fluorescence excess"):
        grade_fits(np.eye(10), np.ones(10), np.arange(10) % 3)


def test_permutations_preserve_field_distributions_and_cutoff_membership():
    fields = np.repeat(np.arange(3), 5)
    y = np.tile([1.0, 2.0, 3.0, 4.0, 5.0], 3)
    binary, _, grades = band_targets(y, 60).T
    shuffled = shuffled_targets(60, binary, grades, fields=fields, marker=1, seed=35)
    assert np.all(shuffled[binary == 0] == 0)
    assert np.any(shuffled != grades[:, None])
    for field in np.unique(fields):
        rows = fields == field
        expected = np.sort(grades[rows])[:, None]
        assert np.all(np.sort(shuffled[rows], axis=0) == expected)
