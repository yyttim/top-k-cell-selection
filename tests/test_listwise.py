from itertools import permutations

import numpy as np
import pytest
from scipy.optimize import approx_fprime, minimize
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.linear_model import Ridge

from screening.listmle import ListLikelihood, list_loss
from screening.listnet import listnet_readout, relevance_levels
from screening.regression import graded_ridge_readout


@pytest.mark.parametrize("prefix", [1, 3, 4])
def test_partial_likelihood_sums_all_tail_orders(prefix):
    scores = np.array([0.2, -0.8, 0.45, 1.1, -0.35])
    value, gradient = list_loss(scores, prefix)
    probability = 0.0
    for tail in permutations(range(prefix, len(scores))):
        order = list(range(prefix)) + list(tail)
        logp = sum(scores[j] - logsumexp(scores[order[i:]]) for i, j in enumerate(order))
        probability += np.exp(logp)
    np.testing.assert_allclose(np.exp(-prefix * value), probability)
    numerical = approx_fprime(scores, lambda s: list_loss(s, prefix)[0], 1e-7)
    np.testing.assert_allclose(gradient, numerical, atol=1e-7)
    shifted, shifted_gradient = list_loss(scores + 800, prefix)
    np.testing.assert_allclose(shifted, value)
    np.testing.assert_allclose(shifted_gradient, gradient, atol=1e-11)


def test_tied_floor_is_unordered():
    y = np.array([10, 7, 4, 4, 4, 4])
    assert ListLikelihood(y).count == 2
    value, gradient = ListLikelihood(np.ones(6))(np.arange(6.0))
    assert value == 0
    np.testing.assert_array_equal(gradient, np.zeros(6))


def test_listwise_and_ordinal_fits_on_identical_source_grades():
    rng = np.random.default_rng(2481)
    x = rng.normal(size=(120, 4))
    y = np.exp(0.9 * x[:, 0] + rng.normal(size=len(x)))
    folds = np.arange(len(y)) % 3
    grid = np.array([0.005, 0.05, 0.5])
    expected_ordinal = np.zeros(len(grid))
    expected_listwise = np.zeros(len(grid))

    def independent_fit(train, penalty, labels):
        q = softmax(labels[train])
        xt = x[train]

        def objective(w):
            score = xt @ w
            return -q @ log_softmax(score) + penalty * (w @ w) / 2, xt.T @ (
                softmax(score) - q
            ) + penalty * w

        return minimize(
            objective,
            np.zeros(x.shape[1]),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-9},
        ).x

    for fold in range(3):
        train = folds != fold
        labels = relevance_levels(y, y[train])
        for j, penalty in enumerate(grid):
            reg = Ridge(alpha=train.sum() * penalty).fit(x[train], labels[train])
            expected_ordinal[j] += np.square(reg.predict(x[~train]) - labels[~train]).sum()
            w = independent_fit(train, penalty, labels)
            expected_listwise[j] -= softmax(labels[~train]) @ log_softmax(x[~train] @ w)
    labels = relevance_levels(y, y)
    assert np.all(np.bincount(labels) == [96, 12, 6, 6])
    expected_reg = Ridge(alpha=len(y) * grid[expected_ordinal.argmin()]).fit(x, labels).coef_
    np.testing.assert_allclose(
        graded_ridge_readout(x, y, folds, grid, relevance_levels)[0], expected_reg, atol=1e-9
    )
    w, a = listnet_readout(x, y, folds, grid)
    assert a == grid[expected_listwise.argmin()]
    np.testing.assert_allclose(w, independent_fit(np.ones(len(y), bool), a, labels), atol=1e-5)
