import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from screening.logistic import LOGIT_GRID, fit_logistic
from screening.ranknet import PairLogistic, train_path
from screening.regression import cutoff, upper_tail


def exhaustive(scores, labels):
    first, second = np.nonzero(labels[:, None] > labels[None, :])
    margin = scores[first] - scores[second]
    weight = expit(-margin)
    grad = np.bincount(second, weight, minlength=len(scores)) - np.bincount(
        first, weight, minlength=len(scores)
    )
    return np.logaddexp(0, -margin).mean(), grad / len(first)


def test_ranknet_matches_all_distinct_pairs_and_their_fitted_order():
    rng = np.random.default_rng(9973)
    x = rng.normal(size=(80, 6))
    labels = np.r_[np.zeros(40), rng.integers(1, 5, 40)]
    scores = rng.normal(size=len(labels))
    ranker = PairLogistic(labels)
    loss, grad = ranker(scores)
    direct_loss, direct_grad = exhaustive(scores, labels)
    np.testing.assert_allclose(loss, direct_loss, atol=3e-7, rtol=0)
    np.testing.assert_allclose(grad, direct_grad, atol=1e-7, rtol=0)
    assert ranker.count == np.sum(labels[:, None] > labels[None, :])
    assert PairLogistic(np.ones(10)).count == 0

    def objective(w):
        loss, grad = exhaustive(x @ w, labels)
        return loss + 0.025 * (w @ w), x.T @ grad + 0.05 * w

    w = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-9}).x
    fitted = train_path(x, ranker, [0.05])[:, 0]
    np.testing.assert_allclose(fitted, w, atol=3e-5, rtol=0)
    np.testing.assert_array_equal(np.argsort(x @ fitted)[-10:], np.argsort(x @ w)[-10:])


def test_validation_targets_use_training_cutoffs():
    ref = np.arange(1.0, 101.0)
    labels = np.array([15.0, 79.0, 81.0, 91.0, 140.0])
    hit = labels >= cutoff(ref, 10)
    np.testing.assert_allclose(upper_tail(labels, ref), np.maximum(np.log(labels / 81.0), 0))
    np.testing.assert_array_equal(hit, [False, False, False, True, True])


def test_classifier_matches_independently_tuned_cross_entropy():
    rng = np.random.default_rng(349)
    x = rng.normal(size=(96, 4))
    y = np.exp(0.8 * x[:, 1] + rng.normal(size=len(x)))
    folds = np.tile(np.arange(3), len(x) // 3)
    actual = fit_logistic(x, y, folds)
    loss = np.zeros(len(LOGIT_GRID))
    for fold in range(3):
        train = folds != fold
        binary = y >= cutoff(y[train], 10)
        for j, penalty in enumerate(LOGIT_GRID):
            model = LogisticRegression(C=1 / (train.sum() * penalty), tol=1e-10, max_iter=2000)
            model.fit(x[train], binary[train])
            s = model.decision_function(x[~train])
            loss[j] += np.sum(np.logaddexp(0, s) - binary[~train] * s)
    final = LogisticRegression(C=1 / (len(x) * LOGIT_GRID[loss.argmin()]), tol=1e-10, max_iter=2000)
    final.fit(x, y >= cutoff(y, 10))
    np.testing.assert_allclose(actual, final.coef_[0], rtol=1e-5, atol=1e-6)
