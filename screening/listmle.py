"""Plackett-Luce likelihood for cells ordered by fluorescence."""

import numpy as np

from .ranknet import train_path
from .regression import PENALTIES


def list_loss(scores, prefix_length):
    """Mean negative log likelihood and derivatives for scores in measured order."""
    if prefix_length == 0:
        return 0.0, np.zeros_like(scores)
    suffix = np.logaddexp.accumulate(scores[::-1])[::-1][:prefix_length]
    log_weights = np.logaddexp.accumulate(-suffix)
    gradient = np.empty_like(scores)
    gradient[:prefix_length] = np.exp(scores[:prefix_length] + log_weights) - 1
    gradient[prefix_length:] = np.exp(scores[prefix_length:] + log_weights[-1])
    return np.mean(suffix - scores[:prefix_length]), gradient / prefix_length


def measured_order(y, ids):
    # Break equal readings by a deterministic hash of the cell ID.
    key = np.asarray(ids, dtype=np.uint64) * np.uint64(11400714819323198485)
    return np.lexsort((key, -y))


class ListLikelihood:
    def __init__(self, y):
        # After selecting every brighter cell, the remaining floor group is unordered.
        self.count = np.count_nonzero(y > y.min())

    def __call__(self, scores):
        return list_loss(scores, self.count)


def listmle_readout(x, y, ids, folds):
    """Choose regularization by the same list loss on spatial validation folds."""
    errors = np.zeros(len(PENALTIES))
    for fold in np.unique(folds):
        fit = folds != fold
        train = np.flatnonzero(fit)[measured_order(y[fit], ids[fit])]
        valid = np.flatnonzero(~fit)[measured_order(y[~fit], ids[~fit])]
        losses = ListLikelihood(y[valid])
        slopes = train_path(x[train], ListLikelihood(y[train]), PENALTIES[::-1])
        scores = x[valid] @ slopes[:, ::-1]
        errors += len(valid) * np.array([losses(s)[0] for s in scores.T])
    order = measured_order(y, ids)
    penalty = PENALTIES[errors.argmin()]
    weights = train_path(x[order], ListLikelihood(y), [penalty])
    return weights[:, 0], penalty
