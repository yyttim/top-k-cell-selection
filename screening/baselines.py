"""Classification and ranking baselines on the same spatial folds."""

import numpy as np

from .listmle import listmle_readout
from .listnet import listnet_readout
from .logistic import fit_logistic
from .ranknet import fit_ranknet
from .regression import PENALTIES

BASELINES = ("logistic", "ranknet", "listnet", "listmle")


def fit_baselines(x, y, ids, folds):
    """Intercepts cancel when ranking cells on the same slide."""
    logistic = fit_logistic(x, y, folds)
    ranknet, _ = fit_ranknet(x, y, folds)
    listnet, _ = listnet_readout(x, y, folds, PENALTIES)
    listmle, _ = listmle_readout(x, y, ids, folds)
    return np.column_stack([logistic, ranknet, listnet, listmle])
