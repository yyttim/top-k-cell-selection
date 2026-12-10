"""Top-k metrics and paired spatial bootstrap intervals."""

import warnings
from pathlib import Path

import numpy as np
from numba import njit
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

N_BOOT = 1999
METRICS = (
    "spearman",
    "auroc",
    "average_precision",
    "ndcg_at_96",
    "precision_at_96",
    "recall_at_96",
)


def rank_cells(scores, ids):
    """Rank each column, breaking exact ties by cell ID."""
    return np.stack([np.lexsort((ids, -s)) for s in scores.T]).astype(np.int32)


def precision_curve(ranked, hit, max_k):
    """Return the precision (%) for each method at every prefix from one to max_k."""
    if not 1 <= max_k <= len(hit):
        raise ValueError("The shortlist must fit within the candidate pool")
    selected = hit[ranked[:, :max_k]]
    return 100 * selected.cumsum(axis=1) / np.arange(1, max_k + 1)


def metrics(score, ids, hit, fluorescence_ranks, k=96):
    """Use the screen's ID tie-break for cutoff metrics and tied ranks for Spearman."""
    if not 0 < k <= len(score):
        raise ValueError("The screening quota must be within the candidate pool")
    order = np.lexsort((ids, -score))[:k]
    discount = 1 / np.log2(np.arange(2, k + 2))
    total_hits = hit.sum()
    selected = hit[order]
    ideal_dcg = discount[: min(k, total_hits)].sum()
    return np.array(
        [
            np.corrcoef(fluorescence_ranks, rankdata(score))[0, 1],
            roc_auc_score(hit, score),
            average_precision_score(hit, score),
            selected @ discount / ideal_dcg,
            selected.mean(),
            selected.sum() / total_hits,
        ]
    )


def hits_from_order(order):
    """Mark the first ceil(N/10) cells in a slide's fluorescence ranking."""
    hit = np.zeros(len(order), dtype=bool)
    hit[order[: (len(order) + 9) // 10]] = True
    return hit


def hit_labels(fluorescence, ids):
    """Mark the brightest tenth of a slide, breaking fluorescence ties by cell ID."""
    return hits_from_order(np.lexsort((ids, -fluorescence)))


@njit
def shortlist_hits(gold, ranked, block, draws):
    """Count exact top-decile hits in each resampled 96-cell list."""
    size = np.bincount(block)
    truth = np.empty_like(gold)
    truth[gold] = np.arange(len(gold))
    hits = np.zeros((len(draws), len(ranked)), np.int32)
    for i, copies in enumerate(draws):
        if (size * copies).sum() < 96:
            raise ValueError("Resampled slide cannot fill the quota")
        left = ((size * copies).sum() + 9) // 10
        boundary = 0
        while copies[block[gold[boundary]]] < left:
            left -= copies[block[gold[boundary]]]
            boundary += 1
        for j, order in enumerate(ranked):
            slots = 96
            for cell in order:
                take = min(slots, copies[block[cell]])
                if truth[cell] < boundary:
                    hits[i, j] += take
                elif truth[cell] == boundary:
                    hits[i, j] += min(take, left)
                slots -= take
                if slots == 0:
                    break
    return hits


def paired_resamples(held, marker, n_draws):
    """Row zero is the observed slide. Other rows resample blocks and training draws."""
    levels, block = np.unique(held["block"], return_inverse=True)
    rg = np.random.default_rng(75930 + marker)
    draws = rg.multinomial(len(levels), np.full(len(levels), 1 / len(levels)), N_BOOT)
    draws = np.vstack((np.ones(len(levels)), draws)).astype(np.int32)
    rg = np.random.default_rng(610232)
    weights = rg.multinomial(n_draws, np.full(n_draws, 1 / n_draws), N_BOOT)
    weights = np.vstack((np.ones(n_draws), weights)) / n_draws
    return block.astype(np.int32), draws, weights


def family_bounds(values, *, calibration=None):
    """Simultaneous paired 95% bootstrap intervals for the supplied columns."""
    sd = values[1:].std(axis=0, ddof=1)
    deviation = abs((values[1:] - values[0]) / np.where(sd > 0, sd, 1))
    maxima = deviation.max(axis=1)
    if calibration is not None:
        # The two control families used joint maxima over both transfer directions.
        with np.load(Path(__file__).with_name("calibration.npz")) as archive:
            reference = archive[calibration + "_local"]
            joint = archive[calibration]
        if reference.shape == maxima.shape and np.allclose(maxima, reference, atol=1e-7, rtol=0):
            maxima = joint
        else:
            warnings.warn(
                f"{calibration}: new resamples, calibrating on the current contrasts only.",
                stacklevel=2,
            )
    step = np.quantile(maxima, 0.95) * sd
    return values[0] - step, values[0] + step
