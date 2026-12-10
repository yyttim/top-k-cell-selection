"""Ridge readouts for measured and field-adjusted fluorescence."""

import numpy as np
from scipy.linalg import eigh

PENALTIES = np.array([0.0005, 0.005, 0.05, 0.5])
ABLATIONS = (
    "intensity_mse",
    "field_only",
    "upper_tail",
    "field_adjusted_upper_tail",
    "full_centering",
)


def cutoff(reference, percent):
    """Lowest reading in the selected training tail, including at least two cells."""
    count = np.ceil(len(reference) * np.asarray(percent) / 100).astype(int)
    return np.sort(reference)[-np.clip(count, 2, len(reference))]


def log_excess(y, c):
    return np.maximum(0, np.log(np.maximum(y, 0.001)) - np.log(np.maximum(c, 0.001)))


def upper_tail(y, reference):
    """Log excess above the threshold for the brightest 20% of the fitting cells."""
    return log_excess(y, cutoff(reference, 20))


def adjust_field_means(target, fields):
    """Subtract empirical-Bayes field offsets estimated by unbalanced one-way ANOVA."""
    _, group = np.unique(fields, return_inverse=True)
    counts = np.bincount(group)
    n, groups = target.size, counts.size
    if groups <= 1 or n <= groups:
        return target.copy(), 0.0
    means = np.bincount(group, weights=target) / counts
    grand = target.mean()
    ms_between = counts @ (means - grand) ** 2 / (groups - 1)
    deviations = target - means[group]
    ms_within = deviations @ deviations / (n - groups)
    effective_size = (n - counts @ counts / n) / (groups - 1)
    var_between = max(0.0, (ms_between - ms_within) / effective_size)
    if var_between == 0:
        return target.copy(), 0.0
    rho = var_between / (var_between + ms_within)
    shrink = counts * rho / (1 + (counts - 1) * rho)
    return target - shrink[group] * (means[group] - grand), rho


def known_icc(target, group, counts, rho):
    """Shrink field means using the supplied intraclass correlation (one gives full centering)."""
    means = np.bincount(group, weights=target) / counts
    weight = counts * rho / (1 + (counts - 1) * rho)
    return target - (weight * (means - target.mean()))[group]


def field_adjusted_upper_tail(y, fields, fit):
    """Correct the fitting cells only. Validation uses their cutoff but no field offsets."""
    tail = upper_tail(y, y[fit])
    corrected, _ = adjust_field_means(tail[fit], fields[fit])
    return corrected, tail


def fit_ridge(x, folds, make_targets, penalties=PENALTIES):
    """Build targets in each fitting fold. Return slopes and penalties for each column."""
    splits = np.unique(folds)
    if len(splits) < 2:
        raise ValueError("Ridge tuning requires at least two folds")
    errors = None
    for fold in (*splits, None):
        fit = np.ones(len(x), dtype=bool) if fold is None else folds != fold
        labels, valid = make_targets(fit)
        center = x[fit].mean(0)
        mean = labels.mean(0)
        design = x[fit] - center
        eig, basis = eigh(design.T @ design / len(design), check_finite=False)
        cov = basis.T @ (design.T @ (labels - mean)) / len(design)
        if fold is None:
            best = penalties[errors.argmin(axis=0)]
            return basis @ (cov / (eig[:, None] + best)), best
        if errors is None:
            errors = np.zeros((len(penalties), labels.shape[1]))
        projection = (x[~fit] - center) @ basis
        for i, penalty in enumerate(penalties):
            pred = projection @ (cov / (eig[:, None] + penalty)) + mean
            errors[i] += np.square(pred - valid).sum(axis=0)


def ridge_readouts(x, labels, folds):
    """Fit fixed targets in the paired grading experiments."""
    return fit_ridge(x, folds, lambda fit: (labels[fit], labels[~fit]))


def graded_ridge_readout(x, y, folds, penalties, encode):
    def build(fit):
        labels = encode(y, y[fit])[:, None]
        return labels[fit], labels[~fit]

    slopes, chosen = fit_ridge(x, folds, build, penalties)
    return slopes[:, 0], chosen[0]


def field_ablation_slopes(x, y, fields, folds):
    """Adjust only the training labels. Validate against the original target."""
    if len(np.unique(folds)) < 2 or sum(
        len(np.unique(fields[folds == f])) for f in np.unique(folds)
    ) != len(np.unique(fields)):
        raise ValueError("Validation folds must contain disjoint fields")

    def build(fit):
        corrected, tail = field_adjusted_upper_tail(y, fields, fit)
        ids = fields[fit]
        field_only, _ = adjust_field_means(y[fit], ids)
        _, group, sizes = np.unique(ids, return_inverse=True, return_counts=True)
        centered = known_icc(y[fit], group, sizes, 1.0)
        labels = np.column_stack([y[fit], field_only, tail[fit], corrected, centered])
        valid = np.column_stack([y, y, tail, tail, y])[~fit]
        return labels, valid

    return fit_ridge(x, folds, build)[0]
