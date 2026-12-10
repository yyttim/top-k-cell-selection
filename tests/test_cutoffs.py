import numpy as np

from experiments.cutoffs import COMPONENTS, effects
from experiments.features import broad_gate, label_loss_contrasts
from screening.regression import PENALTIES, graded_ridge_readout


def test_paired_gate_contrasts_share_one_simultaneous_band_across_widths():
    rng = np.random.default_rng(875)
    fits = rng.uniform(10, 70, (3, 151, len(COMPONENTS), 4))
    table = effects(fits).set_index("components")
    precision = fits.sum(axis=0) * (100 / (len(fits) * 96))
    contrast_columns = []
    for j, width in enumerate(COMPONENTS):
        broad = precision[:, j, 1] - precision[:, j, 0]
        extreme = precision[:, j, 3] - precision[:, j, 2]
        contrast_columns.extend((broad, extreme, broad - extreme))
        np.testing.assert_allclose(
            table.loc[width, ["gain20_pp", "gain1_pp", "interaction_pp"]],
            [broad[0], extreme[0], broad[0] - extreme[0]],
        )
    contrasts = np.column_stack(contrast_columns)
    spread = contrasts[1:].std(axis=0, ddof=1)
    largest = np.max(np.abs(contrasts[1:] - contrasts[0]) / spread, axis=1)
    radius = np.quantile(largest, 0.95) * spread
    for suffix, bound in (("lo", contrasts[0] - radius), ("hi", contrasts[0] + radius)):
        columns = [f"{effect}_{suffix}_pp" for effect in ("gain20", "gain1", "interaction")]
        np.testing.assert_allclose(table[columns], bound.reshape(len(COMPONENTS), 3))


def test_label_and_loss_gains_are_compared_within_each_resampled_screen():
    # Each successive row applies the same block draw to all four fitted models.
    hits = np.array(
        [[30, 33, 40, 43], [28, 35, 39, 40], [31, 34, 37, 42], [32, 32, 41, 44], [29, 36, 37, 39]],
        dtype=float,
    )
    label = hits[:, 2] - hits[:, 0]
    loss = hits[:, 3] - hits[:, 2]
    gains = (100 / 96) * np.column_stack((label, loss, label - loss))
    sd = gains[1:].std(axis=0, ddof=1)
    radius = np.quantile(np.abs((gains[1:] - gains[0]) / sd).max(axis=1), 0.95) * sd
    result = label_loss_contrasts(hits).set_index("contrast")
    assert list(result.index) == ["label_gain", "loss_gain", "label_gain_minus_loss_gain"]
    np.testing.assert_allclose(result.estimate_pp, gains[0])
    np.testing.assert_allclose(result.lo_pp, gains[0] - radius)
    np.testing.assert_allclose(result.hi_pp, gains[0] + radius)


def test_grade_penalty_recomputes_the_gate_on_fitting_rows():
    rng = np.random.default_rng(3720)
    folds = np.arange(90) % 3
    x = rng.normal(size=(90, 8))
    y = np.exp(x[:, 1] + 0.6 * folds + rng.normal(size=len(x)))
    scored = []

    def encode(readings, reference):
        scored.append(reference.copy())
        return broad_gate(readings, reference)

    w, penalty = graded_ridge_readout(x, y, folds, PENALTIES, encode)
    errors = np.zeros(len(PENALTIES))
    for fold in np.unique(folds):
        fit = folds != fold
        np.testing.assert_array_equal(scored[fold], y[fit])
        labels = broad_gate(y, y[fit])
        center, avg = x[fit].mean(0), labels[fit].mean()
        design = x[fit] - center
        system = design.T @ design / fit.sum()
        moment = design.T @ (labels[fit] - avg) / fit.sum()
        for j, p in enumerate(PENALTIES):
            slope = np.linalg.solve(system + p * np.eye(x.shape[1]), moment)
            errors[j] += np.square((x[~fit] - center) @ slope + avg - labels[~fit]).sum()
    np.testing.assert_array_equal(scored[-1], y)
    assert penalty == PENALTIES[errors.argmin()]
    centered = x - x.mean(0)
    target = broad_gate(y, y)
    np.testing.assert_allclose(
        (centered.T @ centered / len(x) + penalty * np.eye(x.shape[1])) @ w,
        centered.T @ (target - target.mean()) / len(x),
    )
