from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import fit_readouts, hit_labels, write_results


def test_binary_threshold_uses_fitting_cells():
    y = np.arange(60.0)
    np.testing.assert_array_equal(hit_labels(y, y[:40]), y >= 36)


def test_matched_mse_uses_the_same_folds_as_the_cutoff_sweep():
    from experiments.cutoffs import GATES, slopes

    rng = np.random.default_rng(721)
    x = rng.normal(size=(120, 8))
    y = np.exp(x[:, 0] + 0.5 * rng.normal(size=len(x)))
    folds = np.arange(len(x)) % 3
    weights = fit_readouts(x, y, folds, 6500)
    assert weights.shape == (8, 3)
    expected = slopes(x, y, folds)[:, list(GATES).index(10)]
    np.testing.assert_allclose(weights[:, 0], expected, atol=1e-10)


def test_intervals_compare_both_losses_to_binary_mse(tmp_path):
    hits = np.random.default_rng(17).uniform(30, 50, (401, 3))
    write_results(tmp_path, hits)
    table = pd.read_csv(tmp_path / "matched_losses.csv")
    diff = (hits[:, 1:] - hits[:, :1]) / 0.96
    se = diff[1:].std(axis=0, ddof=1)
    critical = np.quantile(np.max(np.abs(diff[1:] - diff[0]) / se, axis=1), 0.95)
    expected = np.column_stack((diff[0], diff[0] - critical * se, diff[0] + critical * se))
    np.testing.assert_allclose(table.loc[1:, ["gain_pp", "lo_pp", "hi_pp"]], expected)


def test_published_mse_matches_ten_percent_cutoff():
    root = Path(__file__).resolve().parents[1] / "results"
    sweep = pd.read_csv(root / "cutoffs.csv")
    hit_mse = sweep.query("fields == 64 and components == 128 and upper_percent == 10")
    results = pd.read_csv(root / "matched_losses.csv").set_index("method")
    assert results.loc["binary_10", "hits_per_96"] == hit_mse.binary_hits.item()
    np.testing.assert_allclose(results.precision_pct, results.hits_per_96 / 0.96)
