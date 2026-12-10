from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plot

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture
def figures(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(plot, "save", lambda fig, dest, name: captured.update({name: fig}))
    plot.render(RESULTS, tmp_path)
    yield captured
    for fig in captured.values():
        plot.plt.close(fig)


def test_training_targets(figures):
    hits = pd.read_csv(RESULTS / "features.csv").pivot(
        index="components", columns="method", values="hits"
    )
    curves = {line.get_label(): line for line in figures["standard-width"].axes[0].lines}
    names = {
        "MSE": "intensity_mse",
        "Logistic": "logistic",
        "ListNet": "listnet",
        "RankNet": "ranknet",
        "ListMLE": "listmle",
    }
    assert curves.keys() == names.keys()
    for label, key in names.items():
        np.testing.assert_allclose(curves[label].get_xdata(), np.log2(hits.index))
        np.testing.assert_allclose(curves[label].get_ydata(), hits[key] * 100 / 96)

    levels = pd.read_csv(RESULTS / "ordinal_levels.csv")
    (line,) = figures["ordinal-levels"].axes[0].lines
    np.testing.assert_array_equal(line.get_xdata(), levels.total_levels)
    np.testing.assert_allclose(line.get_ydata(), levels.hits_per_96 * 100 / 96)


def test_cutoff_effects(figures):
    thresholds, widths = figures["graded-cutoff-sweep"].axes
    data = pd.read_csv(RESULTS / "cutoffs.csv")
    for line, hits in zip(thresholds.lines[1:3], [data.graded_hits, data.binary_hits], strict=True):
        np.testing.assert_array_equal(line.get_xdata(), data.upper_percent)
        np.testing.assert_allclose(line.get_ydata(), hits * 100 / 96)

    effects = pd.read_csv(RESULTS / "cutoff_effects.csv")
    for bars, tail in zip(widths.containers, [20, 1], strict=True):
        points, _, (intervals,) = bars.lines
        np.testing.assert_allclose(points.get_xdata(orig=False), np.log2(effects.components))
        np.testing.assert_allclose(points.get_ydata(orig=False), effects[f"gain{tail}_pp"])
        expected = effects[[f"gain{tail}_lo_pp", f"gain{tail}_hi_pp"]]
        np.testing.assert_allclose(np.array(intervals.get_segments())[:, :, 1], expected)


def test_selection_curves(figures):
    precision = pd.read_csv(RESULTS / "precision.csv")
    np.testing.assert_array_equal(precision.k, np.arange(1, 385))
    benchmark = {
        "Ours": "field_adjusted_upper_tail",
        "ListNet": "listnet",
        "MSE": "intensity_mse",
        "Logistic": "logistic",
        "RankNet": "ranknet",
        "ListMLE": "listmle",
    }
    ablation = {
        "Both (ours)": "field_adjusted_upper_tail",
        "Field correction only": "field_only",
        "Field correction only ($B_f=1$)": "full_centering",
        "Upper-tail only": "upper_tail",
        "MSE": "intensity_mse",
    }
    assert sorted(pd.read_csv(RESULTS / "metrics.csv").method) == sorted(benchmark.values())
    for name, mapping in [("field-benchmark", benchmark), ("field-ablation", ablation)]:
        (axis,) = figures[name].axes
        assert [t.get_text() for t in axis.get_legend().get_texts()] == list(mapping)
        guide, *lines = axis.lines
        np.testing.assert_array_equal(guide.get_xdata(), [96, 96])
        curves = {line.get_label(): line for line in lines}
        for label, key in mapping.items():
            np.testing.assert_array_equal(curves[label].get_xdata(), precision.k)
            np.testing.assert_allclose(curves[label].get_ydata(), precision[key])
            assert precision[key].between(*axis.get_ylim()).all()
