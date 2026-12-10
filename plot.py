"""Rebuild the five report figures from the screening results."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEAL = "#116872"
RUST = "#A15431"
INK = "#29363B"
GRID = "#E0E4E5"
GREY = "#647077"
WIDTH = 5.50
PERCENT_PER_HIT = 100 / 96


BENCHMARK_LINES = (
    ("field_adjusted_upper_tail", "Ours", "#00736F", "o"),
    ("listnet", "ListNet", "#3278A5", "D"),
    ("intensity_mse", "MSE", "#303B3D", "s"),
    ("logistic", "Logistic", "#A24D89", "x"),
    ("ranknet", "RankNet", "#AD6541", "^"),
    ("listmle", "ListMLE", "#907122", "v"),
)
ABLATION_LINES = (
    ("field_adjusted_upper_tail", "Both (ours)", "#00736F", "o"),
    ("field_only", "Field correction only", "#A24D89", "D"),
    ("full_centering", "Field correction only ($B_f=1$)", "#3278A5", "v"),
    ("upper_tail", "Upper-tail only", "#B77B10", "^"),
    ("intensity_mse", "MSE", "#303B3D", "s"),
)


def save(fig, dest, name):
    fig.savefig(dest / f"{name}.pdf", format="pdf", metadata={"CreationDate": None})
    if name == "field-benchmark":
        fig.savefig(dest / f"{name}.png", dpi=200)
    plt.close(fig)


def guide(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=2.4, width=0.55, pad=3)


def standard_width(tables, dest):
    frame = pd.read_csv(tables / "features.csv")
    hits = frame.pivot(index="components", columns="method", values="hits").loc[:256]
    names = {key: label for key, label, _, _ in BENCHMARK_LINES}
    precision = hits.rename(columns=names) * PERCENT_PER_HIT
    fig, ax = plt.subplots(figsize=(WIDTH, 2.97))
    fig.subplots_adjust(left=0.106, right=0.979, bottom=0.17, top=0.867)
    x = np.log2(precision.index.to_numpy())
    styles = [
        ("RankNet", "#AD6541", "^", 1.2, 3.4, "white"),
        ("Logistic", "#A24D89", "x", 1.15, 3.8, "#A24D89"),
        ("ListNet", "#3278A5", "D", 1.2, 3.1, "white"),
        ("ListMLE", "#907122", "v", 1.2, 3.3, "white"),
        ("MSE", "#303B3D", "s", 1.35, 2.9, "#303B3D"),
    ]
    handles = {}
    for name, color, marker, weight, size, fill in styles:
        (handles[name],) = ax.plot(
            x,
            precision[name],
            color=color,
            marker=marker,
            linewidth=weight,
            markersize=size,
            markerfacecolor=fill,
            markeredgewidth=0.9,
            label=name,
        )
    ax.set_xlim(x[0] - 0.13, x[-1] + 0.12)
    ax.set_ylim(20, 60)
    ax.set_xticks(x, labels=precision.index)
    ax.set_yticks([20, 30, 40, 50, 60])
    ax.set_xlabel("Number of principal components (log scale)", fontsize=8.5)
    ax.set_ylabel("Mean Precision@96 (%)", fontsize=8.5)
    ax.tick_params(labelsize=7.6, length=2.6, pad=2.7)
    ax.grid(axis="y", color="#E2E6E7", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#939EA0")
        ax.spines[spine].set_linewidth(0.65)

    order = ["MSE", "ListNet", "ListMLE", "RankNet", "Logistic"]
    key = ax.legend(
        [handles[name] for name in order],
        order,
        loc="lower center",
        ncol=len(order),
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        borderaxespad=0.12,
        fontsize=7.55,
        handlelength=1.55,
        handletextpad=0.38,
        columnspacing=0.78,
    )
    key.get_texts()[0].set_fontweight("bold")
    key.get_texts()[0].set_color(handles["MSE"].get_color())
    save(fig, dest, "standard-width")


def ordinal_levels(tables, dest):
    data = pd.read_csv(tables / "ordinal_levels.csv")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.48))
    fig.subplots_adjust(left=0.115, right=0.98, bottom=0.22, top=0.94)
    ax.plot(data.total_levels, data.precision_pct, "-o", color=TEAL, lw=1.5, ms=3.2)
    ax.set(
        xlim=(1.7, 16.3),
        ylim=(30, 45),
        xticks=np.arange(2, 17, 2),
        yticks=[30, 35, 40, 45],
        xlabel="Total number of label levels",
        ylabel="Mean Precision@96 (%)",
    )
    guide(ax)
    save(fig, dest, "ordinal-levels")


def cutoff_sweep(tables, dest):
    frame = pd.read_csv(tables / "cutoffs.csv")
    sweep = frame.query("fields == 64 and components == 128").sort_values("upper_percent")
    feature_table = tables / "cutoff_effects.csv"
    effects = pd.read_csv(feature_table).sort_values("components")

    fig, (gates, widths) = plt.subplots(1, 2, figsize=(WIDTH, 2.62))
    fig.subplots_adjust(left=0.085, right=0.98, top=0.78, bottom=0.22, wspace=0.42)
    gates.axvline(20, color="#9ba6a4", linewidth=0.7, zorder=0)
    gates.plot(
        sweep.upper_percent,
        sweep.graded_hits * PERCENT_PER_HIT,
        "o-",
        color=TEAL,
        markersize=2.9,
        lw=1.3,
        label="Log-excess MSE",
    )
    gates.plot(
        sweep.upper_percent,
        sweep.binary_hits * PERCENT_PER_HIT,
        "s-",
        color=RUST,
        markerfacecolor="white",
        markersize=2.6,
        lw=1.0,
        label="Binary-target MSE",
    )
    gates.axhline(
        sweep.raw_hits.iloc[0] * PERCENT_PER_HIT,
        color=GREY,
        linestyle="--",
        lw=0.9,
        label="Raw-intensity MSE",
    )
    selected = sweep.loc[sweep.upper_percent == 20, "graded_hits"].item() * PERCENT_PER_HIT
    gates.plot(20, selected, "o", ms=6.7, mfc="none", mec=TEAL, mew=0.95, zorder=4)
    gates.annotate(
        "20% gate",
        (20, selected),
        xytext=(13, 6.8),
        textcoords="offset points",
        fontsize=6.9,
        fontweight="semibold",
        color=TEAL,
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": TEAL, "lw": 0.65, "shrinkB": 3.5},
    )
    gates.set_xscale("log")
    gates.set_xticks([1, 5, 20, 100], labels=["1", "5", "20", "100"])
    gates.minorticks_off()
    gates.set_ylim(6, 55)
    gates.set_yticks([10, 20, 30, 40, 50])
    gates.set_xlabel("Upper fraction of training cells (%)")
    gates.set_ylabel("Precision@96 (%)")
    gates.set_title("Vary the training cutoff", loc="left")
    guide(gates)

    x = np.log2(effects.components)
    for gate, label, color, fmt in [(20, "Upper 20%", TEAL, "o-"), (1, "Upper 1%", RUST, "s--")]:
        mean = effects[f"gain{gate}_pp"]
        low, high = effects[f"gain{gate}_lo_pp"], effects[f"gain{gate}_hi_pp"]
        widths.errorbar(
            x,
            mean,
            yerr=[mean - low, high - mean],
            fmt=fmt,
            color=color,
            markersize=3.1,
            lw=1.1,
            elinewidth=0.8,
            capsize=2,
            markerfacecolor=color if gate == 20 else "white",
            label=label,
        )
    widths.axhline(0, color=GREY, lw=0.75)
    widths.set_xticks(x, effects.components)
    widths.tick_params(axis="x", labelsize=6.8)
    widths.set_xlim(x.min() - 0.18, x.max() + 0.18)
    widths.set_yticks([-8, -4, 0, 4, 8])
    widths.set_xlabel("Image components (log scale)")
    widths.set_ylabel("Excess minus binary (pp)")
    widths.set_title("Vary the feature count", loc="left")
    guide(widths)
    gates.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.16),
        fontsize=6.4,
        ncol=2,
        labelspacing=0.1,
        columnspacing=0.6,
        handlelength=1,
        borderaxespad=0,
    )
    widths.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.16),
        fontsize=6.7,
        ncol=2,
        columnspacing=0.7,
        handlelength=1.2,
        borderaxespad=0,
    )
    save(fig, dest, "graded-cutoff-sweep")


def screening_curves(precision, styles, dest, name, bottom):
    fig, ax = plt.subplots(figsize=(WIDTH, 2.96))
    benchmark = name == "field-benchmark"
    fig.subplots_adjust(left=0.107, right=0.978, bottom=0.19, top=0.855 if benchmark else 0.80)
    x = precision.index.to_numpy()
    ax.set_xlim(0, x[-1] + 3)
    ax.set_xticks([1, 48, 96, 192, 288, 384])
    ax.set_xlabel("Cells selected per slide ($k$)")
    ax.set_ylim(bottom, 60)
    ax.set_yticks(np.arange(bottom, 61, 5))
    ax.axvline(96, color="#9DA9AA", linestyle=(0, (2, 2)), linewidth=0.75, zorder=1)
    markers = [precision.index.get_loc(96)]
    handles = {}
    for method, label, color, marker in reversed(styles):
        proposed = method == "field_adjusted_upper_tail"
        (handles[method],) = ax.plot(
            x,
            precision[method],
            label=label,
            color=color,
            linewidth=1.65 if proposed else 1.12,
            marker=marker,
            markevery=markers,
            markersize=3.8 if proposed else 3.3,
            markerfacecolor=color if proposed or marker == "s" else "white",
            markeredgewidth=0.85,
        )
    ax.set_ylabel("Mean Precision@$k$ (%)")
    guide(ax)
    ax.tick_params(labelsize=7.5)
    ordered = [handles[entry[0]] for entry in styles]
    key = ax.legend(
        handles=ordered,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=len(styles) if benchmark else 3,
        frameon=False,
        fontsize=7.8,
        handlelength=1.6 if benchmark else 1.85,
        columnspacing=1.15 if benchmark else 1.45,
        handletextpad=0.45,
        borderaxespad=0.1,
    )
    key.get_texts()[0].set_color("#00736F")
    key.get_texts()[0].set_fontweight("bold")
    save(fig, dest, name)


def render(tables, dest, only=None):
    dest.mkdir(parents=True, exist_ok=True)
    if only in (None, "features"):
        standard_width(tables, dest)
        ordinal_levels(tables, dest)
    if only in (None, "cutoffs"):
        cutoff_sweep(tables, dest)
    if only in (None, "screen"):
        precision = pd.read_csv(tables / "precision.csv").set_index("k")
        screening_curves(precision, BENCHMARK_LINES, dest, "field-benchmark", bottom=30)
        screening_curves(precision, ABLATION_LINES, dest, "field-ablation", bottom=40)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument(
        "tables",
        nargs="?",
        type=Path,
        default=root / "results",
        help="Input tables (default: results)",
    )
    parser.add_argument(
        "figures",
        nargs="?",
        type=Path,
        default=Path("reproduced/figures"),
        help="Output directory (default: reproduced/figures)",
    )
    parser.add_argument(
        "--only",
        choices=["features", "cutoffs", "screen"],
        help="Draw just figures 1-2, 3 or 4-5, respectively",
    )
    args = parser.parse_args()
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.titleweight": "semibold",
            "axes.titlepad": 4,
            "axes.labelsize": 8,
            "axes.labelpad": 4,
            "axes.edgecolor": "#879197",
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "lines.linewidth": 1.65,
            "lines.markersize": 3.8,
            "lines.markeredgewidth": 0.95,
            "legend.frameon": False,
            "legend.fontsize": 7.9,
            "pdf.fonttype": 42,
        }
    ):
        render(args.tables, args.figures, args.only)


if __name__ == "__main__":
    main()
