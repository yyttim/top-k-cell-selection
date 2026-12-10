"""Refit the cell selection experiments from frozen CNN-ViT features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from screening.data import open_bundle

EXPERIMENTS = ("features", "cutoffs", "grading", "fields", "screen", "decision")


def run_marker(name, root, marker):
    module = import_module(f"experiments.{name}")
    with threadpool_limits(1):
        return module.run((root, marker))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", type=Path, help="cell-screening-features.zip or its extracted directory"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reproduced/results"),
        help="CSV output directory (default: reproduced/results)",
    )
    parser.add_argument("--jobs", type=int, default=4, help="Parallel marker fits (default: 4)")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=EXPERIMENTS,
        default=EXPERIMENTS,
        metavar="EXPERIMENT",
        help="Run a subset of: " + ", ".join(EXPERIMENTS),
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    with open_bundle(args.inputs) as (root, markers), ProcessPoolExecutor(args.jobs) as pool:
        for name in args.only:
            start = perf_counter()
            experiment = import_module(f"experiments.{name}")
            tasks = [pool.submit(run_marker, name, root, m) for m in range(len(markers))]
            experiment.summarize([task.result() for task in tasks], markers, args.out)
            print(f"{name} finished in {perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
