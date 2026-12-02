"""Compare the measured cost of the three exact PGM realizations.

Not part of the test suite. For a few training sizes N it times Rc-PGM, the
k-PGM with explicit features and the dense k-PGM (fit + prediction on a fixed
test set) and prints the backend chosen by ``complexity.select_backend``.

    python scripts/benchmark_backends.py --dimension 5 --copies 3 --test 200
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from complexity import select_backend  # noqa: E402
from pgm_core import run_k_pgm, run_r_pgm  # noqa: E402


def unit_rows(rng: np.random.Generator, rows: int, columns: int) -> np.ndarray:
    values = np.abs(rng.normal(size=(rows, columns)))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def timed(function) -> float:
    start = perf_counter()
    function()
    return perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, default=5)
    parser.add_argument("--copies", type=int, default=3)
    parser.add_argument("--classes", type=int, default=3)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[50, 100, 250, 500, 1000, 2000]
    )
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    X_test = unit_rows(rng, args.test, args.dimension)
    print("N, Rc-PGM [s], k-PGM features [s], k-PGM dense [s], fastest, selected")
    for n in args.sizes:
        X = unit_rows(rng, n, args.dimension)
        y = np.arange(n) % args.classes
        common = dict(copies=args.copies, tolerance=1e-10)
        times = {
            "r-PGM": timed(lambda: run_r_pgm(X, y, X_test, **common)),
            "k-PGM (feature esplicite)": timed(
                lambda: run_k_pgm(X, y, X_test, solver="features", **common)
            ),
            "k-PGM": timed(lambda: run_k_pgm(X, y, X_test, solver="dense", **common)),
        }
        choice = select_backend(n, args.test, args.dimension, args.copies, args.classes)
        fastest = min(times, key=times.get)
        print(
            f"{n}, {times['r-PGM']:.4f}, {times['k-PGM (feature esplicite)']:.4f}, "
            f"{times['k-PGM']:.4f}, {fastest}, {choice.backend}"
        )


if __name__ == "__main__":
    main()
