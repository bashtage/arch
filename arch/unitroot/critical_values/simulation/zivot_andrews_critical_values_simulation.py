"""
Simulates the quantiles of the Zivot-Andrews test statistic without lags for the
three models, and prints the tables in zivot_andrews.py.

The regressors other than the lagged level are the same in every replication, so the
cross-products with every break date come from cumulative sums, and the regressions
are not estimated one at a time.
"""

import argparse

from joblib import Parallel, delayed
import numpy as np
from numpy.random import PCG64, Generator, SeedSequence

from arch._typing import Float64Array

NOBS = 2000
TRIM = 0.15
# Replications in each block, and the blocks in each task
BLOCK_SIZE = 50
BLOCKS = 2000
ENTROPY = 20261230

# The columns of [constant, trend, level shift, trend shift] in each model
COLUMNS = {"c": [0, 1, 2], "t": [0, 1, 3], "ct": [0, 1, 2, 3]}

PERCENTILES = [0.001, 0.01, 0.02, 0.05]
PERCENTILES += [i / 10 for i in range(1, 11)]
PERCENTILES += [i / 10 for i in range(25, 601, 25)]
PERCENTILES += [65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 92.5]
PERCENTILES += [95.0, 96.0, 97.0, 98.0, 99.0, 99.9]


def break_rows(nobs: int, trim: float, model: str) -> np.ndarray:
    """
    The first row after each break in a regression without lags.

    ZivotAndrews starts the trend shift of the "t" model one row earlier.
    """
    trimcnt = int(nobs * trim)
    rows = np.arange(trimcnt, nobs - trimcnt)
    return rows - 1 if model == "t" else rows


def whiteners(nobs: int, trim: float) -> dict[str, Float64Array]:
    """
    Matrices that make the deterministic regressors orthonormal for each break.
    """
    trend = np.arange(1.0, nobs) / nobs
    out = {}
    for model, columns in COLUMNS.items():
        inverses = []
        for row in break_rows(nobs, trim, model):
            z = np.ones((nobs - 1, 4))
            z[:, 1] = trend
            z[:, 2] = np.arange(nobs - 1) >= row
            z[:, 3] = np.maximum(np.arange(nobs - 1) - row + 1, 0) / nobs
            r = np.linalg.qr(z[:, columns], mode="r")
            inverses.append(np.linalg.inv(r).T)
        out[model] = np.array(inverses)
    return out


def cross_products(x: Float64Array, rows: np.ndarray, nobs: int) -> Float64Array:
    """
    The products of the 4 deterministic regressors and the columns of x.
    """
    level = np.cumsum(x[::-1], axis=0)[::-1]
    slope = np.cumsum(level[::-1], axis=0)[::-1] / nobs
    out = np.empty((rows.shape[0], 4, x.shape[1]))
    out[:, 0] = level[0]
    out[:, 1] = slope[0]
    out[:, 2] = level[rows]
    out[:, 3] = slope[rows]
    return out


def zivot_andrews_stats(
    y: Float64Array, trim: float, transforms: dict[str, Float64Array]
) -> dict[str, Float64Array]:
    """
    The Zivot-Andrews statistics without lags of each column of y.
    """
    nobs = y.shape[0]
    dy = np.diff(y, axis=0)
    lag = y[:-1] - y[:-1].mean(0)
    lag_lag, dy_dy, lag_dy = (lag**2).sum(0), (dy**2).sum(0), (lag * dy).sum(0)
    out = {}
    for model, columns in COLUMNS.items():
        rows = break_rows(nobs, trim, model)
        a = transforms[model] @ cross_products(lag, rows, nobs)[:, columns]
        b = transforms[model] @ cross_products(dy, rows, nobs)[:, columns]
        # Residual sums of squares and products after removing the deterministic terms
        ll = lag_lag - (a**2).sum(1)
        dd = dy_dy - (b**2).sum(1)
        ld = lag_dy - (a * b).sum(1)
        rho = ld / ll
        sigma2 = (dd - rho * ld) / (nobs - 1 - len(columns) - 1)
        out[model] = (rho / np.sqrt(sigma2 / ll)).min(0)
    return out


def simulate(seed: SeedSequence, nobs: int, trim: float) -> dict[str, Float64Array]:
    """
    Simulate BLOCKS blocks of BLOCK_SIZE random walks.
    """
    gen = Generator(PCG64(seed))
    transforms = whiteners(nobs, trim)
    blocks = [
        zivot_andrews_stats(
            np.cumsum(gen.standard_normal((nobs, BLOCK_SIZE)), axis=0), trim, transforms
        )
        for _ in range(BLOCKS)
    ]
    return {model: np.concatenate([b[model] for b in blocks]) for model in COLUMNS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=200, help="Number of tasks")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    seeds = SeedSequence(ENTROPY).spawn(args.tasks)
    results = Parallel(n_jobs=args.n_jobs)(
        delayed(simulate)(seed, NOBS, TRIM) for seed in seeds
    )
    for model in COLUMNS:
        stats = np.concatenate([r[model] for r in results])
        print(f"{model} = (  # {stats.shape[0]:,} replications")
        for p, q in zip(PERCENTILES, np.percentile(stats, PERCENTILES), strict=True):
            print(f"    ({p:0.3f}, {q:0.5f}),")
        print(")\n")


if __name__ == "__main__":
    main()
