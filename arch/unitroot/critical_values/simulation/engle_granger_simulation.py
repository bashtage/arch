"""
Simulation for critical value production for Engle-Granger
"""

import argparse
from collections.abc import Sequence
import datetime as dt
from functools import partial
import pathlib
from random import shuffle

import colorama
from joblib import Parallel, cpu_count, delayed
import numpy as np
from numpy.random import PCG64, Generator, SeedSequence

ROOT = pathlib.Path(__file__).resolve().parent / "engle-granger"
ROOT.mkdir(exist_ok=True)
# Colors in the Windows console
colorama.just_fix_windows_console()
# Number of simulations per exercise
EX_SIZE = 250_000
# Number of experiments
EX_NUM = 2000
# percentiles to save
PERCENTILES = list(np.arange(1, 50, 1) / 10) + list(np.arange(50, 1000, 5) / 10)
PERCENTILES = PERCENTILES[::-1]
# Maximum memory of the main simulated data
MAX_MEMORY = 2**21
TRENDS = ("nc", "c", "ct", "ctt")
BLUE = colorama.Fore.BLUE
RESET = colorama.Fore.RESET


def block(
    rg: Generator,
    trend: str,
    sample_sizes: Sequence[int],
    cross_section_size: int,
    simulations: int,
    idx: int,
) -> None:
    filename = f"engle-granger-results-trend-{trend}-{idx:04d}.npz"
    fullfile = ROOT / filename
    if fullfile.exists():
        return
    # The data are the dependent variable and max_k regressors
    max_k = cross_section_size
    max_t = max(sample_sizes) + 1
    max_blocks_size = max(MAX_MEMORY // (max_t * (max_k + 1) * 8), 1)
    print(f"Max block size: {max_blocks_size}")
    remaining = simulations
    completed = 0
    tstats = np.empty((len(sample_sizes), simulations, max_k + 1))
    start = dt.datetime.now()
    last_report = remaining + 1001
    while remaining:
        this_block = min(remaining, max_blocks_size)
        remaining -= this_block
        e = rg.standard_normal((this_block, max_t + 50, max_k + 1))
        data = np.cumsum(e, 1)
        data = data[:, 50:, :]
        del e
        for j, sub_size in enumerate(sample_sizes):
            # Copy for needed for 'nc' trend
            sub = data[:, : sub_size + 1].copy()
            if trend not in ("c", "ct", "ctt", "nc"):
                raise NotImplementedError
            if trend in ("c", "ct", "ctt"):
                # Mean 0
                mu = sub.mean(axis=1)
                mu = np.reshape(mu, (this_block, 1, cross_section_size + 1), copy=False)
                sub -= mu
            if trend in ("ct", "ctt"):
                # Orthogonalize to trend
                _tau = np.arange(float(sub_size + 1))
                _tau -= _tau.mean()
                tau = _tau.reshape((sub_size + 1, 1))
                coefs = (tau * sub).sum(1) / (tau**2).sum()
                coefs = np.reshape(
                    coefs, (this_block, 1, cross_section_size + 1), copy=False
                )
                sub -= coefs * tau
            if trend == "ctt":
                _tau = np.arange(float(sub_size + 1))
                _tau -= _tau.mean()
                _tau2 = np.arange(float(sub_size + 1)) ** 2
                _tau2 -= _tau2.mean()
                _tau2 -= (_tau * _tau2).sum() / (_tau**2).sum() * _tau
                tau2 = _tau2.reshape((sub_size + 1, 1))
                coefs = (tau2 * sub).sum(1) / (tau2**2).sum()
                coefs = np.reshape(
                    coefs, (this_block, 1, cross_section_size + 1), copy=False
                )
                sub -= coefs * tau2
            errors = np.empty((this_block, sub_size + 1, max_k + 1))
            errors[:, :, :1] = sub[:, :, :1]
            rhs = sub[:, :, 1:]
            ip = np.matmul(np.transpose(rhs, (0, 2, 1)), rhs) / sub_size
            ip_chol_inv = np.linalg.inv(np.linalg.cholesky(ip))
            orth = np.matmul(rhs, np.transpose(ip_chol_inv, (0, 2, 1)))
            del ip_chol_inv, ip, rhs, sub
            for i in range(1, max_k + 1):
                y = errors[:, :, (i - 1) : i]
                x = orth[:, :, (i - 1) : i]
                xp = np.transpose(x, (0, 2, 1))
                xpy = np.matmul(xp, y)
                xpx = np.matmul(xp, x)
                coefs = xpy / xpx
                errors[:, :, i : (i + 1)] = y - coefs * x
            del orth, x, y
            # Compute ADF statistics for each of the error series
            err_lag = errors[:, :-1]
            derrors = errors[:, 1:] - err_lag

            ypy = (derrors * derrors).sum(1)
            xpy = (derrors * err_lag).sum(1)
            xpx = (err_lag * err_lag).sum(1)
            del errors, err_lag, derrors

            coefs = xpy / xpx
            sse = ypy - coefs**2 * xpx
            # sub_size observations and 1 parameter, as in the ADF regression of the
            # residuals in engle_granger
            sigma2 = sse / (sub_size - 1)
            se = np.sqrt(sigma2 / xpx)
            tstats[j, completed : (completed + this_block)] = coefs / se
        completed += this_block
        elapsed = dt.datetime.now() - start
        time_per_iter = elapsed.total_seconds() / completed
        remaining_time = int(time_per_iter * remaining)
        if last_report - remaining > 10000:
            last_report = remaining
            remaining_count = remaining
            if remaining_count < 15000:
                remaining_count = colorama.Fore.RED + f"{remaining_count}"
            print(f"Index: {idx}, Trend: {trend}, Remaining: {remaining_count}" + RESET)
            print(
                f"Est. time remaining: {BLUE}{dt.timedelta(seconds=remaining_time)!s}{RESET}"
            )

    out = np.percentile(tstats, PERCENTILES, 1)
    np.savez(
        fullfile,
        quantiles=out,
        percentiles=np.array(PERCENTILES),
        trend=np.array([trend]),
        sample_sizes=np.array(sample_sizes),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Simulations for Engle-Granger critical values")
    parser.add_argument(
        "--ncpu",
        type=int,
        action="store",
        help="Number of CPUs to use. If not specified, uses cpu_count() - 1",
    )
    args = parser.parse_args()
    ncpu = getattr(args, "ncpu", None)
    ncpu = cpu_count() - 1 if ncpu is None else ncpu
    print(f"Running on {ncpu} CPUs")
    entropy_bits = [
        30563,
        29781,
        27664,
        17773,
        63689,
        45575,
        42015,
        45634,
        49097,
        29318,
        7636,
        56680,
        64501,
        22706,
        27374,
        28318,
    ]
    entropy = sum(bits << (16 * i) for i, bits in enumerate(entropy_bits))
    seq = SeedSequence(entropy)
    gen = [Generator(PCG64(child)) for child in seq.spawn(EX_NUM * len(TRENDS))]
    assert len(gen) == EX_NUM * len(TRENDS)
    sample_sizes = (
        20,
        25,
        30,
        35,
        40,
        45,
        50,
        60,
        70,
        80,
        90,
        100,
        120,
        140,
        160,
        180,
        200,
        250,
        300,
        350,
        400,
        450,
        500,
        600,
        700,
        800,
        900,
        1000,
        1200,
        1400,
        2000,
    )
    # The largest number of regressors, which is the largest num_x of engle_granger
    cross_section_size = 12
    simulations = EX_SIZE

    partial_block = partial(
        block,
        sample_sizes=sample_sizes,
        cross_section_size=cross_section_size,
        simulations=simulations,
    )

    remaining_configs = []
    count = 0
    ids_seen = []
    for idx in range(EX_NUM):
        for trend in TRENDS:
            config = ((idx, gen[count]), trend)
            ids_seen.append(id(gen[count]))
            filename = f"engle-granger-results-trend-{trend}-{idx:04d}.npz"
            fullfile = ROOT / filename
            count += 1
            if not fullfile.exists():
                remaining_configs.append(config)
    assert len(set(ids_seen)) == (EX_NUM * len(TRENDS))
    assert len({id(config[0][1]) for config in remaining_configs}) == len(
        remaining_configs
    )

    nconfig = colorama.Fore.GREEN + f"{len(gen)}" + colorama.Fore.RESET
    nremconfig = colorama.Fore.RED + f"{len(remaining_configs)}" + colorama.Fore.RESET
    print(f"Total configuration: {nconfig}, Remaining: {nremconfig}")

    shuffle(remaining_configs)
    if ncpu == 1:
        for (idx, rg), trend in remaining_configs:
            partial_block(rg, trend=trend, idx=idx)
    else:
        Parallel(verbose=50, n_jobs=ncpu)(
            delayed(partial_block)(rg, trend=trend, idx=idx)
            for ((idx, rg), trend) in remaining_configs
        )
