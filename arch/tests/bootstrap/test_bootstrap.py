from collections.abc import Callable
import copy
from typing import NamedTuple
import warnings

import numpy as np
from numpy.random import RandomState
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest
from scipy import stats

from arch.bootstrap import (
    CircularBlockBootstrap,
    IIDBootstrap,
    IndependentSamplesBootstrap,
    LocalBlockBootstrap,
    MovingBlockBootstrap,
    StationaryBootstrap,
)
from arch.bootstrap.base import _loo_jackknife
from arch.utility.exceptions import StudentizationError


class BSData(NamedTuple):
    rng: RandomState
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray

    x_df: pd.DataFrame
    y_series: pd.Series
    z_df: pd.DataFrame

    func: Callable[[np.ndarray, int], float | np.ndarray]


@pytest.fixture(params=[1234, "gen", "rs"])
def seed(request):
    if request.param == "gen":
        return np.random.default_rng(1234)
    elif request.param == "rs":
        return RandomState(1234)
    return request.param


@pytest.fixture
def bs_setup():
    rng = RandomState(1234)
    y = rng.standard_normal(1000)
    x = rng.standard_normal((1000, 2))
    z = rng.standard_normal((1000, 1))

    y_series = pd.Series(y)
    x_df = pd.DataFrame(x)
    z_df = pd.DataFrame(z)

    def func(y, axis=0):
        return y.mean(axis=axis)

    return BSData(rng, x, y, z, x_df, y_series, z_df, func)


def test_numpy(bs_setup, seed):
    x, y, z = bs_setup.x, bs_setup.y, bs_setup.z
    bs = IIDBootstrap(y, seed=seed)
    for data, kwdata in bs.bootstrap(10):
        index = bs.index
        assert_equal(len(kwdata.keys()), 0)
        assert_equal(y[index], data[0])
    # Ensure no changes to original data
    assert_equal(bs._args[0], y)

    bs = IIDBootstrap(y=y, seed=seed)
    for data, kwdata in bs.bootstrap(10):
        index = bs.index
        assert_equal(len(data), 0)
        assert_equal(y[index], kwdata["y"])
        assert_equal(y[index], bs.y)
    # Ensure no changes to original data
    assert_equal(bs._kwargs["y"], y)

    bs = IIDBootstrap(x, y, z, seed=seed)
    for data, kwdata in bs.bootstrap(10):
        index = bs.index
        assert_equal(len(data), 3)
        assert_equal(len(kwdata.keys()), 0)
        assert_equal(x[index], data[0])
        assert_equal(y[index], data[1])
        assert_equal(z[index], data[2])

    bs = IIDBootstrap(x, y=y, z=z, seed=seed)
    for data, kwdata in bs.bootstrap(10):
        index = bs.index
        assert_equal(len(data), 1)
        assert_equal(len(kwdata.keys()), 2)
        assert_equal(x[index], data[0])
        assert_equal(y[index], kwdata["y"])
        assert_equal(z[index], kwdata["z"])
        assert_equal(y[index], bs.y)
        assert_equal(z[index], bs.z)


def test_pandas(bs_setup, seed):
    x, y, z = bs_setup.x_df, bs_setup.y_series, bs_setup.z_df
    bs = IIDBootstrap(y, seed=seed)
    for data, kwdata in bs.bootstrap(10):
        index = bs.index
        assert_equal(len(kwdata.keys()), 0)
        assert_series_equal(y.iloc[index], data[0])
    # Ensure no changes to original data
    assert_series_equal(bs._args[0], y)

    bs = IIDBootstrap(y=y, seed=seed)
    for data, kwdata in bs.bootstrap(10):
        index = bs.index
        assert_equal(len(data), 0)
        assert_series_equal(y.iloc[index], kwdata["y"])
        assert_series_equal(y.iloc[index], bs.y)
    # Ensure no changes to original data
    assert_series_equal(bs._kwargs["y"], y)

    bs = IIDBootstrap(x, y, z, seed=seed)
    for data, kwdata in bs.bootstrap(10):
        index = bs.index
        assert_equal(len(data), 3)
        assert_equal(len(kwdata.keys()), 0)
        assert_frame_equal(x.iloc[index], data[0])
        assert_series_equal(y.iloc[index], data[1])
        assert_frame_equal(z.iloc[index], data[2])

    bs = IIDBootstrap(x, y=y, z=z, seed=seed)
    for data, kwdata in bs.bootstrap(10):
        index = bs.index
        assert_equal(len(data), 1)
        assert_equal(len(kwdata.keys()), 2)
        assert_frame_equal(x.iloc[index], data[0])
        assert_series_equal(y.iloc[index], kwdata["y"])
        assert_frame_equal(z.iloc[index], kwdata["z"])
        assert_series_equal(y.iloc[index], bs.y)
        assert_frame_equal(z.iloc[index], bs.z)


def test_mixed_types(bs_setup, seed):
    x, y, z = bs_setup.x_df, bs_setup.y_series, bs_setup.z
    bs = IIDBootstrap(y, x=x, z=z, seed=seed)
    for data, kwdata in bs.bootstrap(10):
        index = bs.index
        assert_equal(len(data), 1)
        assert_equal(len(kwdata.keys()), 2)
        assert_frame_equal(x.iloc[index], kwdata["x"])
        assert_frame_equal(x.iloc[index], bs.x)
        assert_series_equal(y.iloc[index], data[0])
        assert_equal(z[index], kwdata["z"])
        assert_equal(z[index], bs.z)


def test_errors(bs_setup):
    x = np.arange(10)
    y = np.arange(100)
    with pytest.raises(
        ValueError, match=r"args\[1\] must be an array with 10 rows, as args\[0\]"
    ):
        IIDBootstrap(x, y)
    with pytest.raises(
        ValueError, match=r"kwargs must be keywords that are not .*'index'"
    ):
        IIDBootstrap(index=x)
    bs = IIDBootstrap(y)

    with pytest.raises(ValueError, match=r"method must be one of 'basic'"):
        bs.conf_int(bs_setup.func, method="unknown")
    with pytest.raises(
        ValueError, match=r"tail must be one of 'two', 'lower' or 'upper'"
    ):
        bs.conf_int(bs_setup.func, tail="dragon")
    with pytest.raises(
        ValueError, match=r"size must be a finite float in \(0, 1\); got 95"
    ):
        bs.conf_int(bs_setup.func, size=95)


def test_cov(bs_setup):
    bs = IIDBootstrap(bs_setup.x)
    num_bootstrap = 10
    cov = bs.cov(func=bs_setup.func, reps=num_bootstrap, recenter=False)
    bs.reset()

    results = np.zeros((num_bootstrap, 2))
    count = 0
    for data, _ in bs.bootstrap(num_bootstrap):
        results[count] = data[0].mean(axis=0)
        count += 1
    errors = results - bs_setup.x.mean(axis=0)
    direct_cov = errors.T.dot(errors) / num_bootstrap
    assert_allclose(cov, direct_cov)

    bs.reset()
    cov = bs.cov(func=bs_setup.func, recenter=True, reps=num_bootstrap)
    errors = results - results.mean(axis=0)
    direct_cov = errors.T.dot(errors) / num_bootstrap
    assert_allclose(cov, direct_cov)

    bs = IIDBootstrap(bs_setup.x_df)
    cov = bs.cov(func=bs_setup.func, reps=num_bootstrap, recenter=False)
    bs.reset()
    var = bs.var(func=bs_setup.func, reps=num_bootstrap, recenter=False)
    bs.reset()
    results = np.zeros((num_bootstrap, 2))
    count = 0
    for data, _ in bs.bootstrap(num_bootstrap):
        results[count] = data[0].mean(axis=0)
        count += 1
    errors = results - bs_setup.x.mean(axis=0)
    direct_cov = errors.T.dot(errors) / num_bootstrap
    assert_allclose(cov, direct_cov)
    assert_allclose(var, np.diag(direct_cov))

    bs.reset()
    cov = bs.cov(func=bs_setup.func, recenter=True, reps=num_bootstrap)
    errors = results - results.mean(axis=0)
    direct_cov = errors.T.dot(errors) / num_bootstrap
    assert_allclose(cov, direct_cov)


def test_conf_int_basic(bs_setup):
    num_bootstrap = 200
    bs = IIDBootstrap(bs_setup.x)

    ci = bs.conf_int(bs_setup.func, reps=num_bootstrap, size=0.90, method="basic")
    bs.reset()
    ci_u = bs.conf_int(
        bs_setup.func, tail="upper", reps=num_bootstrap, size=0.95, method="basic"
    )
    bs.reset()
    ci_l = bs.conf_int(
        bs_setup.func, tail="lower", reps=num_bootstrap, size=0.95, method="basic"
    )
    bs.reset()
    results = np.zeros((num_bootstrap, 2))
    count = 0
    for pos, _ in bs.bootstrap(num_bootstrap):
        results[count] = bs_setup.func(*pos)
        count += 1
    mu = bs_setup.func(bs_setup.x)
    upper = mu + (mu - np.percentile(results, 5, axis=0))
    lower = mu + (mu - np.percentile(results, 95, axis=0))

    assert_allclose(lower, ci[0, :])
    assert_allclose(upper, ci[1, :])

    assert_allclose(ci[1, :], ci_u[1, :])
    assert_allclose(ci[0, :], ci_l[0, :])
    inf = np.empty_like(ci_l[0, :])
    inf.fill(np.inf)
    assert_equal(inf, ci_l[1, :])
    assert_equal(-1 * inf, ci_u[0, :])


def test_conf_int_percentile(bs_setup):
    num_bootstrap = 200
    bs = IIDBootstrap(bs_setup.x)

    ci = bs.conf_int(bs_setup.func, reps=num_bootstrap, size=0.90, method="percentile")
    bs.reset()
    ci_u = bs.conf_int(
        bs_setup.func, tail="upper", reps=num_bootstrap, size=0.95, method="percentile"
    )
    bs.reset()
    ci_l = bs.conf_int(
        bs_setup.func, tail="lower", reps=num_bootstrap, size=0.95, method="percentile"
    )
    bs.reset()
    results = np.zeros((num_bootstrap, 2))
    count = 0
    for pos, _ in bs.bootstrap(num_bootstrap):
        results[count] = bs_setup.func(*pos)
        count += 1

    upper = np.percentile(results, 95, axis=0)
    lower = np.percentile(results, 5, axis=0)

    assert_allclose(lower, ci[0, :])
    assert_allclose(upper, ci[1, :])

    assert_allclose(ci[1, :], ci_u[1, :])
    assert_allclose(ci[0, :], ci_l[0, :])
    inf = np.empty_like(ci_l[0, :])
    inf.fill(np.inf)
    assert_equal(inf, ci_l[1, :])
    assert_equal(-1 * inf, ci_u[0, :])


def test_conf_int_norm(bs_setup):
    num_bootstrap = 200
    bs = IIDBootstrap(bs_setup.x)

    ci = bs.conf_int(bs_setup.func, reps=num_bootstrap, size=0.90, method="norm")
    bs.reset()
    ci_u = bs.conf_int(
        bs_setup.func, tail="upper", reps=num_bootstrap, size=0.95, method="var"
    )
    bs.reset()
    ci_l = bs.conf_int(
        bs_setup.func, tail="lower", reps=num_bootstrap, size=0.95, method="cov"
    )
    bs.reset()
    cov = bs.cov(bs_setup.func, reps=num_bootstrap)
    mu = bs_setup.func(bs_setup.x)
    std_err = np.sqrt(np.diag(cov))
    upper = mu + stats.norm.ppf(0.95) * std_err
    lower = mu + stats.norm.ppf(0.05) * std_err
    assert_allclose(lower, ci[0, :])
    assert_allclose(upper, ci[1, :])

    assert_allclose(ci[1, :], ci_u[1, :])
    assert_allclose(ci[0, :], ci_l[0, :])
    inf = np.empty_like(ci_l[0, :])
    inf.fill(np.inf)
    assert_equal(inf, ci_l[1, :])
    assert_equal(-1 * inf, ci_u[0, :])


PVALUE_METHODS = ["basic", "percentile", "norm", "studentized", "bc", "bca"]
ALTERNATIVES = ["two-sided", "less", "greater"]
ALTERNATIVE_TAILS = {"two-sided": "two", "less": "upper", "greater": "lower"}


def _std_err_mean(params, x):
    return x.std(0) / np.sqrt(x.shape[0])


def _empirical_level(values, x):
    """The q in [0, 1] at which np.percentile(values, 100 * q) is x."""
    ordered = np.sort(values)
    return np.interp(x, ordered, np.linspace(0.0, 1.0, ordered.shape[0]))


def _expected_pvalues(bs, func, method, null, alternative):
    """
    The p-values in closed form, from the replications stored by the bootstrap.

    ``level`` is the level of the interval whose lower bound is the null, which is
    the p-value of "greater". The upper bound is the null at 1 - level, the
    p-value of "less", and the two-sided p-value is twice the smaller of the two.
    """
    base = np.atleast_1d(bs._base)
    null = np.broadcast_to(null, base.shape)
    expected = []
    for j in range(base.shape[0]):
        values = bs._results[:, j]
        theta, h0 = base[j], null[j]
        std_err = values.std()
        if method == "percentile":
            level = _empirical_level(values, h0)
        elif method == "basic":
            level = 1 - _empirical_level(values, 2 * theta - h0)
        elif method == "norm":
            level = stats.norm.cdf((h0 - theta) / std_err)
        elif method == "studentized":
            t = bs._studentized_results[:, j]
            level = 1 - _empirical_level(t, (theta - h0) / std_err)
        else:
            b = stats.norm.ppf(np.mean(values < theta))
            a = 0.0
            if method == "bca":
                nobs = bs._num_items
                jk = _loo_jackknife(func, nobs, bs._args, bs._kwargs).reshape(nobs, -1)
                u = jk[:, j].mean() - jk[:, j]
                a = np.sum(u**3) / (6 * np.sum(u**2) ** 1.5)
            # Invert Phi(b + w / (1 - a w)) with w = b + z
            d = stats.norm.ppf(_empirical_level(values, h0)) - b
            level = stats.norm.cdf(d / (1 + a * d) - b)
        if alternative == "greater":
            expected.append(level)
        elif alternative == "less":
            expected.append(1 - level)
        else:
            expected.append(min(1.0, 2 * min(level, 1 - level)))
    return np.array(expected)


@pytest.mark.parametrize("method", PVALUE_METHODS)
@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_pvalues_closed_form(bs_setup, method, alternative):
    bs = IIDBootstrap(bs_setup.x, seed=1234)
    # One null below and one above the estimate, about 1 standard error away
    null = bs_setup.func(bs_setup.x) + np.array([-0.03, 0.02])
    kwargs = {"std_err_func": _std_err_mean} if method == "studentized" else {}
    p = bs.pvalues(
        bs_setup.func,
        null=null,
        alternative=alternative,
        reps=499,
        method=method,
        **kwargs,
    )
    expected = _expected_pvalues(bs, bs_setup.func, method, null, alternative)
    assert p.shape == (2,)
    assert p.dtype == np.float64
    assert np.all((expected > 0.05) & (expected < 0.95))
    assert_allclose(p, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("method", PVALUE_METHODS)
@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_pvalues_smallest_interval_containing_null(bs_setup, method, alternative):
    tail = ALTERNATIVE_TAILS[alternative]
    null = bs_setup.func(bs_setup.x) + np.array([-0.03, 0.02])
    kwargs = {"std_err_func": _std_err_mean} if method == "studentized" else {}
    bs = IIDBootstrap(bs_setup.x, seed=1234)
    p = bs.pvalues(
        bs_setup.func,
        null=null,
        alternative=alternative,
        reps=499,
        method=method,
        **kwargs,
    )
    for j in range(2):
        for delta, contains in ((-1e-9, False), (1e-9, True)):
            if method == "studentized":
                # conf_int cannot reuse the replications of the studentized
                # bootstrap, so it uses a new bootstrap with the same seed
                bs = IIDBootstrap(bs_setup.x, seed=1234)
            ci = bs.conf_int(
                bs_setup.func,
                reps=499,
                method=method,
                size=1 - p[j] + delta,
                tail=tail,
                reuse=method != "studentized",
                **kwargs,
            )
            assert bool(ci[0, j] <= null[j] <= ci[1, j]) is contains
            # null is a bound of the interval
            assert np.min(np.abs(ci[:, j] - null[j])) < 1e-8


@pytest.mark.parametrize("method", ["basic", "percentile", "norm", "bc", "bca"])
@pytest.mark.parametrize("tail", ["two", "upper", "lower"])
def test_pvalues_reuse_conf_int(bs_setup, method, tail):
    alternative = {value: key for key, value in ALTERNATIVE_TAILS.items()}[tail]
    func = _CountingMean()
    bs = IIDBootstrap(bs_setup.x, seed=1234)
    ci = bs.conf_int(func, reps=499, method=method, tail=tail, size=0.9)
    results = bs._results
    calls = func.calls
    # The bounds of the 90% interval, the lower bound of the first parameter and
    # the upper bound of the second if the interval is two-sided
    if tail == "two":
        null = np.array([ci[0, 0], ci[1, 1]])
    else:
        null = ci[0] if tail == "lower" else ci[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = bs.pvalues(
            func,
            null=null,
            alternative=alternative,
            reps=499,
            method=method,
            reuse=True,
        )
    assert bs._results is results
    # The jackknife of BCa evaluates func, and nothing else does
    assert func.calls == calls + (bs_setup.x.shape[0] if method == "bca" else 0)
    assert_allclose(p, [0.1, 0.1], rtol=0, atol=1e-12)


@pytest.mark.parametrize("method", ["basic", "studentized"])
def test_pvalues_reuse_conditions(bs_setup, method):
    func = bs_setup.func
    kwargs = {"method": method, "std_err_func": _std_err_mean}
    bs = IIDBootstrap(bs_setup.x, seed=0)
    # No previous bootstrap
    with pytest.warns(RuntimeWarning, match="conditions to reuse") as record:
        bs.pvalues(func, reps=50, reuse=True, **kwargs)
    # The warning is attributed to the caller
    assert record[0].filename == __file__
    if method == "basic":
        results = bs._results
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            bs.pvalues(func, reps=50, reuse=True, **kwargs)
        assert bs._results is results
    else:
        # The studentized replications are never reused
        with pytest.warns(RuntimeWarning, match="conditions to reuse"):
            bs.pvalues(func, reps=50, reuse=True, **kwargs)
    with pytest.warns(RuntimeWarning, match="conditions to reuse"):
        bs.pvalues(func, reps=60, reuse=True, **kwargs)
    assert bs._results.shape[0] == 60
    with pytest.warns(RuntimeWarning, match="conditions to reuse"):
        bs.pvalues(lambda x: x.mean(0), reps=60, reuse=True, **kwargs)


@pytest.mark.parametrize("method", ["conf_int", "pvalues"])
def test_reuse_after_func_raises(bs_setup, method):
    calls = 0

    def fails_after_10_calls(x):
        nonlocal calls
        calls += 1
        if calls > 10:
            raise ValueError("failed")
        return x.mean(0)

    bs = IIDBootstrap(bs_setup.x, seed=0)
    bs.conf_int(bs_setup.func, reps=50)
    results = bs._results
    with pytest.raises(ValueError, match="failed"):
        getattr(bs, method)(fails_after_10_calls, reps=50)
    # The replications are those of bs_setup.func, which are not reused for the
    # function that raised
    calls = -1000
    with pytest.warns(RuntimeWarning, match="conditions to reuse"):
        getattr(bs, method)(fails_after_10_calls, reps=50, reuse=True)
    assert bs._results is not results


def test_conf_int_reuse_warning_attributed_to_caller(bs_setup):
    bs = IIDBootstrap(bs_setup.x, seed=0)
    with pytest.warns(RuntimeWarning, match="conditions to reuse") as record:
        bs.conf_int(bs_setup.func, reps=50, reuse=True)
    assert record[0].filename == __file__


def test_pvalues_complex_statistic(bs_setup):
    def complex_mean(x):
        return x.mean(0) + 1j * x.std(0)

    # The replications of cov, which accepts a complex statistic, are reused
    bs = IIDBootstrap(bs_setup.x, seed=0)
    bs.cov(complex_mean, reps=50)
    with pytest.raises(TypeError, match="func must be real numbers"):
        bs.pvalues(complex_mean, reps=50, reuse=True)
    with pytest.raises(TypeError, match="func must be real numbers"):
        IIDBootstrap(bs_setup.x, seed=0).pvalues(complex_mean, reps=50)


def test_pvalues_keyword_only(bs_setup):
    # The second argument of conf_int is reps, and would be null here
    bs = IIDBootstrap(bs_setup.x, seed=0)
    with pytest.raises(TypeError, match="positional argument"):
        bs.pvalues(bs_setup.func, 50)


def test_pvalues_evaluates_func_once_on_data(bs_setup):
    func = _CountingMean()
    IIDBootstrap(bs_setup.x, seed=0).pvalues(func, reps=50)
    assert func.calls == 51


def test_pvalues_bca_datasets_of_different_lengths(bs_setup):
    def diff(a, b):
        return np.array([a.mean() - b.mean()])

    bs = IndependentSamplesBootstrap(bs_setup.x[:, 0], bs_setup.y[:500], seed=0)
    with pytest.raises(ValueError, match="BCa cannot be applied"):
        bs.pvalues(diff, reps=50, method="bca")


@pytest.mark.parametrize("method", ["percentile", "bca"])
@pytest.mark.parametrize(
    "bootstrap",
    [
        lambda x: StationaryBootstrap(12, x, seed=0),
        lambda x: CircularBlockBootstrap(12, x, seed=0),
        lambda x: MovingBlockBootstrap(12, x, seed=0),
        lambda x: LocalBlockBootstrap(12, 50, x, seed=0),
    ],
    ids=["stationary", "circular", "moving", "local"],
)
def test_pvalues_block_bootstraps(bs_setup, bootstrap, method):
    bs = bootstrap(bs_setup.x)
    null = bs_setup.func(bs_setup.x) + np.array([-0.03, 0.02])
    p = bs.pvalues(bs_setup.func, null=null, reps=199, method=method)
    expected = _expected_pvalues(bs, bs_setup.func, method, null, "two-sided")
    assert_allclose(p, expected, rtol=0, atol=1e-10)


def test_pvalues_independent_samples(bs_setup):
    def diff(a, b):
        return np.array([a.mean() - b.mean(), a.std() - b.std()])

    a, b = bs_setup.x[:, 0], bs_setup.y[:500]
    null = diff(a, b) + np.array([0.05, -0.03])
    bs = IndependentSamplesBootstrap(a, b, seed=0)
    for i, method in enumerate(["basic", "percentile", "norm", "bc"]):
        p = bs.pvalues(diff, null=null, reps=199, method=method, reuse=i > 0)
        expected = _expected_pvalues(bs, diff, method, null, "two-sided")
        assert_allclose(p, expected, rtol=0, atol=1e-10)


def _simulated_mean(x, params=None, state=None):
    if params is None:
        return x.mean(0)
    if state is None:
        # Semi-parametric
        return 0.5 * params + 0.5 * x.mean(0)
    return params + state.standard_normal(x.shape).mean(0) * x.std(0)


@pytest.mark.parametrize("sampling", ["semi", "parametric"])
@pytest.mark.parametrize("method", ["percentile", "norm", "bc"])
def test_pvalues_simulated_data(bs_setup, sampling, method):
    bs = IIDBootstrap(bs_setup.x, seed=0)
    null = bs_setup.x.mean(0) + np.array([-0.03, 0.02])
    p = bs.pvalues(
        _simulated_mean, null=null, reps=199, method=method, sampling=sampling
    )
    expected = _expected_pvalues(bs, _simulated_mean, method, null, "two-sided")
    assert_allclose(p, expected, rtol=0, atol=1e-10)


def test_pvalues_nested_studentized(bs_setup):
    null = bs_setup.func(bs_setup.x) + np.array([-0.03, 0.02])
    bs = IIDBootstrap(bs_setup.x, seed=0)
    p = bs.pvalues(
        bs_setup.func, null=null, reps=99, method="studentized", studentize_reps=25
    )
    expected = _expected_pvalues(bs, bs_setup.func, "studentized", null, "two-sided")
    assert_allclose(p, expected, rtol=0, atol=1e-10)
    # The nested bootstrap of conf_int with the same seed has the same bounds
    fresh = IIDBootstrap(bs_setup.x, seed=0)
    ci = fresh.conf_int(
        bs_setup.func,
        reps=99,
        method="studentized",
        studentize_reps=25,
        size=1 - p[0] + 1e-9,
    )
    assert_allclose(ci[0, 0], null[0], rtol=0, atol=1e-8)


@pytest.mark.parametrize("method", PVALUE_METHODS)
def test_pvalues_alternatives_consistent(bs_setup, method):
    # Each null has its own bootstrap with the same seed, and so the same
    # replications, since the studentized replications cannot be reused
    estimate = bs_setup.y.mean()
    nulls = estimate + np.linspace(-0.12, 0.12, 13)
    kwargs = {"std_err_func": _std_err_mean} if method == "studentized" else {}
    p = {
        alternative: np.array(
            [
                IIDBootstrap(bs_setup.y, seed=0).pvalues(
                    np.mean,
                    null=null,
                    alternative=alternative,
                    reps=199,
                    method=method,
                    **kwargs,
                )[0]
                for null in nulls
            ]
        )
        for alternative in ALTERNATIVES
    }
    # Larger nulls are less likely to be rejected in favor of "greater"
    assert np.all(np.diff(p["greater"]) >= 0)
    assert np.all(np.diff(p["less"]) <= 0)
    assert p["greater"][0] < 0.01
    assert p["less"][-1] < 0.01
    assert_allclose(p["less"] + p["greater"], 1.0, rtol=0, atol=1e-12)
    two_sided = np.minimum(1.0, 2 * np.minimum(p["less"], p["greater"]))
    assert_allclose(p["two-sided"], two_sided, rtol=0, atol=1e-12)


def test_pvalues_scalar_statistic(bs_setup):
    bs = IIDBootstrap(bs_setup.y, seed=0)
    null = bs_setup.y.mean() + 0.02
    for i, method in enumerate(["percentile", "bca"]):
        p = bs.pvalues(np.mean, null=null, reps=199, method=method, reuse=i > 0)
        assert p.shape == (1,)
        expected = _expected_pvalues(bs, np.mean, method, null, "two-sided")
        assert_allclose(p, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("method", ["basic", "percentile", "bc", "bca"])
def test_pvalues_null_beyond_every_interval(bs_setup, method):
    bs = IIDBootstrap(bs_setup.y, seed=0)
    bs.conf_int(np.mean, reps=199)
    results, estimate = bs._results[:, 0], bs._base
    # The bounds are replications, reflected about the estimate by "basic"
    if method == "basic":
        low, high = 2 * estimate - results.max(), 2 * estimate - results.min()
    else:
        low, high = results.min(), results.max()
    for null, rejected, other in (
        (high + 0.01, "less", "greater"),
        (low - 0.01, "greater", "less"),
    ):
        p = {
            alternative: bs.pvalues(
                np.mean,
                null=null,
                alternative=alternative,
                reps=199,
                method=method,
                reuse=True,
            )[0]
            for alternative in ALTERNATIVES
        }
        assert p["two-sided"] == 0.0
        assert p[rejected] == 0.0
        assert p[other] == 1.0


@pytest.mark.parametrize("method", ["basic", "percentile", "bc"])
def test_pvalues_tied_replications(method):
    # The replications of the median of integers have many ties
    x = np.random.default_rng(0).integers(0, 10, size=101).astype(float)
    bs = IIDBootstrap(x, seed=0)
    bs.conf_int(np.median, reps=199)
    distinct = np.unique(bs._results[:, 0])
    assert distinct.shape[0] < 20
    # Tied values and values between two distinct replications
    nulls = np.concatenate([distinct, (distinct[1:] + distinct[:-1]) / 2])
    tested = 0
    for null in nulls:
        for alternative in ALTERNATIVES:
            p = bs.pvalues(
                np.median,
                null=null,
                alternative=alternative,
                reps=199,
                method=method,
                reuse=True,
            )[0]
            if not 1e-8 < p < 1 - 1e-8:
                continue
            tested += 1
            tail = ALTERNATIVE_TAILS[alternative]
            for delta, contains in ((-1e-9, False), (0.0, None), (1e-9, True)):
                ci = bs.conf_int(
                    np.median,
                    reps=199,
                    method=method,
                    size=1 - p + delta,
                    tail=tail,
                    reuse=True,
                )
                if contains is None:
                    # null is on a bound
                    assert np.min(np.abs(ci[:, 0] - null)) < 1e-10
                else:
                    assert bool(ci[0, 0] <= null <= ci[1, 0]) is contains
    assert tested > 10


def test_pvalues_proportion():
    # 10 of 50, where the reflected null 2 * 0.2 - 0.1 is not 15 / 50 in floats
    x = np.r_[np.ones(10), np.zeros(40)]
    bs = IIDBootstrap(x, seed=0)
    bs.conf_int(np.mean, reps=9999)
    greater = stats.binom.sf(14, 50, 0.2)
    less = stats.binom.cdf(15, 50, 0.2)
    expected = {"greater": greater, "less": less, "two-sided": 2 * greater}
    for alternative in ALTERNATIVES:
        p = bs.pvalues(
            np.mean, null=0.1, alternative=alternative, reps=9999, reuse=True
        )
        assert_allclose(p, expected[alternative], rtol=0, atol=0.01)


@pytest.mark.parametrize("method", ["basic", "percentile"])
def test_pvalues_difference_of_proportions(method):
    def diff(x, y):
        return x.mean() - y.mean()

    # Equal differences of counts have different rounding errors
    x = np.r_[np.ones(30), np.zeros(20)]
    y = np.r_[np.ones(25), np.zeros(25)]
    bs = IndependentSamplesBootstrap(x, y, seed=0)
    bs.conf_int(diff, reps=999)
    counts = np.rint(50 * bs._results[:, 0])
    if method == "basic":
        counts = 2 * 5 - counts
    # The null is a difference of 2 in 50
    expected = {"greater": np.mean(counts <= 2), "less": np.mean(counts >= 2)}
    for alternative, value in expected.items():
        p = bs.pvalues(
            diff,
            null=0.04,
            alternative=alternative,
            reps=999,
            method=method,
            reuse=True,
        )
        assert_allclose(p, value, rtol=0, atol=2 / 999)


def test_pvalues_norm_far_from_estimate(bs_setup):
    bs = IIDBootstrap(bs_setup.y, seed=0)
    bs.conf_int(np.mean, reps=199)
    estimate, std_err = bs._base, bs._results[:, 0].std()
    for distance in (10.0, 50.0):
        for sign, rejected, other in ((1, "less", "greater"), (-1, "greater", "less")):
            null = estimate + sign * distance * std_err
            p = {
                alternative: bs.pvalues(
                    np.mean,
                    null=null,
                    alternative=alternative,
                    reps=199,
                    method="norm",
                    reuse=True,
                )[0]
                for alternative in ALTERNATIVES
            }
            # The p-values are accurate to about 1e-16
            assert p["two-sided"] < 1e-15
            assert p[rejected] < 1e-15
            assert p[other] > 1 - 1e-15


class _CountingMean:
    """The mean of each column, counting the calls."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return x.mean(axis=0)


@pytest.mark.parametrize(
    "null",
    [
        None,
        "0.5",
        b"0",
        True,
        np.True_,
        [True, False],
        [0.5, True],
        [np.array(True), 1.0],
        (0.5, np.array([True])),
        np.array([True, False]),
        pd.Series([True, False]),
        1 + 0j,
        np.array([1 + 0j, 0.0]),
        [None, 0.0],
        ["0", "0"],
        [[0.0], [0.0, 0.0]],
        {"a": 0.0},
        object(),
        np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]"),
        np.timedelta64(1, "D"),
        np.array([1, 2], dtype="timedelta64[D]"),
    ],
)
def test_pvalues_null_type_checked_before_func(bs_setup, null):
    bs = IIDBootstrap(bs_setup.x, seed=0)
    func = _CountingMean()
    with pytest.raises(TypeError, match="null must be a finite real number"):
        bs.pvalues(func, null=null, reps=50)
    assert func.calls == 0


@pytest.mark.parametrize(
    "null",
    [
        np.nan,
        np.inf,
        -np.inf,
        10**400,
        [0.0, np.nan],
        np.array([0.0, np.inf]),
        [[0.0, 0.0]],
        np.zeros((2, 1)),
    ],
)
def test_pvalues_null_value_checked_before_func(bs_setup, null):
    bs = IIDBootstrap(bs_setup.x, seed=0)
    func = _CountingMean()
    with pytest.raises(ValueError, match="null must be a finite real number"):
        bs.pvalues(func, null=null, reps=50)
    assert func.calls == 0


@pytest.mark.parametrize(
    ("null", "received"),
    [
        (np.zeros(1), r"shape \(1,\) \(ndarray\)"),
        ([0.0, 0.0, 0.0], r"\[0.0, 0.0, 0.0\] \(list\)"),
        (pd.Series([0.0, 0.0, 0.0]), r"shape \(3,\) \(Series\)"),
    ],
)
def test_pvalues_null_length_checked_before_bootstrap(bs_setup, null, received):
    bs = IIDBootstrap(bs_setup.x, seed=0)
    func = _CountingMean()
    with pytest.raises(ValueError, match="2 values, one value per parameter; got "):
        bs.pvalues(func, null=null, reps=50)
    with pytest.raises(ValueError, match=received):
        bs.pvalues(func, null=null, reps=50)
    # Evaluated once on the original data for each call, and never bootstrapped
    assert func.calls == 2


@pytest.mark.parametrize(
    "null",
    [
        0,
        0.0,
        -0.0,
        np.float32(0.0),
        np.int64(0),
        np.uint8(0),
        np.array(0.0),
        [0, 0],
        (0.0, 0.0),
        np.array([0, 0]),
        np.array([0.0, 0.0], dtype=np.float32),
        pd.Series([0.0, 0.0]),
    ],
)
def test_pvalues_null_real_numbers(bs_setup, null):
    expected = IIDBootstrap(bs_setup.x, seed=0).pvalues(
        bs_setup.func, null=0.0, reps=50
    )
    p = IIDBootstrap(bs_setup.x, seed=0).pvalues(bs_setup.func, null=null, reps=50)
    assert_equal(p, expected)


def test_pvalues_null_vector_and_scalar_statistic(bs_setup):
    bs = IIDBootstrap(bs_setup.x, seed=0)
    p = bs.pvalues(bs_setup.func, null=[0.0, 0.1], reps=50)
    p0 = bs.pvalues(bs_setup.func, null=0.0, reps=50, reuse=True)
    p1 = bs.pvalues(bs_setup.func, null=0.1, reps=50, reuse=True)
    assert_equal(p, [p0[0], p1[1]])
    # A scalar statistic has one parameter, and a null with 1 value is accepted
    bs = IIDBootstrap(bs_setup.y, seed=0)
    p = bs.pvalues(np.mean, null=[0.0], reps=50)
    assert p.shape == (1,)
    assert_equal(p, bs.pvalues(np.mean, null=0.0, reps=50, reuse=True))


def test_pvalues_alternative_checked(bs_setup):
    bs = IIDBootstrap(bs_setup.x, seed=0)
    func = _CountingMean()
    with pytest.raises(ValueError, match="alternative must be one of"):
        bs.pvalues(func, alternative="dragon")
    with pytest.raises(TypeError, match="alternative must be one of"):
        bs.pvalues(func, alternative=1)
    assert func.calls == 0
    p = bs.pvalues(bs_setup.func, alternative="TWO-SIDED", reps=20)
    assert_equal(
        p, bs.pvalues(bs_setup.func, alternative="two-sided", reps=20, reuse=True)
    )


@pytest.mark.parametrize("acceleration", [0.4, -0.4])
def test_bca_interval_widens_past_acceleration_singularity(
    bs_setup, monkeypatch, acceleration
):
    # b + w / (1 - a w) jumps to the other tail where 1 - a w = 0. A jackknife
    # acceleration is at most 1/6 in absolute value, so this is reached only at a
    # very large size, unless the bias is large, so a larger acceleration is set.
    bs = IIDBootstrap(bs_setup.y, seed=0)
    monkeypatch.setattr(
        bs, "_bca_acceleration", lambda func, extra_kwargs: np.array([[acceleration]])
    )
    sizes = [0.5, 0.9, 0.95, 0.98, 0.99, 0.999, 1 - 1e-9]
    cis = np.array(
        [
            bs.conf_int(np.mean, reps=500, method="bca", size=size, reuse=i > 0)
            for i, size in enumerate(sizes)
        ]
    )[:, :, 0]
    assert np.all(np.diff(cis[:, 0]) <= 0)
    assert np.all(np.diff(cis[:, 1]) >= 0)
    results = bs._results[:, 0]
    if acceleration > 0:
        # 1 - a w = 0 at a size of about 0.987, beyond which the bound is extreme
        assert_equal(cis[-3:, 1], results.max())
    else:
        assert_equal(cis[-3:, 0], results.min())
    # The p-value of a null between the bound of the 50% interval and the
    # extreme replication is 1 - the smallest size that contains it
    side = 1 if acceleration > 0 else 0
    extreme = results.max() if acceleration > 0 else results.min()
    for null in np.linspace(cis[0, side], extreme, 6)[1:]:
        p = bs.pvalues(np.mean, null=null, reps=500, method="bca", reuse=True)[0]
        assert 1e-6 < p < 0.5
        for delta, contains in ((1e-9, True), (-1e-9, False)):
            ci = bs.conf_int(
                np.mean, reps=500, method="bca", size=1 - p + delta, reuse=True
            )
            assert bool(ci[0, 0] <= null <= ci[1, 0]) is contains


def test_reuse(bs_setup, seed):
    num_bootstrap = 100
    bs = IIDBootstrap(bs_setup.x, seed=seed)

    ci = bs.conf_int(bs_setup.func, reps=num_bootstrap)
    old_results = bs._results.copy()
    ci_reuse = bs.conf_int(bs_setup.func, reps=num_bootstrap, reuse=True)
    results = bs._results
    assert_equal(results, old_results)
    assert_equal(ci, ci_reuse)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", RuntimeWarning)
        warnings.simplefilter("always")
        bs.conf_int(bs_setup.func, tail="lower", reps=num_bootstrap // 2, reuse=True)
        assert_equal(len(w), 1)


def test_studentized(bs_setup, seed):
    num_bootstrap = 20
    bs = IIDBootstrap(bs_setup.x, seed=seed)

    def std_err_func(mu, y):
        errors = y - mu
        var = (errors**2.0).mean(axis=0)
        return np.sqrt(var / y.shape[0])

    ci = bs.conf_int(
        bs_setup.func,
        reps=num_bootstrap,
        method="studentized",
        std_err_func=std_err_func,
    )
    bs.reset()
    base = bs_setup.func(bs_setup.x)
    results = np.zeros((num_bootstrap, 2))
    stud_results = np.zeros((num_bootstrap, 2))
    count = 0
    for pos, _ in bs.bootstrap(reps=num_bootstrap):
        results[count] = bs_setup.func(*pos)
        std_err = std_err_func(results[count], *pos)
        stud_results[count] = (results[count] - base) / std_err
        count += 1

    assert_allclose(results, bs._results)
    assert_allclose(stud_results, bs._studentized_results)
    errors = results - results.mean(0)
    std_err = np.sqrt(np.mean(errors**2.0, axis=0))
    ci_direct = np.zeros((2, 2))
    for i in range(2):
        ci_direct[0, i] = base[i] - std_err[i] * np.percentile(stud_results[:, i], 97.5)
        ci_direct[1, i] = base[i] - std_err[i] * np.percentile(stud_results[:, i], 2.5)
    assert_allclose(ci, ci_direct)

    bs.reset()
    ci = bs.conf_int(
        bs_setup.func, reps=num_bootstrap, method="studentized", studentize_reps=50
    )

    bs.reset()
    base = bs_setup.func(bs_setup.x)
    results = np.zeros((num_bootstrap, 2))
    stud_results = np.zeros((num_bootstrap, 2))
    count = 0
    for pos, _ in bs.bootstrap(reps=num_bootstrap):
        results[count] = bs_setup.func(*pos)
        if isinstance(bs._generator, RandomState):
            seed = bs._generator.randint(2**31 - 1)
        else:
            seed = bs._generator.integers(2**31 - 1)
        inner_bs = IIDBootstrap(*pos, seed=seed)
        cov = inner_bs.cov(bs_setup.func, reps=50)
        std_err = np.sqrt(np.diag(cov))
        stud_results[count] = (results[count] - base) / std_err
        count += 1

    assert_allclose(results, bs._results)
    assert_allclose(stud_results, bs._studentized_results)
    errors = results - results.mean(0)
    std_err = np.sqrt(np.mean(errors**2.0, axis=0))

    ci_direct = np.zeros((2, 2))
    for i in range(2):
        ci_direct[0, i] = base[i] - std_err[i] * np.percentile(stud_results[:, i], 97.5)
        ci_direct[1, i] = base[i] - std_err[i] * np.percentile(stud_results[:, i], 2.5)
    assert_allclose(ci, ci_direct)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        bs.conf_int(
            bs_setup.func,
            reps=num_bootstrap,
            method="studentized",
            std_err_func=std_err_func,
            reuse=True,
        )
        assert_equal(len(w), 1)


def test_conf_int_bias_corrected(bs_setup):
    num_bootstrap = 20
    bs = IIDBootstrap(bs_setup.x)

    ci = bs.conf_int(bs_setup.func, reps=num_bootstrap, method="bc")
    bs.reset()
    ci_db = bs.conf_int(bs_setup.func, reps=num_bootstrap, method="debiased")
    assert_equal(ci, ci_db)
    base, results = bs._base, bs._results
    p = np.zeros(2)
    p[0] = np.mean(results[:, 0] < base[0])
    p[1] = np.mean(results[:, 1] < base[1])
    b = stats.norm.ppf(p)
    q = stats.norm.ppf(np.array([0.025, 0.975]))
    q = q[:, None]
    percentiles = 100 * stats.norm.cdf(2 * b + q)

    ci = np.zeros((2, 2))
    for i in range(2):
        ci[i] = np.percentile(results[:, i], list(percentiles[:, i]))
    ci = ci.T
    assert_allclose(ci_db, ci)


def test_conf_int_bca_scaler(bs_setup):
    num_bootstrap = 100
    bs = IIDBootstrap(bs_setup.y)

    ci = bs.conf_int(np.mean, reps=num_bootstrap, method="bca")
    msg = (
        "conf_int(method='bca') scalar input regression. Ensure "
        "output is at least 1D with numpy.atleast_1d()."
    )
    assert ci.shape == (2, 1), msg


def test_conf_int_parametric(bs_setup):
    def param_func(x, params=None, state=None):
        if state is not None:
            mu = params
            e = state.standard_normal(x.shape)
            return (mu + e).mean(0)
        else:
            return x.mean(0)

    def semi_func(x, params=None):
        if params is not None:
            mu = params
            e = x - mu
            return (mu + e).mean(0)
        else:
            return x.mean(0)

    reps = 100
    bs = IIDBootstrap(bs_setup.x)

    ci = bs.conf_int(func=param_func, reps=reps, sampling="parametric")
    assert len(ci) == 2
    assert np.all(ci[0] < ci[1])
    bs.reset()
    results = np.zeros((reps, 2))
    count = 0
    mu = bs_setup.x.mean(0)
    for pos, _ in bs.bootstrap(100):
        results[count] = param_func(*pos, params=mu, state=bs.generator)
        count += 1
    assert_equal(bs._results, results)

    bs.reset()
    ci = bs.conf_int(func=semi_func, reps=100, sampling="semi")
    assert len(ci) == 2
    assert np.all(ci[0] < ci[1])
    bs.reset()
    results = np.zeros((reps, 2))
    count = 0
    for pos, _ in bs.bootstrap(100):
        results[count] = semi_func(*pos, params=mu)
        count += 1
    assert_allclose(bs._results, results)

    with pytest.raises(ValueError, match=r"sampling must be one of 'nonparametric'"):
        bs.conf_int(func=semi_func, reps=100, sampling="other")


def test_extra_kwargs(bs_setup):
    extra_kwargs = {"axis": 0}
    bs = IIDBootstrap(bs_setup.x)
    num_bootstrap = 100

    bs.cov(bs_setup.func, reps=num_bootstrap, extra_kwargs=extra_kwargs)

    bs = IIDBootstrap(axis=bs_setup.x)
    with pytest.raises(
        ValueError,
        match=r"extra_kwargs must be a dict with str keys that are not names",
    ):
        bs.cov(bs_setup.func, reps=num_bootstrap, extra_kwargs=extra_kwargs)


def test_jackknife(bs_setup):
    x = bs_setup.x
    results = _loo_jackknife(bs_setup.func, len(x), (x,), {})

    direct_results = np.zeros_like(x)
    for i in range(len(x)):
        if i == 0:
            y = x[1:]
        elif i == (len(x) - 1):
            y = x[:-1]
        else:
            temp = list(x[:i])
            temp.extend(list(x[i + 1 :]))
            y = np.array(temp)
        direct_results[i] = bs_setup.func(y)
    assert_allclose(direct_results, results)

    x = bs_setup.x_df
    results_df = _loo_jackknife(bs_setup.func, len(x), (x,), {})
    assert_allclose(results, results_df)

    y = bs_setup.y
    results = _loo_jackknife(bs_setup.func, len(y), (y,), {})

    direct_results = np.zeros_like(y)
    for i in range(len(y)):
        if i == 0:
            z = y[1:]
        elif i == (len(y) - 1):
            z = y[:-1]
        else:
            temp = list(y[:i])
            temp.extend(list(y[i + 1 :]))
            z = np.array(temp)
        direct_results[i] = bs_setup.func(z)
    assert_allclose(direct_results, results)

    y = bs_setup.y_series
    results_series = _loo_jackknife(bs_setup.func, len(y), (y,), {})
    assert_allclose(results, results_series)


def test_bca(bs_setup):
    num_bootstrap = 20
    bs = IIDBootstrap(bs_setup.x, seed=23456)

    ci_direct = bs.conf_int(bs_setup.func, reps=num_bootstrap, method="bca")
    bs.reset()
    base, results = bs._base, bs._results
    p = np.zeros(2)
    p[0] = np.mean(results[:, 0] < base[0])
    p[1] = np.mean(results[:, 1] < base[1])
    b = stats.norm.ppf(p)
    b = b[:, None]
    q = stats.norm.ppf(np.array([0.025, 0.975]))

    bs_setup.func(bs_setup.x)
    nobs = bs_setup.x.shape[0]
    jk = _loo_jackknife(bs_setup.func, nobs, [bs_setup.x], {})
    u = jk.mean(0) - jk
    u2 = np.sum(u * u, 0)
    u3 = np.sum(u * u * u, 0)
    a = u3 / (6.0 * (u2**1.5))
    a = a[:, None]
    percentiles = 100 * stats.norm.cdf(b + (b + q) / (1 - a * (b + q)))

    ci = np.zeros((2, 2))
    for i in range(2):
        ci[i] = np.percentile(results[:, i], list(percentiles[i]))
    ci = ci.T
    assert_allclose(ci_direct, ci)

    bs = IIDBootstrap(y=bs_setup.x, seed=23456)
    ci_kwarg = bs.conf_int(bs_setup.func, reps=num_bootstrap, method="bca")
    assert_allclose(ci_kwarg, ci)

    bs = IIDBootstrap(y=bs_setup.x_df, seed=23456)
    ci_kwarg_pandas = bs.conf_int(bs_setup.func, reps=num_bootstrap, method="bca")
    assert_allclose(ci_kwarg_pandas, ci)


def test_pandas_integer_index(bs_setup):
    x = bs_setup.x
    x_int = bs_setup.x_df.copy()
    x_int.index = 10 + np.arange(x.shape[0])
    bs = IIDBootstrap(x, x_int, seed=23456)
    for pdata, _ in bs.bootstrap(10):
        assert_equal(pdata[0], np.asarray(pdata[1]))


def test_apply(bs_setup, seed):
    bs = IIDBootstrap(bs_setup.x, seed=seed)
    results = bs.apply(bs_setup.func, 1000)
    bs.reset(True)
    direct_results = []
    for pos, _ in bs.bootstrap(1000):
        direct_results.append(bs_setup.func(*pos))
    direct_results = np.array(direct_results)
    assert_equal(results, direct_results)


def test_apply_series(bs_setup, seed):
    bs = IIDBootstrap(bs_setup.y_series, seed=seed)
    results = bs.apply(bs_setup.func, 1000)
    bs.reset(True)
    direct_results = []
    for pos, _ in bs.bootstrap(1000):
        direct_results.append(bs_setup.func(*pos))
    direct_results = np.array(direct_results)
    direct_results = direct_results[:, None]
    assert_equal(results, direct_results)


def test_str(bs_setup, seed):
    bs = IIDBootstrap(bs_setup.y_series, seed=seed)
    expected = "IID Bootstrap(no. pos. inputs: 1, no. keyword inputs: 0)"
    assert_equal(str(bs), expected)
    expected = expected[:-1] + ", ID: " + hex(id(bs)) + ")"
    assert_equal(bs.__repr__(), expected)
    expected = (
        "<strong>IID Bootstrap</strong>("
        "<strong>no. pos. inputs</strong>: 1, "
        "<strong>no. keyword inputs</strong>: 0, "
        "<strong>ID</strong>: " + hex(id(bs)) + ")"
    )
    assert_equal(bs._repr_html_(), expected)

    bs = StationaryBootstrap(10, bs_setup.y_series, bs_setup.x_df, seed=seed)
    expected = (
        "Stationary Bootstrap(block size: 10, no. pos. "
        "inputs: 2, no. keyword inputs: 0)"
    )
    assert_equal(str(bs), expected)
    expected = expected[:-1] + ", ID: " + hex(id(bs)) + ")"
    assert_equal(bs.__repr__(), expected)

    bs = CircularBlockBootstrap(
        block_size=20, y=bs_setup.y_series, x=bs_setup.x_df, seed=seed
    )
    expected = (
        "Circular Block Bootstrap(block size: 20, no. pos. "
        "inputs: 0, no. keyword inputs: 2)"
    )
    assert_equal(str(bs), expected)
    expected = expected[:-1] + ", ID: " + hex(id(bs)) + ")"
    assert_equal(bs.__repr__(), expected)
    expected = (
        "<strong>Circular Block Bootstrap</strong>"
        "(<strong>block size</strong>: 20, "
        "<strong>no. pos. inputs</strong>: 0, "
        "<strong>no. keyword inputs</strong>: 2,"
        " <strong>ID</strong>: " + hex(id(bs)) + ")"
    )
    assert_equal(bs._repr_html_(), expected)

    bs = MovingBlockBootstrap(
        block_size=20, y=bs_setup.y_series, x=bs_setup.x_df, seed=seed
    )
    expected = (
        "Moving Block Bootstrap(block size: 20, no. pos. "
        "inputs: 0, no. keyword inputs: 2)"
    )
    assert_equal(str(bs), expected)
    expected = expected[:-1] + ", ID: " + hex(id(bs)) + ")"
    assert_equal(bs.__repr__(), expected)
    expected = (
        "<strong>Moving Block Bootstrap</strong>"
        "(<strong>block size</strong>: 20, "
        "<strong>no. pos. inputs</strong>: 0, "
        "<strong>no. keyword inputs</strong>: 2,"
        " <strong>ID</strong>: " + hex(id(bs)) + ")"
    )
    assert_equal(bs._repr_html_(), expected)


def test_uneven_sampling(bs_setup, seed):
    bs = MovingBlockBootstrap(
        block_size=31, y=bs_setup.y_series, x=bs_setup.x_df, seed=seed
    )
    for _, kw in bs.bootstrap(10):
        assert kw["y"].shape == bs_setup.y_series.shape
        assert kw["x"].shape == bs_setup.x_df.shape
    bs = CircularBlockBootstrap(
        block_size=31, y=bs_setup.y_series, x=bs_setup.x_df, seed=seed
    )
    for _, kw in bs.bootstrap(10):
        assert kw["y"].shape == bs_setup.y_series.shape
        assert kw["x"].shape == bs_setup.x_df.shape


def test_bca_against_bcajack():
    # import rpy2.rinterface as ri
    # import rpy2.robjects as robjects
    # import rpy2.robjects.numpy2ri
    # from rpy2.robjects.packages import importr
    # rpy2.robjects.numpy2ri.activate()
    # utils = importr('utils')
    # try:
    #     bcaboot = importr('bcaboot')
    # except Exception:
    #     utils.install_packages('bcaboot',
    #                            repos='https://cran.us.r-project.org')
    #     bcaboot = importr('bcaboot')

    rng_seed_obs = 42
    rs = np.random.RandomState(rng_seed_obs)
    observations = rs.multivariate_normal(mean=[8, 4], cov=np.identity(2), size=20)
    b = 2000
    rng_seed = 123
    rs = np.random.RandomState(rng_seed)
    arch_bs = IIDBootstrap(observations, seed=rs)
    confidence_interval_size = 0.90

    def func(x):
        sample = x.mean(axis=0)
        return sample[1] / sample[0]

    arch_ci = arch_bs.conf_int(
        func=func, reps=b, size=confidence_interval_size, method="bca"
    )

    # # callable from R
    # @ri.rternalize
    # def func_r(x):
    #     x = np.asarray(x)
    #     _mean = x.mean(axis=0)
    #     return float(_mean[1] / _mean[0])
    # output = bcaboot.bcajack(x=observations, B=float(B), func=func_r)
    a = arch_bs._bca_acceleration(func, None)
    b = arch_bs._bca_bias()
    # bca_lims = np.array(output[1])[:, 0]
    # # bca confidence intervals for: 0.025, 0.05, 0.1, 0.16, 0.5,
    #                                 0.84, 0.9, 0.95, 0.975
    # bcajack_ci_90 = [bca_lims[1], bca_lims[-2]]
    # bcajack should estimate similar "a" using jackknife on
    # the same observations
    assert_allclose(a, -0.0004068984)
    # bcajack returns b (or z0) = -0.03635412, but based on
    # different bootstrap samples
    assert_allclose(b, 0.04764396)
    # bcajack_ci_90 = [0.42696, 0.53188]
    arch_ci = list(arch_ci[:, -1])
    saved_arch_ci_90 = [0.42719805360154717, 0.5336561953393736]
    assert_allclose(arch_ci, saved_arch_ci_90)


def test_state():
    final = 0
    final_seed = 1
    final_state = 2
    bs = IIDBootstrap(np.arange(100), seed=23456)
    state = bs.state
    for data, _ in bs.bootstrap(10):
        final = data[0]
    bs.state = state
    for data, _ in bs.bootstrap(10):
        final_seed = data[0]
    bs.state = state
    for data, _ in bs.bootstrap(10):
        final_state = data[0]
    assert_equal(final, final_seed)
    assert_equal(final, final_state)


def test_reset():
    final = 0
    final_reset = 1
    bs = IIDBootstrap(np.arange(100))
    state = bs.state
    for data, _ in bs.bootstrap(10):
        final = data[0]
    bs.reset()
    state_reset = bs.state
    for data, _ in bs.bootstrap(10):
        final_reset = data[0]
    assert_equal(final, final_reset)
    assert_equal(state, state_reset)


def test_iid_unequal_equiv():
    rs = RandomState(0)
    x = rs.standard_normal(500)
    rs1 = RandomState(0)
    bs1 = IIDBootstrap(x, seed=rs1)

    rs2 = RandomState(0)
    bs2 = IndependentSamplesBootstrap(x, seed=rs2)

    v1 = bs1.var(np.mean)
    v2 = bs2.var(np.mean)
    assert_allclose(v1, v2)
    assert isinstance(bs2.index, tuple)
    assert isinstance(bs2.index[0], list)
    assert isinstance(bs2.index[0][0], np.ndarray)
    assert bs2.index[0][0].shape == x.shape


def test_unequal_bs():
    def mean_diff(*args):
        return args[0].mean() - args[1].mean()

    rs = RandomState(0)
    x = rs.standard_normal(800)
    y = rs.standard_normal(200)

    bs = IndependentSamplesBootstrap(x, y, seed=rs)
    variance = bs.var(mean_diff)
    assert variance > 0
    ci = bs.conf_int(mean_diff)
    assert ci[0] < ci[1]
    applied = bs.apply(mean_diff, 1000)
    assert len(applied) == 1000

    x = pd.Series(x)
    y = pd.Series(y)
    bs = IndependentSamplesBootstrap(x, y)
    variance = bs.var(mean_diff)
    assert variance > 0

    with pytest.raises(ValueError, match=r"BCa cannot be applied"):
        bs.conf_int(mean_diff, method="bca")


def test_unequal_bs_kwargs():
    def mean_diff(x, y):
        return x.mean() - y.mean()

    rs = RandomState(0)
    x = rs.standard_normal(800)
    y = rs.standard_normal(200)

    bs = IndependentSamplesBootstrap(x=x, y=y, seed=rs)
    variance = bs.var(mean_diff)
    assert variance > 0
    ci = bs.conf_int(mean_diff)
    assert ci[0] < ci[1]
    applied = bs.apply(mean_diff, 1000)

    x = pd.Series(x)
    y = pd.Series(y)
    bs = IndependentSamplesBootstrap(x=x, y=y, seed=rs)
    variance = bs.var(mean_diff)
    assert variance > 0

    assert len(applied) == 1000


def test_unequal_reset():
    def mean_diff(*args):
        return args[0].mean() - args[1].mean()

    rs = RandomState(0)
    x = rs.standard_normal(800)
    y = rs.standard_normal(200)
    orig_state = rs.get_state()
    bs = IndependentSamplesBootstrap(x, y, seed=rs)
    variance = bs.var(mean_diff)
    assert variance > 0
    bs.reset()
    state = bs.state
    assert_equal(state[1], orig_state[1])

    rs = RandomState(1234)
    bs = IndependentSamplesBootstrap(x, y, seed=rs)
    bs.seed = RandomState(1234)
    orig_state = bs.state
    bs.var(mean_diff)
    bs.reset(use_seed=True)
    state = bs.state
    assert_equal(state[1], orig_state[1])


def test_independent_samples_initial_index():
    x = np.arange(5, dtype=float)
    y = pd.Series(np.arange(3, dtype=float), index=["a", "b", "c"])
    z = np.arange(8, dtype=float).reshape(4, 2)
    w = pd.DataFrame({"c1": np.arange(2, dtype=float), "c2": [10.0, 20.0]})

    bs = IndependentSamplesBootstrap(x, y, z=z, w=w, seed=0)
    assert isinstance(bs.index, tuple)
    pos_indices, kw_indices = bs.index
    assert isinstance(pos_indices, list)
    assert isinstance(kw_indices, dict)
    assert len(pos_indices) == 2
    assert list(kw_indices.keys()) == ["z", "w"]
    assert_equal(pos_indices[0], np.arange(5, dtype=np.int64))
    assert_equal(pos_indices[1], np.arange(3, dtype=np.int64))
    assert_equal(kw_indices["z"], np.arange(4, dtype=np.int64))
    assert_equal(kw_indices["w"], np.arange(2, dtype=np.int64))
    assert pos_indices[0].dtype == np.int64
    assert kw_indices["z"].dtype == np.int64

    pos_data, kw_data = bs._resample()
    assert_equal(pos_data[0], x)
    assert_series_equal(pos_data[1], y)
    assert_equal(kw_data["z"], z)
    assert_frame_equal(kw_data["w"], w)

    bs.reset()
    reset_pos, reset_kw = bs.index
    assert_equal(reset_pos[0], pos_indices[0])
    assert_equal(reset_pos[1], pos_indices[1])
    assert_equal(reset_kw["z"], kw_indices["z"])
    assert_equal(reset_kw["w"], kw_indices["w"])

    bs_pos = IndependentSamplesBootstrap(x, z, seed=0)
    pos_only, kw_empty = bs_pos.index
    assert len(pos_only) == 2
    assert kw_empty == {}
    assert_equal(pos_only[0], np.arange(5, dtype=np.int64))
    assert_equal(pos_only[1], np.arange(4, dtype=np.int64))
    pos_data, kw_data = bs_pos._resample()
    assert_equal(pos_data[0], x)
    assert_equal(pos_data[1], z)
    assert kw_data == {}

    bs_kw = IndependentSamplesBootstrap(x=x, y=y, seed=0)
    pos_empty, kw_only = bs_kw.index
    assert pos_empty == []
    assert list(kw_only.keys()) == ["x", "y"]
    assert_equal(kw_only["x"], np.arange(5, dtype=np.int64))
    assert_equal(kw_only["y"], np.arange(3, dtype=np.int64))
    pos_data, kw_data = bs_kw._resample()
    assert pos_data == ()
    assert_equal(kw_data["x"], x)
    assert_series_equal(kw_data["y"], y)


def test_studentization_error():
    def f(x):
        return np.array([x.mean(), 3])

    x = RandomState(1234).standard_normal(100)
    bs = IIDBootstrap(x)
    with pytest.raises(StudentizationError):
        bs.conf_int(f, 100, method="studentized")


def test_list_input():
    # GH 315
    rs = RandomState(1234)
    vals = rs.standard_normal(25).tolist()
    with pytest.raises(TypeError, match=r"args\[0\] must be an instance of ndarray"):
        IIDBootstrap(vals)
    vals = rs.standard_normal(25).tolist()
    with pytest.raises(TypeError, match=r"data must be an instance of ndarray"):
        IIDBootstrap(data=vals)


def test_bca_extra_kwarg():
    # GH 366
    def f(a, b):
        return a.mean(0)

    x = RandomState(1234).standard_normal(1000)
    bs = IIDBootstrap(x)
    ci = bs.conf_int(f, extra_kwargs={"b": "anything"}, reps=100, method="bca")
    assert isinstance(ci, np.ndarray)
    assert ci.shape == (2, 1)


def test_bca_acceleration_multiple_statistics():
    rs = RandomState(0)
    x = rs.chisquare(3, size=(200, 2))
    x[:, 1] += 100.0

    def single(x):
        return np.array([x.mean()])

    def multiple(x):
        return x.mean(0)

    bs = IIDBootstrap(x, seed=0)
    a = bs._bca_acceleration(multiple, None)
    for i in range(2):
        bs_single = IIDBootstrap(x[:, i], seed=0)
        a_single = bs_single._bca_acceleration(single, None)
        assert_allclose(a[i], a_single[0])

    ci = IIDBootstrap(x, seed=0).conf_int(multiple, reps=500, method="bca")
    for i in range(2):
        ci_single = IIDBootstrap(x[:, i], seed=0).conf_int(
            single, reps=500, method="bca"
        )
        assert_allclose(ci[:, i], ci_single[:, 0])


def test_set_randomstate(bs_setup):
    rs = np.random.RandomState([12345])
    bs = IIDBootstrap(bs_setup.x, seed=rs)
    bs.generator = rs
    assert bs.generator is rs


def test_iid_args_kwargs(bs_setup):
    bs1 = IIDBootstrap(bs_setup.y, seed=0)
    bs2 = IIDBootstrap(y=bs_setup.y, seed=0)
    for a, b in zip(bs1.bootstrap(1), bs2.bootstrap(1), strict=False):
        assert np.all(a[0][0] == b[1]["y"])


def test_iid_semiparametric(bs_setup, seed):
    bs = IIDBootstrap(bs_setup.y, seed=seed)

    def func(y, axis=0, params=None):
        if params is not None:
            return (y - params).mean(axis=axis)
        return y.mean(axis=axis)

    ci = bs.conf_int(func, reps=10, sampling="semiparametric")
    assert ci.shape == (2, 1)


def test_bc_extremum_error():
    # GH 496

    def profile_function(scores):
        tau = np.linspace(-0.1, 1.0, 10)
        comparisons = np.expand_dims(scores.flatten(), axis=0) >= tau[:, np.newaxis]
        return np.mean(comparisons, axis=-1)

    val = np.array(
        [
            0.14333333,
            0.6576,
            0.35882353,
            0.48982389,
            0.35660377,
            0.7,
            -0.00457143,
            0.87817109,
            -0.01538462,
            0.54444444,
        ]
    )
    bs = IIDBootstrap(val, seed=np.random.RandomState(0))
    with pytest.raises(RuntimeError, match=r"Empirical probability used"):
        bs.conf_int(profile_function, 100, method="bc")


def test_invalid_random_state_generator():
    with pytest.raises(TypeError, match=r"seed must be None, a non-negative integer"):
        IIDBootstrap(np.empty(100), seed="123")


def test_generator(seed):
    bs = IIDBootstrap(np.empty(100), seed=seed)
    typ = RandomState if isinstance(seed, RandomState) else np.random.Generator
    assert isinstance(bs.generator, typ)
    gen_copy = copy.deepcopy(bs.generator)
    bs.generator = gen_copy
    with pytest.raises(
        TypeError, match=r"generator must be an instance of Generator or RandomState"
    ):
        bs.generator = 3
    assert isinstance(bs.generator, typ)
    assert bs.generator is gen_copy
    state = bs.state
    if isinstance(bs.generator, np.random.Generator):
        assert isinstance(state, dict)
    else:
        assert isinstance(state, tuple)
    bs.state = state
    if isinstance(bs.generator, np.random.Generator):
        assert isinstance(state, dict)
    else:
        assert isinstance(state, tuple)


@pytest.mark.parametrize(
    ("bootstrap", "args"),
    [
        (IIDBootstrap, ()),
        (IndependentSamplesBootstrap, ()),
        (StationaryBootstrap, (3,)),
    ],
)
@pytest.mark.parametrize("original", [np.random.default_rng, RandomState])
@pytest.mark.parametrize(
    "replacement",
    [
        np.random.default_rng,
        RandomState,
        lambda seed: np.random.Generator(np.random.Philox(seed)),
    ],
    ids=["pcg64", "randomstate", "philox"],
)
def test_reset_after_replacing_generator(bootstrap, args, original, replacement):
    x = np.arange(20)
    bs = bootstrap(*args, x, y=x + 100, seed=original(1))
    gen = replacement(2)
    # Capture the state at assignment, rather than the generator's seed state.
    gen.random(5)
    bs.generator = gen
    expected = bs.apply(lambda x, y: np.r_[x, y], reps=4)
    bs.reset()
    assert bs.generator is gen
    assert_equal(bs.pos_data[0], x)
    assert_equal(bs.kw_data["y"], x + 100)
    assert_equal(bs.apply(lambda x, y: np.r_[x, y], reps=4), expected)
    bs.reset()
    assert_equal(bs.apply(lambda x, y: np.r_[x, y], reps=4), expected)


def test_staionary_seed(bs_setup, seed):
    sb = StationaryBootstrap(10, bs_setup.y, seed=seed)
    for pos, _ in sb.bootstrap(10):
        assert pos[0].shape[0] == bs_setup.y.shape[0]


BLOCK_BOOTSTRAPS = [
    CircularBlockBootstrap,
    MovingBlockBootstrap,
    StationaryBootstrap,
    LocalBlockBootstrap,
]


def make_block(cls, block_size, *args, **kwargs):
    """A block bootstrap; the local block bootstrap also takes a locality."""
    if cls is LocalBlockBootstrap:
        return cls(block_size, 3, *args, **kwargs)
    return cls(block_size, *args, **kwargs)


@pytest.mark.parametrize("cls", BLOCK_BOOTSTRAPS)
def test_block_size_read_only(cls):
    bs = make_block(cls, 5, np.arange(100.0), seed=0)
    assert bs.block_size == 5
    with pytest.raises(AttributeError, match="block_size cannot be changed"):
        bs.block_size = 20
    assert bs.block_size == 5
    assert make_block(cls, 5, np.arange(100.0)).clone(np.arange(50.0)).block_size == 5


@pytest.mark.parametrize("cls", BLOCK_BOOTSTRAPS)
def test_block_size_clone(cls):
    bs = make_block(cls, 7, np.arange(100.0), seed=0)
    clone = bs.clone(np.arange(60.0), seed=1)
    assert isinstance(clone, cls)
    assert clone.block_size == 7
    assert clone.update_indices().shape == (60,)


def test_stationary_mean_block_length_is_block_size():
    # The mean length of the runs of consecutive indices is the block size
    x = np.arange(1000.0)
    rng_seed = 0
    for block_size in (2, 20):
        bs = StationaryBootstrap(block_size, x, seed=rng_seed)
        runs = []
        for _ in range(200):
            index = bs.update_indices()
            breaks = np.count_nonzero(np.diff(index) % x.shape[0] != 1)
            runs.append(index.shape[0] / (1 + breaks))
        # A new block can continue the previous one with probability 1/n
        assert_allclose(np.mean(runs), block_size, rtol=0.06)


@pytest.mark.parametrize("block_size", [6, 10])
def test_moving_block_update_indices_block_size_gt_nobs(block_size, seed):
    x = np.arange(5.0)
    bs = MovingBlockBootstrap(block_size, x, seed=seed)
    state = bs.state
    msg = rf"^block_size must be an integer in \[1, 5\]; got {block_size} \(int\)"
    with pytest.raises(ValueError, match=msg):
        bs.update_indices()
    if isinstance(state, dict):
        assert bs.state == state
    else:
        assert state[0] == bs.state[0]
        assert_equal(state[1], bs.state[1])
        assert state[2:] == bs.state[2:]


def test_block_bootstraps_update_indices_boundary(seed):
    x = np.arange(5.0)
    mbb = MovingBlockBootstrap(5, x, seed=seed)
    assert_equal(mbb.update_indices(), np.arange(5, dtype=np.int64))
    assert CircularBlockBootstrap(10, x, seed=seed).update_indices().shape == (5,)
    assert StationaryBootstrap(10, x, seed=seed).update_indices().shape == (5,)
