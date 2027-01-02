import itertools
import types
from typing import NamedTuple
import warnings

import numpy as np
from numpy.random import RandomState
from numpy.testing import (
    assert_allclose,
    assert_almost_equal,
    assert_array_equal,
    assert_equal,
)
import pandas as pd
import pytest
from scipy.special import binom, gamma, gammaln

from arch.data import sp500
from arch.univariate import ConstantMean, ZeroMean, arch_model
from arch.univariate.distribution import Normal, SkewStudent, StudentsT
import arch.univariate.recursions_python as recpy
from arch.univariate.volatility import (
    APARCH,
    ARCH,
    EGARCH,
    FIAPARCH,
    FIGARCH,
    GARCH,
    HARCH,
    ConstantVariance,
    EWMAVariance,
    FixedVariance,
    MIDASHyperbolic,
    RiskMetrics2006,
)
from arch.utility.exceptions import InitialValueWarning, ValueWarning

rec: types.ModuleType
try:
    from arch.univariate import recursions as rec
except ImportError:
    rec = recpy

pytestmark = pytest.mark.filterwarnings("ignore::arch.compat.numba.PerformanceWarning")

EPS_HALF = np.sqrt(np.finfo(float).eps)


class SetupInfo(NamedTuple):
    rng: RandomState
    t: int
    resids: np.ndarray
    resid_var: float
    sigma2: np.ndarray
    backcast: float


@pytest.fixture(scope="module")
def setup():
    rng = RandomState(1234)
    t = 1000
    resids = rng.standard_normal(t)
    return SetupInfo(
        rng=rng,
        t=t,
        resids=resids,
        resid_var=np.var(resids),
        sigma2=np.zeros_like(resids),
        backcast=1.0,
    )


@pytest.mark.parametrize("initial_value", [None, 1.0])
def test_garch(setup, initial_value):
    garch = GARCH()

    sv = garch.starting_values(setup.resids)
    assert_equal(sv.shape[0], garch.num_params)

    bounds = garch.bounds(setup.resids)
    v = np.mean(setup.resids**2.0)
    assert_allclose(bounds[0], (1.0e-8 * v, 10.0 * v))
    assert_equal(bounds[1], (0.0, 1.0))
    assert_equal(bounds[2], (0.0, 1.0))
    backcast = garch.backcast(setup.resids)
    w = 0.94 ** np.arange(75)
    assert_almost_equal(backcast, np.sum((setup.resids[:75] ** 2) * (w / w.sum())))
    var_bounds = garch.variance_bounds(setup.resids)
    parameters = np.array([0.1, 0.1, 0.8])
    garch.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    cond_var_direct = np.zeros_like(setup.sigma2)
    rec.garch_recursion(
        parameters,
        setup.resids**2.0,
        np.sign(setup.resids),
        cond_var_direct,
        1,
        0,
        1,
        setup.t,
        backcast,
        var_bounds,
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = garch.constraints()
    a_target = np.vstack((np.eye(3), np.array([[0, -1.0, -1.0]])))
    b_target = np.array([0.0, 0.0, 0.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)
    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = garch.simulate(
        parameters, setup.t, rng.simulate([]), initial_value=initial_value
    )
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 1.0
    sigma2 = np.zeros(setup.t + 500)
    data = np.zeros(setup.t + 500)
    for t in range(setup.t + 500):
        sigma2[t] = parameters[0]
        shock = initial_value if t == 0 else data[t - 1] ** 2.0
        sigma2[t] += parameters[1] * shock
        lagged_value = initial_value if t == 0 else sigma2[t - 1]
        sigma2[t] += parameters[2] * lagged_value
        data[t] = e[t] * np.sqrt(sigma2[t])
    data = data[500:]
    sigma2 = sigma2[500:]
    assert_almost_equal(data / sim_data[0], np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))

    names = garch.parameter_names()
    names_target = ["omega", "alpha[1]", "beta[1]"]
    assert_equal(names, names_target)

    assert isinstance(garch.__str__(), str)
    txt = garch.__repr__()
    assert str(hex(id(garch))) in txt

    assert_equal(garch.name, "GARCH")
    assert_equal(garch.num_params, 3)
    assert_equal(garch.power, 2.0)
    assert_equal(garch.p, 1)
    assert_equal(garch.o, 0)
    assert_equal(garch.q, 1)


def test_garch_starting_values_respect_stationarity_eps(setup):
    # Starting values must satisfy the stationarity constraint even when
    # stationarity_eps rules out the high-persistence grid values. On
    # persistent data the likelihood search prefers the 0.98 grid value,
    # so this fails without the grid filter.
    rng = Normal(seed=RandomState(1234))
    sim = GARCH(p=1, o=0, q=1).simulate(
        np.array([0.1, 0.05, 0.93]), 2000, rng.simulate([])
    )
    resids = np.asarray(sim[0])
    vol = GARCH(p=1, o=1, q=1, stationarity_eps=0.15)
    sv = vol.starting_values(resids)
    persistence = sv[1] + 0.5 * sv[2] + sv[3]
    assert persistence < 1.0 - 0.15
    a, b = vol.constraints()
    assert (a.dot(sv) - b >= 0).all()
    # Default eps=0.0 keeps the old grid: the highest persistence value
    # (0.98) is still available.
    vol_default = GARCH(p=1, o=1, q=1)
    sv_default = vol_default.starting_values(setup.resids)
    assert sv_default.shape[0] == vol_default.num_params


def test_garch_starting_values_fallback_for_large_stationarity_eps(setup):
    # When stationarity_eps is so large that no grid persistence value is
    # feasible, starting_values falls back to half the allowed persistence.
    # eps=0.6 leaves max persistence 0.4, below the smallest grid value
    # 0.5, so the fallback runs. o=0 keeps beta non-negative: every
    # candidate has persistence exactly 0.2, split between alpha and beta.
    vol = GARCH(p=1, o=0, q=1, stationarity_eps=0.6)
    sv = vol.starting_values(setup.resids)
    persistence = sv[1] + sv[2]
    assert persistence < 1.0 - 0.6
    a, b = vol.constraints()
    assert (a.dot(sv) - b >= 0).all()


def test_garch_power(setup):
    garch = GARCH(power=1.0)
    assert_equal(garch.num_params, 3)
    assert_equal(garch.name, "AVGARCH")
    assert_equal(garch.power, 1.0)

    sv = garch.starting_values(setup.resids)
    assert_equal(sv.shape[0], garch.num_params)

    bounds = garch.bounds(setup.resids)
    v = np.mean(np.abs(setup.resids))
    assert_allclose(bounds[0], (1.0e-8 * v, 10.0 * v))
    assert_equal(bounds[1], (0.0, 1.0))
    assert_equal(bounds[2], (0.0, 1.0))
    var_bounds = garch.variance_bounds(setup.resids)
    backcast = garch.backcast(setup.resids)
    w = 0.94 ** np.arange(75)
    assert_almost_equal(backcast, np.sum(np.abs(setup.resids[:75]) * (w / w.sum())))

    parameters = np.array([0.1, 0.1, 0.8])
    garch.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    cond_var_direct = np.zeros_like(setup.sigma2)
    rec.garch_recursion(
        parameters,
        np.abs(setup.resids),
        np.sign(setup.resids),
        cond_var_direct,
        1,
        0,
        1,
        setup.t,
        backcast,
        var_bounds,
    )
    cond_var_direct **= 2.0  # Square since recursion does not apply power
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = garch.constraints()
    a_target = np.vstack((np.eye(3), np.array([[0, -1.0, -1.0]])))
    b_target = np.array([0.0, 0.0, 0.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)
    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = garch.simulate(parameters, setup.t, rng.simulate([]))
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 1.0
    sigma = np.zeros(setup.t + 500)
    data = np.zeros(setup.t + 500)
    for t in range(setup.t + 500):
        sigma[t] = parameters[0]
        shock = initial_value if t == 0 else np.abs(data[t - 1])
        sigma[t] += parameters[1] * shock
        lagged_value = initial_value if t == 0 else sigma[t - 1]
        sigma[t] += parameters[2] * lagged_value
        data[t] = e[t] * sigma[t]
    data = data[500:]
    sigma2 = sigma[500:] ** 2.0
    assert_almost_equal(data - sim_data[0] + 1.0, np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))


@pytest.mark.parametrize("initial_value", [None, 1.0])
def test_arch(setup, initial_value):
    arch = ARCH()

    sv = arch.starting_values(setup.resids)
    assert_equal(sv.shape[0], arch.num_params)

    bounds = arch.bounds(setup.resids)
    v = np.mean(setup.resids**2.0)
    assert_allclose(bounds[0], (1.0e-8 * v, 10.0 * v))
    assert_equal(bounds[1], (0.0, 1.0))

    backcast = arch.backcast(setup.resids)
    w = 0.94 ** np.arange(75)
    assert_almost_equal(backcast, np.sum((setup.resids[:75] ** 2) * (w / w.sum())))

    parameters = np.array([0.5, 0.7])
    var_bounds = arch.variance_bounds(setup.resids)
    arch.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    cond_var_direct = np.zeros_like(setup.sigma2)
    rec.arch_recursion(
        parameters, setup.resids, cond_var_direct, 1, setup.t, backcast, var_bounds
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = arch.constraints()
    a_target = np.vstack((np.eye(2), np.array([[0, -1.0]])))
    b_target = np.array([0.0, 0.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)
    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = arch.simulate(
        parameters, setup.t, rng.simulate([]), initial_value=initial_value
    )
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 1.0
    sigma2 = np.zeros(setup.t + 500)
    data = np.zeros(setup.t + 500)
    for t in range(setup.t + 500):
        sigma2[t] = parameters[0]
        shock = initial_value if t == 0 else data[t - 1] ** 2.0
        sigma2[t] += parameters[1] * shock
        data[t] = e[t] * np.sqrt(sigma2[t])
    data = data[500:]
    sigma2 = sigma2[500:]
    assert_almost_equal(data - sim_data[0] + 1.0, np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))

    names = arch.parameter_names()
    names_target = ["omega", "alpha[1]"]
    assert_equal(names, names_target)

    assert_equal(arch.name, "ARCH")
    assert_equal(arch.num_params, 2)
    assert_equal(arch.p, 1)
    assert isinstance(arch.__str__(), str)
    txt = arch.__repr__()
    assert str(hex(id(arch))) in txt


def test_arch_harch(setup):
    arch = ARCH(p=1)
    harch = HARCH(lags=1)
    assert_equal(arch.num_params, harch.num_params)
    parameters = np.array([0.5, 0.5])

    backcast = arch.backcast(setup.resids)
    assert_allclose(backcast, harch.backcast(setup.resids), rtol=1e-12)
    sigma2_arch = np.zeros_like(setup.sigma2)
    sigma2_harch = np.zeros_like(setup.sigma2)
    var_bounds = arch.variance_bounds(setup.resids)
    arch.compute_variance(parameters, setup.resids, sigma2_arch, backcast, var_bounds)
    harch.compute_variance(parameters, setup.resids, sigma2_harch, backcast, var_bounds)
    assert_allclose(sigma2_arch, sigma2_harch)

    a, b = arch.constraints()
    ah, bh = harch.constraints()
    assert_equal(a, ah)
    assert_equal(b, bh)
    assert isinstance(arch.__str__(), str)
    txt = arch.__repr__()
    assert str(hex(id(arch))) in txt


@pytest.mark.parametrize("initial_value", [None, 1.0])
def test_harch(setup, initial_value):
    harch = HARCH(lags=[1, 5, 22])

    sv = harch.starting_values(setup.resids)
    assert_equal(sv.shape[0], harch.num_params)

    bounds = harch.bounds(setup.resids)
    assert_equal(bounds[0], (0.0, 10.0 * np.mean(setup.resids**2.0)))
    assert_equal(bounds[1], (0.0, 1.0))
    assert_equal(bounds[2], (0.0, 1.0))
    assert_equal(bounds[3], (0.0, 1.0))
    var_bounds = harch.variance_bounds(setup.resids)
    backcast = harch.backcast(setup.resids)
    w = 0.94 ** np.arange(75)
    assert_almost_equal(backcast, np.sum((setup.resids[:75] ** 2) * (w / w.sum())))

    parameters = np.array([0.1, 0.4, 0.3, 0.2])

    var_bounds = harch.variance_bounds(setup.resids)
    harch.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    cond_var_direct = np.zeros_like(setup.sigma2)
    lags = np.array([1, 5, 22], dtype=np.int32)
    rec.harch_recursion(
        parameters, setup.resids, cond_var_direct, lags, setup.t, backcast, var_bounds
    )

    names = harch.parameter_names()
    names_target = ["omega", "alpha[1]", "alpha[5]", "alpha[22]"]
    assert_equal(names, names_target)

    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = harch.constraints()
    a_target = np.vstack((np.eye(4), np.array([[0, -1.0, -1.0, -1.0]])))
    b_target = np.array([0.0, 0.0, 0.0, 0.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)
    # Own generator so the test does not depend on the state of the shared setup.rng
    seed = 20260923
    rng = Normal(seed=RandomState(seed))
    sim_data = harch.simulate(
        parameters, setup.t, rng.simulate([]), initial_value=initial_value
    )
    e = RandomState(seed).standard_normal(setup.t + 500)
    if initial_value is None:
        initial_value = parameters[0] / (1.0 - parameters[1:].sum())
    # HARCH.simulate sets the first 22 observations to the initial value
    max_lag = 22
    sigma2 = np.full(setup.t + 500, initial_value)
    data = np.full(setup.t + 500, np.sqrt(initial_value))
    for t in range(max_lag, setup.t + 500):
        shock1 = data[t - 1] ** 2.0
        shock5 = np.mean(data[t - 5 : t] ** 2.0)
        shock22 = np.mean(data[t - 22 : t] ** 2.0)
        sigma2[t] = (
            parameters[0]
            + parameters[1] * shock1
            + parameters[2] * shock5
            + parameters[3] * shock22
        )
        data[t] = e[t] * np.sqrt(sigma2[t])
    data = data[500:]
    sigma2 = sigma2[500:]
    assert_almost_equal(data - sim_data[0] + 1.0, np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))

    assert_equal(harch.name, "HARCH")
    assert_equal(harch.lags, [1, 5, 22])
    assert_equal(harch.num_params, 4)
    assert isinstance(harch.__str__(), str)
    txt = harch.__repr__()
    assert str(hex(id(harch))) in txt


def test_harch_simulate_vector_initial_value():
    harch = HARCH(lags=[1, 3])
    params = np.array([0.1, 0.2, 0.3])
    iv = np.array([1.0, 4.0, 9.0])
    _, sigma2 = harch.simulate(
        params,
        5,
        rng=np.zeros,
        burn=0,
        initial_value=iv,
    )
    assert_allclose(sigma2[:3], iv)
    expected_lag1 = iv[2]
    expected_lag3 = np.mean(iv)
    assert_allclose(
        sigma2[3], params[0] + params[1] * expected_lag1 + params[2] * expected_lag3
    )


@pytest.mark.parametrize("nobs", [1, 2, 5, 10, 21, 22])
def test_harch_forecast_short_sample(nobs):
    harch = HARCH(lags=[1, 5, 22])
    m = 22
    params = np.array([0.1, 0.2, 0.3, 0.2])
    resids = np.arange(1, nobs + 1, dtype=float)
    backcast = 1.5
    horizon = 4
    var_bounds = np.column_stack([np.zeros(nobs), np.full(nobs, 1e12)])

    const, arch, resids2 = harch._common_forecast_components(
        params, resids, backcast, horizon
    )
    expected_hist = np.full((nobs, m), backcast)
    for row in range(nobs):
        for i in range(m):
            offset = m - i - 1
            if row >= offset:
                expected_hist[row, i] = resids[row - offset] ** 2.0
    assert_allclose(resids2[:, :m], expected_hist)

    analytic = harch.forecast(
        params, resids, backcast, var_bounds, start=0, horizon=horizon
    )
    extended_resids = np.append(resids, 0.0)
    extended_bounds = np.column_stack([np.zeros(nobs + 1), np.full(nobs + 1, 1e12)])
    sigma2 = np.empty(nobs + 1)
    harch.compute_variance(params, extended_resids, sigma2, backcast, extended_bounds)
    assert_allclose(analytic.forecasts[:, 0], sigma2[1:])

    expected_fcast = np.empty((nobs, horizon))
    arch_rev = arch[::-1]
    state = expected_hist.copy()
    for step in range(horizon):
        nxt = const + state.dot(arch_rev)
        expected_fcast[:, step] = nxt
        state = np.column_stack([state[:, 1:], nxt])
    assert_allclose(analytic.forecasts, expected_fcast)

    rng = Normal(seed=RandomState(0)).simulate([])
    sim = harch.forecast(
        params,
        resids,
        backcast,
        var_bounds,
        start=0,
        horizon=horizon,
        method="simulation",
        simulations=5,
        rng=rng,
    )
    assert sim.forecast_paths is not None
    assert sim.forecast_paths.shape == (nobs, 5, horizon)
    assert_allclose(
        sim.forecast_paths[:, :, 0], np.tile(analytic.forecasts[:, :1], (1, 5))
    )


def test_harch_model_forecast_short_sample():
    resids = np.arange(1, 11, dtype=float)
    params = np.array([0.1, 0.2, 0.3, 0.2])
    mod = ZeroMean(resids, volatility=HARCH(lags=[1, 5, 22]), rescale=False)
    res = mod.fix(params)
    fcast = res.forecast(horizon=3, start=0, reindex=False)
    assert fcast.variance.shape == (10, 3)
    assert np.all(np.isfinite(fcast.variance.to_numpy()))


def test_constant_variance(setup):
    cv = ConstantVariance()

    sv = cv.starting_values(setup.resids)
    assert_equal(sv.shape[0], cv.num_params)

    bounds = cv.bounds(setup.resids)
    mean_square = np.mean(setup.resids**2.0)
    assert_almost_equal(bounds[0], (setup.resid_var / 100000.0, 10.0 * mean_square))

    backcast = cv.backcast(setup.resids)
    var_bounds = cv.variance_bounds(setup.resids)
    assert_almost_equal(setup.resid_var, backcast)

    parameters = np.array([setup.resid_var])

    cv.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    assert_allclose(np.ones_like(setup.sigma2) * setup.resid_var, setup.sigma2)

    a, b = cv.constraints()
    a_target = np.eye(1)
    b_target = np.array([0.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)

    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = cv.simulate(parameters, setup.t, rng.simulate([]))
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    sigma2 = np.zeros(setup.t + 500)
    sigma2[:] = parameters[0]
    data = np.zeros(setup.t + 500)
    data[:] = np.sqrt(sigma2) * e
    data = data[500:]
    sigma2 = sigma2[500:]

    names = cv.parameter_names()
    names_target = ["sigma2"]
    assert_equal(names, names_target)

    assert_almost_equal(data - sim_data[0] + 1.0, np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))

    assert_equal(cv.num_params, 1)
    assert_equal(cv.name, "Constant Variance")
    assert isinstance(cv.__str__(), str)
    txt = cv.__repr__()
    assert str(hex(id(cv))) in txt


def test_garch_no_symmetric(setup):
    garch = GARCH(p=0, o=1, q=1)

    sv = garch.starting_values(setup.resids)
    assert_equal(sv.shape[0], garch.num_params)

    bounds = garch.bounds(setup.resids)
    v = np.mean(setup.resids**2)
    assert_allclose(bounds[0], (1.0e-8 * v, 10.0 * v))
    assert_equal(bounds[1], (0.0, 2.0))
    assert_equal(bounds[2], (0.0, 1.0))
    var_bounds = garch.variance_bounds(setup.resids)
    backcast = garch.backcast(setup.resids)
    parameters = np.array([0.1, 0.1, 0.8])

    names = garch.parameter_names()
    names_target = ["omega", "gamma[1]", "beta[1]"]
    assert_equal(names, names_target)

    garch.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    cond_var_direct = np.zeros_like(setup.sigma2)
    rec.garch_recursion(
        parameters,
        setup.resids**2.0,
        np.sign(setup.resids),
        cond_var_direct,
        0,
        1,
        1,
        setup.t,
        backcast,
        var_bounds,
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = garch.constraints()
    a_target = np.vstack((np.eye(3), np.array([[0, -0.5, -1.0]])))
    b_target = np.array([0.0, 0.0, 0.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)
    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = garch.simulate(parameters, setup.t, rng.simulate([]))
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 1.0
    sigma2 = np.zeros(setup.t + 500)
    data = np.zeros(setup.t + 500)
    for t in range(setup.t + 500):
        sigma2[t] = parameters[0]
        shock = (
            0.5 * initial_value if t == 0 else data[t - 1] ** 2.0 * (data[t - 1] < 0)
        )
        sigma2[t] += parameters[1] * shock
        lagged_value = initial_value if t == 0 else sigma2[t - 1]
        sigma2[t] += parameters[2] * lagged_value
        data[t] = e[t] * np.sqrt(sigma2[t])
    data = data[500:]
    sigma2 = sigma2[500:]
    assert_almost_equal(data - sim_data[0] + 1.0, np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))

    assert_equal(garch.p, 0)
    assert_equal(garch.o, 1)
    assert_equal(garch.q, 1)
    assert_equal(garch.num_params, 3)
    assert_equal(garch.name, "GJR-GARCH")


def test_garch_no_lagged_vol(setup):
    garch = GARCH(p=1, o=1, q=0)
    sv = garch.starting_values(setup.resids)
    assert_equal(sv.shape[0], garch.num_params)

    bounds = garch.bounds(setup.resids)
    v = np.mean(setup.resids**2)
    assert_allclose(bounds[0], (1.0e-8 * v, 10.0 * v))
    assert_equal(bounds[1], (0.0, 1.0))
    assert_equal(bounds[2], (-1.0, 2.0))

    backcast = garch.backcast(setup.resids)
    parameters = np.array([0.5, 0.25, 0.5])
    var_bounds = garch.variance_bounds(setup.resids)

    garch.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    cond_var_direct = np.zeros_like(setup.sigma2)
    rec.garch_recursion(
        parameters,
        setup.resids**2.0,
        np.sign(setup.resids),
        cond_var_direct,
        1,
        1,
        0,
        setup.t,
        backcast,
        var_bounds,
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = garch.constraints()
    a_target = np.vstack((np.eye(3), np.array([[0, -1.0, -0.5]])))
    a_target[2, 1] = 1.0
    b_target = np.array([0.0, 0.0, 0.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)
    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = garch.simulate(parameters, setup.t, rng.simulate([]))
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 1.0
    sigma2 = np.zeros(setup.t + 500)
    data = np.zeros(setup.t + 500)
    for t in range(setup.t + 500):
        sigma2[t] = parameters[0]
        shock = initial_value if t == 0 else data[t - 1] ** 2.0
        sigma2[t] += parameters[1] * shock
        shock = (
            0.5 * initial_value if t == 0 else (data[t - 1] ** 2.0) * (data[t - 1] < 0)
        )
        sigma2[t] += parameters[2] * shock
        data[t] = e[t] * np.sqrt(sigma2[t])
    data = data[500:]
    sigma2 = sigma2[500:]
    assert_almost_equal(data - sim_data[0] + 1.0, np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))

    assert_equal(garch.p, 1)
    assert_equal(garch.o, 1)
    assert_equal(garch.q, 0)
    assert_equal(garch.num_params, 3)
    assert_equal(garch.name, "GJR-GARCH")


def test_arch_multiple_lags(setup):
    arch = ARCH(p=5)

    sv = arch.starting_values(setup.resids)
    assert_equal(sv.shape[0], arch.num_params)

    bounds = arch.bounds(setup.resids)
    v = np.mean(setup.resids**2)
    assert_allclose(bounds[0], (1.0e-8 * v, 10.0 * v))
    for i in range(1, 6):
        assert_equal(bounds[i], (0.0, 1.0))
    var_bounds = arch.variance_bounds(setup.resids)
    backcast = arch.backcast(setup.resids)
    parameters = np.array([0.25, 0.17, 0.16, 0.15, 0.14, 0.13])
    arch.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    cond_var_direct = np.zeros_like(setup.sigma2)
    rec.arch_recursion(
        parameters, setup.resids, cond_var_direct, 5, setup.t, backcast, var_bounds
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = arch.constraints()
    a_target = np.vstack((np.eye(6), np.array([[0, -1.0, -1.0, -1.0, -1.0, -1.0]])))
    b_target = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)
    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = arch.simulate(parameters, setup.t, rng.simulate([]))
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 1.0
    sigma2 = np.zeros(setup.t + 500)
    data = np.zeros(setup.t + 500)
    for t in range(setup.t + 500):
        sigma2[t] = parameters[0]
        for i in range(5):
            if t - i - 1 < 0:
                sigma2[t] += parameters[i + 1] * initial_value
            else:
                sigma2[t] += parameters[i + 1] * data[t - i - 1] ** 2.0
        data[t] = e[t] * np.sqrt(sigma2[t])
    data = data[500:]
    sigma2 = sigma2[500:]
    assert_almost_equal(data - sim_data[0] + 1.0, np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))

    names = arch.parameter_names()
    names_target = ["omega"]
    names_target.extend(["alpha[" + str(i + 1) + "]" for i in range(5)])
    assert_equal(names, names_target)

    assert_equal(arch.num_params, 6)
    assert_equal(arch.name, "ARCH")


def test_harch_scalar(setup):
    harch = HARCH(lags=2)
    assert_equal(harch.num_params, 3)
    assert_equal(harch.name, "HARCH")


def test_garch_many_lags(setup):
    garch = GARCH(p=1, o=2, q=3)
    assert_equal(garch.num_params, 7)
    assert_equal(garch.name, "GJR-GARCH")

    names = garch.parameter_names()
    names_target = [
        "omega",
        "alpha[1]",
        "gamma[1]",
        "gamma[2]",
        "beta[1]",
        "beta[2]",
        "beta[3]",
    ]
    assert_equal(names, names_target)


def test_errors(setup):
    with pytest.raises(ValueError, match=r"p must be an integer >= 0; got -1"):
        GARCH(p=-1)
    with pytest.raises(ValueError, match=r"o must be an integer >= 0; got -1"):
        GARCH(o=-1)
    with pytest.raises(ValueError, match=r"q must be an integer >= 0; got -1"):
        GARCH(q=-1)
    with pytest.raises(ValueError, match=r"p must be an integer >= 1 when o is 0"):
        GARCH(p=0, q=0)
    with pytest.raises(ValueError, match=r"power must be a finite float > 0; got -0.5"):
        GARCH(power=-0.5)
    with pytest.raises(ValueError, match=r"lam must be a finite float in \(0, 1\) or"):
        EWMAVariance(lam=-0.5)
    with pytest.raises(
        ValueError, match=r"tau0 must be a finite float greater than tau1 \(10\)"
    ):
        RiskMetrics2006(tau0=2, tau1=10)
    with pytest.raises(ValueError, match=r"tau1 must be a finite float > 0; got -10"):
        RiskMetrics2006(tau1=-10)
    with pytest.raises(
        ValueError,
        match=r"kmax must be such that tau1 \* rho \*\* \(kmax - 1\) <= tau0",
    ):
        RiskMetrics2006(tau0=10, tau1=8, rho=1.5)
    with pytest.raises(ValueError, match=r"kmax must be an integer >= 1; got 0"):
        RiskMetrics2006(kmax=0)
    with pytest.raises(ValueError, match=r"rho must be a finite float > 1; got 0.5"):
        RiskMetrics2006(rho=0.5)


def test_warnings_nonstationary(setup):
    garch = GARCH()
    parameters = np.array([0.1, 0.2, 0.8])
    studt = StudentsT()
    warnings.simplefilter("always", UserWarning)
    with pytest.warns(
        InitialValueWarning,
        match=r"Parameters are not consistent with a stationary model",
    ):
        garch.simulate(parameters, 1000, studt.simulate([4.0]))


def test_warnings_nonstationary_garch(setup):
    garch = GARCH()
    parameters = np.array([0.1, 0.2, 0.8])
    skewstud = SkewStudent()
    with pytest.warns(
        InitialValueWarning,
        match=r"Parameters are not consistent with a stationary model",
    ):
        garch.simulate(parameters, 1000, skewstud.simulate([4.0, 0.5]))


def test_warnings_nonstationary_harch(setup):
    studt = StudentsT()
    harch = HARCH(lags=[1, 5, 22])
    parameters = np.array([0.1, 0.2, 0.4, 0.5])
    with pytest.warns(
        InitialValueWarning,
        match=r"Parameters are not consistent with a stationary model",
    ):
        harch.simulate(parameters, 1000, studt.simulate([4.0]))


def test_model_names(setup):
    garch = GARCH(2, 0, 0)
    assert_equal(garch.name, "ARCH")
    garch = GARCH(2, 0, 2)
    assert_equal(garch.name, "GARCH")
    garch = GARCH(2, 2, 2)
    assert_equal(garch.name, "GJR-GARCH")
    garch = GARCH(1, 0, 0, power=1.0)
    assert_equal(garch.name, "AVARCH")
    garch = GARCH(1, 0, 1, power=1.0)
    assert_equal(garch.name, "AVGARCH")
    garch = GARCH(1, 1, 1, power=1.0)
    assert_equal(garch.name, "TARCH/ZARCH")
    garch = GARCH(3, 0, 0, power=1.5)
    assert_equal(garch.name, "Power ARCH (power: 1.5)")
    assert "Power" in garch.__str__()
    garch = GARCH(1, 2, 1, power=1.5)
    assert_equal(garch.name, "Asym. Power GARCH (power: 1.5)")
    garch = GARCH(2, 0, 2, power=1.5)
    assert_equal(garch.name, "Power GARCH (power: 1.5)")


def test_ewma(setup):
    ewma = EWMAVariance()

    sv = ewma.starting_values(setup.resids)
    assert_equal(sv.shape[0], ewma.num_params)

    bounds = ewma.bounds(setup.resids)
    assert_equal(len(bounds), 0)
    var_bounds = ewma.variance_bounds(setup.resids)
    backcast = ewma.backcast(setup.resids)
    parameters = np.array([])

    names = ewma.parameter_names()
    names_target = []
    assert_equal(names, names_target)

    ewma.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    cond_var_direct = np.zeros_like(setup.sigma2)
    parameters = np.array([0.0, 0.06, 0.94])
    rec.garch_recursion(
        parameters,
        setup.resids**2.0,
        np.sign(setup.resids),
        cond_var_direct,
        1,
        0,
        1,
        setup.t,
        backcast,
        var_bounds,
    )

    assert_allclose(setup.sigma2 / cond_var_direct, np.ones_like(setup.sigma2))

    a, b = ewma.constraints()
    a_target = np.empty((0, 0))
    b_target = np.empty((0,))
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)
    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = ewma.simulate(np.array([]), setup.t, rng.simulate([]))
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 1.0

    sigma2 = np.zeros(setup.t + 500)
    data = np.zeros(setup.t + 500)
    sigma2[0] = initial_value
    data[0] = e[0] * np.sqrt(initial_value)
    for t in range(1, setup.t + 500):
        sigma2[t] = 0.94 * sigma2[t - 1] + 0.06 * data[t - 1] ** 2.0
        data[t] = e[t] * np.sqrt(sigma2[t])

    data = data[500:]
    sigma2 = sigma2[500:]
    assert_almost_equal(data - sim_data[0] + 1.0, np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))

    assert_equal(ewma.num_params, 0)
    assert_equal(ewma.name, "EWMA/RiskMetrics")
    assert isinstance(ewma.__str__(), str)
    txt = ewma.__repr__()
    assert str(hex(id(ewma))) in txt


@pytest.mark.parametrize("initial_value", [None, 1.0])
def test_ewma_estimated(setup, initial_value):
    ewma = EWMAVariance(lam=None)

    sv = ewma.starting_values(setup.resids)
    assert sv == 0.94
    assert sv.shape[0] == ewma.num_params

    bounds = ewma.bounds(setup.resids)
    assert len(bounds) == 1
    assert bounds == [(0, 1)]

    ewma.variance_bounds(setup.resids)

    backcast = ewma.backcast(setup.resids)
    w = 0.94 ** np.arange(75)
    assert_almost_equal(backcast, np.sum((setup.resids[:75] ** 2) * (w / w.sum())))

    parameters = np.array([0.9234])

    var_bounds = ewma.variance_bounds(setup.resids)
    ewma.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    cond_var_direct = np.zeros_like(setup.sigma2)
    cond_var_direct[0] = backcast
    parameters = np.array([0, 1 - parameters[0], parameters[0]])
    rec.garch_recursion(
        parameters,
        setup.resids**2.0,
        np.sign(setup.resids),
        cond_var_direct,
        1,
        0,
        1,
        setup.t,
        backcast,
        var_bounds,
    )
    assert_allclose(setup.sigma2, cond_var_direct)
    assert_allclose(setup.sigma2 / cond_var_direct, np.ones_like(setup.sigma2))

    names = ewma.parameter_names()
    names_target = ["lam"]
    assert_equal(names, names_target)

    a, b = ewma.constraints()
    a_target = np.ones((1, 1))
    b_target = np.zeros((1,))
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)

    assert_equal(ewma.num_params, 1)
    assert_equal(ewma.name, "EWMA/RiskMetrics")
    assert isinstance(ewma.__str__(), str)
    txt = ewma.__repr__()
    assert str(hex(id(ewma))) in txt

    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    lam = parameters[-1]
    sim_data = ewma.simulate(
        [lam], setup.t, rng.simulate([]), initial_value=initial_value
    )
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 1.0

    sigma2 = np.zeros(setup.t + 500)
    data = np.zeros(setup.t + 500)
    sigma2[0] = initial_value
    data[0] = e[0] * np.sqrt(initial_value)
    for t in range(1, setup.t + 500):
        sigma2[t] = lam * sigma2[t - 1] + (1 - lam) * data[t - 1] ** 2.0
        data[t] = e[t] * np.sqrt(sigma2[t])

    data = data[500:]
    sigma2 = sigma2[500:]
    assert_almost_equal(data - sim_data[0] + 1.0, np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))


@pytest.mark.parametrize("initial_value", [None, 1.0])
def test_riskmetrics(setup, initial_value):
    rm06 = RiskMetrics2006()

    sv = rm06.starting_values(setup.resids)
    assert_equal(sv.shape[0], rm06.num_params)

    bounds = rm06.bounds(setup.resids)
    assert_equal(len(bounds), 0)
    var_bounds = rm06.variance_bounds(setup.resids)
    backcast = rm06.backcast(setup.resids)
    assert_equal(backcast.shape[0], 14)
    parameters = np.array([])

    names = rm06.parameter_names()
    names_target = []
    assert_equal(names, names_target)

    # TODO: Test variance fit by RM06
    rm06.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)

    a, b = rm06.constraints()
    a_target = np.empty((0, 0))
    b_target = np.empty((0,))
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)

    # TODO: Test RM06 Simulation
    state = setup.rng.get_state()
    assert isinstance(state, tuple)
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = rm06.simulate(
        parameters, setup.t, rng.simulate([]), initial_value=initial_value
    )
    assert isinstance(sim_data, tuple)
    assert len(sim_data) == 2
    assert isinstance(sim_data[0], np.ndarray)
    assert isinstance(sim_data[1], np.ndarray)

    assert_equal(rm06.num_params, 0)
    assert_equal(rm06.name, "RiskMetrics2006")


@pytest.mark.parametrize("burn", [0, 2])
@pytest.mark.parametrize("lam", [0.94, None])
def test_ewma_simulate_matches_garch(lam, burn):
    shocks = np.array([-2.5, 0.5, 1.0, -1.0, 0.3, 1.7, -0.2])
    nobs = shocks.shape[0] - burn
    initial_value = 0.01**2
    ewma = EWMAVariance(lam=lam)
    parameters = [] if lam is not None else [0.94]
    data, sigma2 = ewma.simulate(
        parameters,
        nobs,
        lambda n: shocks[:n].copy(),
        burn=burn,
        initial_value=initial_value,
    )
    garch_data, garch_sigma2 = GARCH().simulate(
        [0.0, 0.06, 0.94],
        nobs,
        lambda n: shocks[:n].copy(),
        burn=burn,
        initial_value=initial_value,
    )
    assert_allclose(data, garch_data)
    assert_allclose(sigma2, garch_sigma2)


@pytest.mark.parametrize("burn", [0, 2])
def test_riskmetrics_simulate(burn):
    shocks = np.array([-2.5, 0.5, 1.0, -1.0, 0.3, 1.7, -0.2])
    nobs = shocks.shape[0] - burn
    initial_value = 0.01**2
    rm06 = RiskMetrics2006(tau0=1560, tau1=4, kmax=14, rho=np.sqrt(2))
    data, sigma2 = rm06.simulate(
        [], nobs, lambda n: shocks[:n].copy(), burn=burn, initial_value=initial_value
    )

    taus = 4 * np.sqrt(2) ** np.arange(14)
    w = 1 - np.log(taus) / np.log(1560)
    w = w / w.sum()
    mus = np.exp(-1.0 / taus)
    component_sigma2 = np.full(14, initial_value)
    expected_sigma2 = np.zeros_like(shocks)
    expected_data = np.zeros_like(shocks)
    for t in range(shocks.shape[0]):
        if t > 0:
            component_sigma2 = (
                mus * component_sigma2 + (1 - mus) * expected_data[t - 1] ** 2.0
            )
        expected_sigma2[t] = w @ component_sigma2
        expected_data[t] = np.sqrt(expected_sigma2[t]) * shocks[t]

    assert_allclose(data, expected_data[burn:])
    assert_allclose(sigma2, expected_sigma2[burn:])


@pytest.mark.parametrize("nobs", [2, 5, 12, 13, 50])
def test_riskmetrics_backcast_short_sample(nobs):
    rng = np.random.default_rng(nobs)
    resids = rng.standard_normal(nobs)
    rm06 = RiskMetrics2006()
    backcast = rm06.backcast(resids)
    assert backcast.shape[0] == rm06.kmax
    assert np.all(np.isfinite(backcast))

    taus = rm06.tau1 * rm06.rho ** np.arange(rm06.kmax)
    expected = np.empty(rm06.kmax)
    for k, mu in enumerate(np.exp(-1.0 / taus)):
        end = min(max(int(np.floor(np.log(0.01) / np.log(mu))), k), nobs)
        w = mu ** np.arange(end)
        expected[k] = w @ resids[:end] ** 2 / w.sum()
    assert_allclose(backcast, expected)

    mod = ConstantMean(resids, volatility=rm06)
    res = mod.fit(disp=False)
    assert np.all(np.isfinite(res.conditional_volatility))


@pytest.mark.parametrize("scale", [1e-4, 1e-2, 1.0, 1e2, 1e4])
@pytest.mark.parametrize("q", [0, 1, 2])
def test_egarch_omega_bounds(setup, scale, q):
    resids = scale * setup.resids / np.sqrt(np.mean(setup.resids**2))
    egarch = EGARCH(p=1, o=1, q=q)
    lower, upper = egarch.bounds(resids)[0]
    const = np.log(10000.0)
    lnv = 2 * np.log(scale)
    if q == 0:
        # omega is the mean of the log variance
        assert_allclose((lower, upper), (lnv - const, lnv + const), atol=1e-10)
        return
    expected = min(lnv - const, 0.0), max(lnv + const, 0.0)
    assert_allclose((lower, upper), expected, atol=1e-10)
    for persistence in (0.0, 0.5, 0.9, 0.99, 1.0):
        assert lower <= (1 - persistence) * lnv <= upper
    assert lower <= egarch.starting_values(resids)[0] <= upper


@pytest.mark.parametrize(
    ("scale", "distribution"),
    [(0.01, "normal"), (300, "normal"), (300, "t")],
    ids=["decimal", "large", "large-t"],
)
def test_egarch_fit_scale(scale, distribution):
    # Rescaling the data only changes mu and omega
    returns = 100 * sp500.load()["Adj Close"].pct_change().dropna()
    returns = returns["2012":"2017"]

    def fit(y):
        mod = arch_model(
            y, vol="EGARCH", p=1, o=1, q=1, dist=distribution, rescale=False
        )
        return mod.fit(disp="off")

    base = fit(returns)
    res = fit(scale * returns)
    expected = base.params.copy()
    expected["mu"] *= scale
    expected["omega"] += (1 - expected["beta[1]"]) * 2 * np.log(scale)
    assert_allclose(res.params, expected, rtol=1e-2)
    llf = res.loglikelihood + returns.shape[0] * np.log(scale)
    assert_allclose(llf, base.loglikelihood, atol=1e-2)


def test_egarch_negative_beta(setup):
    # The betas of a stationary model with q > 1 can be negative
    vol = EGARCH(p=1, o=1, q=2)
    assert_equal(vol.bounds(setup.resids)[3:], [(-2.0, 2.0)] * 2)

    params = np.array([0.01, 0.15, -0.1, 1.6, -0.62])
    mod = ZeroMean(volatility=vol, distribution=Normal(seed=RandomState(0)))
    data = mod.simulate(params, 4000)["data"]
    mod = ZeroMean(data, volatility=EGARCH(p=1, o=1, q=2))
    assert mod.volatility.starting_values(data)[-1] < 0
    res = mod.fit(disp="off")
    assert res.convergence_flag == 0
    assert res.loglikelihood >= mod.fix(params).loglikelihood
    assert_allclose(res.params, params, atol=0.05)


@pytest.mark.parametrize("initial_value", [None, 2.0])
def test_egarch(setup, initial_value):
    egarch = EGARCH(p=1, o=1, q=1)

    sv = egarch.starting_values(setup.resids)
    assert_equal(sv.shape[0], egarch.num_params)

    bounds = egarch.bounds(setup.resids)
    assert_equal(len(bounds), egarch.num_params)
    const = np.log(10000.0)
    lnv = np.log(np.mean(setup.resids**2.0))
    assert_allclose(bounds[0], (lnv - const, lnv + const), rtol=1e-12)
    assert_equal(bounds[1], (-np.inf, np.inf))
    assert_equal(bounds[2], (-np.inf, np.inf))
    assert_equal(bounds[3], (0.0, 1.0))
    backcast = egarch.backcast(setup.resids)

    w = 0.94 ** np.arange(75)
    backcast_test = np.sum((setup.resids[:75] ** 2) * (w / w.sum()))
    assert_almost_equal(backcast, np.log(backcast_test))

    var_bounds = egarch.variance_bounds(setup.resids)
    parameters = np.array([0.1, 0.1, -0.1, 0.95])
    egarch.compute_variance(
        parameters, setup.resids, setup.sigma2, backcast, var_bounds
    )
    cond_var_direct = np.zeros_like(setup.sigma2)
    lnsigma2 = np.empty(setup.t)
    std_resids = np.empty(setup.t)
    abs_std_resids = np.empty(setup.t)
    rec.egarch_recursion(
        parameters,
        setup.resids,
        cond_var_direct,
        1,
        1,
        1,
        setup.t,
        backcast,
        var_bounds,
        lnsigma2,
        std_resids,
        abs_std_resids,
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = egarch.constraints()
    a_target = np.vstack(np.array([[0, 0, 0, -1.0]]))
    b_target = np.array([-1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)

    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = egarch.simulate(
        parameters, setup.t, rng.simulate([]), initial_value=initial_value
    )
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 0.1 / (1 - 0.95)
    lnsigma2 = np.zeros(setup.t + 500)
    lnsigma2[0] = initial_value
    sigma2 = np.zeros(setup.t + 500)
    sigma2[0] = np.exp(lnsigma2[0])
    data = np.zeros(setup.t + 500)
    data[0] = np.sqrt(sigma2[0]) * e[0]
    norm_const = np.sqrt(2 / np.pi)
    for t in range(1, setup.t + 500):
        lnsigma2[t] = parameters[0]
        lnsigma2[t] += parameters[1] * (np.abs(e[t - 1]) - norm_const)
        lnsigma2[t] += parameters[2] * e[t - 1]
        lnsigma2[t] += parameters[3] * lnsigma2[t - 1]

    sigma2 = np.exp(lnsigma2)
    data = e * np.sqrt(sigma2)

    data = data[500:]
    sigma2 = sigma2[500:]

    assert_almost_equal(data - sim_data[0] + 1.0, np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))

    names = egarch.parameter_names()
    names_target = ["omega", "alpha[1]", "gamma[1]", "beta[1]"]
    assert_equal(names, names_target)
    assert_equal(egarch.name, "EGARCH")
    assert_equal(egarch.num_params, 4)

    assert_equal(egarch.p, 1)
    assert_equal(egarch.o, 1)
    assert_equal(egarch.q, 1)
    assert isinstance(egarch.__str__(), str)
    txt = egarch.__repr__()
    assert str(hex(id(egarch))) in txt

    with pytest.raises(ValueError, match=r"p must be an integer >= 1 when o is 0"):
        EGARCH(p=0, o=0, q=1)
    with pytest.raises(ValueError, match=r"q must be an integer >= 0; got -1"):
        EGARCH(p=1, o=1, q=-1)
    # beta > 1 is explosive, so the exponential of the log-variance overflows
    parameters = np.array([0.1, 0.1, -0.1, 1.05])
    with (
        pytest.warns(InitialValueWarning, match=r"Parameters are not consistent with"),
        np.errstate(over="ignore"),
    ):
        egarch.simulate(parameters, setup.t, rng.simulate([]))


def test_egarch_100(setup):
    egarch = EGARCH(p=1, o=0, q=0)

    sv = egarch.starting_values(setup.resids)
    assert_equal(sv.shape[0], egarch.num_params)

    backcast = egarch.backcast(setup.resids)
    w = 0.94 ** np.arange(75)
    backcast_test = np.sum((setup.resids[:75] ** 2) * (w / w.sum()))
    assert_almost_equal(backcast, np.log(backcast_test))

    var_bounds = egarch.variance_bounds(setup.resids)
    parameters = np.array([0.1, 0.4])
    egarch.compute_variance(
        parameters, setup.resids, setup.sigma2, backcast, var_bounds
    )
    cond_var_direct = np.zeros_like(setup.sigma2)
    lnsigma2 = np.empty(setup.t)
    std_resids = np.empty(setup.t)
    abs_std_resids = np.empty(setup.t)
    rec.egarch_recursion(
        parameters,
        setup.resids,
        cond_var_direct,
        1,
        0,
        0,
        setup.t,
        backcast,
        var_bounds,
        lnsigma2,
        std_resids,
        abs_std_resids,
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = egarch.simulate(parameters, setup.t, rng.simulate([]))
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 0.1 / (1 - 0.95)
    lnsigma2 = np.zeros(setup.t + 500)
    lnsigma2[0] = initial_value
    sigma2 = np.zeros(setup.t + 500)
    sigma2[0] = np.exp(lnsigma2[0])
    data = np.zeros(setup.t + 500)
    data[0] = np.sqrt(sigma2[0]) * e[0]
    norm_const = np.sqrt(2 / np.pi)
    for t in range(1, setup.t + 500):
        lnsigma2[t] = parameters[0]
        lnsigma2[t] += parameters[1] * (np.abs(e[t - 1]) - norm_const)

    sigma2 = np.exp(lnsigma2)
    data = e * np.sqrt(sigma2)

    data = data[500:]
    sigma2 = sigma2[500:]

    assert_almost_equal(data - sim_data[0] + 1.0, np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))


def test_fixed_variance(setup):
    variance = np.arange(1000.0) + 1.0
    fv = FixedVariance(variance)
    fv.start, fv.stop = 0, 1000
    parameters = np.array([2.0])
    resids = setup.resids
    sigma2 = np.empty_like(resids)
    backcast = fv.backcast(resids)
    var_bounds = fv.variance_bounds(resids, 2.0)
    fv.compute_variance(parameters, resids, sigma2, backcast, var_bounds)
    sv = fv.starting_values(resids)
    cons = fv.constraints()
    bounds = fv.bounds(resids)
    assert_allclose(sigma2, 2.0 * variance)
    assert_allclose(sv, (resids / np.sqrt(variance)).var())
    assert var_bounds.shape == (resids.shape[0], 2)
    assert fv.num_params == 1
    assert fv.parameter_names() == ["scale"]
    assert fv.name == "Fixed Variance"
    assert_equal(cons[0], np.ones((1, 1)))
    assert_equal(cons[1], np.zeros(1))
    assert_equal(bounds[0][0], sv[0] / 100000.0)

    sigma2 = np.empty(500)
    fv.start = 250
    fv.stop = 750
    fv.compute_variance(parameters, resids[250:750], sigma2, backcast, var_bounds)
    assert_allclose(sigma2, 2.0 * variance[250:750])

    fv = FixedVariance(variance, unit_scale=True)
    fv.start, fv.stop = 0, 1000
    sigma2 = np.empty_like(resids)
    parameters = np.empty(0)
    fv.compute_variance(parameters, resids, sigma2, backcast, var_bounds)
    sv = fv.starting_values(resids)
    cons = fv.constraints()
    bounds = fv.bounds(resids)

    assert_allclose(sigma2, variance)
    assert_allclose(sv, np.empty(0))
    assert fv.num_params == 0
    assert fv.parameter_names() == []
    assert fv.name == "Fixed Variance (Unit Scale)"
    assert_equal(cons[0], np.empty((0, 0)))
    assert_equal(cons[1], np.empty(0))
    assert bounds == []
    rng = Normal()
    with pytest.raises(NotImplementedError):
        fv.simulate(parameters, 1000, rng.simulate([]))

    fv = FixedVariance(variance, unit_scale=True)
    fv.start, fv.stop = 123, 731
    sigma2 = np.empty_like(resids)
    parameters = np.empty(0)
    assert fv.start == 123
    assert fv.stop == 731
    with pytest.raises(ValueError, match=r"start and stop do not"):
        fv.compute_variance(parameters, resids, sigma2, backcast, var_bounds)


@pytest.mark.parametrize("initial_value", [None, 1.0])
def test_midas_symmetric(setup, initial_value):
    midas = MIDASHyperbolic()

    sv = midas.starting_values(setup.resids)
    assert_equal(sv.shape[0], midas.num_params)

    bounds = midas.bounds(setup.resids)
    assert_equal(bounds[0], (0.0, 10.0 * np.mean(setup.resids**2.0)))
    assert_equal(bounds[1], (0.0, 1.0))
    assert_equal(bounds[2], (0.0, 1.0))
    backcast = midas.backcast(setup.resids)
    w = 0.94 ** np.arange(75)
    assert_almost_equal(backcast, np.sum((setup.resids[:75] ** 2) * (w / w.sum())))
    var_bounds = midas.variance_bounds(setup.resids)
    parameters = np.array([0.1, 0.9, 0.4])
    midas.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    cond_var_direct = np.zeros_like(setup.sigma2)
    weights = midas._weights(parameters)
    theta = parameters[-1]
    j = np.arange(1, 22 + 1)
    direct_weights = gamma(j + theta) / (gamma(j + 1) * gamma(theta))
    direct_weights = direct_weights / direct_weights.sum()
    assert_allclose(weights, direct_weights)
    resids = setup.resids
    direct_params = parameters.copy()
    direct_params[-1] = 0.0  # gamma, strip theta
    recpy.midas_recursion_python(
        direct_params,
        weights,
        resids,
        cond_var_direct,
        setup.t,
        backcast,
        var_bounds,
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = midas.constraints()
    a_target = np.zeros((5, 3))
    a_target[0, 0] = 1
    a_target[1, 1] = 1
    a_target[2, 1] = -1
    a_target[3, 2] = 1
    a_target[4, 2] = -1
    b_target = np.array([0.0, 0.0, -1.0, 0.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)
    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = midas.simulate(
        parameters, setup.t, rng.simulate([]), initial_value=initial_value
    )
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 1.0
    sigma2 = np.zeros(setup.t + 500)
    data = np.zeros(setup.t + 500)
    sigma2[:22] = initial_value
    omega, alpha = parameters[:2]
    for t in range(22, setup.t + 500):
        sigma2[t] = omega
        for i in range(22):
            shock = initial_value if t - i - 1 < 22 else data[t - i - 1] ** 2.0
            sigma2[t] += alpha * weights[i] * shock
        data[t] = e[t] * np.sqrt(sigma2[t])
    data = data[500:]
    sigma2 = sigma2[500:]
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))
    assert_almost_equal(data / sim_data[0], np.ones_like(data))

    names = midas.parameter_names()
    names_target = ["omega", "alpha", "theta"]
    assert_equal(names, names_target)

    assert isinstance(midas.__str__(), str)
    txt = midas.__repr__()
    assert str(hex(id(midas))) in txt

    assert_equal(midas.name, "MIDAS Hyperbolic")
    assert_equal(midas.num_params, 3)
    assert_equal(midas.m, 22)

    parameters = np.array([0.1, 1.1, 0.4])
    with pytest.warns(InitialValueWarning, match=r"Parameters are not consistent"):
        midas.simulate(parameters, setup.t, rng.simulate([]))


def test_midas_simulate_vector_initial_value():
    midas = MIDASHyperbolic(m=3)
    params = np.array([0.1, 0.4, 0.5])
    iv = np.array([1.0, 4.0, 9.0])
    _, sigma2 = midas.simulate(
        params,
        5,
        rng=np.zeros,
        burn=0,
        initial_value=iv,
    )
    weights = midas._weights(params)
    expected_first = params[0] + params[1] * np.dot(weights, iv[::-1])
    assert_allclose(sigma2[0], expected_first)


def test_midas_asymmetric(setup):
    midas = MIDASHyperbolic(33, asym=True)

    sv = midas.starting_values(setup.resids)
    assert_equal(sv.shape[0], midas.num_params)

    bounds = midas.bounds(setup.resids)
    assert_equal(bounds[0], (0.0, 10.0 * np.mean(setup.resids**2.0)))
    assert_equal(bounds[1], (0.0, 1.0))
    assert_equal(bounds[2], (-1.0, 2.0))
    assert_equal(bounds[3], (0.0, 1.0))
    backcast = midas.backcast(setup.resids)
    w = 0.94 ** np.arange(75)
    assert_almost_equal(backcast, np.sum((setup.resids[:75] ** 2) * (w / w.sum())))
    var_bounds = midas.variance_bounds(setup.resids)
    parameters = np.array([0.1, 0.3, 1.2, 0.4])
    midas.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    cond_var_direct = np.zeros_like(setup.sigma2)
    weights = midas._weights(parameters)
    wlen = len(weights)
    theta = parameters[-1]
    j = np.arange(1, wlen + 1)
    direct_weights = gammaln(j + theta) - gammaln(j + 1) - gammaln(theta)
    direct_weights = np.exp(direct_weights)
    direct_weights = direct_weights / direct_weights.sum()
    assert_allclose(direct_weights, weights)
    resids = setup.resids
    direct_params = parameters[:3].copy()
    recpy.midas_recursion_python(
        direct_params,
        weights,
        resids,
        cond_var_direct,
        setup.t,
        backcast,
        var_bounds,
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = midas.constraints()
    a_target = np.zeros((5, 4))
    a_target[0, 0] = 1
    a_target[1, 1] = 1
    a_target[1, 2] = 1
    a_target[2, 1] = -1
    a_target[2, 2] = -0.5
    a_target[3, 3] = 1
    a_target[4, 3] = -1
    b_target = np.array([0.0, 0.0, -1.0, 0.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)
    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    burn = wlen
    sim_data = midas.simulate(parameters, setup.t, rng.simulate([]), burn=burn)
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + burn)
    initial_value = 1.0
    sigma2 = np.zeros(setup.t + burn)
    data = np.zeros(setup.t + burn)
    sigma2[:wlen] = initial_value
    omega, alpha, gamma = parameters[:3]
    for t in range(wlen, setup.t + burn):
        sigma2[t] = omega
        for i in range(wlen):
            if t - i - 1 < wlen:
                shock = initial_value
                coeff = (alpha + 0.5 * gamma) * weights[i]
            else:
                shock = data[t - i - 1] ** 2.0
                coeff = (alpha + gamma * (data[t - i - 1] < 0)) * weights[i]
            sigma2[t] += coeff * shock
        data[t] = e[t] * np.sqrt(sigma2[t])
    data = data[burn:]
    sigma2 = sigma2[burn:]
    assert_almost_equal(data / sim_data[0], np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))

    names = midas.parameter_names()
    names_target = ["omega", "alpha", "gamma", "theta"]
    assert_equal(names, names_target)

    assert isinstance(midas.__str__(), str)
    txt = midas.__repr__()
    assert str(hex(id(midas))) in txt

    assert_equal(midas.name, "MIDAS Hyperbolic")
    assert_equal(midas.num_params, 4)
    assert_equal(midas.m, 33)

    parameters = np.array([0.1, 0.3, 1.6, 0.4])
    with pytest.warns(
        InitialValueWarning,
        match=r"Parameters are not consistent with a stationary mode",
    ):
        midas.simulate(parameters, setup.t, rng.simulate([]))


@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("nobs", [1, 5, 10, 21])
def test_midas_forecast_short_sample_analytic(asym, nobs):
    rng = RandomState(20250101 + nobs + int(asym))
    resids = rng.standard_normal(nobs)
    midas = MIDASHyperbolic(m=22, asym=asym)
    params = np.array([0.1, 0.3, 0.6, 0.4]) if asym else np.array([0.1, 0.9, 0.4])
    backcast = midas.backcast(resids)
    var_bounds = midas.variance_bounds(resids)
    horizon = 5

    fcast = midas.forecast(
        params, resids, backcast, var_bounds, horizon=horizon, start=0
    )

    weights = midas._weights(params)
    arch = GARCH(p=22, o=22 if asym else 0, q=0)
    arch_params = (
        np.r_[params[0], params[1] * weights, params[2] * weights]
        if asym
        else np.r_[params[0], params[1] * weights]
    )
    expected = arch.forecast(
        arch_params, resids, backcast, var_bounds, horizon=horizon, start=0
    )
    assert_allclose(fcast.forecasts, expected.forecasts, rtol=1e-12)

    sigma2 = np.empty(nobs + 1)
    midas.compute_variance(
        params,
        np.append(resids, 0.0),
        sigma2,
        backcast,
        np.vstack([var_bounds, [[0.0, np.inf]]]),
    )
    assert_allclose(fcast.forecasts[:, 0], sigma2[1:], rtol=1e-12)

    last_fcast = midas.forecast(
        params, resids, backcast, var_bounds, horizon=horizon, start=nobs - 1
    )
    assert_allclose(last_fcast.forecasts, fcast.forecasts[-1:], rtol=1e-12)


@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("nobs", [1, 5, 10, 21])
def test_midas_forecast_short_sample_simulation(asym, nobs):
    data_rng = RandomState(20250202 + nobs + int(asym))
    resids = data_rng.standard_normal(nobs)
    midas = MIDASHyperbolic(m=22, asym=asym)
    params = np.array([0.1, 0.3, 0.6, 0.4]) if asym else np.array([0.1, 0.9, 0.4])
    backcast = midas.backcast(resids)
    var_bounds = midas.variance_bounds(resids)
    horizon = 5
    simulations = 20

    rng_midas = Normal(seed=RandomState(99)).simulate([])
    fcast = midas.forecast(
        params,
        resids,
        backcast,
        var_bounds,
        horizon=horizon,
        start=0,
        method="simulation",
        simulations=simulations,
        rng=rng_midas,
    )

    weights = midas._weights(params)
    arch = GARCH(p=22, o=22 if asym else 0, q=0)
    arch_params = (
        np.r_[params[0], params[1] * weights, params[2] * weights]
        if asym
        else np.r_[params[0], params[1] * weights]
    )
    rng_arch = Normal(seed=RandomState(99)).simulate([])
    expected = arch.forecast(
        arch_params,
        resids,
        backcast,
        var_bounds,
        horizon=horizon,
        start=0,
        method="simulation",
        simulations=simulations,
        rng=rng_arch,
    )
    assert_allclose(fcast.forecasts, expected.forecasts, rtol=1e-12)
    assert_allclose(fcast.forecast_paths, expected.forecast_paths, rtol=1e-12)
    assert_allclose(fcast.shocks, expected.shocks, rtol=1e-12)


@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("method", ["analytic", "simulation"])
def test_midas_model_forecast_short_sample(asym, method):
    y = RandomState(20250303).standard_normal(10)
    vol = MIDASHyperbolic(m=22, asym=asym)
    params = (
        np.array([0.05, 0.1, 0.3, 0.6, 0.4])
        if asym
        else np.array([0.05, 0.1, 0.9, 0.4])
    )
    res = ConstantMean(y, volatility=vol, distribution=Normal(seed=RandomState(7))).fix(
        params
    )
    fcast = res.forecast(
        horizon=4, start=0, method=method, simulations=20, reindex=False
    )
    assert fcast.variance.shape == (10, 4)
    assert np.all(np.isfinite(fcast.variance.to_numpy()))
    assert np.all(fcast.variance.to_numpy() > 0)


@pytest.mark.parametrize("initial_value", [None, 1.0])
def test_figarch(setup, initial_value):
    trunc_lag = 750
    figarch = FIGARCH(truncation=trunc_lag)

    sv = figarch.starting_values(setup.resids)
    assert_equal(sv.shape[0], figarch.num_params)

    bounds = figarch.bounds(setup.resids)
    assert_equal(bounds[0], (0.0, 10.0 * np.mean(setup.resids**2.0)))
    assert_equal(bounds[1], (0.0, 0.5))
    assert_allclose(np.array(bounds[2]), np.array([0.0, 1 - EPS_HALF]))
    assert_allclose(np.array(bounds[3]), np.array([0.0, 1 - EPS_HALF]))
    assert len(bounds) == figarch.num_params

    backcast = figarch.backcast(setup.resids)
    w = 0.94 ** np.arange(75)
    assert_almost_equal(backcast, np.sum((setup.resids[:75] ** 2) * (w / w.sum())))
    var_bounds = figarch.variance_bounds(setup.resids)
    parameters = np.array([1, 0.2, 0.4, 0.2])
    figarch.compute_variance(
        parameters, setup.resids, setup.sigma2, backcast, var_bounds
    )

    cond_var_direct = np.zeros_like(setup.sigma2)
    fresids = setup.resids**2
    p = q = 1
    nobs = setup.resids.shape[0]
    recpy.figarch_recursion_python(
        parameters,
        fresids,
        cond_var_direct,
        p,
        q,
        nobs,
        trunc_lag,
        backcast,
        var_bounds,
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = figarch.constraints()
    a_target = np.zeros((7, 4))
    a_target[0, 0] = 1
    a_target[1, 1] = 1
    a_target[2, 1] = -2
    a_target[2, 2] = -1
    a_target[3, 2] = 1
    a_target[4, 2] = -1
    a_target[5, 3] = 1
    a_target[6, 1] = 1
    a_target[6, 2] = 1
    a_target[6, 3] = -1
    b_target = np.array([0.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)

    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = figarch.simulate(parameters, setup.t, rng.simulate([]))
    setup.rng.set_state(state)
    lam = rec.figarch_weights(parameters[1:], p, q, trunc_lag)
    lam_rev = lam[::-1]
    omega_tilde = parameters[0] / (1 - parameters[-1])
    initial_value = omega_tilde / (1 - lam.sum())
    e = setup.rng.standard_normal(trunc_lag + setup.t + 500)
    sigma2 = np.zeros(trunc_lag + setup.t + 500)
    data = np.zeros(trunc_lag + setup.t + 500)
    sigma2[:trunc_lag] = initial_value
    data[:trunc_lag] = np.sqrt(sigma2[:trunc_lag]) * e[:trunc_lag]

    for t in range(trunc_lag, trunc_lag + setup.t + 500):
        sigma2[t] = omega_tilde + lam_rev.dot(data[t - trunc_lag : t] ** 2)
        data[t] = e[t] * np.sqrt(sigma2[t])
    data = data[trunc_lag + 500 :]
    sigma2 = sigma2[trunc_lag + 500 :]
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))
    assert_almost_equal(data / sim_data[0], np.ones_like(data))

    names = figarch.parameter_names()
    names_target = ["omega", "phi", "d", "beta"]
    assert_equal(names, names_target)

    assert isinstance(figarch.__str__(), str)
    txt = figarch.__repr__()
    assert str(hex(id(figarch))) in txt

    assert_equal(figarch.name, "FIGARCH")
    assert_equal(figarch.num_params, 4)
    assert_equal(figarch.truncation, trunc_lag)

    params = np.array([0.1, 1.01, 0.4, 1.005])
    with pytest.warns(InitialValueWarning, match=r"Parameters are not consistent"):
        with pytest.warns(ValueWarning, match=r"beta >= 1"):
            figarch.simulate(params, 20, rng.simulate([]))


def test_figarch_no_phi(setup):
    trunc_lag = 333
    figarch = FIGARCH(p=0, truncation=trunc_lag)

    sv = figarch.starting_values(setup.resids)
    assert_equal(sv.shape[0], figarch.num_params)

    bounds = figarch.bounds(setup.resids)
    assert_equal(bounds[0], (0.0, 10.0 * np.mean(setup.resids**2.0)))
    assert_allclose(np.array(bounds[1]), np.array([0.0, 1 - EPS_HALF]))
    assert_allclose(np.array(bounds[2]), np.array([0.0, 1 - EPS_HALF]))
    assert len(bounds) == figarch.num_params

    a, b = figarch.constraints()
    a_target = np.zeros((5, 3))
    a_target[0, 0] = 1
    a_target[1, 1] = 1
    a_target[2, 1] = -1
    a_target[3, 2] = 1
    a_target[4, 1] = 1
    a_target[4, 2] = -1
    b_target = np.array([0.0, 0.0, -1.0, 0.0, 0.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)


def test_figarch_no_beta(setup):
    figarch = FIGARCH(q=0)

    sv = figarch.starting_values(setup.resids)
    assert_equal(sv.shape[0], figarch.num_params)

    bounds = figarch.bounds(setup.resids)
    assert_equal(bounds[0], (0.0, 10.0 * np.mean(setup.resids**2.0)))
    assert_equal(bounds[1], (0.0, 0.5))
    assert_allclose(np.array(bounds[2]), np.array([0.0, 1 - EPS_HALF]))
    assert len(bounds) == figarch.num_params

    a, b = figarch.constraints()
    a_target = np.zeros((5, 3))
    a_target[0, 0] = 1
    a_target[1, 1] = 1
    a_target[2, 1] = -2
    a_target[2, 2] = -1
    a_target[3, 2] = 1
    a_target[4, 2] = -1
    b_target = np.array([0.0, 0.0, -1.0, 0.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)


def test_figarch_no_phi_beta(setup):
    figarch = FIGARCH(p=0, q=0, power=0.7)

    sv = figarch.starting_values(setup.resids)
    assert_equal(sv.shape[0], figarch.num_params)

    backcast = figarch.backcast(setup.resids)
    assert_allclose(np.sqrt(backcast) ** 0.7, figarch.backcast_transform(backcast))

    bounds = figarch.bounds(setup.resids)
    assert_allclose(
        bounds[0], (0.0, 10.0 * np.mean(np.abs(setup.resids) ** 0.7)), rtol=1e-12
    )
    assert_allclose(np.array(bounds[1]), np.array([0.0, 1 - EPS_HALF]))
    assert len(bounds) == figarch.num_params

    a, b = figarch.constraints()
    a_target = np.zeros((3, 2))
    a_target[0, 0] = 1
    a_target[1, 1] = 1
    a_target[2, 1] = -1
    b_target = np.array([0.0, 0.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)


def test_figarch_errors(setup):
    with pytest.raises(ValueError, match=r"truncation must be an integer >= 1"):
        FIGARCH(truncation=-1)
    with pytest.raises(TypeError, match=r"truncation must be an integer >= 1; got 'a"):
        FIGARCH(truncation="apple")
    with pytest.raises(ValueError, match=r"p must be an integer in \[0, 1\]"):
        FIGARCH(p=2)
    with pytest.raises(ValueError, match=r"q must be an integer in \[0, 1\]"):
        FIGARCH(q=-1)
    with pytest.raises(ValueError, match=r"power must be a finite float > 0"):
        FIGARCH(power=0)
    with pytest.raises(ValueError, match=r"power must be a finite float > 0"):
        FIGARCH(power=-0.25)


def test_figarch_edge_cases(setup):
    figarch = FIGARCH(power=0.5)
    assert "power" in str(figarch)
    figarch = FIGARCH()
    assert "power" not in str(figarch)


@pytest.mark.parametrize("p", [0, 1])
@pytest.mark.parametrize("q", [0, 1])
@pytest.mark.parametrize("power", [0.5, 1.0, 2.0])
def test_figarch_str(setup, p, q, power):
    figarch = FIGARCH(p=p, q=q, power=power)
    s = str(figarch).lower()
    assert "arch" in s
    assert f"q: {q}" in s
    assert f"p: {p}" in s
    if power not in (1.0, 2.0):
        assert f"power: {power:0.1f}" in s


@pytest.mark.parametrize("initial_value", [None, 1.0])
def test_aparch(setup, initial_value):
    aparch = APARCH()
    sv = aparch.starting_values(setup.resids)
    assert_equal(sv.shape[0], aparch.num_params)

    bounds = aparch.bounds(setup.resids)
    upper = max(np.mean(setup.resids**2.0), np.mean(np.abs(setup.resids) ** 0.5))
    assert_equal(bounds[0], (0.0, 10.0 * upper))
    assert_equal(bounds[1], (0.0, 1.0))
    assert_equal(bounds[2], (-0.9997, 0.9997))
    assert_equal(bounds[3], (0.0, 1.0))
    assert_equal(bounds[4], (0.05, 4.0))
    backcast = aparch.backcast(setup.resids)
    w = 0.94 ** np.arange(75)
    assert_almost_equal(backcast, np.sum((setup.resids[:75] ** 2) * (w / w.sum())))
    var_bounds = aparch.variance_bounds(setup.resids)
    parameters = np.array([0.1, 0.1, -0.5, 0.8, 1.2])
    aparch.compute_variance(
        parameters, setup.resids, setup.sigma2, backcast, var_bounds
    )
    cond_var_direct = np.zeros_like(setup.sigma2)
    rec.aparch_recursion(
        parameters,
        setup.resids,
        np.abs(setup.resids),
        cond_var_direct,
        cond_var_direct.copy(),
        1,
        1,
        1,
        setup.t,
        backcast,
        var_bounds,
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = aparch.constraints()
    a_target = np.array(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, -1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, -1.0],
            [0, -1, 0, -1, 0],
        ]
    )
    b_target = np.array([0.0, 0.0, -0.9997, -0.9997, 0.0, 0.05, -4.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)
    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = aparch.simulate(
        parameters, setup.t, rng.simulate([]), initial_value=initial_value
    )
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 1.0
    sigma_delta = np.zeros(setup.t + 500)
    sigma2 = np.zeros(setup.t + 500)
    data = np.zeros(setup.t + 500)
    delta = parameters[-1]
    for t in range(setup.t + 500):
        sigma_delta[t] = parameters[0]
        shock = initial_value if t == 0 else np.abs(data[t - 1])
        shock -= 0 if t == 0 else parameters[2] * data[t - 1]
        sigma_delta[t] += parameters[1] * shock**delta
        lagged_value = initial_value if t == 0 else sigma_delta[t - 1]
        sigma_delta[t] += parameters[3] * lagged_value
        sigma2[t] = sigma_delta[t] ** (2 / delta)
        data[t] = e[t] * np.sqrt(sigma2[t])
    data = data[500:]
    sigma2 = sigma2[500:]
    assert_almost_equal(data / sim_data[0], np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))

    names = aparch.parameter_names()
    names_target = ["omega", "alpha[1]", "gamma[1]", "beta[1]", "delta"]
    assert_equal(names, names_target)

    assert isinstance(aparch.__str__(), str)
    assert "p: 1, o: 1, q: 1" in str(aparch)
    txt = aparch.__repr__()
    assert str(hex(id(aparch))) in txt

    assert_equal(aparch.name, "APARCH")
    assert_equal(aparch.num_params, 5)
    assert_equal(aparch._delta, np.nan)
    assert aparch.p == aparch.o == aparch.q == 1

    parameters[1] = 0.20001
    with pytest.warns(
        InitialValueWarning, match=r"Parameters are not consistent with a stationary"
    ):
        aparch.simulate(parameters, setup.t, rng.simulate([]))


def test_aparch_delta(setup):
    delta = 0.7
    aparch = APARCH(delta=0.7)
    sv = aparch.starting_values(setup.resids)
    assert_equal(sv.shape[0], aparch.num_params)

    bounds = aparch.bounds(setup.resids)
    upper = max(np.mean(setup.resids**2.0), np.mean(np.abs(setup.resids) ** 0.5))
    assert_equal(bounds[0], (0.0, 10.0 * upper))
    assert_equal(bounds[1], (0.0, 1.0))
    assert_equal(bounds[2], (-0.9997, 0.9997))
    assert_equal(bounds[3], (0.0, 1.0))
    backcast = aparch.backcast(setup.resids)
    w = 0.94 ** np.arange(75)
    assert_almost_equal(backcast, np.sum((setup.resids[:75] ** 2) * (w / w.sum())))
    var_bounds = aparch.variance_bounds(setup.resids)
    parameters = np.array([0.1, 0.1, -0.5, 0.8])
    aparch.compute_variance(
        parameters, setup.resids, setup.sigma2, backcast, var_bounds
    )
    cond_var_direct = np.zeros_like(setup.sigma2)
    rec_parameters = np.array([0.1, 0.1, -0.5, 0.8, delta])
    rec.aparch_recursion(
        rec_parameters,
        setup.resids,
        np.abs(setup.resids),
        cond_var_direct,
        cond_var_direct.copy(),
        1,
        1,
        1,
        setup.t,
        backcast,
        var_bounds,
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = aparch.constraints()
    a_target = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1],
            [0, -1, 0, -1],
        ]
    )
    b_target = np.array([0.0, 0.0, -0.9997, -0.9997, 0.0, -1.0])
    assert_array_equal(a, a_target)
    assert_array_equal(b, b_target)
    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = aparch.simulate(parameters, setup.t, rng.simulate([]))
    setup.rng.set_state(state)
    e = setup.rng.standard_normal(setup.t + 500)
    initial_value = 1.0
    sigma_delta = np.zeros(setup.t + 500)
    sigma2 = np.zeros(setup.t + 500)
    data = np.zeros(setup.t + 500)
    for t in range(setup.t + 500):
        sigma_delta[t] = parameters[0]
        shock = initial_value if t == 0 else np.abs(data[t - 1])
        shock -= 0 if t == 0 else parameters[2] * data[t - 1]
        sigma_delta[t] += parameters[1] * shock**delta
        lagged_value = initial_value if t == 0 else sigma_delta[t - 1]
        sigma_delta[t] += parameters[3] * lagged_value
        sigma2[t] = sigma_delta[t] ** (2 / delta)
        data[t] = e[t] * np.sqrt(sigma2[t])
    data = data[500:]
    sigma2 = sigma2[500:]
    assert_almost_equal(data / sim_data[0], np.ones_like(data))
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))

    names = aparch.parameter_names()
    names_target = ["omega", "alpha[1]", "gamma[1]", "beta[1]"]
    assert_equal(names, names_target)

    assert isinstance(aparch.__str__(), str)
    assert "p: 1, o: 1, q: 1, delta: 0.7" in str(aparch)
    txt = aparch.__repr__()
    assert str(hex(id(aparch))) in txt

    assert_equal(aparch.name, "APARCH")
    assert not aparch._est_delta
    assert_equal(aparch.num_params, 4)
    assert_equal(aparch._delta, 0.7)
    assert aparch.p == aparch.o == aparch.q == 1


def test_aparch_against_garch(setup):
    garch = GARCH()
    aparch = APARCH(o=0, delta=2.0)
    assert "o:" not in str(aparch)
    assert "Common Asym :" not in str(aparch)

    sv = garch.starting_values(setup.resids)
    assert_equal(sv.shape[0], aparch.num_params)

    backcast = aparch.backcast(setup.resids)
    var_bounds = aparch.variance_bounds(setup.resids)
    parameters = np.array([0.1, 0.1, 0.8])
    garch.compute_variance(parameters, setup.resids, setup.sigma2, backcast, var_bounds)
    aparch_sigma2 = setup.sigma2.copy()
    aparch.compute_variance(
        parameters, setup.resids, aparch_sigma2, backcast, var_bounds
    )
    assert_allclose(setup.sigma2, aparch_sigma2)


def test_aparch_exceptions(setup):
    delta_rule = r"delta must be a finite float in \(0.05, 4\)"
    with pytest.raises(ValueError, match=delta_rule):
        APARCH(delta=0.0)
    with pytest.raises(ValueError, match=delta_rule):
        APARCH(delta=4.1)
    with pytest.raises(TypeError, match=delta_rule):
        APARCH(delta="a")
    with pytest.raises(ValueError, match=r"p must be an integer >= 1"):
        APARCH(p=0)
    with pytest.raises(ValueError, match=r"o must be an integer <= p \(1\)"):
        APARCH(p=1, o=2)


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("o", [0, 1, 2])
@pytest.mark.parametrize("q", [0, 1, 2])
@pytest.mark.parametrize("common_asym", [True, False])
@pytest.mark.parametrize("delta", [1.7, None])
def test_aparch_configs(p, o, q, delta, common_asym):
    if o > p or p == 0:
        pytest.skip("o < p or p is 0")
    rs = np.random.RandomState(19992131)
    rng = Normal(seed=rs)

    aparch = APARCH(p=p, o=o, q=q, delta=delta, common_asym=common_asym)
    omega = 1
    a = [0.15 / p] * p
    o = 1 if (common_asym and o > 0) else o
    g = [-0.6] * o
    params = np.r_[omega, a, g]
    if q > 0:
        params = np.r_[params, [0.8 / q] * q]
    if delta is None:
        params = np.r_[params, 1.7]
    data, _ = aparch.simulate(params, 2500, rng=rng.simulate([]))
    mod = ZeroMean(data, volatility=aparch)
    res = mod.fit(disp="off")
    assert res.params.shape[0] == aparch.num_params
    assert aparch.common_asym == (common_asym and o > 0)


def test_aparch_constraints_multiple_q():
    aparch = APARCH(p=1, o=1, q=2)
    a, b = aparch.constraints()
    # alpha (2 rows: omega, alpha[1]), gamma (2*o rows), beta (q rows),
    # delta (2 rows), stationarity (1 row) -> 9 x 6
    assert_equal(a.shape, (9, 6))
    # Each beta[i] >= 0 constraint must occupy its own row
    assert_array_equal(a[4], np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
    assert_array_equal(a[5], np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
    assert_array_equal(a[8], np.array([0.0, -1.0, 0.0, -1.0, -1.0, 0.0]))
    assert_array_equal(b[4:6], np.array([0.0, 0.0]))


def test_figarch_weights():
    params = np.array([0.2, 0.4, 0.2])
    lam_py = recpy.figarch_weights_python(params, 1, 1, 1000)
    lam_nb = recpy.figarch_weights(params, 1, 1, 1000)
    lam_cy = rec.figarch_weights(params, 1, 1, 1000)
    assert_allclose(lam_py, lam_nb)
    assert_allclose(lam_py, lam_cy)


def test_fiaparch(setup):
    trunc_lag = 750
    fiaparch = FIAPARCH(truncation=trunc_lag)

    sv = fiaparch.starting_values(setup.resids)
    assert_equal(sv.shape[0], fiaparch.num_params)

    bounds = fiaparch.bounds(setup.resids)
    assert len(bounds) == fiaparch.num_params
    assert bounds[0][0] == 0.0  # omega lower
    assert bounds[1] == (0.0, 0.5)  # phi
    assert bounds[3][0] == 0.0  # beta lower
    assert bounds[4] == (-0.9997, 0.9997)  # gamma
    assert bounds[5] == (0.05, 4.0)  # delta

    backcast = fiaparch.backcast(setup.resids)
    var_bounds = fiaparch.variance_bounds(setup.resids)
    # omega, phi, d, beta, gamma, delta
    parameters = np.array([1.0, 0.2, 0.4, 0.2, -0.3, 1.5])
    fiaparch.compute_variance(
        parameters, setup.resids, setup.sigma2, backcast, var_bounds
    )
    # Call again to exercise the sigma_delta buffer reuse path
    sigma2_second = np.zeros_like(setup.sigma2)
    fiaparch.compute_variance(
        parameters, setup.resids, sigma2_second, backcast, var_bounds
    )
    assert_allclose(setup.sigma2, sigma2_second)

    cond_var_direct = np.zeros_like(setup.sigma2)
    sigma_delta_direct = np.zeros_like(setup.sigma2)
    fig_params = parameters[:4]  # omega, phi, d, beta
    gamma = parameters[4]
    delta = parameters[5]
    recpy.fiaparch_recursion_python(
        fig_params,
        setup.resids,
        np.abs(setup.resids),
        cond_var_direct,
        sigma_delta_direct,
        1,
        1,
        setup.t,
        trunc_lag,
        backcast,
        var_bounds,
        gamma,
        delta,
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    a, b = fiaparch.constraints()
    # Full model: omega, phi, d, beta, gamma, delta => 6 params
    # FIGARCH constraints: 7 rows for (omega, phi, d, beta)
    # gamma: 2 rows (> -0.9997, < 0.9997)
    # delta: 2 rows (> 0.05, < 4)
    assert a.shape == (11, 6)
    assert b.shape == (11,)
    # omega > 0
    assert a[0, 0] == 1
    # gamma constraints
    assert a[7, 4] == 1.0  # gamma > -0.9997
    assert a[8, 4] == -1.0  # gamma < 0.9997
    # delta constraints
    assert a[9, 5] == 1.0  # delta > 0.05
    assert a[10, 5] == -1.0  # delta < 4.0

    state = setup.rng.get_state()
    rng = Normal(seed=RandomState())
    rng.generator.set_state(state)
    sim_data = fiaparch.simulate(parameters, setup.t, rng.simulate([]))
    setup.rng.set_state(state)
    lam = rec.figarch_weights(fig_params[1:], 1, 1, trunc_lag)
    lam_rev = lam[::-1]
    omega_tilde = fig_params[0] / (1 - fig_params[-1])
    persistence = np.sum(lam)
    initial_value = omega_tilde / (1 - persistence)
    e = setup.rng.standard_normal(trunc_lag + setup.t + 500)
    sigma2 = np.zeros(trunc_lag + setup.t + 500)
    data = np.zeros(trunc_lag + setup.t + 500)
    sigma_delta_sim = np.zeros(trunc_lag + setup.t + 500)
    sigma_delta_sim[:trunc_lag] = initial_value
    sigma2[:trunc_lag] = initial_value ** (2.0 / delta)
    data[:trunc_lag] = np.sqrt(sigma2[:trunc_lag]) * e[:trunc_lag]

    for t in range(trunc_lag, trunc_lag + setup.t + 500):
        fshocks = np.empty(trunc_lag)
        for i in range(trunc_lag):
            shock = abs(data[t - 1 - i]) - gamma * data[t - 1 - i]
            fshocks[i] = shock**delta
        sigma_delta_sim[t] = omega_tilde + lam_rev.dot(fshocks[::-1])
        sigma2[t] = sigma_delta_sim[t] ** (2.0 / delta)
        data[t] = e[t] * np.sqrt(sigma2[t])
    data = data[trunc_lag + 500 :]
    sigma2 = sigma2[trunc_lag + 500 :]
    assert_almost_equal(sigma2 / sim_data[1], np.ones_like(sigma2))
    assert_almost_equal(data / sim_data[0], np.ones_like(data))

    names = fiaparch.parameter_names()
    names_target = ["omega", "phi", "d", "beta", "gamma", "delta"]
    assert_equal(names, names_target)

    assert isinstance(fiaparch.__str__(), str)
    txt = fiaparch.__repr__()
    assert str(hex(id(fiaparch))) in txt

    assert_equal(fiaparch.name, "FIAPARCH")
    assert_equal(fiaparch.num_params, 6)
    assert_equal(fiaparch.truncation, trunc_lag)


@pytest.mark.parametrize("p", [0, 1])
@pytest.mark.parametrize("o", [0, 1])
@pytest.mark.parametrize("q", [0, 1])
@pytest.mark.parametrize("delta", [None, 1.5])
def test_fiaparch_updater_matches_recursion(setup, p, o, q, delta):
    fiaparch = FIAPARCH(p=p, o=o, q=q, truncation=300, delta=delta)
    params = [0.1]
    if p:
        params.append(0.2)
    params.append(0.4)
    if q:
        params.append(0.2)
    if o:
        params.append(0.8)
    if delta is None:
        params.append(1.3)
    parameters = np.array(params)
    backcast = fiaparch.backcast(setup.resids)
    var_bounds = fiaparch.variance_bounds(setup.resids)

    sigma2 = np.zeros_like(setup.sigma2)
    fiaparch.compute_variance(parameters, setup.resids, sigma2, backcast, var_bounds)

    updater = fiaparch.volatility_updater
    updater.initialize_update(parameters, backcast, setup.t)
    sigma2_updater = np.zeros_like(setup.sigma2)
    for t in range(setup.t):
        updater._update_tester(t, parameters, setup.resids, sigma2_updater, var_bounds)

    assert_allclose(sigma2_updater, sigma2)

    # Second initialize_update to exercise the buffer-already-allocated branch
    updater.initialize_update(parameters, backcast, setup.t)
    sigma2_updater2 = np.zeros_like(setup.sigma2)
    for t in range(setup.t):
        updater._update_tester(t, parameters, setup.resids, sigma2_updater2, var_bounds)
    assert_allclose(sigma2_updater2, sigma2)


def test_fiaparch_no_phi(setup):
    trunc_lag = 333
    fiaparch = FIAPARCH(p=0, truncation=trunc_lag)

    sv = fiaparch.starting_values(setup.resids)
    assert_equal(sv.shape[0], fiaparch.num_params)

    bounds = fiaparch.bounds(setup.resids)
    # omega, d, beta, gamma, delta
    assert len(bounds) == fiaparch.num_params

    names = fiaparch.parameter_names()
    assert "phi" not in names
    assert names == ["omega", "d", "beta", "gamma", "delta"]

    a, _ = fiaparch.constraints()
    # No phi => FIGARCH block shrinks (5 rows), gamma (2 rows), delta (2 rows) = 9
    assert a.shape[1] == 5
    assert a.shape[0] == 9

    backcast = fiaparch.backcast(setup.resids)
    var_bounds = fiaparch.variance_bounds(setup.resids)
    # omega, d, beta, gamma, delta (no phi)
    parameters = np.array([1.0, 0.4, 0.2, -0.3, 1.5])
    sigma2 = np.zeros_like(setup.sigma2)
    fiaparch.compute_variance(parameters, setup.resids, sigma2, backcast, var_bounds)
    assert np.all(np.isfinite(sigma2))


def test_fiaparch_no_beta(setup):
    fiaparch = FIAPARCH(q=0)

    sv = fiaparch.starting_values(setup.resids)
    assert_equal(sv.shape[0], fiaparch.num_params)

    bounds = fiaparch.bounds(setup.resids)
    # omega, phi, d, gamma, delta
    assert len(bounds) == fiaparch.num_params

    names = fiaparch.parameter_names()
    assert "beta" not in names
    assert names == ["omega", "phi", "d", "gamma", "delta"]

    a, _ = fiaparch.constraints()
    # No beta => FIGARCH block shrinks (5 rows), gamma (2 rows), delta (2 rows) = 9
    assert a.shape[1] == 5
    assert a.shape[0] == 9

    backcast = fiaparch.backcast(setup.resids)
    var_bounds = fiaparch.variance_bounds(setup.resids)
    # omega, phi, d, gamma, delta (no beta)
    parameters = np.array([1.0, 0.2, 0.4, -0.3, 1.5])
    sigma2 = np.zeros_like(setup.sigma2)
    fiaparch.compute_variance(parameters, setup.resids, sigma2, backcast, var_bounds)
    assert np.all(np.isfinite(sigma2))

    cond_var_direct = np.zeros_like(setup.sigma2)
    sigma_delta_direct = np.zeros_like(setup.sigma2)
    fig_params = parameters[:3]  # omega, phi, d (no beta)
    gamma = parameters[3]
    delta = parameters[4]
    recpy.fiaparch_recursion_python(
        fig_params,
        setup.resids,
        np.abs(setup.resids),
        cond_var_direct,
        sigma_delta_direct,
        1,
        0,
        setup.t,
        1000,
        backcast,
        var_bounds,
        gamma,
        delta,
    )
    assert_allclose(sigma2, cond_var_direct)


def test_fiaparch_no_asym(setup):
    fiaparch = FIAPARCH(o=0)

    sv = fiaparch.starting_values(setup.resids)
    assert_equal(sv.shape[0], fiaparch.num_params)

    bounds = fiaparch.bounds(setup.resids)
    # omega, phi, d, beta, delta (no gamma)
    assert len(bounds) == fiaparch.num_params
    assert fiaparch.num_params == 5

    names = fiaparch.parameter_names()
    assert "gamma" not in names
    assert names == ["omega", "phi", "d", "beta", "delta"]

    assert_equal(fiaparch.name, "FI Power ARCH")

    backcast = fiaparch.backcast(setup.resids)
    var_bounds = fiaparch.variance_bounds(setup.resids)
    # omega, phi, d, beta, delta (no gamma)
    parameters = np.array([1.0, 0.2, 0.4, 0.2, 1.5])
    sigma2 = np.zeros_like(setup.sigma2)
    fiaparch.compute_variance(parameters, setup.resids, sigma2, backcast, var_bounds)
    assert np.all(np.isfinite(sigma2))


def test_fiaparch_fixed_delta(setup):
    delta_val = 1.5
    fiaparch = FIAPARCH(delta=delta_val)

    sv = fiaparch.starting_values(setup.resids)
    assert_equal(sv.shape[0], fiaparch.num_params)
    assert fiaparch.num_params == 5  # omega, phi, d, beta, gamma

    bounds = fiaparch.bounds(setup.resids)
    assert len(bounds) == 5
    # No delta bounds
    for b in bounds:
        assert b != (0.05, 4.0)

    names = fiaparch.parameter_names()
    assert "delta" not in names
    assert_equal(fiaparch.delta, delta_val)

    a, _ = fiaparch.constraints()
    # FIGARCH (7 rows) + gamma (2 rows) + no delta => 9
    assert a.shape == (9, 5)

    backcast = fiaparch.backcast(setup.resids)
    var_bounds = fiaparch.variance_bounds(setup.resids)
    parameters = np.array([1.0, 0.2, 0.4, 0.2, -0.3])
    fiaparch.compute_variance(
        parameters, setup.resids, setup.sigma2, backcast, var_bounds
    )

    cond_var_direct = np.zeros_like(setup.sigma2)
    sigma_delta_direct = np.zeros_like(setup.sigma2)
    fig_params = parameters[:4]
    gamma = parameters[4]
    recpy.fiaparch_recursion_python(
        fig_params,
        setup.resids,
        np.abs(setup.resids),
        cond_var_direct,
        sigma_delta_direct,
        1,
        1,
        setup.t,
        1000,
        backcast,
        var_bounds,
        gamma,
        delta_val,
    )
    assert_allclose(setup.sigma2, cond_var_direct)

    rng = Normal(seed=RandomState())
    sim_data = fiaparch.simulate(parameters, setup.t, rng.simulate([]))
    assert sim_data[0].shape[0] == setup.t
    assert sim_data[1].shape[0] == setup.t


def test_fiaparch_str_fixed_delta(setup):
    fiaparch = FIAPARCH(delta=1.5)
    s = str(fiaparch)
    assert "delta: 1.5" in s


def test_fiaparch_simulate_initial_value(setup):
    fiaparch = FIAPARCH(truncation=100)
    rng = Normal(seed=RandomState())
    parameters = np.array([1.0, 0.2, 0.4, 0.2, -0.3, 1.5])
    sim_data = fiaparch.simulate(
        parameters, setup.t, rng.simulate([]), initial_value=5.0
    )
    assert sim_data[0].shape[0] == setup.t
    assert sim_data[1].shape[0] == setup.t


def test_fiaparch_simulate_high_persistence(setup):
    fiaparch = FIAPARCH(truncation=100)
    rng = Normal(seed=RandomState(0))
    parameters = np.array([0.1, 0.2, 1.01, 0.2, -0.3, 1.5])
    with pytest.warns(InitialValueWarning, match=r"Parameters are not consistent"):
        fiaparch.simulate(parameters, 20, rng.simulate([]))


def test_fiaparch_simulate_high_beta(setup):
    fiaparch = FIAPARCH(truncation=100)
    rng = Normal(seed=RandomState(0))
    parameters = np.array([0.1, 0.0, 0.4, 1.005, -0.3, 1.5])
    # The variance process is explosive, which eventually makes the base of the
    # power transformation negative
    with (
        pytest.warns(InitialValueWarning, match=r"Parameters are not consistent"),
        pytest.warns(ValueWarning, match=r"beta >= 1"),
        pytest.warns(RuntimeWarning, match=r"invalid value encountered"),
    ):
        fiaparch.simulate(parameters, 20, rng.simulate([]))


def test_fiaparch_simulate_persistence_ge_1(setup):
    fiaparch = FIAPARCH(truncation=100)
    rng = Normal(seed=RandomState(0))
    # d > 1 pushes persistence >= 1
    parameters = np.array([0.1, 0.2, 1.01, 0.2, -0.3, 1.5])
    fig_params = parameters[:4]
    lam = rec.figarch_weights(fig_params[1:], 1, 1, 100)
    persistence = np.sum(lam)
    assert persistence >= 1
    with pytest.warns(InitialValueWarning):
        sim_data = fiaparch.simulate(parameters, 20, rng.simulate([]))
    assert sim_data[0].shape[0] == 20
    assert sim_data[1].shape[0] == 20


@pytest.mark.parametrize(
    ("p", "o", "q"),
    [(0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 0, 0)],
)
def test_fiaparch_simulate_reduced(setup, p, o, q):
    fiaparch = FIAPARCH(p=p, o=o, q=q, truncation=100)
    rng = Normal(seed=RandomState())
    params = [1.0]
    if p:
        params.append(0.2)
    params.append(0.4)
    if q:
        params.append(0.2)
    if o:
        params.append(-0.3)
    params.append(1.5)
    parameters = np.array(params)
    sim_data = fiaparch.simulate(parameters, setup.t, rng.simulate([]))
    assert sim_data[0].shape[0] == setup.t
    assert sim_data[1].shape[0] == setup.t
    assert np.all(np.isfinite(sim_data[0]))
    assert np.all(np.isfinite(sim_data[1]))


def test_fiaparch_backcast_scale(setup):
    # The backcast is a variance for both estimated and fixed delta, and a user
    # provided value is not transformed
    expected = APARCH().backcast(setup.resids)
    for fiaparch in (FIAPARCH(), FIAPARCH(delta=1.5), FIAPARCH(delta=0.7)):
        backcast = fiaparch.backcast(setup.resids)
        assert_allclose(backcast, expected)
        assert_allclose(fiaparch.backcast_transform(backcast), backcast)
        users = np.array([backcast, 2 * backcast])
        assert_allclose(fiaparch.backcast_transform(users), users)
        with pytest.raises(ValueError, match=r"backcast must be a finite float > 0"):
            fiaparch.backcast_transform(-1.0)


def _hand_fiaparch_lambda(phi, d, beta, truncation):
    # ARCH(infinity) weights of 1 - (1 - phi L) (1 - L)**d / (1 - beta L) for lags
    # 1, ..., truncation, using the binomial series and polynomial division
    lags = np.arange(truncation + 1)
    num = np.convolve(binom(d, lags) * (-1.0) ** lags, [1.0, -phi])[: truncation + 1]
    quot = np.empty(truncation + 1)
    quot[0] = num[0]
    for k in range(1, truncation + 1):
        quot[k] = num[k] + beta * quot[k - 1]
    return -quot[1:]


def _hand_variance_backcast(resids):
    tau = min(75, resids.shape[0])
    w = 0.94 ** np.arange(tau)
    w = w / w.sum()
    return float(np.sum(w * resids[:tau] ** 2))


def _hand_fiaparch_sigma2(resids, params, delta, truncation, backcast):
    """
    FIAPARCH(1,d,1) with the ARCH(truncation) recursion written out term by term.
    ``backcast`` is a variance, so the pre-sample value of the asymmetric power
    shock is ``backcast ** (delta / 2)``
    """
    omega, phi, d, beta, gamma = params
    lam = _hand_fiaparch_lambda(phi, d, beta, truncation)
    nobs = resids.shape[0]
    sigma2 = np.empty(nobs)
    for t in range(nobs):
        sigma_delta = omega / (1.0 - beta)
        for i in range(1, truncation + 1):
            if t - i >= 0:
                shock = abs(resids[t - i]) - gamma * resids[t - i]
                sigma_delta += lam[i - 1] * shock**delta
            else:
                sigma_delta += lam[i - 1] * backcast ** (delta / 2.0)
        sigma2[t] = sigma_delta ** (2.0 / delta)
    return sigma2


FIAPARCH_DELTAS = [0.7, 1.0, 1.5, 2.0]
FIAPARCH_PARAMS = [0.2, 0.15, 0.4, 0.3, -0.3]


@pytest.mark.parametrize("delta", FIAPARCH_DELTAS)
@pytest.mark.parametrize("est_delta", [True, False], ids=["estimated", "fixed"])
def test_fiaparch_matches_hand_recursion(delta, est_delta):
    # Estimated and fixed delta must agree: the pre-sample term is the variance
    # backcast converted using the current delta
    truncation = 25
    resids = RandomState(2024).standard_t(8, 200) * 1.2
    backcast = _hand_variance_backcast(resids)
    expected = _hand_fiaparch_sigma2(
        resids, FIAPARCH_PARAMS, delta, truncation, backcast
    )

    fiaparch = FIAPARCH(truncation=truncation, delta=None if est_delta else delta)
    assert_allclose(fiaparch.backcast(resids), backcast, rtol=1e-12)
    params = np.array(FIAPARCH_PARAMS + ([delta] if est_delta else []))
    var_bounds = fiaparch.variance_bounds(resids)
    sigma2 = np.zeros(resids.shape[0])
    fiaparch.compute_variance(params, resids, sigma2, backcast, var_bounds)
    assert_allclose(sigma2, expected, rtol=1e-10)

    modules = [recpy] if rec is recpy else [recpy, rec]
    for module in modules:
        updater = module.FIAPARCHUpdater(
            1, 1, 1, truncation, est_delta, np.nan if est_delta else delta
        )
        updater.initialize_update(params, backcast, resids.shape[0])
        sigma2_updater = np.zeros(resids.shape[0])
        for t in range(resids.shape[0]):
            updater._update_tester(t, params, resids, sigma2_updater, var_bounds)
        assert_allclose(sigma2_updater, expected, rtol=1e-10)


@pytest.mark.parametrize("delta", FIAPARCH_DELTAS)
def test_fiaparch_model_loglikelihood_estimated_vs_fixed(delta):
    truncation = 25
    y = pd.Series(RandomState(2024).standard_t(8, 200) * 1.2 + 0.1)
    params = np.array([0.1] + FIAPARCH_PARAMS)
    mod_fixed = ConstantMean(
        y, volatility=FIAPARCH(truncation=truncation, delta=delta), rescale=False
    )
    llf_fixed = mod_fixed.fix(params).loglikelihood
    mod_est = ConstantMean(y, volatility=FIAPARCH(truncation=truncation), rescale=False)
    llf_est = mod_est.fix(np.r_[params, delta]).loglikelihood

    resids = y.to_numpy() - y.mean()
    backcast = _hand_variance_backcast(resids)
    sigma2 = _hand_fiaparch_sigma2(
        y.to_numpy() - 0.1, FIAPARCH_PARAMS, delta, truncation, backcast
    )
    e = y.to_numpy() - 0.1
    llf = np.sum(-0.5 * (np.log(2 * np.pi) + np.log(sigma2) + e**2 / sigma2))
    assert_allclose(llf_fixed, llf, rtol=1e-10)
    assert_allclose(llf_est, llf, rtol=1e-10)


@pytest.mark.parametrize("est_delta", [True, False], ids=["estimated", "fixed"])
def test_fiaparch_simulation_one_step_first_origins(est_delta):
    # The first origins use the backcast to pad the history in simulations
    delta = 1.3
    truncation = 20
    resids = RandomState(5).standard_normal(60)
    fiaparch = FIAPARCH(truncation=truncation, delta=None if est_delta else delta)
    params = np.array(FIAPARCH_PARAMS + ([delta] if est_delta else []))
    backcast = fiaparch.backcast(resids)
    var_bounds = fiaparch.variance_bounds(resids)
    analytic = fiaparch.forecast(
        params, resids, backcast, var_bounds, horizon=1, start=0
    )
    rng = Normal(seed=RandomState(0)).simulate([])
    sim = fiaparch.forecast(
        params,
        resids,
        backcast,
        var_bounds,
        horizon=2,
        start=0,
        method="simulation",
        simulations=5,
        rng=rng,
    )
    assert sim.forecast_paths is not None
    assert_allclose(
        sim.forecast_paths[:, :, 0],
        np.tile(analytic.forecasts[:, :1], (1, 5)),
        rtol=1e-10,
    )
    expected = _hand_fiaparch_sigma2(
        resids, FIAPARCH_PARAMS, delta, truncation, backcast
    )
    assert_allclose(analytic.forecasts[:-1, 0], expected[1:], rtol=1e-10)


def test_fiaparch_minimal(setup):
    fiaparch = FIAPARCH(p=0, q=0)

    assert fiaparch.num_params == 4  # omega, d, gamma, delta

    names = fiaparch.parameter_names()
    assert names == ["omega", "d", "gamma", "delta"]

    bounds = fiaparch.bounds(setup.resids)
    assert len(bounds) == 4

    a, b = fiaparch.constraints()
    # FIGARCH block: omega > 0, d > 0, d < 1 => 3 rows
    # gamma: 2 rows, delta: 2 rows => total 7
    assert a.shape == (7, 4)
    assert b.shape == (7,)

    sv = fiaparch.starting_values(setup.resids)
    assert sv.shape[0] == 4

    backcast = fiaparch.backcast(setup.resids)
    var_bounds = fiaparch.variance_bounds(setup.resids)
    # omega, d, gamma, delta
    parameters = np.array([1.0, 0.4, -0.3, 1.5])
    sigma2 = np.zeros_like(setup.sigma2)
    fiaparch.compute_variance(parameters, setup.resids, sigma2, backcast, var_bounds)
    assert np.all(np.isfinite(sigma2))

    cond_var_direct = np.zeros_like(setup.sigma2)
    sigma_delta_direct = np.zeros_like(setup.sigma2)
    fig_params = parameters[:2]  # omega, d (no phi, no beta)
    gamma = parameters[2]
    delta = parameters[3]
    recpy.fiaparch_recursion_python(
        fig_params,
        setup.resids,
        np.abs(setup.resids),
        cond_var_direct,
        sigma_delta_direct,
        0,
        0,
        setup.t,
        1000,
        backcast,
        var_bounds,
        gamma,
        delta,
    )
    assert_allclose(sigma2, cond_var_direct)


def test_fiaparch_errors(setup):
    delta_rule = r"delta must be a finite float in \(0.05, 4\)"
    with pytest.raises(ValueError, match=r"truncation must be an integer >= 1"):
        FIAPARCH(truncation=-1)
    with pytest.raises(ValueError, match=r"p must be an integer in \[0, 1\]"):
        FIAPARCH(p=2)
    with pytest.raises(ValueError, match=r"q must be an integer in \[0, 1\]"):
        FIAPARCH(q=-1)
    with pytest.raises(ValueError, match=r"o must be an integer in \[0, 1\]"):
        FIAPARCH(o=2)
    with pytest.raises(ValueError, match=delta_rule):
        FIAPARCH(delta=0.0)
    with pytest.raises(ValueError, match=delta_rule):
        FIAPARCH(delta=4.1)
    with pytest.raises(TypeError, match=delta_rule):
        FIAPARCH(delta="a")


@pytest.mark.parametrize("p", [0, 1])
@pytest.mark.parametrize("o", [0, 1])
@pytest.mark.parametrize("q", [0, 1])
def test_fiaparch_str(setup, p, o, q):
    fiaparch = FIAPARCH(p=p, o=o, q=q)
    s = str(fiaparch).lower()
    assert "arch" in s
    assert f"q: {q}" in s
    assert f"p: {p}" in s
    assert f"o: {o}" in s
    assert "delta:" not in s


@pytest.mark.parametrize("delta", [None, 1.5])
def test_fiaparch_updater_reduce_setstate(setup, delta):
    fiaparch = FIAPARCH(truncation=300, delta=delta)
    params = [0.1, 0.2, 0.4, 0.2, -0.3]
    if delta is None:
        params.append(1.5)
    parameters = np.array(params)
    backcast = fiaparch.backcast(setup.resids)
    var_bounds = fiaparch.variance_bounds(setup.resids)

    sigma2 = np.zeros_like(setup.sigma2)
    fiaparch.compute_variance(parameters, setup.resids, sigma2, backcast, var_bounds)

    updater = fiaparch.volatility_updater
    updater.initialize_update(parameters, backcast, setup.t)
    sigma2_pre = np.zeros_like(setup.sigma2)
    for t in range(setup.t):
        updater._update_tester(t, parameters, setup.resids, sigma2_pre, var_bounds)

    cls, init_args, state = updater.__reduce__()
    restored = cls(*init_args)
    restored.__setstate__(state)
    sigma2_post = np.zeros_like(setup.sigma2)
    for t in range(setup.t):
        restored._update_tester(t, parameters, setup.resids, sigma2_post, var_bounds)

    assert_allclose(sigma2_post, sigma2_pre)


def _full_grid_starting_values(vol, resids):
    # The original search: every (alpha, gamma, persistence) in the 4 x 4 x 4 grid,
    # each scored with compute_variance, the first maximum wins
    p, o, q, power = vol.p, vol.o, vol.q, vol.power
    alphas = [0.01, 0.05, 0.1, 0.2]
    persistences = [0.5, 0.7, 0.9, 0.98]
    target = np.mean(np.absolute(resids) ** power)
    scale = np.mean(resids**2) / (target ** (2.0 / power))
    target *= scale ** (power / 2)
    var_bounds = vol.variance_bounds(resids)
    backcast = vol.backcast(resids)
    svs, llfs = [], []
    for alpha, asym, persistence in itertools.product(alphas, alphas, persistences):
        sv = (1.0 - persistence) * target * np.ones(p + o + q + 1)
        remaining = persistence
        if p > 0:
            sv[1 : 1 + p] = alpha / p
            remaining -= alpha
        if o > 0:
            sv[1 + p : 1 + p + o] = asym / o
            remaining -= asym / 2.0
        if q > 0:
            sv[1 + p + o : 1 + p + o + q] = remaining / q
        sigma2 = np.zeros(resids.shape[0])
        vol.compute_variance(sv, resids, sigma2, backcast, var_bounds)
        svs.append(sv)
        llfs.append(Normal().loglikelihood([], resids, sigma2))
    return svs[int(np.argmax(llfs))]


@pytest.mark.parametrize(
    ("p", "o", "q", "power"),
    [
        (1, 0, 1, 2.0),
        (1, 1, 1, 2.0),
        (2, 0, 2, 2.0),
        (1, 0, 1, 1.0),
        (1, 1, 1, 1.0),
        (0, 1, 1, 2.0),
        (1, 0, 0, 2.0),
    ],
)
def test_garch_starting_values_match_full_grid(setup, p, o, q, power):
    vol = GARCH(p=p, o=o, q=q, power=power)
    resids = setup.resids * np.sqrt(np.linspace(0.5, 2.0, setup.t))
    assert_equal(vol.starting_values(resids), _full_grid_starting_values(vol, resids))


@pytest.mark.parametrize(
    ("p", "o", "q", "expected"),
    [(1, 0, 1, 16), (0, 1, 1, 16), (1, 1, 1, 64), (2, 0, 2, 16), (1, 0, 0, 16)],
)
def test_garch_starting_values_score_distinct_candidates(setup, p, o, q, expected):
    # alpha is unused when p is 0 and gamma when o is 0, so only the distinct
    # candidates of the 4 x 4 x 4 grid are scored, each once
    scored = []

    class RecordingGARCH(GARCH):
        def compute_variance(self, parameters, resids, sigma2, backcast, var_bounds):
            scored.append(tuple(parameters))
            return super().compute_variance(
                parameters, resids, sigma2, backcast, var_bounds
            )

    RecordingGARCH(p=p, o=o, q=q).starting_values(setup.resids)
    num_scored, num_distinct = len(scored), len(set(scored))
    assert num_scored == expected
    assert num_distinct == expected


@pytest.mark.parametrize(
    ("p", "o", "q", "t"),
    [
        (5, 0, 1, 3),
        (1, 5, 1, 3),
        (1, 0, 5, 3),
        (4, 5, 6, 2),
        (4, 0, 1, 1),
        (4, 0, 1, 3),
    ],
)
def test_egarch_simulation_forecast_short_sample(p, o, q, t):
    egarch = EGARCH(p=p, o=o, q=q)
    params = np.concatenate(
        (
            [0.05],
            np.full(p, 0.1 / max(p, 1)),
            np.full(o, -0.05 / max(o, 1)),
            np.full(q, 0.7 / max(q, 1)),
        )
    )
    resids = np.linspace(-0.5, 0.7, t)
    backcast = egarch.backcast(resids)
    var_bounds = egarch.variance_bounds(resids)

    horizon = 3
    simulations = 6
    rng = np.random.default_rng(12345)
    draws = rng.standard_normal((t, simulations, horizon))
    call_idx = 0

    def deterministic_rng(shape):
        nonlocal call_idx
        out = draws[call_idx]
        assert out.shape == shape
        call_idx += 1
        return out

    sim = egarch.forecast(
        params,
        resids,
        backcast,
        var_bounds,
        start=0,
        horizon=horizon,
        method="simulation",
        simulations=simulations,
        rng=deterministic_rng,
    )
    analytic = egarch.forecast(
        params, resids, backcast, var_bounds, start=0, horizon=1, method="analytic"
    )

    assert sim.forecasts.shape == (t, horizon)
    assert sim.forecast_paths is not None
    assert sim.shocks is not None
    assert sim.forecast_paths.shape == (t, simulations, horizon)
    assert sim.shocks.shape == (t, simulations, horizon)
    assert np.all(np.isfinite(sim.forecast_paths))
    assert np.all(sim.forecast_paths > 0.0)
    assert_allclose(
        sim.forecast_paths[:, :, 0],
        np.tile(analytic.forecasts, (1, simulations)),
        rtol=1e-12,
    )

    # Verify multi-step paths directly against the EGARCH recursion with
    # backcast / unconditional initial values for pre-sample lags.
    sigma2 = np.zeros(t)
    egarch.compute_variance(params, resids, sigma2, backcast, var_bounds)
    lnsigma2 = np.log(sigma2)
    std_e = resids / np.sqrt(sigma2)
    sqrt2pi = np.sqrt(2.0 / np.pi)

    expected_paths = np.empty((t, simulations, horizon))
    for origin in range(t):
        for s in range(simulations):
            hist_lnsigma2 = list(lnsigma2[: origin + 1])
            hist_e = list(std_e[: origin + 1])
            for h in range(horizon):
                val = params[0]
                loc = 1
                for k in range(p):
                    idx = origin + h - k
                    abs_e_lag = abs(hist_e[idx]) if idx >= 0 else sqrt2pi
                    val += params[loc] * (abs_e_lag - sqrt2pi)
                    loc += 1
                for k in range(o):
                    idx = origin + h - k
                    e_lag = hist_e[idx] if idx >= 0 else 0.0
                    val += params[loc] * e_lag
                    loc += 1
                for k in range(q):
                    idx = origin + h - k
                    lns2_lag = hist_lnsigma2[idx] if idx >= 0 else backcast
                    val += params[loc] * lns2_lag
                    loc += 1
                hist_lnsigma2.append(val)
                hist_e.append(draws[origin, s, h])
                expected_paths[origin, s, h] = np.exp(val)

    assert_allclose(sim.forecast_paths, expected_paths, rtol=1e-12)
    assert_allclose(sim.forecasts, expected_paths.mean(axis=1), rtol=1e-12)
    assert_allclose(sim.shocks, np.sqrt(expected_paths) * draws, rtol=1e-12)


def test_egarch_bootstrap_forecast_short_sample():
    p, o, q = 105, 0, 1
    t = 102
    start = 100
    egarch = EGARCH(p=p, o=o, q=q)
    params = np.concatenate(([0.05], np.full(p, 0.1 / p), [0.7]))
    resids = np.random.default_rng(42).standard_normal(t)
    backcast = egarch.backcast(resids)
    var_bounds = egarch.variance_bounds(resids)

    boot = egarch.forecast(
        params,
        resids,
        backcast,
        var_bounds,
        start=start,
        horizon=1,
        method="bootstrap",
        simulations=5,
        random_state=RandomState(0),
    )
    analytic = egarch.forecast(
        params, resids, backcast, var_bounds, start=start, horizon=1, method="analytic"
    )

    assert boot.forecasts.shape == (t - start, 1)
    assert boot.forecast_paths is not None
    assert_allclose(
        boot.forecast_paths[:, :, 0],
        np.tile(analytic.forecasts, (1, 5)),
        rtol=1e-12,
    )
