import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest
from scipy import integrate, stats

from arch.data import sp500
from arch.univariate import ARX, ARCHInMean, Normal
from arch.univariate.recursions_python import ARCHInMeanRecursion
from arch.univariate.volatility import (
    APARCH,
    ARCH,
    EGARCH,
    FIAPARCH,
    FIGARCH,
    GARCH,
    HARCH,
    NGARCH,
    ConstantVariance,
    EWMAVariance,
    FixedVariance,
    MIDASHyperbolic,
    RiskMetrics2006,
)

SP500 = 100 * sp500.load()["Adj Close"].pct_change().dropna()
SP500 = SP500.iloc[SP500.shape[0] // 2 :]
RANDOMSTATE = np.random.RandomState(12349876)
X = pd.DataFrame(
    RANDOMSTATE.standard_normal((SP500.shape[0], 2)), columns=[0, 1], index=SP500.index
)

# FIAPARCH intentionally left out
SUPPORTED = [
    HARCH,
    ARCH,
    GARCH,
    EWMAVariance,
    MIDASHyperbolic,
    FIGARCH,
    RiskMetrics2006,
    EGARCH,
    NGARCH,
]


def test_exceptions():
    with pytest.raises(TypeError, match=r"form must be 'log', 'vol', 'var' or a "):
        ARCHInMean(SP500, form=0 + 3j, volatility=GARCH())
    with pytest.raises(ValueError, match=r"form must be 'log', 'vol', 'var' or a "):
        ARCHInMean(SP500, form=0, volatility=GARCH())
    with pytest.raises(ValueError, match=r"form must be 'log', 'vol', 'var' or a "):
        ARCHInMean(SP500, form="unknown", volatility=GARCH())


@pytest.mark.parametrize("form_and_id", [("vol", 1), ("var", 2), ("log", 0), (1.5, 3)])
def test_formid(form_and_id):
    form, form_id = form_and_id
    mod = ARCHInMean(SP500, volatility=GARCH(), form=form)
    assert mod.form == form
    assert mod._form_id == form_id

    mod_str = str(mod)
    if isinstance(form, str):
        assert f"form: {form}" in mod_str
        assert "numeric" not in mod_str
    else:
        assert f"form: {form} (numeric)" in mod_str
    assert mod.num_params == 2


@pytest.mark.parametrize("form", ["vol", "var", "log", 1.5])
def test_smoke(form):
    mod = ARCHInMean(SP500, volatility=GARCH(), form=form)
    res = mod.fit(disp=False)
    assert "kappa" in res.params.index
    assert res.params.shape[0] == 5
    assert res.param_cov.shape == (5, 5)
    assert isinstance(res.param_cov, pd.DataFrame)

    fc = res.forecast()
    assert fc.mean.shape == (1, 1)
    assert np.isfinite(fc.mean.values).all()
    assert np.isfinite(fc.variance.values).all()
    assert np.isfinite(fc.residual_variance.values).all()


def test_example_smoke():
    rets = SP500
    gim = ARCHInMean(rets, lags=[1, 2], volatility=GARCH())
    res = gim.fit(disp=False)
    assert res.params.shape[0] == 7


def test_no_constant():
    gim = ARCHInMean(SP500, constant=False, volatility=GARCH())
    res = gim.fit(disp=False)
    assert res.params.shape[0] == 4


@pytest.mark.parametrize("x", [X[0], X])
def test_exog_smoke(x):
    gim = ARCHInMean(SP500, constant=False, volatility=GARCH(), x=x)
    res = gim.fit(disp="off")
    x_shape = 1 if isinstance(x, pd.Series) else x.shape[1]
    assert res.params.shape[0] == 4 + x_shape


@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize("lags", [None, 1])
@pytest.mark.parametrize("x_type", ["frame", "fortran"])
def test_exog_not_c_contiguous(constant, lags, x_type):
    # DataFrames, and some arrays, are F-ordered, and the compiled
    # recursions require C-ordered regressors
    x_f = X if x_type == "frame" else np.asfortranarray(X.to_numpy())
    x_c = np.ascontiguousarray(X.to_numpy())
    mod = ARCHInMean(SP500, x=x_f, lags=lags, constant=constant, volatility=GARCH())
    assert mod.regressors.flags.c_contiguous
    res = mod.fit(disp="off")
    mod_c = ARCHInMean(SP500, x=x_c, lags=lags, constant=constant, volatility=GARCH())
    res_c = mod_c.fit(disp="off")
    assert_allclose(res.params, res_c.params)


def test_simulate():
    normal = Normal(seed=np.random.RandomState(0))
    gim = ARCHInMean(SP500, volatility=GARCH(), distribution=normal)
    res = gim.fit(disp="off")
    sim = gim.simulate(res.params, 1000)
    assert sim.shape == (1000, 3)
    assert "data" in sim
    assert "volatility" in sim
    assert "errors" in sim
    mean = sim.data - sim.errors
    vol = mean - res.params.iloc[0]
    kappa = res.params.iloc[1]
    rescaled_vol = vol / kappa
    np.testing.assert_allclose(rescaled_vol, sim.volatility)
    with pytest.raises(ValueError, match=r"initial_value must be a 1-d array"):
        gim.simulate(res.params, 1000, initial_value=np.array([0.0, 0.0]))


@pytest.mark.slow
def test_fiaparch():
    # Special case for FIAPARCH which is very slow
    aim = ARCHInMean(SP500, volatility=FIAPARCH(), form="log")
    assert isinstance(aim, ARCHInMean)
    sv = np.array(
        [0.051519, 0.019036, 0.102975, 0.188827, 0.528414, 0.600234, 0.999700, 0.894997]
    )
    res = aim.fit(disp=True, starting_values=sv)
    print(res.params)


@pytest.mark.slow
@pytest.mark.parametrize("good_vol", SUPPORTED)
def test_supported(good_vol):
    aim = ARCHInMean(SP500, volatility=good_vol(), form="log")
    assert isinstance(aim, ARCHInMean)
    res = aim.fit(disp=False)
    n = res.params.shape[0]
    assert res.param_cov.shape == (n, n)
    res2 = aim.fit(disp=False, starting_values=res.params)
    assert res2.params.shape == (n,)


def test_egarch_bad_params():
    aim = ARCHInMean(SP500, volatility=EGARCH(), form="log")
    res = aim.fit(disp=False)
    sv = res.params.copy()
    sv["omega"] = 4
    sv["alpha[1]"] = 0.75
    sv["beta[1]"] = 0.999998
    res2 = aim.fit(disp=False, starting_values=sv)
    n = res2.params.shape[0]
    assert res.param_cov.shape == (n, n)
    res3 = aim.fit(disp=False, starting_values=res.params)
    assert res3.params.shape == (n,)


@pytest.mark.parametrize("form", ["log", "vol", 1.5])
def test_simulate_arx(form):
    normal = Normal(seed=np.random.RandomState(0))
    gim = ARCHInMean(
        SP500,
        constant=False,
        lags=2,
        volatility=GARCH(),
        distribution=normal,
        x=X,
        form=form,
    )
    res = gim.fit(disp="off")
    sim = gim.simulate(res.params, 1000, x=X.iloc[:1500], initial_value=0.0)
    assert sim.shape == (1000, 3)
    assert "data" in sim
    assert "volatility" in sim
    assert "errors" in sim
    gim.simulate(res.params, 1000, x=X.iloc[:1500], initial_value=np.zeros(2))


@pytest.mark.slow
@pytest.mark.parametrize("m", [22, 33])
@pytest.mark.parametrize("asym", [True, False])
def test_alt_parameterizations(asym, m):
    mod = ARCHInMean(SP500, volatility=MIDASHyperbolic(m=m, asym=asym))
    res = mod.fit(disp=False)
    assert res.params.shape[0] == 5 + asym
    res2 = mod.fit(disp=False)
    np.testing.assert_allclose(res.params, res2.params)


def test_not_updateable():
    class NonUpdateableGARCH(GARCH):
        _updatable = False

        def __init__(self):
            super().__init__()
            self._volatility_updater = None

    nug = NonUpdateableGARCH()
    with pytest.raises(
        NotImplementedError, match=r"Subclasses may optionally implement"
    ):
        _ = nug.volatility_updater
    with pytest.raises(ValueError, match=r"The volatility process"):
        _ = ARCHInMean(SP500, volatility=nug)


@pytest.mark.parametrize(
    "volatility",
    [None, ConstantVariance(), FixedVariance(np.ones(SP500.shape[0])), APARCH()],
    ids=["default", "constant", "fixed", "aparch"],
)
def test_no_updater(volatility):
    with pytest.raises(ValueError, match=r"not updateable.*, ``volatility=GARCH\(\)``"):
        ARCHInMean(SP500, volatility=volatility)


def test_wrong_process():

    with pytest.raises(TypeError, match=r"updater must be a VolatilityUpdater"):
        ARCHInMeanRecursion(updater=object())


IN_MEAN_FORMS = ["log", "vol", "var", 1.5]
IN_MEAN_FORM_IDS = ["log", "vol", "var", "power-1.5"]
IN_MEAN_SPECS = [
    {"lags": None, "x": None},
    {"lags": [1], "x": None},
    {"lags": [1, 2], "x": X},
]
IN_MEAN_SPEC_IDS = ["constant", "ar1", "ar12-x"]


def _in_mean_function(form, sigma2):
    """The form of the conditional variance in the mean, from the documentation"""
    if form == "log":
        return np.log(sigma2)
    elif form == "vol":
        return np.sqrt(sigma2)
    elif form == "var":
        return sigma2
    return sigma2 ** (form / 2.0)


def _in_mean_reference(y, lags, x, form, params, backcast):
    """
    Direct implementation of a GARCH(1,1)-in-mean model

    y_t = mu + sum_i phi_i y_{t-i} + gamma'x_t + kappa g(sigma2_t) + e_t
    sigma2_t = omega + alpha e_{t-1}^2 + beta sigma2_{t-1}

    sigma2_0 = omega + (alpha + beta) * backcast
    params are ordered (mean parameters, kappa, omega, alpha, beta)
    """
    y = np.asarray(y, dtype=float)
    max_lag = 0 if lags is None else max(lags)
    nobs = y.shape[0] - max_lag
    columns = [np.ones(nobs)]
    columns.extend(y[max_lag - lag : y.shape[0] - lag] for lag in lags or [])
    if x is not None:
        columns.extend(np.asarray(x, dtype=float)[max_lag:].T)
    regressors = np.column_stack(columns)
    k = regressors.shape[1]
    mean_params, kappa = params[:k], params[k]
    omega, alpha, beta = params[k + 1 :]
    y_fit = y[max_lag:]

    eps = np.empty(nobs)
    sigma2 = np.empty(nobs)
    for t in range(nobs):
        if t == 0:
            sigma2[t] = omega + (alpha + beta) * backcast
        else:
            sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
        eps[t] = (
            y_fit[t]
            - regressors[t] @ mean_params
            - kappa * _in_mean_function(form, sigma2[t])
        )
    return y_fit, eps, sigma2


def _assert_in_mean_result(res, mod, spec, form, params):
    max_lag = 0 if spec["lags"] is None else max(spec["lags"])
    y_fit, eps, sigma2 = _in_mean_reference(
        SP500.to_numpy(), spec["lags"], spec["x"], form, params, mod._backcast
    )
    resid = np.asarray(res.resid)
    vol = np.asarray(res.conditional_volatility)
    assert np.all(np.isnan(resid[:max_lag]))
    assert np.all(np.isnan(vol[:max_lag]))
    assert_allclose(resid[max_lag:], eps, rtol=1e-8, atol=1e-10)
    assert_allclose(vol[max_lag:], np.sqrt(sigma2), rtol=1e-8)
    assert_allclose(
        np.asarray(res.std_resid)[max_lag:], eps / np.sqrt(sigma2), rtol=1e-8
    )

    # Internal consistency: the log-likelihood of the reported residuals and
    # volatility, using an independent normal density, is the log-likelihood
    llf = stats.norm.logpdf(resid[max_lag:], scale=vol[max_lag:]).sum()
    assert_allclose(llf, res.loglikelihood, rtol=1e-8)
    return y_fit, eps


@pytest.mark.parametrize("spec", IN_MEAN_SPECS, ids=IN_MEAN_SPEC_IDS)
@pytest.mark.parametrize("form", IN_MEAN_FORMS, ids=IN_MEAN_FORM_IDS)
def test_in_mean_resid_and_volatility(form, spec):
    # The in-mean term was previously omitted from resid, conditional_volatility
    # and R-squared although it was correctly part of the log-likelihood
    mod = ARCHInMean(SP500, volatility=GARCH(), form=form, **spec)
    res = mod.fit(disp="off")
    assert abs(res.params["kappa"]) > 1e-3
    y_fit, eps = _assert_in_mean_result(res, mod, spec, form, res.params.to_numpy())

    tss = np.sum((y_fit - y_fit.mean()) ** 2)
    assert_allclose(res.rsquared, 1.0 - np.sum(eps**2) / tss, rtol=1e-8, atol=1e-10)
    assert_allclose(res.resid.mean(), eps.mean(), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("spec", IN_MEAN_SPECS, ids=IN_MEAN_SPEC_IDS)
@pytest.mark.parametrize("form", IN_MEAN_FORMS, ids=IN_MEAN_FORM_IDS)
def test_in_mean_fix_resid_and_volatility(form, spec):
    mod = ARCHInMean(SP500, volatility=GARCH(), form=form, **spec)
    k = 1 + (0 if spec["lags"] is None else len(spec["lags"]))
    k += 0 if spec["x"] is None else spec["x"].shape[1]
    params = np.r_[np.full(k, 0.02), 0.15, 0.05, 0.08, 0.9]
    res = mod.fix(params)
    _assert_in_mean_result(res, mod, spec, form, params)


@pytest.mark.parametrize("form", ["log", "vol", 1.5])
@pytest.mark.parametrize(("nobs", "burn"), [(2, 0), (2, 1), (1, 2)])
def test_simulate_short_path_vector_initial_value(form, nobs, burn):
    gim = ARCHInMean(lags=4, volatility=GARCH(), form=form)
    params = np.array([0.1, 0.2, 0.1, 0.05, 0.05, 0.1, 0.1, 0.1, 0.8])
    initial = np.array([1.0, 2.0, 3.0, 4.0])
    sim = gim.simulate(params, nobs=nobs, burn=burn, initial_value=initial)
    full = gim.simulate(params, nobs=6, burn=0, initial_value=initial)
    assert sim.shape == (nobs, 3)
    assert_allclose(sim["data"].to_numpy(), initial[burn : burn + nobs])
    assert_allclose(
        sim["data"].to_numpy(), full["data"].iloc[burn : burn + nobs].to_numpy()
    )


@pytest.mark.parametrize("process", [GARCH, EGARCH])
def test_reassign_volatility_matches_fresh(process):
    y = SP500.iloc[-400:]
    mod = ARCHInMean(y, lags=1, volatility=GARCH())
    first = mod.fit(disp="off", backcast=1.5)
    mod.volatility = process(1, 1, 1)

    fresh = ARCHInMean(y, lags=1, volatility=process(1, 1, 1))
    result = mod.fit(disp="off")
    expected = fresh.fit(disp="off")
    assert_allclose(result.params, expected.params)
    assert_allclose(result.loglikelihood, expected.loglikelihood)
    assert_allclose(result.conditional_volatility, expected.conditional_volatility)
    assert_allclose(mod.fix(expected.params).resid, fresh.fix(expected.params).resid)
    assert isinstance(first.model.volatility, GARCH)
    assert first.model.volatility.o == 0


def test_reassign_volatility_rejects_invalid():
    vol = GARCH()
    mod = ARCHInMean(SP500.iloc[-400:], volatility=vol)
    with pytest.raises(ValueError, match="not updateable"):
        mod.volatility = ConstantVariance()
    with pytest.raises(TypeError, match="volatility"):
        mod.volatility = "GARCH"
    assert mod.volatility is vol
    assert mod._volatility_updater is vol.volatility_updater


FORECAST_Y = SP500.iloc[-300:]
FORECAST_SPECS = [
    {"lags": None, "x": None},
    {"lags": [1], "x": None},
    {"lags": [1, 2], "x": X.iloc[-300:]},
]
FORECAST_VOL_PARAMS = [0.05, 0.08, 0.9]


def _forecast_params(spec):
    """Mean parameters, kappa and the parameters of a GARCH(1,1)"""
    phi = [] if spec["lags"] is None else [0.25, -0.15][: len(spec["lags"])]
    gamma = [] if spec["x"] is None else [0.3, -0.2]
    return np.r_[0.02, phi, gamma, 0.15, FORECAST_VOL_PARAMS]


def _default_backcast(y, spec):
    """Backcast of fit and fix, which use the OLS residuals of the mean model"""
    y = np.asarray(y, dtype=float)
    lags = spec["lags"] or []
    max_lag = max(lags, default=0)
    columns = [np.ones(y.shape[0] - max_lag)]
    columns.extend(y[max_lag - lag : y.shape[0] - lag] for lag in lags)
    if spec["x"] is not None:
        columns.extend(np.asarray(spec["x"])[max_lag:].T)
    regressors = np.column_stack(columns)
    lhs = y[max_lag:]
    resid = lhs - regressors @ np.linalg.lstsq(regressors, lhs, rcond=None)[0]
    weights = 0.94 ** np.arange(75)
    return weights @ resid[:75] ** 2 / weights.sum()


def _in_mean_forecasts(y, spec, form, params, backcast, horizon, x_fcast=None):
    """
    Forecasts of the GARCH(1,1)-in-mean model in _in_mean_reference from each origin

    These are exact for horizon 1 and, if form is "var", for all horizons. Returns
    the forecasts of the mean, the variance and the variance of the residuals. The
    first origin is the first observation that has a residual.
    """
    _, eps, sigma2 = _in_mean_reference(
        y, spec["lags"], spec["x"], form, params, backcast
    )
    y = np.asarray(y, dtype=float)
    lags = spec["lags"] or []
    max_lag = max(lags, default=0)
    phi = params[1 : 1 + len(lags)]
    gamma = params[1 + len(lags) : -4]
    kappa, omega, alpha, beta = params[-4:]
    # Effect of a shock on y after j periods
    psi = [1.0]
    for j in range(1, horizon):
        psi.append(
            sum(p * psi[j - lag] for p, lag in zip(phi, lags, strict=True) if j >= lag)
        )
    shape = (eps.shape[0], horizon)
    mean, variance, resid_variance = np.empty(shape), np.empty(shape), np.empty(shape)
    for i in range(shape[0]):
        path = list(y[: max_lag + i + 1])
        value = omega + alpha * eps[i] ** 2 + beta * sigma2[i]
        for h in range(horizon):
            if h > 0:
                value = omega + (alpha + beta) * value
            resid_variance[i, h] = value
            expected = params[0] + kappa * _in_mean_function(form, value)
            expected += sum(p * path[-lag] for p, lag in zip(phi, lags, strict=True))
            if x_fcast is not None:
                expected += gamma @ x_fcast[:, i, h]
            path.append(expected)
            mean[i, h] = expected
            variance[i, h] = sum(
                psi[h - j] ** 2 * resid_variance[i, j] for j in range(h + 1)
            )
    return mean, variance, resid_variance


def _x_forecasts(spec, norigin, horizon):
    if spec["x"] is None:
        return None
    return np.random.RandomState(0).standard_normal((2, norigin, horizon))


def _assert_forecasts(fcast, expected, slc=slice(None), rtol=1e-8):
    mean, variance, resid_variance = expected
    assert_allclose(fcast.mean, mean[slc], rtol=rtol, atol=1e-10)
    assert_allclose(fcast.variance, variance[slc], rtol=rtol)
    assert_allclose(fcast.residual_variance, resid_variance[slc], rtol=rtol)


@pytest.mark.parametrize("method", ["analytic", "simulation"])
@pytest.mark.parametrize("spec", FORECAST_SPECS, ids=IN_MEAN_SPEC_IDS)
@pytest.mark.parametrize("form", IN_MEAN_FORMS, ids=IN_MEAN_FORM_IDS)
def test_forecast_one_step(form, spec, method):
    # The variance is known one step ahead, so the forecast is exact
    params = _forecast_params(spec)
    mod = ARCHInMean(FORECAST_Y, volatility=GARCH(), form=form, **spec)
    backcast = _default_backcast(FORECAST_Y, spec)
    first = max(spec["lags"] or [0])
    x = _x_forecasts(spec, 300 - first, 1)
    expected = _in_mean_forecasts(FORECAST_Y, spec, form, params, backcast, 1, x)
    kwargs = {"start": first, "method": method, "simulations": 3, "x": x}
    fcast = mod.fix(params).forecast(**kwargs)
    assert_frame_equal(fcast.mean, mod.forecast(params, **kwargs).mean)
    assert fcast.mean.index.equals(FORECAST_Y.index[first:])
    _assert_forecasts(fcast, expected)


@pytest.mark.parametrize("spec", FORECAST_SPECS, ids=IN_MEAN_SPEC_IDS)
@pytest.mark.parametrize("form", ["var", 2])
def test_forecast_multi_step_var(form, spec):
    params = _forecast_params(spec)
    res = ARCHInMean(FORECAST_Y, volatility=GARCH(), form=form, **spec).fix(params)
    backcast = _default_backcast(FORECAST_Y, spec)
    first = max(spec["lags"] or [0])
    x = _x_forecasts(spec, 300 - first, 4)
    expected = _in_mean_forecasts(FORECAST_Y, spec, form, params, backcast, 4, x)
    _assert_forecasts(res.forecast(horizon=4, start=first, x=x), expected)


def test_forecast_start_align_reindex():
    spec = FORECAST_SPECS[2]
    params = _forecast_params(spec)
    res = ARCHInMean(FORECAST_Y, volatility=GARCH(), form="var", **spec).fix(params)
    x = _x_forecasts(spec, 298, 3)
    backcast = _default_backcast(FORECAST_Y, spec)
    expected = _in_mean_forecasts(FORECAST_Y, spec, "var", params, backcast, 3, x)

    # The default is the last observation
    _assert_forecasts(res.forecast(horizon=3, x=x[:, -1:]), expected, slice(-1, None))
    start = FORECAST_Y.index[200]
    fcast = res.forecast(horizon=3, x=x[:, 198:], start=start)
    assert fcast.mean.index[0] == start
    _assert_forecasts(fcast, expected, slice(198, None))

    fcast = res.forecast(horizon=3, x=x[:, 198:], start=start, reindex=True)
    assert fcast.mean.index.equals(FORECAST_Y.index)
    assert np.all(np.isnan(fcast.mean.iloc[:200]))
    assert_allclose(fcast.mean.iloc[200:], expected[0][198:], rtol=1e-8)

    fcast = res.forecast(horizon=3, x=x[:, 198:], start=start, align="target")
    for h in range(3):
        actual = fcast.mean.iloc[:, h]
        assert np.all(np.isnan(actual.iloc[: h + 1]))
        assert_allclose(actual.iloc[h + 1 :], expected[0][198 : 297 - h, h], rtol=1e-8)

    # One observation before the first residual is allowed, but has no forecast
    full_x = np.concatenate([x[:, :1], x], axis=1)
    fcast = res.forecast(horizon=3, x=full_x, start=1)
    assert np.all(np.isnan(fcast.mean.iloc[0]))
    _assert_forecasts(res.forecast(horizon=3, x=x, start=2), expected)
    assert_allclose(fcast.mean.iloc[1:], expected[0], rtol=1e-8)
    sim = res.forecast(horizon=3, x=full_x, start=1, method="simulation", simulations=4)
    assert sim.simulations.values.shape == (299, 4, 3)
    assert np.all(np.isnan(sim.simulations.values[0]))
    assert np.all(np.isfinite(sim.simulations.values[1:]))
    with pytest.raises(ValueError, match=r"Due to backcasting.*this value is 1"):
        res.forecast(horizon=3, x=x, start=0)


def test_forecast_last_obs():
    # The backcast only uses the estimation sample, and the forecasts start at its
    # last observation and use the observations that follow
    spec = FORECAST_SPECS[1]
    params = _forecast_params(spec)
    mod = ARCHInMean(FORECAST_Y, lags=1, volatility=GARCH(), form="var")
    res = mod.fix(params, last_obs=100)
    backcast = _default_backcast(FORECAST_Y.iloc[:100], spec)
    expected = _in_mean_forecasts(FORECAST_Y, spec, "var", params, backcast, 2)
    fcast = res.forecast(horizon=2)
    assert fcast.mean.index.equals(FORECAST_Y.index[99:])
    _assert_forecasts(fcast, expected, slice(98, None))
    _assert_forecasts(res.forecast(horizon=2, start=1), expected)


@pytest.mark.parametrize("rescale", [False, True])
@pytest.mark.parametrize("backcast", [None, 9.0])
def test_forecast_fit_backcast_rescale(backcast, rescale):
    spec = FORECAST_SPECS[1]
    factor = 100 if rescale else 1
    mod = ARCHInMean(
        FORECAST_Y / factor, lags=1, volatility=GARCH(), form="var", rescale=rescale
    )
    res = mod.fit(
        disp="off",
        # backcast is in the units of the data
        backcast=None if backcast is None else backcast / factor**2,
        starting_values=_forecast_params(spec),
        options={"maxiter": 0},
        show_warning=False,
    )
    assert res.scale == factor
    params = res.params.to_numpy()
    assert params[2] != 0
    if backcast is None:
        backcast = _default_backcast(FORECAST_Y, spec)
    expected = _in_mean_forecasts(FORECAST_Y, spec, "var", params, backcast, 3)
    # The forecasts have the units of the rescaled data
    _assert_forecasts(res.forecast(horizon=3, start=1), expected)
    vol = res.conditional_volatility.to_numpy()
    fcast = res.forecast(start=1)
    assert_allclose(fcast.residual_variance.iloc[:-1, 0], vol[2:] ** 2, rtol=1e-8)


@pytest.mark.parametrize("volatility", [*SUPPORTED, FIAPARCH])
def test_forecast_continues_fitted_variance(volatility):
    # The one-step forecast is the variance that is used for the next observation
    y = FORECAST_Y.iloc[:60]
    mod = ARCHInMean(y, lags=1, volatility=volatility(), form="log")
    sv = mod.volatility.starting_values(y.to_numpy() - y.mean())
    res = mod.fix(np.r_[0.05, 0.2, 0.1, sv])
    fcast = res.forecast(start=1)
    vol = res.conditional_volatility.to_numpy()
    assert_allclose(fcast.residual_variance.iloc[:-1, 0], vol[2:] ** 2, rtol=1e-8)
    mean = y.to_numpy() - res.resid.to_numpy()
    assert_allclose(fcast.mean.iloc[:-1, 0], mean[2:], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("method", ["simulation", "bootstrap"])
@pytest.mark.parametrize("form", ["log", "vol", "var", 1.5, -1])
def test_forecast_simulation_expected_value(form, method):
    # Two steps ahead, sigma2 = omega + (alpha z^2 + beta) * v where v is the known
    # one-step variance. The expected value of its transformation is an integral
    # over the density of z, or the average over the standardized residuals.
    spec = FORECAST_SPECS[1]
    params = _forecast_params(spec)
    params[-3:] = 0.05, 0.3, 0.6
    kappa, omega, alpha, beta = params[-4:]
    backcast = _default_backcast(FORECAST_Y, spec)
    _, eps, sigma2 = _in_mean_reference(
        FORECAST_Y, spec["lags"], spec["x"], form, params, backcast
    )
    one_step = _in_mean_forecasts(FORECAST_Y, spec, form, params, backcast, 1)
    mean, _, variance = (values[-1, 0] for values in one_step)

    def two_step_variance(z):
        return omega + (alpha * z**2 + beta) * variance

    def in_mean(z):
        return _in_mean_function(form, two_step_variance(z))

    def expectation(func):
        if method == "bootstrap":
            return func(eps / np.sqrt(sigma2)).mean()
        return 2 * integrate.quad(lambda z: func(z) * stats.norm.pdf(z), 0, np.inf)[0]

    expected_in_mean = expectation(in_mean)
    expected = params[0] + params[1] * mean + kappa * expected_in_mean

    simulations = 50_000
    res = ARCHInMean(FORECAST_Y, lags=1, volatility=GARCH(), form=form).fix(params)
    random_state = np.random.RandomState(20270102)
    fcast = res.forecast(
        horizon=2,
        method=method,
        simulations=simulations,
        rng=random_state.standard_normal,
        random_state=random_state,
    )
    # 4 standard errors of the average of the simulated values
    in_mean_var = expectation(lambda z: (in_mean(z) - expected_in_mean) ** 2)
    std_err = kappa * np.sqrt(in_mean_var / simulations)
    assert_allclose(fcast.mean.iloc[0, 0], mean, rtol=1e-8)
    assert_allclose(fcast.mean.iloc[0, 1], expected, rtol=0, atol=4 * std_err)
    if form in ("log", "vol"):
        # The tolerance detects using the transformation of the expected variance
        plug_in = _in_mean_function(form, expectation(two_step_variance))
        assert kappa * (plug_in - expected_in_mean) > 10 * std_err


@pytest.mark.parametrize("form", IN_MEAN_FORMS, ids=IN_MEAN_FORM_IDS)
def test_forecast_simulated_paths(form):
    # The paths computed from the model equations using the same shocks
    spec = FORECAST_SPECS[2]
    params = _forecast_params(spec)
    mu, phi, gamma = params[0], params[1:3], params[3:5]
    kappa, omega, alpha, beta = params[-4:]
    simulations, horizon = 7, 4
    z = np.random.RandomState(1).standard_normal((simulations, horizon))
    x = _x_forecasts(spec, 1, horizon)
    backcast = _default_backcast(FORECAST_Y, spec)
    _, eps, sigma2 = _in_mean_reference(
        FORECAST_Y, [1, 2], spec["x"], form, params, backcast
    )
    values = np.empty((simulations, horizon))
    resid_variances, resids = np.empty_like(values), np.empty_like(values)
    in_mean = np.empty_like(values)
    for i in range(simulations):
        path = list(FORECAST_Y.iloc[-2:])
        s2, e = sigma2[-1], eps[-1]
        for h in range(horizon):
            s2 = omega + alpha * e**2 + beta * s2
            e = np.sqrt(s2) * z[i, h]
            in_mean[i, h] = kappa * _in_mean_function(form, s2)
            value = mu + phi[0] * path[-1] + phi[1] * path[-2] + gamma @ x[:, 0, h]
            path.append(value + in_mean[i, h] + e)
            values[i, h], resid_variances[i, h], resids[i, h] = path[-1], s2, e
    # Expected values use the average of the in-mean term, and 0 for the residuals
    path = list(FORECAST_Y.iloc[-2:])
    for h in range(horizon):
        value = mu + phi[0] * path[-1] + phi[1] * path[-2] + gamma @ x[:, 0, h]
        path.append(value + in_mean[:, h].mean())

    res = ARCHInMean(FORECAST_Y, volatility=GARCH(), form=form, **spec).fix(params)
    fcast = res.forecast(
        horizon=horizon,
        method="simulation",
        simulations=simulations,
        rng=z.reshape,
        x=x,
    )
    assert_allclose(fcast.simulations.values[0], values, rtol=1e-8, atol=1e-10)
    assert_allclose(fcast.simulations.residuals[0], resids, rtol=1e-8, atol=1e-10)
    assert_allclose(fcast.simulations.residual_variances[0], resid_variances, rtol=1e-8)
    assert_allclose(fcast.mean.iloc[0], path[2:], rtol=1e-8, atol=1e-10)
    assert_allclose(fcast.residual_variance.iloc[0], resid_variances.mean(0), rtol=1e-8)


@pytest.mark.parametrize("form", ["log", "vol", 1.5])
def test_forecast_analytic_multi_step_not_available(form):
    params = _forecast_params(FORECAST_SPECS[1])
    mod = ARCHInMean(FORECAST_Y, lags=1, volatility=GARCH(), form=form)
    msg = "Analytic forecasts not available for horizon > 1 when form is not 'var'"
    with pytest.raises(ValueError, match=msg):
        mod.forecast(params, horizon=2)
    assert mod.forecast(params, horizon=1).mean.shape == (1, 1)


def test_forecast_egarch_analytic_horizon():
    mod = ARCHInMean(FORECAST_Y, volatility=EGARCH(), form="var")
    params = [0.02, 0.15, 0.0, 0.1, 0.95]
    assert mod.forecast(params).mean.shape == (1, 1)
    with pytest.raises(ValueError, match="Analytic forecasts not available for hor"):
        mod.forecast(params, horizon=2)


@pytest.mark.parametrize("method", ["analytic", "simulation", "bootstrap"])
def test_forecast_kappa_zero_matches_arx(method):
    params = _forecast_params(FORECAST_SPECS[1])
    params[2] = 0.0
    fcasts = []
    for mod, mod_params in (
        (ARCHInMean(SP500, lags=1, volatility=GARCH(), form="var"), params),
        (ARX(SP500, lags=1, volatility=GARCH()), np.delete(params, 2)),
    ):
        random_state = np.random.RandomState(0)
        fcasts.append(
            mod.forecast(
                mod_params,
                horizon=3,
                method=method,
                simulations=10,
                rng=random_state.standard_normal,
                random_state=random_state,
            )
        )
    for attr in ("mean", "variance", "residual_variance"):
        assert_frame_equal(getattr(fcasts[0], attr), getattr(fcasts[1], attr))


def test_forecast_after_append():
    params = _forecast_params(FORECAST_SPECS[1])
    mod = ARCHInMean(FORECAST_Y.iloc[:-5], lags=1, volatility=GARCH(), form="var")
    mod.fix(params)
    mod.append(FORECAST_Y.iloc[-5:])
    direct = ARCHInMean(FORECAST_Y, lags=1, volatility=GARCH(), form="var")
    fcast = mod.forecast(params, horizon=3, start=1)
    expected = direct.forecast(params, horizon=3, start=1)
    assert_frame_equal(fcast.mean, expected.mean)
    assert_frame_equal(fcast.variance, expected.variance)
