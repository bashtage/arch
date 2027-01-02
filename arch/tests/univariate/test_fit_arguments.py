import datetime as dt
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

import arch.data.sp500
from arch.univariate import (
    ARX,
    EGARCH,
    GARCH,
    ARCHInMean,
    ConstantMean,
    FixedVariance,
    MAMean,
    RiskMetrics2006,
    arch_model,
)
from arch.utility.exceptions import ConvergenceWarning, StartingValueWarning


@pytest.fixture(scope="module")
def returns():
    rs = np.random.RandomState(20241016)
    return pd.Series(
        rs.standard_t(5, 600), index=pd.date_range("2000-01-01", periods=600)
    )


@pytest.fixture(scope="module")
def default_start_params(returns):
    # With maxiter=0 the optimizer returns the starting values it was given
    res = arch_model(returns).fit(
        disp="off", options={"maxiter": 0}, show_warning=False
    )
    return res.params


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param([0.0, -5.0, 0.5, 0.5], id="outside-bounds"),
        pytest.param([0.0, 0.1, 0.7, 0.6], id="violates-constraint"),
    ],
)
def test_invalid_starting_values_ignored(returns, default_start_params, bad):
    mod = arch_model(returns)
    with pytest.warns(StartingValueWarning, match="will be ignored"):
        res = mod.fit(
            disp="off", starting_values=bad, options={"maxiter": 0}, show_warning=False
        )
    assert_allclose(res.params, default_start_params)


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param([0.0, 0.1, 0.1], id="too-short"),
        pytest.param([0.0, 0.1, 0.1, 0.1, 0.1, 0.1], id="too-long"),
    ],
)
def test_starting_values_of_wrong_length_raise(returns, bad):
    mod = arch_model(returns)
    with pytest.raises(ValueError, match=r"starting_values must be .*shape \(4,\)"):
        mod.fit(disp="off", starting_values=bad)


def test_starting_values_with_nan_raise(returns):
    mod = arch_model(returns)
    with pytest.raises(ValueError, match=r"starting_values must be .*; got 1 NaN"):
        mod.fit(disp="off", starting_values=[0.0, np.nan, 0.1, 0.1])


def test_valid_starting_values_used(returns):
    mod = arch_model(returns)
    sv = np.array([0.05, 0.02, 0.1, 0.8])
    res = mod.fit(
        disp="off", starting_values=sv, options={"maxiter": 0}, show_warning=False
    )
    assert_allclose(res.params, sv)


def test_failed_optimizer_returns_best_point():
    # The optimizer can fail for this sample after it leaves the region of the
    # optimum. The result is then at least as good as the first iterate.
    sp500 = 100 * arch.data.sp500.load()["Adj Close"].pct_change().dropna()
    mod = ConstantMean(sp500.iloc[750:1750], volatility=EGARCH(2, 2, 2))
    first = mod.fit(disp="off", show_warning=False, options={"maxiter": 1})
    res = mod.fit(disp="off", show_warning=False)
    assert res.loglikelihood >= first.loglikelihood


def test_invalid_starting_values_fit_matches_default_fit(returns):
    mod = arch_model(returns)
    ref = mod.fit(disp="off")
    with pytest.warns(StartingValueWarning):
        res = mod.fit(disp="off", starting_values=[0.0, -5.0, 0.5, 0.5])
    assert_allclose(res.params, ref.params, rtol=1e-6)
    assert_allclose(res.loglikelihood, ref.loglikelihood, rtol=1e-8)


@pytest.fixture(scope="module", params=["daily", "monthly-period"])
def indexed(request):
    rs = np.random.RandomState(7)
    if request.param == "daily":
        index = pd.date_range("2000-01-01", periods=200, freq="D")
    else:
        index = pd.period_range("2000-01", periods=200, freq="M")
    return pd.Series(rs.standard_normal(200), index=index)


def cutoff_values(index, loc):
    """Equivalent ways to give location loc as a cutoff, with the expected type"""
    if isinstance(index, pd.PeriodIndex):
        period = index[loc]
        stamp = period.start_time
    else:
        stamp = index[loc]
        period = pd.Period(stamp, freq="D")
    return {
        "int": loc,
        "np-int": np.int64(loc),
        "timestamp": stamp,
        "datetime": stamp.to_pydatetime(),
        "datetime64": stamp.to_datetime64(),
        "date": stamp.date(),
        "period": period,
        "str": stamp.strftime("%Y-%m-%d"),
    }


CUTOFF_KINDS = [
    "int",
    "np-int",
    "timestamp",
    "datetime",
    "datetime64",
    "date",
    "period",
    "str",
]


@pytest.mark.parametrize("kind", CUTOFF_KINDS)
def test_fit_first_last_obs_types(indexed, kind):
    mod = ConstantMean(indexed)
    first, last = 20, 150
    cutoffs_first = cutoff_values(indexed.index, first)
    cutoffs_last = cutoff_values(indexed.index, last)
    res = mod.fit(
        disp="off", first_obs=cutoffs_first[kind], last_obs=cutoffs_last[kind]
    )
    assert res.fit_start == first
    assert res.fit_stop == last
    assert res.nobs == last - first
    assert_allclose(res.params["mu"], indexed.iloc[first:last].mean())


@pytest.mark.parametrize("kind", CUTOFF_KINDS)
def test_fit_garch_first_obs_types(indexed, kind):
    mod = ConstantMean(indexed, volatility=GARCH())
    first = 20
    res = mod.fit(disp="off", first_obs=cutoff_values(indexed.index, first)[kind])
    ref = mod.fit(disp="off", first_obs=first)
    assert res.fit_start == first
    assert_allclose(res.params, ref.params)


@pytest.mark.parametrize("kind", CUTOFF_KINDS)
def test_fix_first_last_obs_types(indexed, kind):
    mod = ConstantMean(indexed, volatility=GARCH())
    params = [0.0, 0.1, 0.1, 0.8]
    res = mod.fix(
        params,
        first_obs=cutoff_values(indexed.index, 30)[kind],
        last_obs=cutoff_values(indexed.index, 120)[kind],
    )
    # Residuals are only available in the sample, and last_obs is exclusive
    used = np.flatnonzero(res.resid.notna().to_numpy())
    assert (used[0], used[-1] + 1) == (30, 120)


@pytest.mark.parametrize("kind", CUTOFF_KINDS)
def test_forecast_start_types(indexed, kind):
    res = ConstantMean(indexed, volatility=GARCH()).fit(disp="off")
    ref = res.forecast(start=150, reindex=False)
    fcast = res.forecast(start=cutoff_values(indexed.index, 150)[kind], reindex=False)
    assert fcast.mean.shape[0] == indexed.shape[0] - 150
    assert_allclose(fcast.mean.to_numpy(), ref.mean.to_numpy())
    assert_allclose(fcast.variance.to_numpy(), ref.variance.to_numpy())


@pytest.mark.parametrize(
    "tz", [None, "UTC", "Europe/London", "Asia/Tokyo", "America/New_York"]
)
def test_dates_are_in_time_zone_of_index(returns, tz):
    # The same rows are selected in any time zone, in winter and in summer
    y = returns.tz_localize(tz)
    res = ConstantMean(y).fit(disp="off", first_obs="2000-01-01", last_obs="2001-07-01")
    assert res.fit_start == 0
    assert res.fit_stop == returns.index.get_loc("2001-07-01")
    fcast = res.forecast(start="2000-07-01")
    assert fcast.mean.index[0] == y.index[returns.index.get_loc("2000-07-01")]


@pytest.mark.parametrize("kind", ["date", "period", "datetime"])
def test_ma_mean_cutoff_types(indexed, kind):
    mod = MAMean(indexed, lags=1)
    cutoffs = cutoff_values(indexed.index, 20)
    res = mod.fit(disp="off", first_obs=cutoffs[kind])
    assert res.fit_start == 20
    fcast = res.forecast(start=cutoff_values(indexed.index, 150)[kind], reindex=False)
    assert fcast.mean.shape[0] == indexed.shape[0] - 150


@pytest.mark.parametrize(
    "bad",
    [
        10.0,
        np.float64(10),
        np.float32(10),
        [10],
        (10,),
        {"a": 1},
        1 + 2j,
        b"2000-01-05",
        np.array([10]),
    ],
    ids=[
        "float",
        "np-float64",
        "np-float32",
        "list",
        "tuple",
        "dict",
        "complex",
        "bytes",
        "array",
    ],
)
def test_unsupported_cutoff_types(returns, bad):
    mod = ConstantMean(returns, volatility=GARCH())
    with pytest.raises(TypeError, match="first_obs must be an integer position"):
        mod.fit(disp="off", first_obs=bad)
    with pytest.raises(TypeError, match="last_obs must be an integer position"):
        mod.fit(disp="off", last_obs=bad)
    with pytest.raises(TypeError, match="first_obs must be an integer position"):
        mod.fix([0.0, 0.1, 0.1, 0.8], first_obs=bad)
    res = mod.fit(disp="off")
    with pytest.raises(TypeError, match="start must be an integer position"):
        res.forecast(start=bad)
    with pytest.raises(TypeError, match="first_obs must be an integer position"):
        MAMean(returns, lags=1).fit(disp="off", first_obs=bad)


@pytest.mark.parametrize(
    "value",
    ["2000-01-05", dt.date(2000, 1, 5), pd.Period("2000-01-05")],
    ids=["str", "date", "period"],
)
def test_date_cutoff_requires_datetime_index(value):
    y = np.random.RandomState(3).standard_normal(100)
    with pytest.raises(ValueError, match="first_obs must be an integer position"):
        ConstantMean(y).fit(disp="off", first_obs=value)
    with pytest.raises(ValueError, match="first_obs must be an integer position"):
        ConstantMean(pd.Series(y)).fit(disp="off", first_obs=value)
    res = ConstantMean(y).fit(disp="off")
    with pytest.raises(ValueError, match="start must be an integer position"):
        res.forecast(start=value)


@pytest.mark.parametrize("show_warning", [True, False])
def test_fit_does_not_change_warning_filters(returns, show_warning):
    mod = arch_model(returns)
    # catch_warnings restores the filters on exit, so a change would be undone
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        before = list(warnings.filters)
        mod.fit(disp="off", show_warning=show_warning, options={"maxiter": 2})
        mod.fit(disp="off", show_warning=show_warning)
        assert warnings.filters == before


def test_fit_respects_error_filter(returns):
    mod = arch_model(returns)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # A previous fit must not stop a later fit from raising
        mod.fit(disp="off", show_warning=False, options={"maxiter": 2})
        with pytest.raises(ConvergenceWarning):
            mod.fit(disp="off", options={"maxiter": 2})
        mod.fit(disp="off", show_warning=True)


def test_fit_show_warning_false_is_silent_and_local(returns):
    mod = arch_model(returns)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mod.fit(disp="off", show_warning=False, options={"maxiter": 2})
    assert not [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    # Warnings after a call with show_warning=False are not silenced
    with pytest.warns(ConvergenceWarning, match="optimizer returned code"):
        mod.fit(disp="off", options={"maxiter": 2})


@pytest.mark.parametrize("bad", ["White", "HC0", "foo", "mle", ""])
@pytest.mark.parametrize(
    "model", ["constant", "garch", "arx-garch", "ma", "fixed-variance"]
)
def test_unknown_cov_type(returns, model, bad):
    if model == "constant":
        mod = ConstantMean(returns)
    elif model == "garch":
        mod = ConstantMean(returns, volatility=GARCH())
    elif model == "arx-garch":
        mod = ARX(returns, lags=1, volatility=GARCH())
    elif model == "ma":
        mod = MAMean(returns, lags=1, volatility=GARCH())
    else:
        mod = ConstantMean(returns, volatility=FixedVariance(np.ones(returns.shape[0])))
    with pytest.raises(
        ValueError, match=r"cov_type must be one of 'robust' or 'classic'"
    ):
        mod.fit(disp="off", cov_type=bad)


@pytest.mark.parametrize("bad", [None, 1, b"robust"], ids=["none", "int", "bytes"])
def test_cov_type_not_a_string(returns, bad):
    with pytest.raises(TypeError, match=r"cov_type must be one of 'robust' or 'cla"):
        ConstantMean(returns).fit(disp="off", cov_type=bad)


@pytest.mark.parametrize("cov_type", ["robust", "classic"])
def test_valid_cov_type(returns, cov_type):
    mod = ConstantMean(returns, volatility=GARCH())
    res = mod.fit(disp="off", cov_type=cov_type)
    assert res.cov_type == cov_type


def test_cov_type_changes_standard_errors(returns):
    mod = ConstantMean(returns, volatility=GARCH())
    robust = mod.fit(disp="off", cov_type="robust")
    classic = mod.fit(disp="off", cov_type="classic")
    # robust covariance: H^{-1} S H^{-1}, classic: H^{-1}, from the same estimates
    assert_allclose(robust.params, classic.params, rtol=1e-8)
    assert np.all(np.abs(robust.std_err / classic.std_err - 1) > 1e-4)


@pytest.mark.parametrize("mean", [ConstantMean, ARCHInMean])
def test_new_volatility_discards_backcast(returns, mean):
    # The backcast of a GARCH process is a variance, and that of EGARCH is its log
    mod = mean(returns, volatility=GARCH())
    mod.fit(disp="off", backcast=1.5)
    mod.volatility = EGARCH(1, 1, 1)
    fresh = mean(returns, volatility=EGARCH(1, 1, 1))
    # With maxiter=0 the optimizer returns the starting values
    options = {"maxiter": 0}
    params = fresh.fit(disp="off", options=options, show_warning=False).params
    params = params.to_numpy()
    assert_allclose(mod.compute_param_cov(params), fresh.compute_param_cov(params))


def test_new_volatility_discards_fit_backcast(returns):
    # RiskMetrics2006 uses one backcast for each component
    mod = ConstantMean(returns, volatility=GARCH())
    mod.fit(disp="off", backcast=1.5)
    mod.volatility = RiskMetrics2006()
    fresh = ConstantMean(returns, volatility=RiskMetrics2006())
    params = np.array([0.05])
    forecast = mod.forecast(params).variance
    assert_allclose(forecast, fresh.forecast(params).variance)
