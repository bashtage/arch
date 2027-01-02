# TODO: Tests for features that are just called
# TODO: Test for trend='ctt'
from arch.compat.statsmodels import dataset_loader

import os
from typing import NamedTuple
import warnings

import numpy as np
from numpy import ceil, diff, log, polyval
from numpy.random import RandomState
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import stats
from statsmodels.datasets import macrodata, modechoice, nile, randhie, sunspots
from statsmodels.regression.linear_model import OLS
from statsmodels.tsa.stattools import lagmat

try:
    from statsmodels.tsa.stattools import _autolag
except ImportError:
    from statsmodels.tsa.stattools._stattools import _autolag

from arch.unitroot import ADF, DFGLS, KPSS, PhillipsPerron, VarianceRatio, ZivotAndrews
from arch.unitroot.critical_values.dickey_fuller import adf_t_cv_approx
from arch.unitroot.unitroot import (
    _autolag_ols,
    _autolag_ols_low_memory,
    _df_select_lags,
    _is_reduced_rank,
    auto_bandwidth,
    mackinnoncrit,
    mackinnonp,
)
from arch.utility.exceptions import (
    InfeasibleTestException,
    InvalidLengthWarning,
    PerformanceWarning,
)

DECIMAL_5 = 5
DECIMAL_4 = 4
DECIMAL_3 = 3
DECIMAL_2 = 2
DECIMAL_1 = 1

BASE_PATH = os.path.split(os.path.abspath(__file__))[0]
DATA_PATH = os.path.join(BASE_PATH, "data")
ZIVOT_ANDREWS_DATA = pd.read_csv(
    os.path.join(DATA_PATH, "zivot-andrews.csv"), index_col=0
)

# Time series to test the autobandwidth method against its implementation under R
REAL_TIME_SERIES = [8, 9, 2, 4, 8, 9, 9, 4, 4, 9, 7, 1, 1, 9, 4, 9, 3]
TRUE_BW_FROM_R_BA = 3.033886
TRUE_BW_FROM_R_PA = 7.75328
TRUE_BW_FROM_R_QS = 3.851586


class TestUnitRoot:
    @classmethod
    def setup_class(cls):
        cls.rng = RandomState(12345)

        data = dataset_loader(macrodata)
        cls.cpi = log(data["cpi"])
        cls.realgdp = data["realgdp"]
        cls.inflation = diff(cls.cpi)
        cls.inflation_change = diff(cls.inflation)

    def test_adf_no_options(self):
        adf = ADF(self.inflation)
        assert_almost_equal(adf.stat, -3.09310, DECIMAL_4)
        assert_equal(adf.lags, 2)
        assert_almost_equal(adf.pvalue, 0.027106, DECIMAL_4)
        adf.regression.summary()
        adf2 = ADF(self.inflation, low_memory=True)
        assert_equal(adf2.lags, 2)

    def test_adf_no_lags(self):
        adf = ADF(self.inflation, lags=0).stat
        assert_almost_equal(adf, -6.56880, DECIMAL_4)

    def test_adf_nc_no_lags(self):
        adf = ADF(self.inflation, trend="n", lags=0)
        assert_almost_equal(adf.stat, -3.88845, DECIMAL_4)
        # 16.239

    def test_adf_c_no_lags(self):
        adf = ADF(self.inflation, trend="c", lags=0)
        assert_almost_equal(adf.stat, -6.56880, DECIMAL_4)
        assert_equal(adf.nobs, self.inflation.shape[0] - adf.lags - 1)

    def test_adf_ct_no_lags(self):
        adf = ADF(self.inflation, trend="ct", lags=0)
        assert_almost_equal(adf.stat, -6.66705, DECIMAL_4)

    def test_adf_lags_10(self):
        adf = ADF(self.inflation, lags=10)
        assert_almost_equal(adf.stat, -2.28375, DECIMAL_4)
        adf.summary()

    def test_adf_auto_bic(self):
        adf = ADF(self.inflation, method="bic")
        assert_equal(adf.lags, 2)
        adf2 = ADF(self.inflation, method="bic", low_memory=True)
        assert_equal(adf2.lags, 2)

    def test_adf_critical_value(self):
        adf = ADF(self.inflation, trend="c", lags=3)
        adf_cv = adf.critical_values
        temp = polyval(np.array(adf_t_cv_approx["c"])[:, ::-1].T, 1.0 / adf.nobs)
        cv = {"1%": temp[0], "5%": temp[1], "10%": temp[2]}
        for k, v in cv.items():
            assert_almost_equal(v, adf_cv[k])

    def test_adf_auto_t_stat(self):
        # adfuller in statsmodels also selects 10 lags
        adf = ADF(self.inflation, method="t-stat")
        assert_equal(adf.lags, 10)
        adf2 = ADF(self.inflation, method="t-stat", low_memory=True)
        assert_equal(adf2.lags, 10)
        old_stat = adf.stat
        adf = ADF(self.inflation, method="t-stat", lags=adf.lags + 1)
        assert adf.stat != old_stat
        old_stat = adf.stat
        assert_equal(adf.y, self.inflation)
        adf = ADF(self.inflation, method="t-stat", trend="ctt", lags=adf.lags)
        assert adf.stat != old_stat
        assert adf.trend == "ctt"
        assert len(adf.valid_trends) == len(("n", "c", "ct", "ctt"))
        for d in adf.valid_trends:
            assert d in ("n", "c", "ct", "ctt")
        assert adf.null_hypothesis == "The process contains a unit root."
        assert adf.alternative_hypothesis == "The process is weakly stationary."

    def test_kpss_auto(self):
        kpss = KPSS(self.inflation, lags=-1)
        m = self.inflation.shape[0]
        lags = np.ceil(12.0 * (m / 100) ** (1.0 / 4))
        assert_equal(kpss.lags, lags)

    def test_kpss(self):
        kpss = KPSS(self.inflation, trend="ct", lags=12)
        assert_almost_equal(kpss.stat, 0.235581902996454, DECIMAL_4)
        assert_equal(self.inflation.shape[0], kpss.nobs)
        kpss.summary()

    def test_kpss_c(self):
        kpss = KPSS(self.inflation, trend="c", lags=12)
        assert_almost_equal(kpss.stat, 0.3276290340191141, DECIMAL_4)

    def test_pp(self):
        pp = PhillipsPerron(self.inflation, lags=12)
        assert_almost_equal(pp.stat, -7.8076512, DECIMAL_4)
        assert pp.test_type == "tau"
        pp = PhillipsPerron(self.inflation, lags=12, test_type="rho")
        assert_almost_equal(pp.stat, -108.1552688, DECIMAL_2)
        pp.summary()

    def test_pp_regression(self):
        pp = PhillipsPerron(self.inflation, lags=12)
        reg = pp.regression
        assert len(reg.params) == 2
        assert "(HAC) using 12 lags" in str(reg.summary())

    def test_pp_bad_type(self):
        pp = PhillipsPerron(self.inflation, lags=12)
        assert isinstance(pp.test_type, str)

    def test_pp_auto(self):
        pp = PhillipsPerron(self.inflation)
        n = self.inflation.shape[0] - 1
        lags = ceil(12.0 * ((n / 100.0) ** (1.0 / 4.0)))
        assert_equal(pp.lags, lags)
        assert_almost_equal(pp.stat, -8.135547778, DECIMAL_4)
        pp = PhillipsPerron(self.inflation, test_type="rho")
        assert_almost_equal(pp.stat, -118.7746451, DECIMAL_2)

    def test_dfgls_c(self):
        dfgls = DFGLS(self.inflation, trend="c", lags=0)
        assert_almost_equal(dfgls.stat, -6.017304, DECIMAL_4)
        dfgls.summary()
        dfgls.regression.summary()
        assert dfgls.trend == "c"
        dfgls = DFGLS(self.inflation, trend="ct", lags=0)
        assert dfgls.trend == "ct"
        dfgls = DFGLS(self.inflation, trend="c")
        assert dfgls.trend == "c"
        dfgls_hm = DFGLS(self.inflation, trend="c", lags=0, low_memory=False)
        assert_almost_equal(dfgls_hm.stat, -6.017304, DECIMAL_4)
        dfgls_lm = DFGLS(self.inflation, trend="c", lags=0, low_memory=True)
        assert_almost_equal(dfgls_lm.stat, -6.017304, DECIMAL_4)

    def test_dfgls(self):
        dfgls = DFGLS(self.inflation, trend="ct", lags=0)
        assert_almost_equal(dfgls.stat, -6.300927, DECIMAL_4)
        dfgls.summary()
        dfgls.regression.summary()

    def test_dfgls_auto(self):
        dfgls = DFGLS(self.inflation, trend="ct", method="bic", max_lags=3)
        assert_equal(dfgls.lags, 2)
        assert_equal(dfgls.max_lags, 3)
        assert_almost_equal(dfgls.stat, -2.9035369, DECIMAL_4)
        dfgls = DFGLS(self.inflation, trend="ct", method="bic", max_lags=1)
        assert_equal(dfgls.lags, 1)

    def test_dfgls_bad_trend(self):
        dfgls = DFGLS(self.inflation, trend="ct", method="bic", max_lags=3)
        with pytest.raises(ValueError, match=r"trend must be one of "):
            DFGLS(self.inflation, method="bic", max_lags=3, trend="n")

        assert dfgls != 0.0

    @pytest.mark.parametrize("low_memory", [False, True])
    @pytest.mark.parametrize(
        ("max_lags", "lag", "criterion"),
        [(14, 13, -10.1539438645049476), (4, 2, -10.1896734885054840)],
    )
    def test_dfgls_auto_maic(self, low_memory, max_lags, lag, criterion):
        # select_lag_maic of R's boundedur 1.0.3 on the same series, which
        # demeans by OLS and selects on the common sample as DFGLS does
        demeaned = self.inflation - self.inflation.mean()
        selected = _df_select_lags(
            demeaned, "n", max_lags, "maic", low_memory=low_memory
        )
        assert_allclose(selected[0], criterion)
        assert_equal(selected[1], lag)
        dfgls = DFGLS(
            self.inflation, max_lags=max_lags, method="MAIC", low_memory=low_memory
        )
        assert_equal(dfgls.lags, lag)

    @pytest.mark.parametrize("low_memory", [False, True])
    @pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
    def test_tstat_lag_selection_small_sample(self, trend, low_memory):
        # Compare to the t-statistics of regressions estimated on the common sample
        y = np.cumsum(RandomState(30).standard_normal(30))
        max_lags = 9
        delta_y = np.diff(y)
        lhs = delta_y[max_lags:]
        nobs = lhs.shape[0]
        time = np.arange(1, nobs + 1)
        order = 0 if trend == "n" else len(trend)
        det = [time**i for i in range(order)]
        lagged = [delta_y[max_lags - i : -i] for i in range(1, max_lags + 1)]
        expected_lag, expected_tstat = 0, np.inf
        for lag in range(1, max_lags + 1):
            rhs = np.column_stack([y[max_lags:-1], *det, *lagged[:lag]])
            tstat = OLS(lhs, rhs).fit().tvalues[-1]
            if np.abs(tstat) >= stats.norm.ppf(0.95):
                expected_lag, expected_tstat = lag, tstat
        tstat, lag = _df_select_lags(
            y, trend, max_lags, "t-stat", low_memory=low_memory
        )
        assert_equal(lag, expected_lag)
        assert_allclose(tstat, expected_tstat)
        adf = ADF(
            y, trend=trend, max_lags=max_lags, method="t-stat", low_memory=low_memory
        )
        assert_equal(adf.lags, expected_lag)

    def test_dfgls_auto_low_memory(self):
        y = np.cumsum(self.rng.standard_normal(200000))
        dfgls = DFGLS(y, trend="c", method="bic", low_memory=None)
        assert isinstance(dfgls.stat, float)
        assert dfgls._low_memory

    def test_negative_lag(self):
        with pytest.raises(
            ValueError, match=r"lags must be an integer >= 0 or None; got -1 \(int\)"
        ):
            ADF(self.inflation, lags=-1)

    def test_invalid_determinstic(self):
        with pytest.raises(ValueError, match=r"trend must be one of "):
            ADF(self.inflation, trend="bad-value")

    def test_variance_ratio(self):
        vr = VarianceRatio(self.inflation, debiased=False)
        y = self.inflation
        dy = np.diff(y)
        mu = dy.mean()
        dy2 = y[2:] - y[:-2]
        nq = dy.shape[0]
        denom = np.sum((dy - mu) ** 2.0) / nq
        num = np.sum((dy2 - 2 * mu) ** 2.0) / (nq * 2)
        ratio = num / denom

        assert_almost_equal(ratio, vr.vr)
        assert "Variance-Ratio Test" in str(vr)
        vr = VarianceRatio(self.inflation, debiased=True)
        assert vr.debiased is True

    def test_variance_ratio_no_overlap(self):
        vr = VarianceRatio(self.inflation, overlap=False)

        with warnings.catch_warnings(record=True) as w:
            computed_value = vr.vr
            assert_equal(len(w), 1)

        y = self.inflation
        # Adjust due ot sample size
        y = y[:-1]
        dy = np.diff(y)
        mu = dy.mean()
        dy2 = y[2::2] - y[:-2:2]
        nq = dy.shape[0]
        denom = np.sum((dy - mu) ** 2.0) / nq
        num = np.sum((dy2 - 2 * mu) ** 2.0) / nq
        ratio = num / denom
        assert_allclose(ratio, computed_value)

        vr = VarianceRatio(self.inflation, overlap=True)
        assert_equal(vr.overlap, True)
        vr2 = VarianceRatio(self.inflation)
        assert_almost_equal(vr.stat, vr2.stat)

    def test_variance_ratio_non_robust(self):
        vr = VarianceRatio(self.inflation, robust=False, debiased=False)
        y = self.inflation
        dy = np.diff(y)
        mu = dy.mean()
        dy2 = y[2:] - y[:-2]
        nq = dy.shape[0]
        denom = np.sum((dy - mu) ** 2.0) / nq
        num = np.sum((dy2 - 2 * mu) ** 2.0) / (nq * 2)
        ratio = num / denom
        variance = 3.0 / 3.0
        stat = np.sqrt(nq) * (ratio - 1) / np.sqrt(variance)
        assert_almost_equal(stat, vr.stat)
        orig_stat = vr.stat
        vr = VarianceRatio(self.inflation, robust=True, debiased=False)
        assert_equal(vr.robust, True)
        assert vr.stat != orig_stat

    def test_variance_ratio_no_constant(self):
        y = self.rng.standard_normal(100)
        vr = VarianceRatio(y, trend="n", debiased=False)
        dy = np.diff(y)
        mu = 0.0
        dy2 = y[2:] - y[:-2]
        nq = dy.shape[0]
        denom = np.sum((dy - mu) ** 2.0) / nq
        num = np.sum((dy2 - 2 * mu) ** 2.0) / (nq * 2)
        ratio = num / denom
        assert_almost_equal(ratio, vr.vr)
        assert_equal(vr.debiased, False)

    def test_variance_ratio_no_constant_debiased(self):
        # With trend "n" the drift is known to be 0, and so no degree of freedom is
        # used to estimate it. The unbiased variances divide by nq and q(nq - q + 1),
        # not by the nq - 1 and m of an estimated drift.
        y = np.cumsum(self.rng.standard_normal(101))
        q = 10
        vr = VarianceRatio(y, lags=q, trend="n", debiased=True)
        dy = np.diff(y)
        nq = dy.shape[0]
        denom = np.sum(dy**2.0) / nq
        num = np.sum((y[q:] - y[:-q]) ** 2.0) / (q * (nq - q + 1))
        assert_allclose(vr.vr, num / denom)
        assert_equal(vr.debiased, True)

    @pytest.mark.parametrize("trend", ["n", "c"])
    def test_variance_ratio_debiased_centered(self, trend):
        # Under the null of a Gaussian random walk without drift, the debiased
        # variance ratio has mean 1 whether or not the drift is estimated
        rng = RandomState(12345)
        nq, q = 60, 12
        ratios = [
            VarianceRatio(
                np.cumsum(rng.standard_normal(nq + 1)),
                lags=q,
                trend=trend,
                debiased=True,
            ).vr
            for _ in range(1000)
        ]
        assert_allclose(np.mean(ratios), 1.0, atol=0.06)

    def test_variance_ratio_invalid_lags(self):
        y = self.inflation
        with pytest.raises(ValueError, match=r"lags must be an integer >= 2; got 1"):
            VarianceRatio(y, lags=1)

    def test_variance_ratio_generic(self):
        # TODO: Currently not a test, just makes sure code runs at all
        vr = VarianceRatio(self.inflation, lags=24)
        assert isinstance(vr, VarianceRatio)


class TestAutolagOLS:
    @classmethod
    def setup_class(cls):
        cls.rng = RandomState(12345)
        t = 1100
        y = np.zeros(t)
        e = cls.rng.standard_normal(t)
        y[:2] = e[:2]
        for i in range(3, t):
            y[i] = 1.5 * y[i - 1] - 0.8 * y[i - 2] + 0.2 * y[i - 3] + e[i]
        cls.y = y[100:]
        cls.x = cls.y.std() * cls.rng.randn(t, 2)
        cls.x = cls.x[100:]
        cls.z = cls.y + cls.x.sum(1)

        cls.cpi = log(dataset_loader(macrodata)["cpi"])
        cls.inflation = diff(cls.cpi)
        cls.inflation_change = diff(cls.inflation)

    def test_aic(self):
        exog, endog = lagmat(self.inflation, 12, original="sep", trim="both")
        _, sel_lag = _autolag(OLS, endog, exog, 1, 11, "aic")
        icbest2, sel_lag2 = _autolag_ols(endog, exog, 0, 12, "aic")
        assert np.isscalar(icbest2)
        assert np.isscalar(sel_lag2)
        assert sel_lag == sel_lag2

        exog, endog = lagmat(self.y, 12, original="sep", trim="both")
        _, sel_lag = _autolag(OLS, endog, exog, 1, 11, "aic")
        icbest2, sel_lag2 = _autolag_ols(endog, exog, 0, 12, "aic")
        assert np.isscalar(icbest2)
        assert np.isscalar(sel_lag2)
        assert sel_lag == sel_lag2

    def test_bic(self):
        exog, endog = lagmat(self.inflation, 12, original="sep", trim="both")
        _, sel_lag = _autolag(OLS, endog, exog, 1, 11, "bic")
        icbest2, sel_lag2 = _autolag_ols(endog, exog, 0, 12, "bic")
        assert np.isscalar(icbest2)
        assert np.isscalar(sel_lag2)
        assert sel_lag == sel_lag2

        exog, endog = lagmat(self.y, 12, original="sep", trim="both")
        _, sel_lag = _autolag(OLS, endog, exog, 1, 11, "bic")
        icbest2, sel_lag2 = _autolag_ols(endog, exog, 0, 12, "bic")
        assert np.isscalar(icbest2)
        assert np.isscalar(sel_lag2)
        assert sel_lag == sel_lag2

    def test_tstat(self):
        exog, endog = lagmat(self.inflation, 12, original="sep", trim="both")
        _, sel_lag = _autolag(OLS, endog, exog, 1, 11, "t-stat")
        icbest2, sel_lag2 = _autolag_ols(endog, exog, 0, 12, "t-stat")
        assert np.isscalar(icbest2)
        assert np.isscalar(sel_lag2)
        assert sel_lag == sel_lag2

        exog, endog = lagmat(self.y, 12, original="sep", trim="both")
        _, sel_lag = _autolag(OLS, endog, exog, 1, 11, "t-stat")
        icbest2, sel_lag2 = _autolag_ols(endog, exog, 0, 12, "t-stat")
        assert np.isscalar(icbest2)
        assert np.isscalar(sel_lag2)
        assert sel_lag == sel_lag2

    def test_aic_exogenous(self):
        exog, endog = lagmat(self.z, 12, original="sep", trim="both")
        exog = np.concatenate([self.x[12:], exog], axis=1)
        _, sel_lag = _autolag_ols(endog, exog, 2, 12, "aic")
        direct = np.zeros(exog.shape[1])
        direct.fill(np.inf)
        for i in range(3, exog.shape[1]):
            res = OLS(endog, exog[:, :i]).fit()
            direct[i] = res.aic
        assert np.argmin(direct[2:]) == sel_lag

    def test_bic_exogenous(self):
        exog, endog = lagmat(self.z, 12, original="sep", trim="both")
        exog = np.concatenate([self.x[12:], exog], axis=1)
        _, sel_lag = _autolag_ols(endog, exog, 2, 12, "bic")
        direct = np.zeros(exog.shape[1])
        direct.fill(np.inf)
        for i in range(3, exog.shape[1]):
            res = OLS(endog, exog[:, :i]).fit()
            direct[i] = res.bic
        assert np.argmin(direct[2:]) == sel_lag

    def test_tstat_exogenous(self):
        exog, endog = lagmat(self.z, 12, original="sep", trim="both")
        exog = np.concatenate([self.x[12:], exog], axis=1)
        _, sel_lag = _autolag_ols(endog, exog, 2, 12, "t-stat")
        direct = np.zeros(exog.shape[1])
        for i in range(3, exog.shape[1]):
            res = OLS(endog, exog[:, :i]).fit()
            direct[i] = res.tvalues[-1]
        crit = stats.norm.ppf(0.95)
        assert np.max(np.argwhere(np.abs(direct[2:]) > crit)) == sel_lag


@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_trends_low_memory(trend):
    rnd = np.random.RandomState(12345)
    y = np.cumsum(rnd.standard_normal(250))
    adf = ADF(y, trend=trend, max_lags=16)
    adf2 = ADF(y, trend=trend, low_memory=True, max_lags=16)
    assert adf.lags == adf2.lags
    assert adf.max_lags == 16
    adf = ADF(y, trend=trend, max_lags=1)
    assert_equal(adf.lags, 1)
    assert_equal(adf.max_lags, 1)


@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_representations(trend):
    rnd = np.random.RandomState(12345)
    y = np.cumsum(rnd.standard_normal(250))
    adf = ADF(y, trend=trend, max_lags=16)
    check = "Constant"
    if trend == "n":
        check = "No Trend"
    assert check in adf.__repr__()
    assert check in adf.__repr__()
    assert check in adf._repr_html_()
    assert 'class="simpletable"' in adf._repr_html_()


def test_unknown_method():
    rnd = np.random.RandomState(12345)
    y = np.cumsum(rnd.standard_normal(250))
    with pytest.raises(ValueError, match=r"method must be one"):
        assert np.isfinite(ADF(y, method="unknown").stat)
    with pytest.raises(
        TypeError, match=r"method must be one of 'aic', 'bic', 't-stat' or 'maic'"
    ):
        assert np.isfinite(ADF(y, method=1).stat)


@pytest.mark.parametrize("method", ["aic", "AIC", "BIC", "bic", "t-stat", "tstat", "t"])
def test_acceptable_method(method):
    rnd = np.random.RandomState(12345)
    y = np.cumsum(rnd.standard_normal(250))
    used_method = ADF(y, method=method)._method
    if method in ("t-stat", "t", "tstat"):
        expected_method = "t-stat"
    else:
        expected_method = method.lower()
    assert used_method == expected_method


def test_auto_low_memory():
    rnd = np.random.RandomState(12345)
    y = np.cumsum(rnd.standard_normal(250))
    adf = ADF(y, trend="ct")
    assert adf._low_memory is False
    y = np.cumsum(rnd.standard_normal(1000000))
    adf = ADF(y, trend="ct")
    assert adf._low_memory is True


def test_mackinnonp_errors():
    with pytest.raises(
        ValueError, match=r"num_unit_roots must be 1 for dist_type='adf-z'"
    ):
        mackinnonp(-1.0, regression="c", num_unit_roots=2, dist_type="ADF-z")
    with pytest.raises(ValueError, match=r"dist_type must be one of "):
        mackinnonp(-1.0, dist_type="unknown")


def test_mackinnonp_small():
    val_large = mackinnonp(-7.0, regression="c", num_unit_roots=1, dist_type="adf-z")
    val = mackinnonp(-10.0, regression="c", num_unit_roots=1, dist_type="adf-z")
    assert val < val_large


def test_mackinnonp_large():
    val = mackinnonp(100.0, regression="c", num_unit_roots=1)
    assert val == 1.0


@pytest.mark.parametrize("dist_type", ["adf-t", "adf-z", "dfgls"])
def test_mackinnonp_infinite(dist_type):
    # Some tables have infinite bounds, and the polynomials gave nan at -inf and
    # inf, and an overflow warning for a very large statistic
    regressions = ("c", "ct") if dist_type == "dfgls" else ("n", "c", "ct", "ctt")
    for regression in regressions:
        assert mackinnonp(-np.inf, regression, dist_type=dist_type) == 0.0
        assert mackinnonp(np.inf, regression, dist_type=dist_type) == 1.0
        assert mackinnonp(-1e300, regression, dist_type=dist_type) == 0.0
        assert mackinnonp(1e300, regression, dist_type=dist_type) == 1.0


def test_mackinnoncrit_errors():
    with pytest.raises(ValueError, match=r"regression must be one of "):
        mackinnoncrit(regression="ttc")
    with pytest.raises(ValueError, match=r"dist_type must be one of "):
        mackinnoncrit(dist_type="unknown")
    cv_50 = mackinnoncrit(nobs=50)
    cv_inf = mackinnoncrit()
    assert np.all(cv_50 <= cv_inf)


def test_adf_buggy_timeseries1():
    x = np.asarray([0])
    # ValueError: maxlag should be < nobs
    msg = "y must be at least 4 observations long"
    with pytest.raises(InfeasibleTestException, match=msg):
        ADF(x)


def test_adf_buggy_timeseries2():
    x = np.asarray([0, 0])
    # IndexError: index 0 is out of bounds for axis 0 with size 0
    msg = "y must be at least 4 observations long"
    with pytest.raises(InfeasibleTestException, match=msg):
        ADF(x)


def test_adf_buggy_timeseries3():
    x = np.asarray([1] * 1000)
    # AssertionError: Number of manager items must equal union of block items
    # # manager items: 1, # tot_items: 0
    # The constant series is now rejected when the test is created
    with pytest.raises(InfeasibleTestException, match=r"y is constant"):
        ADF(x)


def test_kpss_buggy_timeseries1():
    x = np.asarray([0])
    # ValueError: cannot convert float NaN to integer
    with pytest.raises(
        InfeasibleTestException, match=r"y must be at least 2 observations long"
    ):
        KPSS(x, lags=0)


kpss_autolag_data = (
    (dataset_loader(macrodata)["realgdp"], "c", 9),
    (dataset_loader(sunspots)["SUNACTIVITY"], "c", 7),
    (dataset_loader(nile)["volume"], "c", 5),
    (dataset_loader(randhie)["lncoins"], "ct", 75),
    (dataset_loader(modechoice)["invt"], "ct", 18),
    # Differenced noise, where the sum of the autocovariances is negative
    (np.diff(np.random.default_rng(7).standard_normal(101)), "c", 25),
)


@pytest.mark.parametrize(("data", "trend", "lags"), kpss_autolag_data)
def test_kpss_data_dependent_lags(data, trend, lags):
    # real GDP from macrodata data set
    kpss = KPSS(data, trend=trend)
    assert_equal(kpss.lags, lags)


@pytest.mark.parametrize("trend", ["c", "ct"])
def test_kpss_default_lags_no_warning(trend):
    y = np.random.default_rng(20240).standard_normal(250).cumsum() * 0.05
    y += np.random.default_rng(20241).standard_normal(250)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default = KPSS(y, trend=trend)
        stat = default.stat
        lags = default.lags
    # The default is the data-dependent rule, and lags=-1 keeps the legacy rule
    explicit = KPSS(y, trend=trend, lags=lags)
    assert_allclose(stat, explicit.stat, rtol=1e-12)
    legacy = KPSS(y, trend=trend, lags=-1)
    assert_equal(legacy.lags, int(np.ceil(12.0 * (250 / 100) ** 0.25)))


class ZATestResult(NamedTuple):
    stat: float
    pvalue: float
    lags: int | None
    trend: str
    max_lags: int | None
    method: str | None
    actual_lags: int


series = {
    "REAL_GNP": ZATestResult(
        stat=-5.57615,
        pvalue=0.00348,
        lags=8,
        trend="c",
        max_lags=None,
        method=None,
        actual_lags=8,
    ),
    "GNP_DEFLATOR": ZATestResult(
        stat=-4.12155,
        pvalue=0.26011,
        lags=None,
        trend="c",
        max_lags=8,
        method="t-stat",
        actual_lags=5,
    ),
    "STOCK_PRICES": ZATestResult(
        stat=-5.60689,
        pvalue=0.00953,
        lags=None,
        trend="ct",
        max_lags=8,
        method="t-stat",
        actual_lags=1,
    ),
    "REAL_GNP_QTR": ZATestResult(
        stat=-3.02761,
        pvalue=0.62164,
        lags=None,
        trend="t",
        max_lags=12,
        method="t-stat",
        actual_lags=12,
    ),
    "RAND10000": ZATestResult(
        stat=-3.48223,
        pvalue=0.64695,
        lags=None,
        trend="c",
        max_lags=None,
        method="t-stat",
        actual_lags=25,
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("series_name", series.keys())
def test_zivot_andrews(series_name):
    # Test results from package urca.ur.za (1.13-0)
    y = ZIVOT_ANDREWS_DATA[series_name].dropna()
    result = series[series_name]
    kwargs = {"method": result.method} if result.method is not None else {}
    za = ZivotAndrews(
        y,
        lags=result.lags,
        trend=result.trend,
        max_lags=result.max_lags,
        **kwargs,
    )
    assert_almost_equal(za.stat, result.stat, decimal=3)
    assert_almost_equal(za.pvalue, result.pvalue, decimal=3)
    assert_equal(za.lags, result.actual_lags)
    assert isinstance(za.__repr__(), str)


def test_zivot_andrews_hypotheses():
    # Zivot and Andrews (1992, p. 252): the null "is a unit-root process with drift
    # that excludes any structural change". The break is only in the alternative.
    y = np.random.default_rng(0).standard_normal(200).cumsum()
    za = ZivotAndrews(y, lags=0)
    null = "The process contains a unit root without a structural break."
    assert za.null_hypothesis == null
    assert za.alternative_hypothesis == "The process is trend and break stationary."
    assert f"Null Hypothesis: {null}" in str(za)


@pytest.mark.parametrize(("trend", "max_lags"), [("c", 6), ("ct", 5), ("t", 4)])
def test_zivot_andrews_default_lags_short_series(trend, max_lags):
    # The ADF selects 9 of at most 11 lags, and the first break is after 7 observations
    y = np.random.default_rng(34).standard_normal(50).cumsum()
    assert_equal(ADF(y, trend="ct").lags, 9)
    za = ZivotAndrews(y, trend=trend)
    assert np.isfinite(za.stat)
    assert_equal(za.lags, ADF(y, trend="ct", max_lags=max_lags).lags)


def test_zivot_andrews_error():
    series_name = "REAL_GNP"
    y = ZIVOT_ANDREWS_DATA[series_name].dropna()
    with pytest.raises(ValueError, match=r"trim must be a finite float in \[0, 0.33"):
        ZivotAndrews(y, trim=0.5)


def test_zivot_andrews_integer_data():
    rs = np.random.RandomState(0)
    y = rs.randint(0, 10, size=250).cumsum()
    za_int = ZivotAndrews(y, lags=2)
    za_float = ZivotAndrews(y.astype(np.float64), lags=2)
    assert_almost_equal(za_int.stat, za_float.stat)
    assert_almost_equal(za_int.pvalue, za_float.pvalue)


@pytest.mark.parametrize("trend", ["c", "ct"])
def test_dfgls_integer_data(trend):
    rs = np.random.RandomState(0)
    y = rs.randint(0, 10, size=250).cumsum()
    dfgls_int = DFGLS(y, trend=trend, lags=2)
    dfgls_float = DFGLS(y.astype(np.float64), trend=trend, lags=2)
    assert_almost_equal(dfgls_int.stat, dfgls_float.stat)
    assert_almost_equal(dfgls_int.pvalue, dfgls_float.pvalue)


def test_zivot_andrews_reduced_rank():
    y = np.random.default_rng(1234).standard_normal(1000)
    y[1:] = 3.0
    with pytest.raises(InfeasibleTestException, match=r"The regressor matrix is"):
        assert np.isfinite(ZivotAndrews(y, lags=1).stat)


def test_bw_selection():
    bw_ba = round(auto_bandwidth(REAL_TIME_SERIES, kernel="ba"), 7)
    assert_allclose(bw_ba, TRUE_BW_FROM_R_BA)

    bw_pa = round(auto_bandwidth(REAL_TIME_SERIES, kernel="pa"), 6)
    assert_allclose(bw_pa, TRUE_BW_FROM_R_PA)

    bw_qs = round(auto_bandwidth(REAL_TIME_SERIES, kernel="qs"), 6)
    assert_allclose(bw_qs, TRUE_BW_FROM_R_QS)

    with pytest.raises(ValueError, match=r"kernel must be one of "):
        auto_bandwidth(REAL_TIME_SERIES, kernel="err")

    with pytest.raises(
        ValueError, match=r"y must be a 1-d array .* at least 2 elements"
    ):
        auto_bandwidth([1])


@pytest.mark.parametrize("kernel", ["ba", "pa", "qs"])
def test_bw_selection_non_integer(kernel):
    auto_bandwidth(np.array([0.5, 0.0]), kernel=kernel)


@pytest.mark.parametrize(
    ("kernel", "expected"),
    [("ba", TRUE_BW_FROM_R_BA), ("pa", TRUE_BW_FROM_R_PA), ("qs", TRUE_BW_FROM_R_QS)],
)
def test_bw_selection_scale_invariant(kernel, expected):
    # cointReg::getBandwidthNW gives the same bandwidths for the series over 10
    scaled = np.asarray(REAL_TIME_SERIES) / 10
    assert_allclose(auto_bandwidth(scaled, kernel=kernel), expected, rtol=1e-6)


@pytest.mark.parametrize("kernel", ["ba", "pa", "qs"])
def test_bw_selection_extreme_scale(kernel):
    y = np.asarray(REAL_TIME_SERIES, dtype=float)
    expected = auto_bandwidth(y, kernel=kernel)
    scales = (1e-200, 1e-150, 1e-100, 1e100, 1e150, 1e200, 2.0**-600, 2.0**600)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for scale in scales:
            bw = auto_bandwidth(scale * y, kernel=kernel)
            assert np.isfinite(bw)
            assert_allclose(bw, expected, rtol=1e-13)
        for power_of_two in (2.0**-600, 2.0**600):
            assert auto_bandwidth(power_of_two * y, kernel=kernel) == expected


@pytest.mark.parametrize("kernel", ["ba", "pa", "qs"])
def test_bw_selection_zero_series_raises(kernel):
    with pytest.raises(ValueError, match=r"auto_bandwidth cannot estimate"):
        auto_bandwidth(np.zeros(20), kernel=kernel)
    with pytest.raises(ValueError, match=r"auto_bandwidth cannot estimate"):
        auto_bandwidth(np.zeros(2), kernel=kernel)


@pytest.mark.parametrize("kernel", ["ba", "pa", "qs"])
def test_bw_selection_zero_denominator_raises(kernel):
    # sig[0] = 2, sig[1] = -1, sig[2] = 0 -> s0 = 2 + 2 * (-1) = 0
    y = np.array([1.0, -1.0])
    for scale in (1.0, 1e-200, 1e200):
        with pytest.raises(ValueError, match=r"auto_bandwidth cannot estimate"):
            auto_bandwidth(scale * y, kernel=kernel)


def test_invalid_trend():
    with pytest.raises(ValueError, match=r"trend must be one of "):
        ADF(np.random.default_rng(1234).standard_normal(100), trend="unknown")


@pytest.mark.parametrize("nobs", np.arange(1, 11).tolist())
@pytest.mark.parametrize("stat", [ADF, PhillipsPerron, KPSS, ZivotAndrews, DFGLS])
@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_wrong_exceptions(stat, nobs, trend):
    skip = trend == "ctt" and stat in (PhillipsPerron, KPSS, ZivotAndrews, DFGLS)
    skip |= trend == "n" and stat in (KPSS, ZivotAndrews, DFGLS)
    if skip:
        return
    y = np.random.default_rng(nobs).standard_normal((nobs,))
    try:
        assert np.isfinite(stat(y, trend=trend).stat)
    except InfeasibleTestException:
        pass


@pytest.mark.parametrize("nobs", [2, 10, 100])
@pytest.mark.parametrize("stat", [ADF, PhillipsPerron, KPSS, ZivotAndrews, DFGLS])
@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_wrong_exceptions_nearly_constant_series(stat, nobs, trend):
    skip = trend == "ctt" and stat in (PhillipsPerron, KPSS, ZivotAndrews, DFGLS)
    skip |= trend == "n" and stat in (KPSS, ZivotAndrews, DFGLS)
    if skip:
        return
    rs = np.random.RandomState(328823)
    y = rs.standard_normal((nobs,))
    y[-1] = 1.0
    try:
        assert np.isfinite(stat(y, trend=trend).stat)
    except InfeasibleTestException:
        pass


def test_phillips_perron_specifed_lag():
    y = np.zeros((10,))
    with pytest.raises(
        InfeasibleTestException, match=r"lags must be at most 9 for the 10 observations"
    ):
        PhillipsPerron(y, lags=12)


def test_kpss_legacy():
    y = np.random.default_rng(1234).standard_normal(4)
    with pytest.raises(
        InfeasibleTestException, match=r"y must be at least 6 observations long"
    ):
        KPSS(y, lags=-1)


@pytest.mark.parametrize(
    "x", [np.ones((2, 10)), np.full((20, 2), np.nan), np.ones((20, 2))]
)
def test_rank_checker(x):
    assert _is_reduced_rank(x)


@pytest.mark.parametrize("nobs", list(range(1, 11)))
@pytest.mark.parametrize("trend", ["c", "ct", "t"])
def test_wrong_exceptions_nearly_constant_series_za_lags(nobs, trend):
    rs = np.random.RandomState(328823)
    y = rs.standard_normal((nobs,))
    y[-1] = 1.0
    try:
        assert np.isfinite(ZivotAndrews(y, lags=2, trend=trend).stat)
    except InfeasibleTestException:
        pass


@pytest.mark.filterwarnings("ignore::arch.utility.exceptions.InvalidLengthWarning")
@pytest.mark.parametrize("nobs", np.arange(1, 11).tolist())
@pytest.mark.parametrize("trend", ["n", "c"])
@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("debiased", [True, False])
def test_wrong_exceptions_variance_ratio(nobs, trend, overlap, debiased):
    y = np.random.default_rng(nobs).standard_normal((nobs,))
    try:
        vr = VarianceRatio(y, trend=trend, lags=4, overlap=overlap, debiased=debiased)
        assert np.isfinite(vr.stat)
    except InfeasibleTestException:
        pass


def test_low_memory_singular():
    x = np.zeros(1000)
    rng = np.random.default_rng(1234)
    x[:3] = rng.standard_normal()
    x[-3:] = rng.standard_normal()
    match = (
        r"The maximum lag you are considering \(10\) results in an ADF regression "
        r"with a\nsingular regressor matrix after including 3 lags"
    )
    with pytest.raises(InfeasibleTestException, match=match):
        _ = ADF(x, max_lags=10, low_memory=True).stat


def test_low_memory_singular_lag_count():
    # The lagged differences are exactly 0, so the solver fails on every platform
    z = np.ones(20)
    z[-1] = 2.0
    match = (
        r"The maximum lag you are considering \(3\) results in an ADF regression "
        r"with a\nsingular regressor matrix after including 1 lags"
    )
    with pytest.raises(InfeasibleTestException, match=match):
        _ = ADF(z, trend="n", max_lags=3, low_memory=True).stat


@pytest.mark.parametrize("method", ["aic", "bic", "t-stat", "maic"])
@pytest.mark.parametrize("trend", ["c", "t", "ct", "ctt"])
def test_autolag_ols_low_memory_smoke(trend, method):
    data = dataset_loader(macrodata)
    realgdp = np.log(data["realgdp"])
    _autolag_ols_low_memory(realgdp, maxlag=4, trend=trend, method=method)


def test_autolag_warning():
    y = np.random.default_rng(1234).standard_normal(1000000)
    with pytest.warns(PerformanceWarning, match=r""):
        assert isinstance(ADF(y).stat, float)


@pytest.mark.parametrize("trend", ["n", "c", "ct"])
@pytest.mark.parametrize("seed", [0, 3, 8])
def test_t_stat_lag_selection_low_memory(seed, trend):
    # Lag 0 is always eligible, so no significant lag selects 0 lags
    y = np.random.default_rng(seed).standard_normal(100)
    max_lags = 6
    # Reference: t-statistic of the last lag in each model on the common sample
    delta_y = np.diff(y)
    lhs = delta_y[max_lags:]
    level = y[max_lags:-1]
    lags = np.column_stack(
        [delta_y[max_lags - j : delta_y.shape[0] - j] for j in range(1, max_lags + 1)]
    )
    nobs = lhs.shape[0]
    trends = {
        "n": np.empty((nobs, 0)),
        "c": np.ones((nobs, 1)),
        "ct": np.column_stack([np.ones(nobs), np.arange(1.0, nobs + 1)]),
    }
    expected = 0
    for lag in range(1, max_lags + 1):
        rhs = np.column_stack([level, trends[trend], lags[:, :lag]])
        tstat = OLS(lhs, rhs).fit().tvalues[-1]
        if abs(tstat) >= 1.6448536269514722:
            expected = lag
    kwargs = {"trend": trend, "max_lags": max_lags, "method": "t-stat"}
    assert ADF(y, low_memory=False, **kwargs).lags == expected
    assert ADF(y, low_memory=True, **kwargs).lags == expected


def test_adf_z_no_trend_critical_values():
    # Fuller (1996), Table 10.A.1; Hamilton (1994), Table B.5, Case 1
    fuller = {
        100: [-13.3, -7.9, -5.6],
        250: [-13.6, -8.0, -5.7],
        500: [-13.7, -8.0, -5.7],
    }
    for nobs, expected in fuller.items():
        cv = mackinnoncrit(regression="n", nobs=nobs, dist_type="adf-z")
        assert_allclose(cv, expected, atol=0.3)


# The regressions of ADF, DFGLS and Zivot-Andrews lose 1 + lags observations, and
# that of Phillips-Perron loses 1. KPSS and the variance ratio use all of y, except
# the end of y that does not fill a block when the blocks do not overlap.
@pytest.mark.filterwarnings("ignore::arch.utility.exceptions.InvalidLengthWarning")
@pytest.mark.parametrize(
    ("test", "expected"),
    [
        (lambda y: ADF(y, lags=2), 97),
        (lambda y: DFGLS(y, lags=2), 97),
        (PhillipsPerron, 99),
        (KPSS, 100),
        (lambda y: ZivotAndrews(y, lags=2), 97),
        (lambda y: VarianceRatio(y, lags=2), 100),
        (lambda y: VarianceRatio(y, lags=3, overlap=False), 100),
        (lambda y: VarianceRatio(y, lags=4, overlap=False), 97),
    ],
    ids=[
        "ADF",
        "DFGLS",
        "PhillipsPerron",
        "KPSS",
        "ZivotAndrews",
        "VarianceRatio",
        "VarianceRatio-blocks-of-3",
        "VarianceRatio-blocks-of-4",
    ],
)
def test_nobs_before_and_after_stat(test, expected):
    # nobs was the length of y until the statistic had been computed
    y = np.cumsum(np.random.default_rng(0).standard_normal(100))
    nobs_first = test(y).nobs
    res = test(y)
    _ = res.stat
    assert nobs_first == expected
    assert res.nobs == expected


@pytest.mark.parametrize("trend", ["c", "t", "ct"])
def test_zivot_andrews_nobs_with_selected_lags(trend):
    # The regression loses 1 + lags observations, with the lags selected by ADF
    y = np.cumsum(np.random.default_rng(0).standard_normal(100))
    za = ZivotAndrews(y, trend=trend, max_lags=8)
    assert za.nobs == y.shape[0] - 1 - za.lags


def test_variance_ratio_nobs_without_overlap():
    # The 99 differences do not fill blocks of 4, so the last 3 observations of y are
    # dropped, and the test is the same as the test of the first 97
    y = np.cumsum(np.random.default_rng(0).standard_normal(100))
    vr = VarianceRatio(y, lags=4, overlap=False)
    with pytest.warns(InvalidLengthWarning):
        assert vr.nobs == 97
    first = VarianceRatio(y[:97], lags=4, overlap=False)
    assert first.nobs == 97
    assert_allclose(vr.stat, first.stat, rtol=1e-12)
    assert_allclose(vr.vr, first.vr, rtol=1e-12)


@pytest.mark.parametrize("trend", ["n", "c"])
@pytest.mark.parametrize("q", [2, 5])
def test_variance_ratio_robust_without_overlap(q, trend):
    # robust was ignored when overlap is False. VR - 1 is a sum over the pairs of
    # increments that are in the same block, 1 - k / q of the pairs k apart
    rng = np.random.default_rng(0)
    e = rng.standard_normal(500) * np.repeat([1.0, 3.0], 250)
    y = np.r_[0.0, np.cumsum(e)]
    vr = VarianceRatio(y, lags=q, trend=trend, overlap=False, robust=True)

    z2 = (e - (e.mean() if trend == "c" else 0.0)) ** 2
    delta = [500 * z2[k:] @ z2[:-k] / z2.sum() ** 2 for k in range(1, q)]
    theta = 4 * sum((1 - k / q) * d for k, d in enumerate(delta, 1))
    assert_allclose(vr.stat, np.sqrt(500) * (vr.vr - 1) / np.sqrt(theta), rtol=1e-10)

    # The variance is unchanged if robust is False
    vr = VarianceRatio(y, lags=q, trend=trend, overlap=False, robust=False)
    expected = np.sqrt(500) * (vr.vr - 1) / np.sqrt(2 * (q - 1))
    assert_allclose(vr.stat, expected, rtol=1e-10)
