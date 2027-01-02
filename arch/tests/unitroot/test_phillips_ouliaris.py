import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest
from statsmodels.iolib.summary import Summary

from arch._typing import Float64Array, UnitRootTrend
from arch.covariance.kernel import KERNELS
from arch.unitroot import _phillips_ouliaris as po_module
from arch.unitroot._phillips_ouliaris import (
    CriticalValueWarning,
    phillips_ouliaris_cv,
    phillips_ouliaris_pval,
)
from arch.unitroot.cointegration import phillips_ouliaris
from arch.unitroot.critical_values.dickey_fuller import (
    adf_z_large_p,
    adf_z_small_p,
    adf_z_star,
)
from arch.unitroot.unitroot import mackinnonp
from arch.utility.timeseries import add_trend


def z_tests(z: Float64Array, lag: int, trend: UnitRootTrend) -> tuple[float, float]:
    z = add_trend(z, trend=trend)
    u = z
    if z.shape[1] > 1:
        delta = np.linalg.lstsq(z[:, 1:], z[:, 0], rcond=None)[0]
        u = z[:, 0] - z[:, 1:] @ delta
    alpha = (u[:-1].T @ u[1:]) / (u[:-1].T @ u[:-1])
    k = u[1:] - alpha * u[:-1]
    nobs = u.shape[0]
    one_sided_strict = 0.0
    for i in range(1, lag + 1):
        w = 1 - i / (lag + 1)
        one_sided_strict += float(1 / nobs * w * k[i:].T @ k[:-i])
    u2 = u[:-1].T @ u[:-1]
    z = (alpha - 1) - nobs * one_sided_strict / u2
    z_a = nobs * z
    long_run = k.T @ k / nobs + 2 * one_sided_strict
    se = np.sqrt(long_run / u2)
    z_t = z / se
    return float(z_a), float(z_t)


def p_tests(z: Float64Array, lag: int, trend: UnitRootTrend) -> tuple[float, float]:
    if trend == "n":
        # The initial value has no effect
        z = z - z[0]
    x, y = z[:, 1:], z[:, 0]
    nobs = x.shape[0]
    x = add_trend(x, trend=trend)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    u = y - x @ beta
    z_lead = z[1:]
    z_lag = add_trend(z[:-1], trend=trend)
    phi = np.linalg.lstsq(z_lag, z_lead, rcond=None)[0]
    xi = z_lead - z_lag @ phi

    omega = xi.T @ xi / nobs
    for i in range(1, lag + 1):
        w = 1 - i / (lag + 1)
        gamma = xi[i:].T @ xi[:-i] / nobs
        omega += w * (gamma + gamma.T)
    omega21 = omega[0, 1:]
    omega22 = omega[1:, 1:]
    omega112 = omega[0, 0] - np.squeeze(omega21.T @ np.linalg.inv(omega22) @ omega21)
    denom = u.T @ u / nobs
    p_u = nobs * omega112 / denom

    tr = add_trend(nobs=z.shape[0], trend=trend)
    if tr.shape[1]:
        z = z - tr @ np.linalg.lstsq(tr, z, rcond=None)[0]
    m_zz = z.T @ z / nobs
    p_z = nobs * (omega @ np.linalg.inv(m_zz)).trace()
    return p_u, p_z


@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
@pytest.mark.parametrize("test_type", ["za", "zt", "pu", "pz"])
@pytest.mark.parametrize("kernel", ["bartlett", "parzen", "quadratic-spectral"])
@pytest.mark.parametrize("bandwidth", [None, 10])
@pytest.mark.parametrize("force_int", [True, False])
def test_smoke(trivariate_data, trend, test_type, kernel, bandwidth, force_int):
    y, x = trivariate_data
    res = phillips_ouliaris(
        y,
        x,
        trend=trend,
        test_type=test_type,
        kernel=kernel,
        bandwidth=bandwidth,
        force_int=force_int,
    )
    assert isinstance(res.stat, float)


def test_errors(trivariate_data):
    y, x = trivariate_data
    with pytest.raises(ValueError, match=r"kernel must be one of "):
        phillips_ouliaris(y, x, kernel="fancy-kernel")
    with pytest.raises(
        ValueError, match=r"test_type must be one of 'za', 'zt', 'pu' or 'pz'"
    ):
        phillips_ouliaris(y, x, test_type="z-alpha")


@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
@pytest.mark.parametrize("bandwidth", [0, 1, 10])
def test_z_test_direct(trivariate_data, trend, bandwidth):
    y, x = trivariate_data
    y = np.asarray(y)
    x = np.asarray(x)
    z = np.column_stack([y, x])
    ref_z_a, ref_z_t = z_tests(z, bandwidth, trend)
    z_a = phillips_ouliaris(y, x, trend=trend, bandwidth=bandwidth, test_type="za")
    z_t = phillips_ouliaris(y, x, trend=trend, bandwidth=bandwidth, test_type="zt")
    assert_allclose(z_a.stat, ref_z_a)
    assert_allclose(z_t.stat, ref_z_t)
    assert isinstance(z_a.summary(), Summary)
    assert isinstance(z_t.summary(), Summary)


@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
@pytest.mark.parametrize("bandwidth", [0, 1, 10])
def test_p_test_direct(trivariate_data, trend, bandwidth):
    y, x = trivariate_data
    y = np.asarray(y)
    x = np.asarray(x)
    z = np.column_stack([y, x])
    ref_p_u, ref_p_z = p_tests(z, bandwidth, trend)
    p_u = phillips_ouliaris(y, x, trend=trend, bandwidth=bandwidth, test_type="pu")
    p_z = phillips_ouliaris(y, x, trend=trend, bandwidth=bandwidth, test_type="pz")
    assert_allclose(p_u.stat, ref_p_u)
    assert_allclose(p_z.stat, ref_p_z)
    assert isinstance(p_u.summary(), Summary)
    assert isinstance(p_z.summary(), Summary)


# Without a trend, za and zt assume that the initial value is 0
@pytest.mark.parametrize(
    ("test_type", "trend"),
    [
        (test_type, trend)
        for test_type in ("za", "zt", "pu", "pz")
        for trend in ("n", "c", "ct", "ctt")
        if trend != "n" or test_type in ("pu", "pz")
    ],
)
def test_initial_value(trivariate_data, test_type, trend):
    y, x = trivariate_data
    kwargs = {"trend": trend, "test_type": test_type, "bandwidth": 1}
    expected = phillips_ouliaris(y, x, **kwargs)
    res = phillips_ouliaris(y + 100.0, x - 50.0, **kwargs)
    assert_allclose(res.stat, expected.stat, rtol=1e-6)


def test_cv_exceptions():
    with pytest.raises(ValueError, match=r"test_type must be one of"):
        phillips_ouliaris_cv("unknown", "c", 2, 500)
    with pytest.raises(ValueError, match=r"trend must be one of "):
        phillips_ouliaris_cv("pu", "unknown", 2, 500)
    with pytest.raises(ValueError, match=r"The number of stochastic trends must"):
        phillips_ouliaris_cv("pu", "ct", 25, 500)
    with pytest.warns(
        CriticalValueWarning, match=r"The sample size is smaller than the smallest"
    ):
        phillips_ouliaris_cv("pu", "ct", 2, 10)


def test_pval_exceptions():
    with pytest.raises(ValueError, match=r"test_type must be one of"):
        phillips_ouliaris_pval(3.0, "unknown", "c", 2)
    with pytest.raises(ValueError, match=r"trend must be one of "):
        phillips_ouliaris_pval(3.0, "pu", "unknown", 2)
    with pytest.raises(ValueError, match=r"The number of stochastic trends must"):
        phillips_ouliaris_pval(3.0, "pu", "ct", 25)


def test_pval_extremes():
    assert phillips_ouliaris_pval(10.0, "zt", "n", 2) == 1.0
    np.testing.assert_allclose(phillips_ouliaris_pval(2.1, "zt", "n", 2), 0.998532187)
    assert phillips_ouliaris_pval(-3000.0, "zt", "n", 2) == 0.0
    # Above and below tau-star
    above = phillips_ouliaris_pval(1.0, "zt", "n", 2)
    below = phillips_ouliaris_pval(0.0, "zt", "n", 2)
    assert above > below


def test_pval_small_p_in_log(monkeypatch):
    # The ADF-Z table has a small p polynomial in log|stat|, and mackinnonp
    # evaluates it independently
    key = ("Za", "c", 3)
    monkeypatch.setitem(po_module.PVAL_SMALL_P, key, adf_z_small_p["c"])
    monkeypatch.setitem(po_module.PVAL_LARGE_P, key, adf_z_large_p["c"])
    monkeypatch.setitem(po_module.PVAL_TAU_STAR, key, adf_z_star["c"])
    monkeypatch.setitem(po_module.PVAL_TAU_MIN, key, -np.inf)
    monkeypatch.setitem(po_module.PVAL_TAU_MAX, key, np.inf)
    monkeypatch.setitem(po_module.PVAL_SMALL_P_LOG, "Za", True)
    star = adf_z_star["c"]
    for stat in (-1e6, -50.0, -20.0, star - 1e-6, star, star + 1e-6, -1.0, 3.0):
        expected = mackinnonp(stat, regression="c", dist_type="adf-z")
        assert_allclose(phillips_ouliaris_pval(stat, "za", "c", 3), expected)


@pytest.mark.parametrize("test_type", ["za", "zt", "pu", "pz"])
@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_pval_infinite_and_huge(test_type, trend):
    # Some tables have infinite bounds, and then the polynomials are evaluated at
    # the statistic, which overflows when it is huge
    for num in range(2, 14):
        for stat in (np.inf, 1e300, 1e200, 1e12):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                large = phillips_ouliaris_pval(stat, test_type, trend, num)
                small = phillips_ouliaris_pval(-stat, test_type, trend, num)
            assert isinstance(large, float)
            assert isinstance(small, float)
            if test_type in ("pu", "pz"):
                # Large values reject
                large, small = small, large
            assert large == 1.0
            assert small == 0.0


@pytest.mark.parametrize("test_type", ["za", "zt", "pu", "pz"])
@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_pval_agrees_with_cv(test_type, trend):
    # Both come from the same simulations
    for num in range(2, 14):
        cv = phillips_ouliaris_cv(test_type, trend, num, 2000)
        for level in (1, 5, 10):
            pval = phillips_ouliaris_pval(cv[level], test_type, trend, num)
            assert_allclose(pval, level / 100, atol=0.004)


@pytest.mark.parametrize("test_type", ["za", "zt", "pu", "pz"])
@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_pval_continuous_and_monotone(test_type, trend):
    # Large values reject for pu and pz, which are positive
    upper = test_type in ("pu", "pz")
    for num in range(2, 14):
        cv = phillips_ouliaris_cv(test_type, trend, num, 2000)
        # From not extreme to extreme, so that the p-values decrease
        stats = np.linspace(0.05 if upper else -0.5, 2, 400) * cv[1]
        pvals = np.array(
            [phillips_ouliaris_pval(stat, test_type, trend, num) for stat in stats]
        )
        steps = np.diff(pvals)
        assert steps.max() <= 1e-12
        assert steps.min() > -0.05
        # On the two sides of the point where the polynomials meet
        star = po_module.PVAL_TAU_STAR[(test_type.title(), trend, num)]
        star = -star if upper else star
        below = phillips_ouliaris_pval(star * (1 - 1e-9), test_type, trend, num)
        above = phillips_ouliaris_pval(star * (1 + 1e-9), test_type, trend, num)
        assert_allclose(below, above, atol=1e-6)


def test_auto_bandwidth(trivariate_data):
    y, x = trivariate_data
    res = phillips_ouliaris(y, x)
    assert isinstance(res.summary(), Summary)
    assert int(res.bandwidth) != res.bandwidth
    res = phillips_ouliaris(y, x, force_int=True)
    assert int(res.bandwidth) == res.bandwidth


@pytest.mark.parametrize("test_type", ["za", "zt", "pu", "pz"])
@pytest.mark.parametrize("kernel", ["bartlett", "parzen", "quadratic-spectral"])
def test_bandwidth_method(trivariate_data, test_type, kernel):
    y, x = trivariate_data
    nw = phillips_ouliaris(y, x, test_type=test_type, kernel=kernel)
    default = phillips_ouliaris(
        y, x, test_type=test_type, kernel=kernel, bandwidth_method="Newey_West"
    )
    assert_allclose(default.stat, nw.stat, rtol=1e-12)
    andrews = phillips_ouliaris(
        y, x, test_type=test_type, kernel=kernel, bandwidth_method="andrews"
    )
    assert andrews.bandwidth != nw.bandwidth
    # The statistic is the one with the bandwidth that the method selected
    direct = phillips_ouliaris(
        y, x, test_type=test_type, kernel=kernel, bandwidth=andrews.bandwidth
    )
    assert_allclose(andrews.stat, direct.stat, rtol=1e-12)
    # bandwidth_method is ignored when bandwidth is given
    fixed = phillips_ouliaris(
        y,
        x,
        test_type=test_type,
        kernel=kernel,
        bandwidth=5,
        bandwidth_method="andrews",
    )
    assert fixed.bandwidth == 5


@pytest.mark.parametrize("kernel", KERNELS)
def test_all_kernels(trivariate_data, kernel):
    y, x = trivariate_data
    res = phillips_ouliaris(y, x, kernel=kernel)
    # The names of the kernels are the names of the classes
    assert res.kernel == kernel


@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
@pytest.mark.parametrize("test_type", ["za", "zt", "pu", "pz"])
def test_distribution_order(trivariate_data, trend, test_type):
    y, x = trivariate_data
    res = phillips_ouliaris(y, x, trend=trend, test_type=test_type, bandwidth=5)
    assert res.distribution_order == 3
    assert "Distribution Order: 3" in str(res)
    assert "Distribution Order: 3" in res.summary().as_text()

    x_1d = x.iloc[:, 0] if hasattr(x, "iloc") else x[:, 0]
    res_biv = phillips_ouliaris(y, x_1d, trend=trend, test_type=test_type, bandwidth=5)
    assert res_biv.distribution_order == 2
    assert "Distribution Order: 2" in str(res_biv)
    assert "Distribution Order: 2" in res_biv.summary().as_text()
