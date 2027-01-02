import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest
from scipy import stats

from arch.univariate import excess_kurtosis, hill_estimator, var_ratio
from arch.univariate.distribution import Normal, StudentsT
from arch.univariate.mean import ZeroMean
from arch.univariate.volatility import ConstantVariance


class PositiveTailNormal(Normal):
    def ppf(self, pits, parameters=None):
        return 1.0


class NonfiniteTailNormal(Normal):
    def ppf(self, pits, parameters=None):
        return np.nan


def test_excess_kurtosis():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, np.nan])
    assert_allclose(excess_kurtosis(x), stats.kurtosis(x[:-1], fisher=True))


def test_excess_kurtosis_constant():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_equal(np.isnan(excess_kurtosis(np.ones(10))), True)
        assert_equal(np.isnan(excess_kurtosis(np.zeros(10))), True)
        assert_equal(np.isnan(excess_kurtosis(np.array([1.0]))), True)


@pytest.mark.parametrize("value", [0.1, np.finfo(float).max])
def test_excess_kurtosis_constant_before_demeaning(value):
    # The sample mean can round away from a constant or overflow.
    x = np.array([np.nan, value, value, value])
    with np.errstate(all="raise"):
        assert np.isnan(excess_kurtosis(x))


@pytest.mark.parametrize("scale", [1e100, 1e-100, 1e200, 1e-200])
def test_excess_kurtosis_scale_invariance(scale):
    x = np.array([-1.5, -0.8, -0.4, 0.2, 0.7, 1.0, 1.8, 2.4])
    expected = excess_kurtosis(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scaled = excess_kurtosis(x * scale)
    assert_allclose(scaled, expected)


@pytest.mark.parametrize("power", [500, -500])
def test_excess_kurtosis_power_of_two_invariance(power):
    x = np.array([-1.5, -0.8, -0.4, 0.2, 0.7, 1.0, 1.8, 2.4])
    demeaned = x - x.mean()
    direct = float(np.mean(demeaned**4.0) / np.mean(demeaned**2.0) ** 2.0 - 3.0)
    assert_allclose(excess_kurtosis(x), direct, rtol=1e-13)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_allclose(excess_kurtosis(np.ldexp(x, power)), direct, rtol=1e-13)


def test_excess_kurtosis_no_finite():
    with pytest.raises(ValueError, match="at least one finite"):
        excess_kurtosis(np.array([np.nan, np.inf]))


def test_hill_estimator():
    x = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    expected = 1.0 / np.mean(np.log(np.array([8.0, 16.0])) - np.log(4.0))
    assert_allclose(hill_estimator(x, 2), expected)


def test_hill_estimator_default_k():
    x = np.arange(1.0, 10.0)
    expected = 1.0 / np.mean(np.log(np.array([7.0, 8.0, 9.0])) - np.log(6.0))
    assert_allclose(hill_estimator(x), expected)


def test_hill_estimator_default_k_with_zeros():
    # Previously int(sqrt(nobs)) exceeded positive - 1 and raised ValueError
    x = np.array([0.0] * 10 + [1.0, 2.0, 4.0])
    expected = 1.0 / (np.log(4.0) - np.log(2.0))
    assert_allclose(hill_estimator(x), expected)
    assert_allclose(hill_estimator(x), hill_estimator(x, k=1))

    # Minimal positive count (positive=2) padded with zeros so int(sqrt(nobs)) >= 2
    x_min = np.array([0.0, 0.0, 1.0, 2.0])
    assert_allclose(hill_estimator(x_min), 1.0 / (np.log(2.0) - np.log(1.0)))
    assert_allclose(hill_estimator(x_min), hill_estimator(x_min, k=1))

    # Leading/trailing zeros do not change default k when non-zero count is unchanged
    nonzero = np.arange(1.0, 10.0)
    padded = np.concatenate([np.zeros(20), nonzero])
    assert_allclose(hill_estimator(padded), hill_estimator(nonzero))

    # Verify the result method path as well
    mod = ZeroMean(x, volatility=ConstantVariance(), distribution=Normal())
    res = mod.fix(np.array([1.0]))
    assert_allclose(res.hill_estimator(), hill_estimator(res.std_resid))


def test_hill_estimator_invalid_k():
    x = np.arange(1.0, 10.0)
    with pytest.raises(ValueError, match=r"k must be an integer >= 1 or None; got 0"):
        hill_estimator(x, 0)
    with pytest.raises(ValueError, match=r"k must be an integer in \[1, 8\]; got 9"):
        hill_estimator(x, 9)
    with pytest.raises(TypeError, match="k must be an integer"):
        hill_estimator(x, 2.0)


def test_hill_estimator_no_positive():
    with pytest.raises(ValueError, match="at least two non-zero"):
        hill_estimator(np.zeros(10))


def test_hill_estimator_repeated_extremes():
    assert_equal(hill_estimator(np.array([1.0, 2.0, 2.0, 2.0]), 2), np.inf)


def test_var_ratio():
    assert_allclose(var_ratio(), 1.0)
    assert_allclose(var_ratio(distribution=Normal()), 1.0)

    # p is the probability of an exception: 0.01 is a 99% VaR
    p = 0.01
    nu = 8.0
    gaussian_var = -stats.norm.ppf(p)
    model_var = -StudentsT().ppf(p, [nu])
    assert_allclose(var_ratio(p, StudentsT(), [nu]), gaussian_var / model_var)
    # The default is the 99.9% VaR
    assert_allclose(
        var_ratio(distribution=StudentsT(), parameters=[nu]),
        stats.norm.ppf(0.001) / StudentsT().ppf(0.001, [nu]),
    )


def test_var_ratio_invalid():
    with pytest.raises(ValueError, match=r"p must be a finite float in \(0, 0.5\)"):
        var_ratio(0.5)
    # A confidence level is not a probability of an exception
    with pytest.raises(ValueError, match=r"p must be a finite float in \(0, 0.5\)"):
        var_ratio(0.99)
    with pytest.raises(
        TypeError, match=r"distribution must be an instance of Distribution or None"
    ):
        var_ratio(distribution="normal")


def test_var_ratio_no_level():
    # var_ratio is new in 9.0, and only takes p, the probability of an exception
    data = np.array([-1.5, -0.8, -0.4, 0.2, 0.7, 1.0, 1.8, 2.4])
    mod = ZeroMean(data, volatility=ConstantVariance(), distribution=StudentsT())
    res = mod.fix(np.array([1.0, 8.0]))
    for func in (var_ratio, res.var_ratio):
        with pytest.raises(TypeError, match="level"):
            func(level=0.99)  # type: ignore[call-arg]


def test_var_ratio_invalid_model_var():
    with pytest.raises(ValueError, match="positive finite"):
        var_ratio(distribution=PositiveTailNormal())
    with pytest.raises(ValueError, match="positive finite"):
        var_ratio(distribution=NonfiniteTailNormal())


def test_result_diagnostics():
    data = np.array([-1.5, -0.8, -0.4, 0.2, 0.7, 1.0, 1.8, 2.4])
    mod = ZeroMean(data, volatility=ConstantVariance(), distribution=StudentsT())
    res = mod.fix(np.array([1.0, 8.0]))

    assert_allclose(res.excess_kurtosis, excess_kurtosis(res.std_resid))
    assert_allclose(res.hill_estimator(2), hill_estimator(res.std_resid, 2))
    assert_allclose(res.var_ratio(0.01), var_ratio(0.01, StudentsT(), [8.0]))
    assert_allclose(res.var_ratio(), var_ratio(0.001, StudentsT(), [8.0]))
