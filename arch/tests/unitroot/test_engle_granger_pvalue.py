"""
Tests that the Engle-Granger p-value is a smooth function of the test statistic.

The p-value is a cubic in stat below TAU_STAR and another cubic in stat above it.
The two pieces are estimated jointly so that they have the same value and the same
slope at TAU_STAR, and the p-value is monotone in the statistic.
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from arch.unitroot._engle_granger import engle_granger_pval
from arch.unitroot.critical_values.engle_granger import TAU_STAR

KEYS = list(TAU_STAR)

# Mean over the 2000 simulation files engle-granger-results-trend-<trend>-NNNN.npz
# (written by engle_granger_simulation.py in critical_values/simulation) of the 1, 5,
# 10, 50 and 90 percentiles of the statistic with T=2000 observations, rounded to 4
# decimals. The files divided the sum of squared residuals by T, and the percentiles
# are multiplied by sqrt((T - 1) / T) to use T - 1, as engle_granger does. These are
# the data that the p-value models are fit to, and are the reference for the accuracy
# of the fitted p-values.
PERCENTILES = np.array([0.01, 0.05, 0.10, 0.50, 0.90])
SIMULATED_QUANTILES = {
    ("n", 1): [-3.3472, -2.7637, -2.4603, -1.4317, -0.2743],
    ("n", 6): [-5.2532, -4.7099, -4.4261, -3.4581, -2.5285],
    ("n", 11): [-6.4550, -5.9218, -5.6425, -4.6863, -3.7702],
    ("c", 1): [-3.9019, -3.3392, -3.0465, -2.0533, -1.0085],
    ("c", 6): [-5.5271, -4.9867, -4.7042, -3.7391, -2.8099],
    ("c", 11): [-6.6629, -6.1310, -5.8523, -4.8970, -3.9806],
    ("ct", 1): [-4.3352, -3.7854, -3.4998, -2.5368, -1.6027],
    ("ct", 6): [-5.7823, -5.2447, -4.9635, -4.0023, -3.0792],
    ("ct", 11): [-6.8623, -6.3313, -6.0531, -5.0991, -4.1840],
    ("ctt", 1): [-4.7029, -4.1605, -3.8788, -2.9292, -2.0294],
    ("ctt", 6): [-6.0255, -5.4902, -5.2103, -4.2532, -3.3365],
    ("ctt", 11): [-7.0557, -6.5258, -6.2480, -5.2954, -4.3818],
}
# The largest error seen is 2.7e-5 for the 1, 5 and 10 percentiles and 2.0e-3 for the
# 50 and 90 percentiles
ATOL = np.array([1e-4, 1e-4, 1e-4, 4e-3, 4e-3])


@pytest.mark.parametrize("key", KEYS)
def test_pvalue_continuous_at_star(key):
    trend, num_x = key
    star = TAU_STAR[key]
    # stat <= star uses the small p model and the next float is in the large p model
    p_small = engle_granger_pval(star, trend, num_x)
    p_large = engle_granger_pval(float(np.nextafter(star, 0.0)), trend, num_x)
    assert_allclose(p_small, p_large, rtol=0, atol=1e-7)
    for step in (1e-3, 1e-6):
        p_small = engle_granger_pval(star - step, trend, num_x)
        p_large = engle_granger_pval(star + step, trend, num_x)
        # p changes by at most 2 * step times a slope no larger than 0.75
        assert_allclose(p_small, p_large, rtol=0, atol=1.5 * step)


@pytest.mark.parametrize("key", KEYS)
def test_pvalue_derivative_continuous_at_star(key):
    trend, num_x = key
    star = TAU_STAR[key]
    step = 1e-6
    # One-sided finite differences, using the small p model on the left and the
    # large p model on the right
    left = (
        engle_granger_pval(star, trend, num_x)
        - engle_granger_pval(star - step, trend, num_x)
    ) / step
    right = (
        engle_granger_pval(star + step, trend, num_x)
        - engle_granger_pval(float(np.nextafter(star, 0.0)), trend, num_x)
    ) / step
    assert left > 0
    assert_allclose(left, right, rtol=1e-4)


@pytest.mark.parametrize("key", KEYS)
def test_pvalue_monotone_and_bounded(key):
    trend, num_x = key
    star = TAU_STAR[key]
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(-60.0, 10.0, 701),
                star + np.linspace(-0.5, 0.5, 201),
                -np.logspace(-6, 12, 30)[::-1],
                np.logspace(-6, 12, 30),
            ]
        )
    )
    pvals = np.array([engle_granger_pval(float(stat), trend, num_x) for stat in grid])
    assert np.all(np.isfinite(pvals))
    assert np.all(pvals >= 0.0)
    assert np.all(pvals <= 1.0)
    # Allow for rounding when two points of the grid are within 1e-15 of each other
    assert np.all(np.diff(pvals) >= -1e-14)
    assert engle_granger_pval(-np.inf, trend, num_x) == 0.0
    assert engle_granger_pval(np.inf, trend, num_x) == 1.0
    assert pvals[0] < 1e-12
    assert pvals[-1] > 1 - 1e-12
    # The p-value is not constant in the part of the distribution that matters.
    # The normal cdf rounds to the largest double below 1 once 1 - p is below about
    # 1e-16, which some tables with many regressors reach before a statistic of 0,
    # so the p-value can only increase strictly where it differs from 1.
    middle = np.array(
        [
            engle_granger_pval(float(stat), trend, num_x)
            for stat in np.linspace(star - 3, 0, 301)
        ]
    )
    middle = middle[middle < 1 - 1e-12]
    assert np.all(
        np.diff(middle) > 0.0
    ), f"Count 0 or negative {(np.diff(middle) <= 0.0).sum()}"


@pytest.mark.parametrize("key", list(SIMULATED_QUANTILES))
def test_pvalue_matches_simulated_distribution(key):
    trend, num_x = key
    quantiles = SIMULATED_QUANTILES[key]
    pvals = np.array([engle_granger_pval(stat, trend, num_x) for stat in quantiles])
    # assert_allclose does not take an array for atol
    assert np.all(np.abs(pvals - PERCENTILES) <= ATOL)
