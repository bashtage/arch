"""
Tests that the DFGLS critical values are those of the statistic that DFGLS computes.
"""

from numpy.testing import assert_allclose
import pytest

from arch.unitroot.unitroot import mackinnoncrit

# 1, 5 and 10 percentiles of 2,000,000 simulated DFGLS t-statistics with lags=0, by
# trend and number of observations. The variance of the residuals is the sum of squares
# over nobs - 2, as in the regression of DFGLS.
SIMULATED_QUANTILES = {
    ("c", 20): [-3.3122, -2.6218, -2.3068],
    ("c", 25): [-3.1694, -2.5095, -2.2010],
    ("c", 50): [-2.8965, -2.2720, -1.9670],
    ("ct", 20): [-4.4693, -3.6653, -3.2909],
    ("ct", 25): [-4.2374, -3.5057, -3.1628],
    ("ct", 50): [-3.8045, -3.1849, -2.8826],
}


@pytest.mark.parametrize(("trend", "nobs"), list(SIMULATED_QUANTILES))
def test_critical_values_match_simulated_quantiles(trend, nobs):
    # The regression has one observation fewer than the data
    crit = mackinnoncrit(regression=trend, nobs=nobs - 1, dist_type="dfgls")
    assert_allclose(crit, SIMULATED_QUANTILES[trend, nobs], rtol=0, atol=0.01)
