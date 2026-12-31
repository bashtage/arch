"""
Tests that the Zivot-Andrews table contains the quantiles of the test statistic.
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from arch.unitroot.critical_values.zivot_andrews import za_critical_values

PERCENTILES = [0.1, 1.0, 5.0, 10.0, 50.0, 90.0, 99.0]

# Percentiles of 2,000,000 simulated statistics with 2000 observations, trim=0.15 and no
# lags, from zivot_andrews_critical_values_simulation.py with --tasks 20 and
# ENTROPY = 987654321, which is not the seed of the table
SIMULATED_QUANTILES = {
    "c": [-5.8774, -5.2932, -4.7990, -4.5472, -3.7127, -2.9227, -2.1743],
    "t": [-5.5078, -4.9004, -4.3796, -4.1103, -3.2256, -2.4580, -1.9443],
    "ct": [-6.1763, -5.5934, -5.0991, -4.8449, -4.0094, -3.2584, -2.6761],
}


@pytest.mark.parametrize("trend", list(SIMULATED_QUANTILES))
def test_table_matches_simulated_quantiles(trend):
    percentiles, quantiles = za_critical_values[trend].T
    actual = np.interp(PERCENTILES, percentiles, quantiles)
    assert_allclose(actual, SIMULATED_QUANTILES[trend], rtol=0, atol=0.015)


@pytest.mark.parametrize("trend", list(SIMULATED_QUANTILES))
def test_table_is_increasing(trend):
    # interp requires increasing values
    assert np.all(np.diff(za_critical_values[trend], axis=0) > 0)
