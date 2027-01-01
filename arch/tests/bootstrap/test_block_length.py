import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from arch.bootstrap.base import optimal_block_length


def test_block_length():
    rs = np.random.RandomState(0)
    e = rs.standard_normal(10000 + 100)
    y = e
    for i in range(1, len(e)):
        y[i] = 0.3 * y[i - 1] + e[i]
    s = pd.Series(y[100:], name="x")
    bl = optimal_block_length(s)
    sb, cb = bl.loc["x"]
    assert_allclose(sb, 13.635665, rtol=1e-4)
    assert_allclose(cb, 15.60894, rtol=1e-4)

    df = pd.DataFrame([s, s]).T
    df.columns = ["x", "y"]
    bl = optimal_block_length(df)
    for idx in ("x", "y"):
        sb, cb = bl.loc[idx]
        assert_allclose(sb, 13.635665, rtol=1e-4)
        assert_allclose(cb, 15.60894, rtol=1e-4)

    assert tuple(bl.columns) == ("stationary", "circular")
    assert tuple(bl.index) == ("x", "y")

    bl = optimal_block_length(np.asarray(df))
    assert tuple(bl.index) == (0, 1)


def test_block_length_uses_matched_lag_pairs():
    x = np.array([0, 2, 0, 2, 0, 0, -2, -1, -2, 0, -2, 1, -2, 2, 0, 1, -1, -1, 1, 0])
    # Using all 13 pairs at lag 7 gives |rho| = 0.5021 < 0.5101. Lags 3 to 7
    # are the first five below the cutoff, so m = 6.
    expected = [1.793448873608, 2.052986468910]
    assert_allclose(optimal_block_length(x).iloc[0], expected, rtol=1e-12)


def test_block_length_strong_dependence():
    rs = np.random.RandomState(1)
    y = rs.standard_normal(1000)
    for i in range(1, len(y)):
        y[i] += 0.85 * y[i - 1]
    # The autocorrelations are below the cutoff from lag 9. This is known at lag 14,
    # but the autocovariances up to lag 18 are used.
    expected = [20.624514754, 23.609175785]
    assert_allclose(optimal_block_length(y).iloc[0], expected, rtol=1e-6)


@pytest.mark.parametrize("exponent", [-400, 400])
def test_block_length_is_invariant_to_scale(exponent):
    x = np.array([2.0, 5.0, 4.0, 0.0, 5.0, 5.0, 5.0, -5.0, -1.0, 1.0, -2.0, -1.0])
    expected = optimal_block_length(x)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        actual = optimal_block_length(np.ldexp(x, exponent))
    assert_allclose(actual, expected, rtol=1e-13, equal_nan=False)


def test_block_length_constant_column_raises():
    # A constant series has zero autocovariances, so the Politis-White
    # ratio is 0 / 0 and the estimate used to be NaN
    with pytest.raises(ValueError, match="constant column"):
        optimal_block_length(np.ones(50))
    with pytest.raises(ValueError, match=r"constant column\(s\) \['b'\]"):
        frame = pd.DataFrame(
            {"a": np.random.default_rng(0).standard_normal(50), "b": np.ones(50)}
        )
        optimal_block_length(frame)
    # A non-constant series still returns finite block lengths
    out = optimal_block_length(np.random.default_rng(0).standard_normal(50))
    assert np.isfinite(out.to_numpy()).all()
