import numpy as np
import pandas as pd
import pytest

from arch.unitroot.cointegration import FullyModifiedOLS

Y = np.array([2, 1, 5, 3, 4, 8, 6, 7])
X = pd.Series(
    [1, 2, 4, 2, 5, 6, 4, 7], index=pd.date_range("2000-01-01", periods=8), name="x"
)


@pytest.mark.parametrize("x", [X, X.to_frame()])
def test_array_y_uses_x_index(x):
    result = FullyModifiedOLS(Y, x).fit(bandwidth=0)
    expected = FullyModifiedOLS(pd.Series(Y, index=x.index), x).fit(bandwidth=0)
    pd.testing.assert_series_equal(result.resid, expected.resid)


@pytest.mark.parametrize("y", [pd.Series(Y), pd.DataFrame(Y)])
def test_pandas_y_requires_matching_index(y):
    with pytest.raises(ValueError, match="same index as y"):
        FullyModifiedOLS(y, X)
