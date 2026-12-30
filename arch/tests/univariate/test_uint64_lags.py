import numpy as np
from numpy.testing import assert_array_equal
import pytest

from arch.univariate import ARX, HARX


@pytest.mark.parametrize(
    ("model", "lags", "kwargs"),
    [
        (ARX, [1, 3], {}),
        (ARX, 0, {}),
        (ARX, 2, {}),
        (HARX, [[1, 2], [1, 3]], {}),
        (HARX, [1, 3], {"use_rotated": True}),
        (HARX, 0, {}),
        (HARX, 2, {}),
    ],
)
def test_uint64_lags(model, lags, kwargs):
    y = np.arange(8.0)
    expected = model(y, lags=lags, **kwargs)
    actual = model(y, lags=np.uint64(lags), **kwargs)
    assert_array_equal(actual.regressors, expected.regressors)


def test_uint64_lags_hold_back():
    with pytest.warns(RuntimeWarning, match="hold_back"):
        model = HARX(np.arange(8.0), lags=np.uint64(2), hold_back=0)
    assert model._hold_back == 2
