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


@pytest.mark.parametrize(
    ("model", "lags", "hold_back"),
    [
        (ARX, [2, 2**64 - 1], None),
        (HARX, [[1, 2**64 - 2], [3, 2**64 - 1]], None),
        (HARX, [2**63], None),
        (HARX, 2**63, 0),
        (ARX, 2**63, None),
    ],
)
def test_uint64_lags_out_of_range(model, lags, hold_back):
    with pytest.raises(ValueError, match=rf"^lags must be .*{np.iinfo(np.int64).max}"):
        model(None, lags=np.uint64(lags), hold_back=hold_back)


@pytest.mark.parametrize(
    ("model", "lags"),
    [
        (ARX, [1, 2**64 - 1]),
        (ARX, [2**63]),
        (HARX, [[1, 2**63], [2, 2**63]]),
        (HARX, 2**63),
    ],
)
def test_uint64_lags_exceed_sample(model, lags):
    with pytest.raises(
        ValueError, match=r"^lags must be smaller than the number of observations \(8\)"
    ):
        model(np.arange(8.0), lags=np.uint64(lags))
