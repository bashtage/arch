import numpy as np
import pytest

from arch.utility.cov import cov_nw


@pytest.mark.parametrize("days", [0, 1, 2])
def test_timedelta_is_not_a_flag(days):
    with pytest.raises(TypeError, match=r"^demean must be True, False, 0 or 1"):
        cov_nw(np.arange(3.0), demean=np.timedelta64(days, "D"))


@pytest.mark.parametrize("flag", [np.int64(0), np.int64(1)])
def test_numpy_integer_flag(flag):
    y = np.array([1.0, 3.0])
    assert cov_nw(y, demean=flag) == cov_nw(y, demean=bool(flag))
