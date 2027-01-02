import numpy as np
import pytest

from arch.utility.array import as_float64, to_array_1d


def test_to_array_1d_single_object():
    result = to_array_1d(np.array([1.5], dtype=object))
    assert result.dtype == np.float64
    assert result.shape == (1,)
    assert result[0] == 1.5


@pytest.mark.parametrize(
    ("value", "dtype"), [(1.5, np.float64), (1 + 2j, np.complex128)]
)
def test_object_scalar(value, dtype):
    data = np.array(value, dtype=object)
    result = as_float64(data, "x", allow_complex=True)
    assert isinstance(result, np.ndarray)
    assert result.shape == data.shape
    assert result.dtype == dtype
    assert result.item() == value


def test_object_scalar_string():
    with pytest.raises(TypeError, match="got strings"):
        as_float64(np.array("1.5", dtype=object), "x")
