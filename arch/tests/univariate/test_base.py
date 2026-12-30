import numpy as np
import pytest

from arch.univariate.base import format_float_fixed, implicit_constant


def test_format_float_fixed():
    out = format_float_fixed(0.0)
    assert out == "0.0000"
    out = format_float_fixed(1.23e-9)
    assert out == "1.2300e-09"
    out = format_float_fixed(123456789.0)
    assert out == "1.2346e+08"


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (np.zeros((5, 1)), False),
        (np.zeros((5, 3)), False),
        (np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]), False),
        (np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 1.0], [3.0, 3.0, 1.0]]), True),
        (np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]), True),
        (np.empty((0, 0)), False),
        (np.empty((0, 2)), False),
        (np.empty((5, 0)), False),
    ],
)
def test_implicit_constant_rank_deficient_and_empty(x, expected):
    result = implicit_constant(x)
    assert isinstance(result, bool)
    assert result is expected
