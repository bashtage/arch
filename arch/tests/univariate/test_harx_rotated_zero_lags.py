import numpy as np
from numpy.testing import assert_allclose

from arch.univariate import HARX


def test_harx_rotated_zero_lags():
    y = np.array([1.0, -2.0, 3.0, -4.0, 5.0])
    model = HARX(y, lags=0, use_rotated=True)
    assert model.parameter_names() == ["Const"]
    assert_allclose(model.fit().params, [y.mean(), y.var()])
