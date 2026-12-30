import numpy as np
from numpy.testing import assert_allclose
import pytest

from arch.bootstrap import IIDBootstrap


@pytest.mark.parametrize("api", ["conf_int", "pvalues"])
@pytest.mark.parametrize("method", ["basic", "percentile", "norm"])
def test_unused_std_err_func(api, method):
    def std_err_func(params, x):
        pytest.fail("Only the studentized bootstrap should call std_err_func")

    bs = IIDBootstrap(np.arange(10.0), seed=0)
    compute = getattr(bs, api)
    expected = compute(np.mean, reps=20, method=method)
    bs.reset()
    actual = compute(np.mean, reps=20, method=method, std_err_func=std_err_func)
    assert_allclose(actual, expected)
