import numpy as np
from numpy.testing import assert_array_equal
import pandas as pd
import pytest

from arch.bootstrap import SPA


@pytest.fixture
def spa():
    benchmark = np.arange(10.0, 30.0)
    models = np.column_stack([np.zeros(20), np.ones(20)])
    return SPA(benchmark, models, reps=20, studentize=False, seed=0)


@pytest.mark.parametrize(
    "selector",
    [
        np.array([False, True]),
        np.array([[False], [True]]),
        [False, True],
        [[False], [True]],
        pd.Series([False, True]),
        pd.DataFrame([False, True]),
    ],
)
def test_spa_subset_selector_shape(spa, selector):
    spa.subset(selector)
    spa.compute()
    assert_array_equal(spa.better_models(), [1])


@pytest.mark.parametrize("shape", [(1, 2), (1, 2, 1), (2, 1, 1)])
def test_spa_subset_selector_invalid_shape(spa, shape):
    selector = np.array([False, True]).reshape(shape)
    with pytest.raises(ValueError, match=r"selector must be a 1-d or column .* shape"):
        spa.subset(selector)
    # The selector is not changed
    assert_array_equal(spa._selector, [True, True])


def test_spa_subset_one_model():
    spa = SPA(np.arange(10.0, 30.0), np.ones(20), reps=20, seed=0)
    with pytest.raises(ValueError, match=r"selector must be a 1-d or column .* shape"):
        spa.subset(True)
    spa.subset([[True]])
    assert spa._selector.shape == (1,)
