import numpy as np
from numpy.testing import assert_array_equal
import pytest

from arch.bootstrap import SPA


@pytest.mark.parametrize("shape", [(2,), (2, 1)])
def test_spa_subset_selector_shape(shape):
    benchmark = np.arange(10.0, 30.0)
    models = np.column_stack([np.zeros(20), np.ones(20)])
    spa = SPA(benchmark, models, reps=20, studentize=False, seed=0)
    spa.subset(np.array([False, True]).reshape(shape))
    spa.compute()
    assert_array_equal(spa.better_models(), [1])


def test_spa_subset_single_model():
    benchmark = np.arange(10.0, 30.0)
    spa = SPA(benchmark, np.zeros((20, 1)), reps=20, studentize=False, seed=0)
    with pytest.raises(ValueError, match=r"^selector must be "):
        spa.subset(True)
    spa.subset([[True]])
    spa.compute()
    assert_array_equal(spa.better_models(), [0])
