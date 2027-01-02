from arch.compat.numba import jit

from arch._typing import Float64Array, Int64Array


def stationary_bootstrap_sample_python(
    indices: Int64Array, u: Float64Array, p: float
) -> Int64Array:
    """
    Generate indices for sampling from the stationary bootstrap.

    Parameters
    ----------
    indices : ndarray
        Single-dimensional int64 array containing draws from randint with the same
        size as the data in the range of [0,nobs). Modified in place.
    u : ndarray
        Single-dimensional float64 array of standard uniforms, with at least as many
        elements as indices.
    p : float
        Probability that a new block is started in the stationary bootstrap.
        The multiplicative reciprocal of the window length.

    Returns
    -------
    ndarray
        Indices for an iteration of the stationary bootstrap.

    Notes
    -----
    The arrays cannot be None. For speed, the length of u is not checked. If it is
    shorter than indices, it is read past its end, which can return wrong values or
    crash Python.
    """
    num_items = indices.shape[0]
    for i in range(1, num_items):
        if u[i] > p:
            indices[i] = indices[i - 1] + 1
            if indices[i] == num_items:
                indices[i] = 0

    return indices


stationary_bootstrap_sample = jit(stationary_bootstrap_sample_python)
