from itertools import product
import re

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.special import spherical_jn

from arch._typing import ArrayLike
from arch.covariance import kernel as kernel_module
from arch.covariance.kernel import (
    KERNEL_ESTIMATORS,
    KERNELS,
    Andrews,
    Bartlett,
    CovarianceEstimate,
    CovarianceEstimator,
    Gallant,
    NeweyWest,
    Parzen,
    ParzenCauchy,
    ParzenGeometric,
    ParzenRiesz,
    QuadraticSpectral,
    TukeyHamming,
    TukeyHanning,
    TukeyParzen,
    ZeroLag,
    get_kernel_estimator,
    normalize_kernel_name,
)

ESTIMATORS = [
    Andrews,
    Bartlett,
    Gallant,
    NeweyWest,
    Parzen,
    ParzenCauchy,
    ParzenGeometric,
    ParzenRiesz,
    QuadraticSpectral,
    TukeyHamming,
    TukeyHanning,
    TukeyParzen,
]

KERNEL_PARAMS = {
    "Andrews": (1.3221, 2, 2 / 25),
    "Bartlett": (1.1447, 1, 2 / 9),
    "Gallant": (2.6614, 2, 4 / 25),
    "NeweyWest": (1.1447, 1, 2 / 9),
    "Parzen": (2.6614, 2, 4 / 25),
    "ParzenCauchy": (1.0924, 2, 4 / 25),
    "ParzenGeometric": (1.0000, 1, 2 / 9),
    "ParzenRiesz": (1.1340, 2, 4 / 25),
    "QuadraticSpectral": (1.3221, 2, 2 / 25),
    "TukeyHamming": (1.6694, 2, 4 / 25),
    "TukeyHanning": (1.7462, 2, 4 / 25),
    "TukeyParzen": (1.8587, 2, 4 / 25),
}


DATA_PARAMS = list(product([1, 2], [True, False]))
DATA_IDS = [f"{ndim}-{pandas}" for ndim, pandas in DATA_PARAMS]


@pytest.fixture(scope="module", params=DATA_PARAMS, ids=DATA_IDS)
def data(request) -> ArrayLike:
    rs = np.random.RandomState([3894830, 432841, 323297, 8927821])
    ndim, use_pandas = request.param
    burn = 100
    size: tuple[int, ...] = (500 + burn,)
    if ndim == 2:
        size += (3,)
    e = rs.standard_normal(size)
    if ndim == 1:
        phi = rs.uniform(0, 0.9)
        for i in range(1, size[0]):
            e[i] += e[i - 1] * phi
    else:
        phi_arr = np.diag(rs.uniform(0, 0.9, size[1]))
        for i in range(1, size[0]):
            e[i] += e[i - 1] @ phi_arr
    e = e[burn:]
    if use_pandas:
        if ndim == 1:
            return pd.Series(e, name="x")
        else:
            return pd.DataFrame(e, columns=[f"x{i}" for i in range(e.shape[1])])
    return e


@pytest.fixture(params=ESTIMATORS)
def estimator(request) -> CovarianceEstimator:
    return request.param


def test_covariance_smoke(data: ArrayLike, estimator: type[CovarianceEstimator]):
    cov = estimator(data)
    est_cov = cov.cov
    ndim = data.shape[1] if data.ndim > 1 else 1
    assert isinstance(est_cov, CovarianceEstimate)
    assert est_cov.long_run.shape == (ndim, ndim)
    assert est_cov.short_run.shape == (ndim, ndim)
    assert est_cov.one_sided_strict.shape == (ndim, ndim)
    assert est_cov.one_sided.shape == (ndim, ndim)
    assert isinstance(str(cov), str)
    assert isinstance(repr(cov), str)


def test_covariance_errors(data: ArrayLike, estimator: type[CovarianceEstimator]):
    with pytest.raises(ValueError, match=r"df_adjust must be an integer in \[0, "):
        estimator(data, df_adjust=data.shape[0] + 1)
    with pytest.raises(ValueError, match=r"df_adjust must be an integer in "):
        estimator(data, df_adjust=-2)
    with pytest.raises(TypeError, match=r"df_adjust must be an integer"):
        # Type ignored due to invalid type used in test
        estimator(data, df_adjust=np.ones(2))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"bandwidth must be"):
        estimator(data, bandwidth=-3)
    with pytest.raises(ValueError, match=r"weights must be"):
        estimator(data, weights=np.ones(7))


def test_bartlett_auto(data: ArrayLike):
    nw = Bartlett(data, force_int=True)
    # The integer part of the optimal bandwidths 8.48 and 11.87, as in Newey and West
    # (1994), see SANDWICH_NW_BANDWIDTHS
    if data.ndim == 1:
        expected_bw = 8
    else:
        expected_bw = 11
    assert int(nw.bandwidth) == expected_bw
    expected = 1.0 - np.arange(nw.bandwidth + 1) / (nw.bandwidth + 1)
    assert_allclose(nw.kernel_weights, expected)
    resid = data - np.asarray(data.mean(axis=0))
    resid = np.asarray(resid)
    nobs = resid.shape[0]
    expected_cov = resid.T @ resid / nobs
    assert_allclose(expected_cov, np.squeeze(nw.cov.short_run))
    expected_oss = np.zeros_like(expected_cov)
    for i in range(1, int(nw.bandwidth) + 1):
        gamma = (resid[i:].T @ resid[:-i]) / nobs
        expected_oss += expected[i] * gamma
        expected_cov += expected[i] * (gamma + gamma.T)
    assert_allclose(expected_oss, np.squeeze(nw.cov.one_sided_strict))
    assert_allclose(expected_cov, np.squeeze(nw.cov.long_run))
    ce = CovarianceEstimate(
        short_run=np.asarray(nw.cov.short_run),
        one_sided_strict=np.asarray(nw.cov.one_sided_strict),
        long_run=np.asarray(nw.cov.long_run),
        one_sided=np.asarray(nw.cov.one_sided),
    )
    assert_allclose(ce.short_run, nw.cov.short_run)
    assert_allclose(ce.one_sided_strict, nw.cov.one_sided_strict)
    assert_allclose(ce.long_run, nw.cov.long_run)
    assert_allclose(ce.one_sided, nw.cov.one_sided)


def test_parzen_auto(data: ArrayLike):
    pz = Parzen(data, force_int=True)

    # The integer parts of the optimal bandwidths 15.56 and 16.28, with weights
    # k(h / (H + 1))
    if data.ndim == 1:
        expected_bw: tuple[int, ...] = (15,)
        expected_weights = [
            1.00000000e00,
            9.78027344e-01,
            9.17968750e-01,
            8.28613281e-01,
            7.18750000e-01,
            5.97167969e-01,
            4.72656250e-01,
            3.54003906e-01,
            2.50000000e-01,
            1.67480469e-01,
            1.05468750e-01,
            6.10351562e-02,
            3.12500000e-02,
            1.31835938e-02,
            3.90625000e-03,
            4.88281250e-04,
        ]
    else:
        expected_bw = (16,)
        expected_weights = [
            1.00000000e00,
            9.80460004e-01,
            9.26725015e-01,
            8.46122532e-01,
            7.45980053e-01,
            6.33625076e-01,
            5.16385101e-01,
            4.01587625e-01,
            2.96560147e-01,
            2.08426623e-01,
            1.39629554e-01,
            8.79299817e-02,
            5.08854061e-02,
            2.60533279e-02,
            1.09912477e-02,
            3.25666599e-03,
            4.07083249e-04,
        ]
    assert int(pz.bandwidth) in expected_bw
    if data.ndim > 1 or (pz.bandwidth + 1) == len(expected_weights):
        assert_allclose(pz.kernel_weights, np.array(expected_weights), rtol=1e-4)


@pytest.mark.parametrize("bandwidth", [300.0, 1e9])
def test_qs_large_bandwidth(bandwidth: float):
    x = np.arange(12.0)
    weights = QuadraticSpectral(x, bandwidth=bandwidth).kernel_weights
    z = 6 * np.pi * x[1:] / (5 * bandwidth)
    # The kernel is 3 * j_1(z) / z, with limit 1 at the origin.
    assert weights[0] == 1.0
    assert_allclose(weights[1:], 3 * spherical_jn(1, z) / z, rtol=3e-13)


def test_qs_auto(data: ArrayLike):
    qs = QuadraticSpectral(data, force_int=True)
    if data.ndim == 1:
        expected_bw = 7
        expected_weights = [
            1.0,
            0.97129429,
            0.88868708,
            0.76215336,
            0.60656912,
            0.43941928,
            0.27818444,
            0.13786058,
            0.0290259,
            -0.043247115,
        ]
    else:
        expected_bw = 8
        expected_weights = [
            1.0,
            0.97796879,
            0.91394558,
            0.81388998,
            0.68693073,
            0.54427698,
            0.3979104,
            0.25923469,
            0.13786058,
            0.04067932,
        ]
    assert int(qs.bandwidth) == expected_bw
    assert_allclose(qs.kernel_weights[:10], np.array(expected_weights))


def test_force_int(data: ArrayLike, estimator: type[CovarianceEstimator]):
    bw = estimator(data, force_int=False).bandwidth
    bw_int = estimator(data, force_int=True).bandwidth
    assert bw_int >= bw
    assert bw_int == int(bw_int)


def test_first_weights(data: ArrayLike, estimator: type[CovarianceEstimator]):
    w = estimator(data).kernel_weights
    assert_allclose(w[0], 1.0)


def test_constants(data: ArrayLike, estimator: type[CovarianceEstimator]):
    cov_est = estimator(data)
    kc, bs, rate = KERNEL_PARAMS[estimator.__name__]
    assert_allclose(cov_est.kernel_const, kc)
    assert cov_est.bandwidth_scale == bs
    assert_allclose(cov_est.rate, rate)


def test_weight_len(data: ArrayLike, estimator: type[CovarianceEstimator]):
    cov_est = estimator(data, force_int=True)
    name = estimator.__name__
    is_qs = name in ("QuadraticSpectral", "Andrews")
    if is_qs:
        exp_len = data.shape[0]
    else:
        exp_len = int(cov_est.bandwidth) + 1
    assert cov_est.kernel_weights.shape[0] == exp_len


def test_kernel_weights(data: ArrayLike, estimator: type[CovarianceEstimator]):
    if data.ndim == 1:
        return
    weights = np.arange(1, data.shape[1] + 1)
    weights = weights / weights.mean()
    wcov = estimator(data, weights=weights, force_int=False)
    cov = estimator(data, force_int=False)
    assert wcov.bandwidth != cov.bandwidth


def test_center(data: ArrayLike, estimator: type[CovarianceEstimator]):
    centered_cov = estimator(data, center=False, force_int=False)
    cov = estimator(data, force_int=False)
    assert centered_cov.bandwidth != cov.bandwidth


def test_kernel_names():
    # The canonical list is the estimators tested here, each of which is a
    # public class, and excludes ZeroLag which is only used when kernel=None
    assert sorted(KERNELS) == sorted(est.__name__ for est in ESTIMATORS)
    assert len(set(KERNELS)) == len(KERNELS) == 12
    assert "ZeroLag" not in KERNELS
    assert ZeroLag.__name__ in kernel_module.__all__
    for name in KERNELS:
        assert name in kernel_module.__all__
        assert issubclass(getattr(kernel_module, name), CovarianceEstimator)


def test_kernel_estimators():
    # One entry for each canonical name, with distinct normalized names
    assert len(KERNEL_ESTIMATORS) == len(KERNELS)
    assert set(KERNEL_ESTIMATORS) == {name.lower() for name in KERNELS}
    for name in KERNELS:
        assert KERNEL_ESTIMATORS[name.lower()] is getattr(kernel_module, name)
    assert ZeroLag not in KERNEL_ESTIMATORS.values()


@pytest.mark.parametrize("cls", [*ESTIMATORS, ZeroLag])
def test_estimator_name(cls: type[CovarianceEstimator]):
    cov = cls(np.arange(10.0))
    assert cov.name == cls.__name__
    assert str(cov).startswith(f"Kernel: {cls.__name__}\n")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Bartlett", "bartlett"),
        ("quadratic-spectral", "quadraticspectral"),
        ("Quadratic_Spectral", "quadraticspectral"),
        ("TUKEY-hanning", "tukeyhanning"),
        ("parzen_cauchy", "parzencauchy"),
    ],
)
def test_normalize_kernel_name(name, expected):
    assert normalize_kernel_name(name) == expected


@pytest.mark.parametrize("name", KERNELS)
def test_get_kernel_estimator(name):
    estimator = getattr(kernel_module, name)
    # Class names, lower case, upper case, hyphenated and underscored
    words = re.sub(r"(?<!^)(?=[A-Z])", "-", name)
    for variant in (name, name.lower(), name.upper(), words, words.replace("-", "_")):
        assert get_kernel_estimator(variant) is estimator
        assert get_kernel_estimator(variant.lower()) is estimator


@pytest.mark.parametrize(
    ("name", "error"),
    [("unknown", ValueError), ("", ValueError), ("zerolag", ValueError)]
    + [("ZeroLag", ValueError), ("zero-lag", ValueError), (1, TypeError)],
)
def test_get_kernel_estimator_errors(name, error):
    with pytest.raises(error, match="kernel must be one of") as e:
        get_kernel_estimator(name)
    # The message lists every available kernel using lower case names
    listed = str(e.value).split("; got")[0]
    for known in KERNELS:
        assert repr(re.sub(r"(?<!^)(?=[A-Z])", "-", known).lower()) in listed
    assert listed == listed.lower()
    # Excluding the value that was received
    assert "zero" not in listed


@pytest.mark.parametrize(
    ("estimator", "const", "q", "rate"),
    [
        (Bartlett, 1.1447, 1, 2 / 9),
        (Parzen, 2.6614, 2, 4 / 25),
        (QuadraticSpectral, 1.3221, 2, 2 / 25),
    ],
    ids=["Bartlett", "Parzen", "QuadraticSpectral"],
)
def test_opt_bandwidth_documented_formula(estimator, const, q, rate):
    # The constants of Andrews (1991) and the nonparametric estimate of the
    # scale from Newey and West (1994), as in the docstring of opt_bandwidth
    rng = np.random.default_rng(0)
    nobs = 500
    shocks = rng.standard_normal(nobs)
    x = np.zeros(nobs)
    for i in range(1, nobs):
        x[i] = 0.5 * x[i - 1] + shocks[i]
    z = x - x.mean()
    n = int(4 * (nobs / 100) ** rate)
    sigma = np.array([z[j:] @ z[: nobs - j] / nobs for j in range(n + 1)])
    lags = np.arange(n + 1)
    s_0 = sigma[0] + 2 * sigma[1:].sum()
    s_q = 2 * (lags[1:] ** q * sigma[1:]).sum()
    expected = const * ((s_q / s_0) ** 2 * nobs) ** (1 / (2 * q + 1))
    assert_allclose(estimator(x).opt_bandwidth, expected, rtol=1e-10)


# sandwich::bwNeweyWest(x, kernel=..., prewhite=FALSE) in R 4.6.1 with sandwich 3.1.3,
# where x is the data of the fixture minus its mean. Its pilot lag is the integer part
# of 4 (T/100)^r, as in Newey and West (1994, eq. 2-2).
SANDWICH_NW_BANDWIDTHS = {
    (1, "Bartlett"): 8.482469062117,
    (1, "Parzen"): 15.558350760305,
    (1, "QuadraticSpectral"): 6.292055048942,
    (2, "Bartlett"): 11.865684348060,
    (2, "Parzen"): 16.276954502525,
    (2, "QuadraticSpectral"): 7.397450850350,
}


@pytest.mark.parametrize("kernel", [Bartlett, Parzen, QuadraticSpectral])
def test_opt_bandwidth_matches_sandwich(data: ArrayLike, kernel):
    expected = SANDWICH_NW_BANDWIDTHS[(data.ndim, kernel.__name__)]
    assert_allclose(kernel(data).opt_bandwidth, expected, rtol=1e-11)


BOUNDED_ESTIMATORS = [
    est for est in ESTIMATORS if est not in (Andrews, QuadraticSpectral)
]


@pytest.mark.parametrize("cls", BOUNDED_ESTIMATORS)
@pytest.mark.parametrize("bandwidth", [1e18, float(np.finfo(float).max)])
@pytest.mark.parametrize("force_int", [False, True])
def test_bounded_kernel_huge_bandwidth(
    cls: type[CovarianceEstimator], bandwidth: float, force_int: bool
) -> None:
    x = np.array(
        [[1.0, -0.5], [2.0, 0.25], [-1.5, 1.0], [0.5, -1.25], [3.0, 2.0]],
        dtype=float,
    )
    nobs = x.shape[0]
    est = cls(x, bandwidth=bandwidth, center=False, force_int=force_int)
    assert est.kernel_weights.shape == (nobs,)
    assert_allclose(est.kernel_weights, np.ones(nobs))
    total = x.sum(axis=0, keepdims=True)
    expected_long_run = (total.T @ total) / nobs
    assert_allclose(est.cov.long_run, expected_long_run, rtol=1e-12, atol=1e-12)

    est_centered = cls(x, bandwidth=bandwidth, center=True, force_int=force_int)
    assert est_centered.kernel_weights.shape == (nobs,)
    assert_allclose(est_centered.cov.long_run, np.zeros((2, 2)), atol=1e-12)


@pytest.mark.parametrize("cls", BOUNDED_ESTIMATORS)
@pytest.mark.parametrize("bandwidth", [4.0, 4.5, 20.0])
def test_bounded_kernel_bandwidth_capped_at_nobs(
    cls: type[CovarianceEstimator], bandwidth: float
) -> None:
    rng = np.random.default_rng(12345)
    x_long = rng.standard_normal((30, 2))
    nobs = 5
    x = x_long[:nobs]

    est = cls(x, bandwidth=bandwidth, center=False)
    ref = cls(x_long, bandwidth=bandwidth, center=False)
    assert est.kernel_weights.shape == (nobs,)
    assert_allclose(est.kernel_weights, ref.kernel_weights[:nobs])

    expected_oss = np.zeros((2, 2))
    for i in range(1, nobs):
        expected_oss += est.kernel_weights[i] * (x[i:].T @ x[:-i]) / nobs
    expected_sr = (x.T @ x) / nobs
    assert_allclose(est.cov.one_sided_strict, expected_oss, rtol=1e-12, atol=1e-12)
    assert_allclose(
        est.cov.long_run,
        expected_sr + expected_oss + expected_oss.T,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("cls", BOUNDED_ESTIMATORS)
def test_bounded_kernel_normal_bandwidth_length(cls: type[CovarianceEstimator]) -> None:
    rng = np.random.default_rng(54321)
    x = rng.standard_normal((20, 2))
    assert cls(x, bandwidth=0.0).kernel_weights.shape == (1,)
    assert cls(x, bandwidth=3.0).kernel_weights.shape == (4,)
    assert cls(x, bandwidth=3.4).kernel_weights.shape == (5,)
