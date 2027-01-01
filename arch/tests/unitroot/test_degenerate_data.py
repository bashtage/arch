"""
Every unit root and cointegration test with degenerate data.

The statistics are ratios of quantities that are 0 for a constant series, so a
constant y must raise InfeasibleTestException (a ValueError). Previously the tests
returned nan, raised ZeroDivisionError or LinAlgError, or computed arbitrary
statistics and p-values from the rounding errors of removing the mean of a constant
that is not 0 (KPSS rejected stationarity with a p-value of 0.0001).

NaN and inf in the data raise a ValueError that names the argument. A statistic, a
p-value or estimates that are not finite, which data at an extreme scale produce,
and singular matrices raise InfeasibleTestException, where the tests returned nan or
raised LinAlgError or ValueError.
"""

from collections.abc import Callable
import contextlib
from typing import Any
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from statsmodels.regression.linear_model import OLS

from arch.unitroot import (
    ADF,
    DFGLS,
    KPSS,
    PhillipsPerron,
    VarianceRatio,
    ZivotAndrews,
)
from arch.unitroot._shared import _check_finite_data, _check_not_deterministic
from arch.unitroot.cointegration import (
    CanonicalCointegratingReg,
    DynamicOLS,
    FullyModifiedOLS,
    engle_granger,
    phillips_ouliaris,
)
from arch.utility.exceptions import InfeasibleTestException

NOBS = 250
X = pd.DataFrame(
    np.random.default_rng(0).standard_normal((NOBS, 2)).cumsum(0),
    columns=["x0", "x1"],
)


def _unit_root_cases() -> list[Any]:
    lags = (None, 2)
    cases: list[Any] = [
        pytest.param(ADF, {"trend": trend, "lags": lag})
        for trend in ("n", "c", "ct", "ctt")
        for lag in lags
    ]
    cases.extend(
        pytest.param(test, {"trend": trend, "lags": lag})
        for test in (DFGLS, KPSS)
        for trend in ("c", "ct")
        for lag in lags
    )
    cases.extend(
        pytest.param(
            PhillipsPerron, {"trend": trend, "test_type": test_type, "lags": lag}
        )
        for trend in ("n", "c", "ct")
        for test_type in ("tau", "rho")
        for lag in lags
    )
    cases.extend(
        pytest.param(ZivotAndrews, {"trend": trend, "lags": lag})
        for trend in ("c", "t", "ct")
        for lag in lags
    )
    cases.extend(
        pytest.param(
            VarianceRatio,
            {"lags": 2, "trend": trend, "robust": robust, "overlap": overlap},
        )
        for trend in ("n", "c")
        for robust in (True, False)
        for overlap in (True, False)
    )
    return cases


UNIT_ROOT_CASES = _unit_root_cases()


def _id(case: Any) -> str:
    test, kwargs = case.values
    return test.__name__ + "-" + "-".join(f"{k}={v}" for k, v in kwargs.items())


UNIT_ROOT_IDS = [_id(case) for case in UNIT_ROOT_CASES]


def _cointegration_cases() -> list[Any]:
    trends = ("n", "c", "ct", "ctt")
    cases: list[Any] = [
        pytest.param(
            lambda y, trend=trend: engle_granger(y, X, trend=trend),
            id=f"engle_granger-{trend}",
        )
        for trend in trends
    ]
    cases.extend(
        pytest.param(
            lambda y, trend=trend, test_type=test_type: phillips_ouliaris(
                y, X, trend=trend, test_type=test_type
            ),
            id=f"phillips_ouliaris-{trend}-{test_type}",
        )
        for trend in trends
        for test_type in ("za", "zt", "pu", "pz")
    )
    cases.extend(
        pytest.param(
            lambda y, trend=trend: DynamicOLS(y, X, trend=trend).fit(),
            id=f"DynamicOLS-{trend}",
        )
        for trend in trends
    )
    cases.extend(
        pytest.param(
            lambda y, cls=cls, trend=trend: cls(y, X, trend=trend).fit(),
            id=f"{cls.__name__}-{trend}",
        )
        for trend in ("n", "c", "ct")
        for cls in (FullyModifiedOLS, CanonicalCointegratingReg)
    )
    return cases


COINTEGRATION_CASES = _cointegration_cases()

CONSTANTS = [0.0, 1.0, 5.3, -2.5, 1e8]
CONTAINERS: list[tuple[str, Callable[[float], Any]]] = [
    ("ndarray", lambda value: np.full(NOBS, value)),
    ("series", lambda value: pd.Series(np.full(NOBS, value), index=X.index)),
    ("list", lambda value: [value] * NOBS),
]
CONTAINER_IDS = [name for name, _ in CONTAINERS]


def _check_raises(func: Callable[[], Any], value: float) -> None:
    match = r"^y is constant \(every value is " + str(float(value)).replace("+", r"\+")
    with pytest.raises(InfeasibleTestException, match=match) as info:
        func()
    # InfeasibleTestException is also a ValueError
    assert isinstance(info.value, ValueError)


@pytest.mark.parametrize("value", CONSTANTS)
@pytest.mark.parametrize("container", [c for _, c in CONTAINERS], ids=CONTAINER_IDS)
@pytest.mark.parametrize(("test", "kwargs"), UNIT_ROOT_CASES, ids=UNIT_ROOT_IDS)
def test_unit_root_constant(test, kwargs, container, value):
    # Raised when the test is created, and not when the statistic is computed
    _check_raises(lambda: test(container(value), **kwargs), value)


@pytest.mark.parametrize("value", CONSTANTS)
@pytest.mark.parametrize("container", [c for _, c in CONTAINERS], ids=CONTAINER_IDS)
@pytest.mark.parametrize("func", COINTEGRATION_CASES)
def test_cointegration_constant(func, container, value):
    _check_raises(lambda: func(container(value)), value)


def test_integer_constant():
    _check_raises(lambda: KPSS(np.full(NOBS, 3, dtype=np.int64)), 3.0)
    _check_raises(lambda: engle_granger(np.full(NOBS, 3, dtype=np.int64), X), 3.0)


@pytest.mark.parametrize(("test", "kwargs"), UNIT_ROOT_CASES, ids=UNIT_ROOT_IDS)
def test_unit_root_varying(test, kwargs):
    # A series that varies is not affected. 251 observations have 250 differences,
    # a multiple of the lags of the variance ratio test without overlap
    y = np.random.default_rng(1).standard_normal(NOBS + 1).cumsum()
    res = test(y, **kwargs)
    assert np.isfinite(res.stat)
    assert np.isfinite(res.pvalue)


@pytest.mark.parametrize("func", COINTEGRATION_CASES)
def test_cointegration_varying(func):
    y = X.sum(axis=1) + np.random.default_rng(2).standard_normal(NOBS)
    res = func(y)
    if hasattr(res, "stat"):
        assert np.isfinite(res.stat)
        assert np.isfinite(res.pvalue)
    else:
        assert np.all(np.isfinite(np.asarray(res.params)))


def test_constant_except_one_value():
    # Only a series in which every value is the same is constant
    y = np.zeros(NOBS)
    y[NOBS // 2] = 1.0
    KPSS(y)
    ADF(y, lags=2)


def test_too_few_observations_is_reported_first():
    # A specification that is not possible is reported before a constant series
    with pytest.raises(InfeasibleTestException, match="at least 4 observations"):
        ADF(np.zeros(2))
    with pytest.raises(ValueError, match=r"x must be .* with at least 5 rows"):
        engle_granger(np.zeros(2), np.ones((2, 2)))


NOT_FINITE = [np.nan, np.inf, -np.inf]
NOT_FINITE_IDS = ["nan", "inf", "-inf"]
RANDOM_WALK = np.random.default_rng(3).standard_normal(NOBS).cumsum()


@pytest.mark.parametrize("bad", NOT_FINITE, ids=NOT_FINITE_IDS)
@pytest.mark.parametrize(("test", "kwargs"), UNIT_ROOT_CASES, ids=UNIT_ROOT_IDS)
def test_unit_root_not_finite_y(test, kwargs, bad):
    y = RANDOM_WALK.copy()
    y[NOBS // 2] = bad
    with pytest.raises(ValueError, match=r"^y must be a 1-d array of finite numbers"):
        test(y, **kwargs)


@pytest.mark.parametrize("bad", NOT_FINITE, ids=NOT_FINITE_IDS)
@pytest.mark.parametrize("func", COINTEGRATION_CASES)
def test_cointegration_not_finite_y(func, bad):
    y = RANDOM_WALK.copy()
    y[NOBS // 2] = bad
    with pytest.raises(ValueError, match=r"^y must be a 1-d array of finite numbers"):
        func(y)


@pytest.mark.parametrize("bad", NOT_FINITE, ids=NOT_FINITE_IDS)
@pytest.mark.parametrize(
    "func",
    [
        engle_granger,
        phillips_ouliaris,
        lambda y, x: DynamicOLS(y, x).fit(),
        lambda y, x: FullyModifiedOLS(y, x).fit(),
        lambda y, x: CanonicalCointegratingReg(y, x).fit(),
    ],
    ids=["engle_granger", "phillips_ouliaris", "DynamicOLS", "FMOLS", "CCR"],
)
def test_cointegration_not_finite_x(func, bad):
    x = X.copy()
    x.iloc[NOBS // 2, 0] = bad
    with pytest.raises(ValueError, match=r"^x must be a 2-d array of finite numbers"):
        func(RANDOM_WALK, x)


def _finite_or_infeasible(compute: Callable[[], Any]) -> None:
    """
    The result is finite, or InfeasibleTestException is raised, and never nan or inf.

    The data at an extreme scale overflow or underflow, which NumPy warns about.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = compute()
            # The unit root tests compute the statistic when it is first used
            if hasattr(res, "stat"):
                values = [res.stat, res.pvalue]
            else:
                values = [*np.asarray(res.params), *np.asarray(res.cov).ravel()]
        except InfeasibleTestException:
            return
    assert np.all(np.isfinite(values))


EXTREME_SCALES = {
    "1e300": 1e300 * RANDOM_WALK,
    "1e-300": 1e-300 * np.random.default_rng(4).standard_normal(NOBS),
}


@pytest.mark.parametrize("scale", list(EXTREME_SCALES))
@pytest.mark.parametrize(("test", "kwargs"), UNIT_ROOT_CASES, ids=UNIT_ROOT_IDS)
def test_unit_root_extreme_scale(test, kwargs, scale):
    # These gave a statistic and a p-value of nan, and KPSS raised
    # ValueError: cannot convert float NaN to integer
    y = EXTREME_SCALES[scale]
    if test is VarianceRatio and not kwargs["overlap"]:
        y = y[1:]  # A multiple of lags differences, which avoids a warning
    _finite_or_infeasible(lambda: test(y, **kwargs))


@pytest.mark.parametrize("scale", list(EXTREME_SCALES))
@pytest.mark.parametrize("func", COINTEGRATION_CASES)
def test_cointegration_extreme_scale(func, scale):
    _finite_or_infeasible(lambda: func(EXTREME_SCALES[scale]))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_not_finite_statistic_raises_every_time():
    # The variance ratio of a linear trend with a constant was nan. The statistic is
    # not kept, so that every access raises
    vr = VarianceRatio(1.0 + 0.5 * np.arange(NOBS), lags=2)
    for _ in range(2):
        with pytest.raises(InfeasibleTestException, match="statistic is nan"):
            _ = vr.stat
    with pytest.raises(InfeasibleTestException, match="statistic is nan"):
        _ = vr.pvalue


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    ("test", "match"),
    [
        (
            lambda: VarianceRatio(1.0 + 0.5 * np.arange(NOBS), lags=2),
            "statistic is nan",
        ),
        (lambda: KPSS(1e300 * RANDOM_WALK), "autocovariances of the residuals"),
    ],
    ids=["VarianceRatio", "KPSS"],
)
def test_nobs_raises_when_statistic_cannot_be_computed(test, match):
    # nobs returned the length of y for a test without a statistic
    with pytest.raises(InfeasibleTestException, match=match):
        _ = test().nobs


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_kpss_extreme_scale_automatic_lags():
    kpss = KPSS(1e300 * RANDOM_WALK)
    with pytest.raises(
        InfeasibleTestException, match="autocovariances of the residuals"
    ):
        _ = kpss.stat


@pytest.mark.parametrize("trend", ["c", "t", "ct"])
@pytest.mark.parametrize("scale", [1e-300, 1e-150, 1e150, 1e300])
def test_zivot_andrews_extreme_scale(trend, scale):
    # The data were standardized by the square root of their sum of squares, which
    # underflows or overflows. The statistic does not depend on the scale. With
    # data of 1e-300, it raised LinAlgError, or a ValueError from LAPACK with NumPy
    # 1.22
    y = RANDOM_WALK
    expected = ZivotAndrews(y, trend=trend, lags=2).stat
    assert_allclose(ZivotAndrews(scale * y, trend=trend, lags=2).stat, expected)


@pytest.mark.parametrize("trend", ["n", "c"])
@pytest.mark.parametrize("robust", [True, False])
@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("debiased", [True, False])
@pytest.mark.parametrize("scale", [1e-300, 1e-100, 1e100, 1e300])
def test_variance_ratio_extreme_scale(trend, robust, overlap, debiased, scale):
    # VarianceRatio forms squared and fourth-power sums of centered increments,
    # which overflowed or underflowed at extreme scales (producing NaN and
    # InfeasibleTestException). Use 249 observations (248 differences, divisible
    # by lags=4) so overlap=False does not warn about dropped observations.
    y = RANDOM_WALK[:-1]
    kwargs = {
        "lags": 4,
        "trend": trend,
        "robust": robust,
        "overlap": overlap,
        "debiased": debiased,
    }
    expected = VarianceRatio(y, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = VarianceRatio(scale * y, **kwargs)
        assert_allclose(res.vr, expected.vr, rtol=1e-13)
        assert_allclose(res.stat, expected.stat, rtol=1e-13)
        assert_allclose(res.pvalue, expected.pvalue, rtol=1e-13)


@pytest.mark.parametrize("trend", ["n", "c"])
@pytest.mark.parametrize("robust", [True, False])
@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("exponent", [-400, 400])
def test_variance_ratio_power_of_two_scale(trend, robust, overlap, exponent):
    y = RANDOM_WALK[:-1]
    kwargs = {"lags": 4, "trend": trend, "robust": robust, "overlap": overlap}
    expected = VarianceRatio(y, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = VarianceRatio(np.ldexp(y, exponent), **kwargs)
        assert_allclose(res.vr, expected.vr, rtol=1e-14)
        assert_allclose(res.stat, expected.stat, rtol=1e-14)
        assert_allclose(res.pvalue, expected.pvalue, rtol=1e-14)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("exponent", [-400, 0, 400])
def test_variance_ratio_zero_centered_increments_infeasible(exponent):
    # Exact linear trend has delta_y - mu == 0 identically; rescaling must
    # handle zero max increment cleanly and still raise InfeasibleTestException.
    y = np.ldexp(1.0 + 0.5 * np.arange(NOBS), exponent)
    vr = VarianceRatio(y, lags=2, trend="c", robust=True, overlap=True)
    with pytest.raises(InfeasibleTestException, match="statistic is nan"):
        _ = vr.stat


def test_linear_algebra_error_is_converted(monkeypatch):
    # A LinAlgError while the statistic is computed raises InfeasibleTestException,
    # every time, on every platform
    adf = ADF(RANDOM_WALK, lags=2)

    def singular() -> None:
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(adf, "_compute_statistic", singular)
    for _ in range(2):
        with pytest.raises(InfeasibleTestException, match="matrix that it needs"):
            _ = adf.stat


# Exact trends, computed in float64 as users compute them, so that their
# differences are rounding errors and not exact zeros
T = np.arange(NOBS, dtype=float)
LINEAR_TRENDS = {
    "1+0.5t": 1 + 0.5 * T,
    "0.1+0.01t": 0.1 + 0.01 * T,
    "1e6+3t": 1e6 + 3.0 * T,
    "-2.5-1e3t": -2.5 - 1e3 * T,
}
QUADRATIC_TRENDS = {
    "0.1+0.01t+1e-4t2": 0.1 + 0.01 * T + 1e-4 * T**2,
    "3-0.7t+0.002t2": 3 - 0.7 * T + 0.002 * T**2,
}
ALTERNATING = np.where(T % 2 == 0, 1.0, 0.0)


def _removes(test, kwargs, trend_order):
    """Whether the deterministic terms of the test remove a trend of trend_order."""
    if test is ZivotAndrews:
        return trend_order == 1
    if test is VarianceRatio:
        return False
    return {"ct": 1, "ctt": 2}.get(kwargs["trend"], 0) >= trend_order


@pytest.mark.parametrize("name", list(LINEAR_TRENDS) + list(QUADRATIC_TRENDS))
@pytest.mark.parametrize(("test", "kwargs"), UNIT_ROOT_CASES, ids=UNIT_ROOT_IDS)
def test_unit_root_exact_trend(test, kwargs, name):
    # A trend that the test removes leaves only rounding errors. A trend that it
    # does not remove makes its regression singular, or gives a valid statistic,
    # for example KPSS with trend="c" rejects the stationarity of a linear trend
    linear = name in LINEAR_TRENDS
    y = LINEAR_TRENDS[name] if linear else QUADRATIC_TRENDS[name]
    if _removes(test, kwargs, 1 if linear else 2):
        shape = "linear" if linear else "quadratic"
        with pytest.raises(InfeasibleTestException, match=f"y is exactly a {shape}"):
            test(y, **kwargs)
    else:
        _finite_or_infeasible(lambda: test(y, **kwargs))


@pytest.mark.parametrize(
    "test",
    [
        lambda y: ADF(y, trend="c", lags=2),
        lambda y: ADF(y, trend="c", lags=0),
        lambda y: ADF(y, trend="n", lags=1),
        lambda y: DFGLS(y, trend="c", lags=2),
        lambda y: PhillipsPerron(y, trend="c"),
        lambda y: PhillipsPerron(y, trend="c", test_type="rho"),
    ],
    ids=["ADF-c-2", "ADF-c-0", "ADF-n-1", "DFGLS-c-2", "PP-c", "PP-c-rho"],
)
@pytest.mark.parametrize(
    "y", [LINEAR_TRENDS["0.1+0.01t"], ALTERNATING], ids=["linear", "alternating"]
)
def test_unit_root_singular_regression(test, y):
    # These gave statistics such as -3.97e15 with a SingularMatrixWarning, or
    # statistics computed from residuals that are rounding errors
    with pytest.raises(InfeasibleTestException, match="regression"):
        _ = test(y).stat


def test_numerically_collinear_regression_does_not_warn():
    # The lagged y and the trend differ by noise that is less than 1e-13 of their
    # size. That is more than the rounding error of y, but statsmodels finds that they
    # are rank-deficient, with or without scaling the columns. The test raises without
    # the SingularMatrixWarning of statsmodels
    t = np.arange(2500.0)
    y = t + 1e-10 * np.random.default_rng(6).standard_normal(t.shape[0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(InfeasibleTestException, match="numerically collinear"):
            _ = ADF(y, trend="ctt", lags=2).stat


def test_tiny_variation_with_quadratic_trend():
    # The variation of y is tiny compared with t**2. statsmodels 0.15 finds that the
    # regressors are rank-deficient, and the statistic was -0.07 for white noise.
    # Later versions scale the columns first and find full rank. The test either
    # raises or gives the statistic of the noise, which does not depend on the level
    noise = np.random.default_rng(6).standard_normal(NOBS)
    expected = ADF(noise, trend="ctt", lags=2).stat
    with contextlib.suppress(InfeasibleTestException):
        y = 5.3 + 1e-12 * noise
        assert_allclose(ADF(y, trend="ctt", lags=2).stat, expected, rtol=1e-3)


COINTEGRATION_FUNCS = {
    "engle_granger": lambda y, trend: engle_granger(y, X, trend=trend),
    "phillips_ouliaris": lambda y, trend: phillips_ouliaris(y, X, trend=trend),
    "DynamicOLS": lambda y, trend: DynamicOLS(y, X, trend=trend).fit(),
    "FMOLS": lambda y, trend: FullyModifiedOLS(y, X, trend=trend).fit(),
    "CCR": lambda y, trend: CanonicalCointegratingReg(y, X, trend=trend).fit(),
}


@pytest.mark.parametrize("trend", ["n", "c", "ct"])
@pytest.mark.parametrize(
    "coefs", [(1.0, 2.0, 3.0), (0.3, -1e3, 1e4), (1e-3, 2e-3, 0.5)], ids=str
)
@pytest.mark.parametrize("name", list(COINTEGRATION_FUNCS))
def test_cointegration_exact_combination(name, coefs, trend):
    # y is x times a vector, plus a constant if the trend has one, which the
    # cointegrating regression fits exactly
    y = coefs[0] * X["x0"] + coefs[1] * X["x1"]
    if trend != "n":
        y = y + coefs[2]
    with pytest.raises(InfeasibleTestException, match="fits exactly"):
        COINTEGRATION_FUNCS[name](y.to_numpy(), trend)


@pytest.mark.parametrize(
    "func",
    [
        engle_granger,
        phillips_ouliaris,
        lambda y, x: DynamicOLS(y, x).fit(),
        lambda y, x: FullyModifiedOLS(y, x).fit(),
        lambda y, x: CanonicalCointegratingReg(y, x).fit(),
    ],
    ids=["engle_granger", "phillips_ouliaris", "DynamicOLS", "FMOLS", "CCR"],
)
@pytest.mark.parametrize("case", ["duplicate", "constant"])
def test_cointegration_collinear_x(func, case):
    y = RANDOM_WALK
    if case == "duplicate":
        x = X.assign(x2=X["x0"])
    else:
        x = X.assign(x2=1.0)  # collinear with the constant of trend="c"
    with pytest.raises(InfeasibleTestException, match="collinear"):
        func(y, x)


def test_dynamic_ols_trend_in_x():
    # The cointegrating regression is not singular, but the lags of the differences
    # of a trend in x are constant, and so collinear with the constant
    x = X.assign(x2=T)
    with pytest.raises(InfeasibleTestException, match="Dynamic OLS regression"):
        DynamicOLS(RANDOM_WALK, x, lags=1, leads=1).fit()


@pytest.mark.parametrize(
    "y",
    [
        # The noise is 1e5 ulps of 5.3. At 1e-12, the lagged level and the constant
        # of the ADF regression are numerically collinear by the rank rule of
        # statsmodels 0.15.1, max(nobs, ncols) * eps
        5.3 + 1e-10 * np.random.default_rng(7).standard_normal(NOBS),
        1e3 + 1e-6 * np.random.default_rng(8).standard_normal(NOBS).cumsum(),
        np.random.default_rng(9).standard_normal(NOBS).cumsum(),
    ],
    ids=["noise-1e-10-around-5.3", "rw-1e-6-around-1e3", "random-walk"],
)
@pytest.mark.parametrize(
    "test",
    [
        lambda y: ADF(y, trend="c", lags=2),
        lambda y: PhillipsPerron(y, trend="c"),
        lambda y: KPSS(y, trend="ct"),
        lambda y: DFGLS(y, trend="ct", lags=2),
        lambda y: VarianceRatio(y[1:], lags=2),
    ],
    ids=["ADF-c", "PP-c", "KPSS-ct", "DFGLS-ct", "VR"],
)
def test_tiny_variation_is_not_singular(test, y):
    # A variation that is tiny compared with the level of y is far larger than the
    # rounding errors of y, and is not treated as an exact trend or a singular
    # regression
    res = test(y)
    assert np.isfinite(res.stat)
    assert np.isfinite(res.pvalue)


def test_large_sample_quadratic_trend_regression():
    # t**2 is about 1e10, which the normalization of the regressors keeps from
    # looking collinear with the constant
    y = np.random.default_rng(10).standard_normal(100_000).cumsum()
    res = ADF(y, trend="ctt", lags=2)
    assert np.isfinite(res.stat)


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_random_walk_is_not_a_trend(scale):
    # The second and third differences of data are far larger than rounding errors
    for n in (20, 250, 5000):
        y = scale * np.random.default_rng(n).standard_normal(n).cumsum()
        ADF(y, trend="ctt", lags=1)
        KPSS(y, trend="ct")


@pytest.mark.parametrize("trend", ["c", "ct"])
@pytest.mark.parametrize("test_type", ["tau", "rho"])
def test_phillips_perron_level_does_not_change_statistic(trend, test_type):
    # The statistic does not depend on the level or the scale of y. A small
    # variation around a large level gave -150 where the same steps gave -2.67
    e = np.random.default_rng(11).standard_normal(NOBS).cumsum()
    expected = PhillipsPerron(e, trend=trend, test_type=test_type).stat
    for level, step in ((1e3, 1e-3), (1e3, 1e-6), (1e8, 1.0)):
        res = PhillipsPerron(level + step * e, trend=trend, test_type=test_type)
        assert_allclose(res.stat, expected, rtol=1e-6)


@pytest.mark.parametrize("trend", ["c", "ct", "ctt"])
@pytest.mark.parametrize(("level", "scale"), [(0.0, 1e12), (1e3, 1e-6)])
def test_adf_selected_lags_do_not_depend_on_units_or_level(level, scale, trend):
    # Values in dollars and not in trillions of dollars were treated as singular, and
    # a small variation around a large level as well, or changed the selected lags
    y = np.random.default_rng(12).standard_normal(1000).cumsum()
    expected = ADF(y, trend=trend)
    res = ADF(level + scale * y, trend=trend)
    assert res.lags == expected.lags
    assert_allclose(res.stat, expected.stat, rtol=1e-3)


def test_check_not_deterministic_short_series():
    # The tests check the number of observations first, and so a series too short
    # to difference only reaches the check when it is called directly
    _check_not_deterministic(np.array([1.0, 2.0]), "ct")
    _check_not_deterministic(np.array([1.0, 2.0, 4.0]), "ctt")
    _check_not_deterministic(np.arange(10.0), "c")
    with pytest.raises(InfeasibleTestException, match="exactly a linear trend"):
        _check_not_deterministic(np.arange(3.0), "ctt")


def test_check_finite_data():
    # CanonicalCointegratingReg checks its transformed data before lstsq, which
    # some LAPACK builds do not return from when the data are not finite
    _check_finite_data("data", np.ones(3), np.zeros((2, 2)))
    for bad in (np.nan, np.inf):
        with pytest.raises(InfeasibleTestException, match="data are not finite"):
            _check_finite_data("data", np.ones(3), np.array([1.0, bad]))


def test_level_with_tiny_variation_regressions_are_centered():
    # The lagged level of a series that varies little around 5.3 is nearly 5.3 times
    # the constant, which statsmodels can treat as rank-deficient. The regressions
    # are estimated with the regressors centered and reported for the level.
    y = 5.3 + 1e-12 * np.random.default_rng(7).standard_normal(NOBS)
    adf = ADF(y, trend="c", lags=2)
    reg = adf.regression
    assert int(reg.model.rank) == reg.model.exog.shape[1]
    assert reg.tvalues["Level.L1"] == adf.stat
    pp = PhillipsPerron(y, trend="c")
    reg = pp.regression
    assert int(reg.model.rank) == 2
    # The slope of the regression of y on its lag, from centered and normalized data
    level = y[:-1] - y[:-1].mean()
    lhs = y[1:] - y[1:].mean()
    assert_allclose(reg.params.iloc[0], level @ lhs / (level @ level), rtol=1e-4)


@pytest.mark.parametrize("trend", ["c", "ct", "ctt"])
def test_centered_regressions_match_ols(trend):
    # The regressions are reported for the regressors of the test, so they are the
    # regressions on those regressors
    y = np.random.default_rng(12).standard_normal(NOBS).cumsum() + 50.0
    adf = ADF(y, trend=trend, lags=2)
    reg = adf.regression
    expected = OLS(reg.model.endog, reg.model.exog).fit()
    assert_allclose(reg.params, expected.params, rtol=1e-8)
    assert_allclose(reg.bse, expected.bse, rtol=1e-8)
    assert_allclose(adf.stat, expected.tvalues[0], rtol=1e-8)
    if trend != "ctt":
        pp = PhillipsPerron(y, trend=trend, lags=4)
        reg = pp.regression
        expected = OLS(reg.model.endog, reg.model.exog).fit(
            cov_type="HAC", cov_kwds={"maxlags": 4}
        )
        assert_allclose(reg.params, expected.params, rtol=1e-8)
        assert_allclose(reg.bse, expected.bse, rtol=1e-8)
