from abc import ABCMeta, abstractmethod
from collections.abc import Callable, Sequence
from typing import NoReturn, cast
import warnings

import numpy as np
from numpy import (
    abs,
    amax,
    amin,
    any as npany,
    arange,
    argwhere,
    array,
    asarray,
    ceil,
    cumsum,
    diag,
    diff,
    empty,
    float64,
    full,
    hstack,
    inf,
    interp,
    isnan,
    log,
    nan,
    ndarray,
    ones,
    pi,
    polyval,
    power,
    sort,
    sqrt,
    squeeze,
)
from numpy.linalg import LinAlgError, inv, lstsq, matrix_rank, pinv, qr, solve
from pandas import DataFrame
from scipy.stats import norm
from statsmodels.iolib.summary import Summary
from statsmodels.iolib.table import SimpleTable
from statsmodels.regression.linear_model import RegressionResults
from statsmodels.tsa.tsatools import lagmat

from arch._typing import (
    ArrayLike,
    ArrayLike1D,
    ArrayLike2D,
    Float64Array,
    Float64Array1D,
    Float64Array2D,
    Literal,
    UnitRootTrend,
)
from arch.unitroot._shared import (
    _check_finite_data,
    _check_finite_statistic,
    _check_not_constant,
    _check_not_deterministic,
    _fit_ols,
    _infeasible_from,
)
from arch.unitroot.critical_values.dfgls import (
    dfgls_cv_approx,
    dfgls_large_p,
    dfgls_small_p,
    dfgls_tau_max,
    dfgls_tau_min,
    dfgls_tau_star,
)
from arch.unitroot.critical_values.dickey_fuller import (
    adf_t_cv_approx,
    adf_t_large_p,
    adf_t_max,
    adf_t_min,
    adf_t_small_p,
    adf_t_star,
    adf_z_cv_approx,
    adf_z_large_p,
    adf_z_max,
    adf_z_min,
    adf_z_small_p,
    adf_z_star,
    tau_2010,
    tau_large_p,
    tau_max,
    tau_min,
    tau_small_p,
    tau_star,
)
from arch.unitroot.critical_values.kpss import kpss_critical_values
from arch.unitroot.critical_values.zivot_andrews import za_critical_values
from arch.utility._regression import centered_ols
from arch.utility._validation import (
    check_array,
    check_bool,
    check_float,
    check_int,
    check_option,
)
from arch.utility.array import AbstractDocStringInheritor, ensure2d, to_array_1d
from arch.utility.cov import cov_nw
from arch.utility.exceptions import (
    InfeasibleTestException,
    InvalidLengthWarning,
    PerformanceWarning,
    invalid_length_doc,
)
from arch.utility.timeseries import add_trend

__all__ = [
    "ADF",
    "DFGLS",
    "KPSS",
    "SHORT_TREND_DESCRIPTION",
    "TREND_DESCRIPTION",
    "PhillipsPerron",
    "VarianceRatio",
    "ZivotAndrews",
    "auto_bandwidth",
    "kpss_crit",
    "mackinnoncrit",
    "mackinnonp",
]

TREND_MAP = {None: "n", 0: "c", 1: "ct", 2: "ctt"}

TREND_DESCRIPTION = {
    "n": "No Trend",
    "c": "Constant",
    "ct": "Constant and Linear Time Trend",
    "ctt": "Constant, Linear and Quadratic Time Trends",
    "t": "Linear Time Trend (No Constant)",
}

SHORT_TREND_DESCRIPTION = {
    "n": "No Trend",
    "c": "Constant",
    "ct": "Const and Linear Trend",
    "ctt": "Const., Lin. and Quad. Trends",
    "t": "Linear Time Trend (No Const.)",
}

# Why the regression of a unit root test is singular, for its error message
_UNIT_ROOT_SINGULAR = (
    "This happens when y is exactly a deterministic trend, alternates between "
    "values, or has differences that are exactly a deterministic trend."
)

# The observations before the first break date of a Zivot-Andrews regression that the
# lags cannot use, since its regressors are collinear without them
_ZA_MIN_BREAK_NOBS = {"c": 1, "ct": 2, "t": 3}


def _is_reduced_rank(
    x: Float64Array | DataFrame,
) -> tuple[bool, int | None]:
    """
    Check if a matrix has reduced rank preferring quick checks
    """
    if x.shape[1] > x.shape[0]:
        return True, None
    elif npany(isnan(x)):
        return True, None
    elif sum(amax(x, axis=0) == amin(x, axis=0)) > 1:
        return True, None
    else:
        # Scale the columns so that the rank does not depend on the units of the data
        scale = amax(abs(x), axis=0)
        x_rank = matrix_rank(x / np.where(scale > 0, scale, 1.0))
        return x_rank < x.shape[1], x_rank


def _select_best_ic(
    method: Literal["aic", "bic", "t-stat", "maic"],
    nobs: float,
    sigma2: Float64Array,
    tstat: Float64Array,
    tau: Float64Array,
) -> tuple[float, int]:
    """
    Computes the best information criteria

    Parameters
    ----------
    method : {"aic", "bic", "t-stat", "maic"}
        Method to use when finding the lag length
    nobs : float
        Number of observations in time series
    sigma2 : ndarray
        maxlag + 1 array containing MLE estimates of the residual variance
    tstat : ndarray
        maxlag + 1 array containing t-statistic values. Only used if method
        is "t-stat"
    tau : ndarray
        maxlag + 1 array containing the penalty term of the modified
        information criteria. Only used if method is "maic"

    Returns
    -------
    icbest : float
        Minimum value of the information criteria
    lag : int
        The lag length that maximizes the information criterion.

    Notes
    -----
    The modified AIC is (13) of Ng and Perron (2001) with :math:`C_T=2`,

    .. math::

       MAIC(k) = \\ln(\\hat{\\sigma}_k^2) + \\frac{2(\\tau_T(k) + k)}{T - k_{max}},
       \\qquad
       \\tau_T(k) = \\hat{\\sigma}_k^{-2}\\hat{\\beta}_0^2
                    \\sum_{t=k_{max}+1}^{T}\\tilde{y}_{t-1}^2,

    where :math:`\\hat{\\beta}_0` is the coefficient on the lagged level and
    :math:`\\tilde{y}_{t-1}` is the lagged level after the trend terms are
    removed, both over the common sample of :math:`T - k_{max}` observations.
    """
    llf = -nobs / 2.0 * (log(2 * pi) + log(sigma2) + 1)
    maxlag = len(sigma2) - 1
    if method == "aic":
        crit = -2 * llf + 2 * arange(float(maxlag + 1))
        icbest, _lag = min(zip(crit, arange(maxlag + 1), strict=False))
        lag = int(_lag)
    elif method == "bic":
        crit = -2 * llf + log(nobs) * arange(float(maxlag + 1))
        icbest, _lag = min(zip(crit, arange(maxlag + 1), strict=False))
        lag = int(_lag)
    elif method == "t-stat":
        stop = 1.6448536269514722
        large_tstat = abs(tstat) >= stop
        lag = int(squeeze(argwhere(large_tstat)).max())
        icbest = float(tstat[lag])
    elif method == "maic":
        crit = log(sigma2) + 2 * (tau + arange(maxlag + 1)) / nobs
        icbest, _lag = min(zip(crit, arange(maxlag + 1), strict=False))
        lag = int(_lag)

    return icbest, lag


singular_array_error: str = """\
The maximum lag you are considering ({max_lags}) results in an ADF regression with a
singular regressor matrix after including {lag} lags, and so a specification test be
run. This may occur if your series have little variation and so is locally constant,
or may occur if you are attempting to test a very short series. You can manually set
maximum lag length to consider smaller models.\
"""


def _autolag_ols_low_memory(
    y: Float64Array,
    maxlag: int,
    trend: UnitRootTrend,
    method: Literal["aic", "bic", "t-stat", "maic"],
) -> tuple[float, int]:
    """
    Computes the lag length that minimizes an info criterion .

    Parameters
    ----------
    y : ndarray
        Variable being tested for a unit root
    maxlag : int
        The highest lag order for lag length selection.
    trend : {"n", "c", "ct", "ctt"}
        Trend in the model
    method : {"aic", "bic", "t-stat", "maic"}
        Method to use when finding the lag length

    Returns
    -------
    icbest : float
        Minimum value of the information criteria
    lag : int
        The lag length that maximizes the information criterion.

    Notes
    -----
    Minimizes creation of large arrays. Uses approx 6 * nobs temporary values
    """
    y = asarray(y)
    lower_method = method.lower()
    deltay = diff(y)
    deltay_ss = deltay @ deltay
    deltay = deltay / sqrt(deltay_ss)
    lhs = deltay[maxlag:][:, None]
    level = y[maxlag:-1]
    level = level / sqrt(level @ level)
    trendx: list[Float64Array] = []
    nobs = lhs.shape[0]
    if trend == "n":
        trendx.append(empty((nobs, 0)))
    else:
        if "tt" in trend:
            tt = arange(1, nobs + 1, dtype=float64)[:, None] ** 2
            tt *= sqrt(5) / float(nobs) ** (5 / 2)
            trendx.append(tt)
        if "t" in trend:
            t = arange(1, nobs + 1, dtype=float)[:, None]
            t *= sqrt(3) / float(nobs) ** (3 / 2)
            trendx.append(t)
        if trend.startswith("c"):
            trendx.append(ones((nobs, 1)) / sqrt(nobs))
    rhs = hstack([level[:, None], hstack(trendx)])
    m = rhs.shape[1]
    xpx = full((m + maxlag, m + maxlag), nan)
    xpy = full((m + maxlag, 1), nan)
    assert isinstance(xpx, ndarray)
    assert isinstance(xpy, ndarray)
    xpy[:m] = rhs.T @ lhs
    xpx[:m, :m] = rhs.T @ rhs
    for i in range(maxlag):
        x1 = deltay[maxlag - i - 1 : -(1 + i)]
        block = rhs.T @ x1
        xpx[m + i, :m] = block
        xpx[:m, m + i] = block
        xpy[m + i] = x1 @ lhs
        for j in range(i, maxlag):
            x2 = deltay[maxlag - j - 1 : -(1 + j)]
            x1px2 = x1 @ x2
            xpx[m + i, m + j] = x1px2
            xpx[m + j, m + i] = x1px2
    ypy = lhs.T @ lhs
    sigma2 = empty(maxlag + 1)
    # The level is the first column and the trend terms follow it
    level_ss = xpx[0, 0] - xpx[0, 1:m] @ solve(xpx[1:m, 1:m], xpx[1:m, 0])

    tstat = empty(maxlag + 1)
    tstat[0] = inf
    tau = full(maxlag + 1, nan)
    for i in range(m, m + maxlag + 1):
        xpx_sub = xpx[:i, :i]
        try:
            b = solve(xpx_sub, xpy[:i])
        except LinAlgError as exc:
            raise InfeasibleTestException(
                singular_array_error.format(max_lags=maxlag, lag=i - m)
            ) from exc
        sigma2[i - m] = squeeze(ypy - b.T @ xpx_sub @ b) / nobs
        if lower_method == "t-stat" and i > m:
            xpxi = inv(xpx_sub)
            # Use the residual degrees of freedom as in the reported regression
            stderr = sqrt(sigma2[i - m] * nobs / (nobs - i) * xpxi[-1, -1])
            tstat[i - m] = squeeze(b[-1]) / stderr
        elif lower_method == "maic":
            tau[i - m] = squeeze(b[0]) ** 2 * level_ss / sigma2[i - m]

    # The residual variances are of the rescaled differences; restore the scale
    # of the data so the criteria match those of the full-memory search
    sigma2 *= deltay_ss
    return _select_best_ic(method, nobs, sigma2, tstat, tau)


def _autolag_ols(
    endog: ArrayLike1D,
    exog: ArrayLike2D,
    startlag: int,
    maxlag: int,
    method: Literal["aic", "bic", "t-stat", "maic"],
) -> tuple[float, int]:
    """
    Returns the results for the lag length that maximizes the info criterion.

    Parameters
    ----------
    endog : {ndarray, Series}
        nobs array containing endogenous variable
    exog : {ndarray, DataFrame}
        nobs by (startlag + maxlag) array containing lags and possibly other
        variables
    startlag : int
        The first zero-indexed column to hold a lag.  See Notes.
    maxlag : int
        The highest lag order for lag length selection.
    method : {"aic", "bic", "t-stat", "maic"}

        * aic - Akaike Information Criterion
        * bic - Bayes Information Criterion
        * t-stat - Based on last lag
        * maic - Ng and Perron's modified Akaike Information Criterion

    Returns
    -------
    icbest : float
        Minimum value of the information criteria
    lag : int
        The lag length that maximizes the information criterion.

    Notes
    -----
    Does estimation like mod(endog, exog[:,:i]).fit()
    where i goes from lagstart to lagstart + maxlag + 1.  Therefore, lags are
    assumed to be in contiguous columns from low to high lag length with
    the highest lag in the last column.
    """
    lower_method = method.lower()
    exog_singular, exog_rank = _is_reduced_rank(exog)
    if exog_singular:
        if exog_rank is None:
            exog_rank = int(matrix_rank(exog))
        raise InfeasibleTestException(
            singular_array_error.format(
                max_lags=maxlag, lag=max(int(exog_rank) - startlag, 0)
            )
        )
    _exog = np.asarray(exog, dtype=float)
    _endog = to_array_1d(endog)
    q, r = qr(_exog)
    qpy = q.T @ _endog
    ypy = _endog.T @ _endog
    xpx: Float64Array2D = _exog.T @ _exog

    sigma2 = empty(maxlag + 1)
    tstat = empty(maxlag + 1)
    nobs = float(endog.shape[0])
    tstat[0] = inf
    tau = full(maxlag + 1, nan)
    # The level is the last column before the lags, so the square of its
    # diagonal element of R is its sum of squares after the trend terms
    level = startlag - 1
    for i in range(startlag, startlag + maxlag + 1):
        b = solve(r[:i, :i], qpy[:i])
        sigma2[i - startlag] = squeeze(ypy - b.T @ xpx[:i, :i] @ b) / nobs
        if lower_method == "t-stat" and i > startlag:
            xpxi = inv(xpx[:i, :i])
            # Use the residual degrees of freedom as in the reported regression
            stderr = sqrt(sigma2[i - startlag] * nobs / (nobs - i) * xpxi[-1, -1])
            tstat[i - startlag] = squeeze(b[-1]) / stderr
        elif lower_method == "maic":
            tau[i - startlag] = (
                squeeze(b[level]) ** 2 * r[level, level] ** 2 / sigma2[i - startlag]
            )

    return _select_best_ic(method, nobs, sigma2, tstat, tau)


def _df_select_lags(
    y: Float64Array,
    trend: Literal["n", "c", "ct", "ctt"],
    max_lags: int | None,
    method: Literal["aic", "bic", "t-stat", "maic"],
    low_memory: bool = False,
) -> tuple[float, int]:
    """
    Helper method to determine the best lag length in DF-like regressions

    Parameters
    ----------
    y : ndarray
        The data for the lag selection exercise
    trend : {"n","c","ct","ctt"}
        The trend order
    max_lags : int
        The maximum number of lags to check.  This setting affects all
        estimation since the sample is adjusted by max_lags when
        fitting the models
    method : {"aic", "bic", "t-stat", "maic"}
        The method to use when estimating the model
    low_memory : bool
        Flag indicating whether to use the low-memory algorithm for
        lag-length selection.

    Returns
    -------
    best_ic : float
        The information criteria at the selected lag
    best_lag : int
        The selected lag

    Notes
    -----
    If max_lags is None, the default value of 12 * (nobs/100)**(1/4) is used.
    """
    nobs = y.shape[0]
    # This is the absolute maximum number of lags possible,
    # only needed to very short time series.
    max_max_lags = max((nobs - 1) // 2 - 1, 0)
    if trend != "n":
        max_max_lags -= len(trend)
    if max_lags is None:
        max_lags = int(ceil(12.0 * power(nobs / 100.0, 1 / 4.0)))
        max_lags = max(min(max_lags, max_max_lags), 0)
        assert isinstance(max_lags, int)
        if max_lags > 119:
            warnings.warn(
                "The value of max_lags was not specified and has been calculated as "
                f"{max_lags}. Searching over a large lag length with a sample size "
                f"of {nobs} is likely to be slow. Consider directly setting "
                "``max_lags`` to a small value to avoid this performance issue.",
                PerformanceWarning,
                stacklevel=2,
            )
    assert max_lags is not None
    if trend != "n":
        # The regressions have a constant, so the mean of y only adds rounding error
        y = y - y.mean()
    if low_memory:
        out = _autolag_ols_low_memory(y, max_lags, trend, method)
        return out
    delta_y = diff(y)
    rhs = lagmat(delta_y[:, None], max_lags, trim="both", original="in")
    nobs = rhs.shape[0]
    rhs[:, 0] = y[-nobs - 1 : -1]  # replace 0 with level of y
    lhs = to_array_1d(delta_y[-nobs:])

    if trend != "n":
        full_rhs = add_trend(rhs, trend, prepend=True)
    else:
        full_rhs = rhs

    start_lag = full_rhs.shape[1] - rhs.shape[1] + 1
    ic_best, best_lag = _autolag_ols(lhs, full_rhs, start_lag, max_lags, method)
    return ic_best, best_lag


def _add_column_names(rhs: Float64Array, lags: int) -> DataFrame:
    """Return a DataFrame with named columns"""
    lag_names = [f"Diff.L{i}" for i in range(1, lags + 1)]
    return DataFrame(rhs, columns=["Level.L1"] + lag_names)


def _estimate_df_regression(
    y: Float64Array, trend: Literal["n", "c", "ct", "ctt"], lags: int
) -> RegressionResults:
    """Helper function that estimates the core (A)DF regression

    Parameters
    ----------
    y : ndarray
        The data for the lag selection
    trend : {"n","c","ct","ctt"}
        The trend order
    lags : int
        The number of lags to include in the ADF regression

    Returns
    -------
    ols_res : OLSResults
        A results class object produced by OLS.fit()

    Notes
    -----
    See statsmodels.regression.linear_model.OLS for details on the results
    returned
    """
    delta_y = diff(y)

    rhs = lagmat(delta_y[:, None], lags, trim="both", original="in")
    nobs = rhs.shape[0]
    lhs = rhs[:, 0].copy()  # lag-0 values are lhs, Is copy() necessary?
    rhs[:, 0] = y[-nobs - 1 : -1]  # replace lag 0 with level of y
    rhs = _add_column_names(rhs, lags)

    if trend != "n":
        rhs = add_trend(rhs.iloc[:, : lags + 1], trend)

    # lhs, the lagged level and the lagged differences have the rounding errors of
    # y, and the trend terms, which are last, are exact
    y_scale = float(amax(abs(y)))
    return _fit_ols(
        lhs,
        rhs,
        "Dickey-Fuller",
        scale=y_scale,
        column_scales=[y_scale] * (lags + 1) + [0.0] * (rhs.shape[1] - lags - 1),
        hint=_UNIT_ROOT_SINGULAR,
    )


def _newey_west_lags(nobs: int) -> int:
    """The rule of thumb for the number of lags of a Newey-West estimator"""
    return int(ceil(12.0 * power(nobs / 100.0, 1 / 4.0)))


def _y_too_short(
    test: str, required: int, nobs: int, trend: str, lags_text: str = ""
) -> NoReturn:
    """Raise the error for a series that is too short to run a test"""
    raise InfeasibleTestException(
        f"y must be at least {required} observations long to run the {test} test with "
        f"trend {trend!r}{lags_text}; got {nobs} observations (ndarray)"
    )


def _lags_too_large(name: str, value: int, limit: int, nobs: int) -> NoReturn:
    """Raise the error for lags that the observations in y cannot support"""
    raise InfeasibleTestException(
        f"{name} must be at most {limit} for the {nobs} observations in y; "
        f"got {value} (int)"
    )


def _check_max_lags(
    max_lags: int | None, lags: int | None, nobs: int, limit: int
) -> None:
    """
    Check the maximum lag of the lag selection against the observations

    max_lags is not used if lags is given, so it is only checked against nobs if
    lags is None.
    """
    if max_lags is not None and lags is None and max_lags > limit:
        _lags_too_large("max_lags", max_lags, limit, nobs)


class UnitRootTest(metaclass=ABCMeta):
    """
    Base class to be used for inheritance in unit root tests.

    Parameters
    ----------
    y : array_like
        The data to test.
    lags : int or None
        The number of lags used by the test. If None, the number of lags is
        selected when the test statistic is computed.
    trend : str
        The deterministic trend used in the test. It must be one of
        ``valid_trends``. Not case sensitive.
    valid_trends : list of str or tuple of str
        The trends that are supported by the test.

    Raises
    ------
    TypeError
        If y cannot be converted to numbers, lags is not an integer or trend is not
        a str.
    ValueError
        If y is not 1-d, contains NaN or inf, lags is negative or trend is not one
        of valid_trends.
    InfeasibleTestException
        If y is constant or has too few observations for the test and lags. This
        is also a ``ValueError``.
    """

    # The smallest number of lags that the test accepts
    _min_lags = 0

    def __init__(
        self,
        y: ArrayLike,
        lags: int | None,
        trend: UnitRootTrend | Literal["t"],
        valid_trends: list[str] | tuple[str, ...],
    ) -> None:
        self._y = check_array("y", y, ndim=1)
        self._delta_y = diff(self._y)
        self._nobs = self._y.shape[0]
        self._lags = check_int("lags", lags, lower=self._min_lags, allow_none=True)
        self._valid_trends = list(valid_trends)
        self._trend = check_option("trend", trend, self._valid_trends)
        self._stat: float | None = None
        self._critical_values: dict[str, float] = {}
        self._pvalue: float | None = None
        self._null_hypothesis = "The process contains a unit root."
        self._alternative_hypothesis = "The process is weakly stationary."
        self._test_name = ""
        self._title = ""
        self._summary_text: list[str] = []

    def __str__(self) -> str:
        return self.summary().__str__()

    def __repr__(self) -> str:
        return str(type(self)) + '\n"""\n' + self.__str__() + '\n"""'

    def _repr_html_(self) -> str:
        """Display as HTML for IPython notebook."""
        return self.summary().as_html()

    @abstractmethod
    def _check_specification(self) -> None:
        """
        Check that the data are compatible with running a test.

        This is called when the test is created.
        """

    def _validate(self) -> None:
        """
        Check the specification, and then that y is not constant or a trend.

        This is called at the end of the constructor of every test. A specification
        that is not possible, such as too few observations, is reported first.
        """
        self._check_specification()
        _check_not_constant(self._y)
        _check_not_deterministic(self._y, self._deterministic_terms)

    @property
    def _deterministic_terms(self) -> str:
        """The deterministic terms that the test removes, as a trend."""
        return self._trend

    def _check_nobs(
        self,
        test: str,
        limit: Callable[[int], int],
        default: Callable[[int], int] | None = None,
    ) -> None:
        """
        Check the number of observations in y against the lags.

        Parameters
        ----------
        test : str
            The name of the test, used in the message.
        limit : callable
            The largest number of lags that nobs observations can support, which is
            below the smallest number of lags if nobs is too small to run the test.
        default : callable, optional
            The number of lags that the test uses if lags is None, if that is
            known from nobs.
        """
        nobs, lags = self._nobs, self._lags
        max_lags = limit(nobs)
        if max_lags < self._min_lags:
            required = nobs + 1
            while limit(required) < self._min_lags:
                required += 1
            _y_too_short(test, required, nobs, self._trend)
        if lags is not None:
            if lags > max_lags:
                _lags_too_large("lags", lags, max_lags, nobs)
        elif default is not None and default(nobs) > max_lags:
            required = nobs + 1
            while default(required) > limit(required):
                required += 1
            _y_too_short(
                test, required, nobs, self._trend, " and the default number of lags"
            )

    @abstractmethod
    def _compute_statistic(self) -> None:
        """This is the core routine that computes the test statistic, computes
        the p-value and constructs the critical values.
        """

    def _compute_if_needed(self) -> None:
        """Checks whether the statistic needs to be computed, and computed if
        needed
        """
        if self._stat is not None:
            return
        try:
            self._compute_statistic()
        except LinAlgError as err:
            self._stat = self._pvalue = None
            raise _infeasible_from(err, self._test_name) from err
        assert self._stat is not None
        assert self._pvalue is not None
        if not (np.isfinite(self._stat) and np.isfinite(self._pvalue)):
            # Cleared so that every access raises, and not only the first one
            stat, pvalue = self._stat, self._pvalue
            self._stat = self._pvalue = None
            _check_finite_statistic(stat, pvalue, self._test_name)

    def _clean_method(self, method: str) -> Literal["aic", "bic", "t-stat", "maic"]:
        method = check_option(
            "method",
            method,
            {
                "aic": "aic",
                "bic": "bic",
                "t-stat": "t-stat",
                "maic": "maic",
                "t": "t-stat",
                "tstat": "t-stat",
            },
            display=("aic", "bic", "t-stat", "maic"),
        )
        return cast("Literal['aic', 'bic', 't-stat', 'maic']", method)

    @property
    def null_hypothesis(self) -> str:
        """The null hypothesis."""
        return self._null_hypothesis

    @property
    def alternative_hypothesis(self) -> str:
        """The alternative hypothesis."""
        return self._alternative_hypothesis

    @property
    def nobs(self) -> int:
        """
        The number of observations used when computing the test statistic.

        Accounts for loss of data due to lags for regression-based tests.
        """
        self._compute_if_needed()
        return self._nobs

    @property
    def valid_trends(self) -> list[str]:
        """List of valid trend terms."""
        return self._valid_trends

    @property
    def pvalue(self) -> float:
        """The p-value for the test statistic."""
        self._compute_if_needed()
        assert self._pvalue is not None
        return self._pvalue

    @property
    def stat(self) -> float:
        """The test statistic for a unit root."""
        self._compute_if_needed()
        assert self._stat is not None
        return self._stat

    @property
    def critical_values(self) -> dict[str, float]:
        """
        The critical values of the test.

        The dictionary contains critical values specific to the test, the number
        of observations and the included deterministic trend terms.
        """
        self._compute_if_needed()
        return self._critical_values

    def summary(self) -> Summary:
        """
        Summary of test, containing statistic, p-value and critical values.

        Returns
        -------
        statsmodels.iolib.summary.Summary
            A summary instance with methods that support export to text, csv
            or latex.
        """
        table_data = [
            ("Test Statistic", f"{self.stat:0.3f}"),
            ("P-value", f"{self.pvalue:0.3f}"),
            ("Lags", f"{self.lags:d}"),
        ]
        title = self._title

        if not title:
            title = self._test_name + " Results"
        table = SimpleTable(
            table_data,
            stubs=None,
            title=title,
            colwidths=18,
            datatypes=[0, 1],
            data_aligns=("l", "r"),
        )

        smry = Summary()
        smry.tables.append(table)

        cv_string = "Critical Values: "
        cv = self._critical_values.keys()
        cv_numeric = array([float(x.split("%")[0]) for x in cv])
        cv_numeric = sort(cv_numeric)
        for val in cv_numeric:
            p = str(int(val)) + "%"
            cv_string += f"{self._critical_values[p]:0.2f}"
            cv_string += " (" + p + ")"
            if val != cv_numeric[-1]:
                cv_string += ", "

        extra_text = [
            "Trend: " + TREND_DESCRIPTION[self._trend],
            cv_string,
            "Null Hypothesis: " + self.null_hypothesis,
            "Alternative Hypothesis: " + self.alternative_hypothesis,
        ]

        smry.add_extra_txt(extra_text)
        if self._summary_text:
            smry.add_extra_txt(self._summary_text)
        return smry

    @property
    def lags(self) -> int:
        """
        The number of lags used in the model.

        When tests use DF-type regressions, lags is the number of lags in the
        regression model.  When tests use long-run variance estimators, lags
        is the number of lags used in the long-run variance estimator.
        """
        self._compute_if_needed()
        assert self._lags is not None
        return self._lags

    @property
    def y(self) -> ArrayLike:
        """The data used in the test statistic."""
        return self._y

    @property
    def trend(self) -> str:
        """
        The deterministic trend term used in the test.

        See valid_trends for a list of supported trends.
        """
        return self._trend


class ADF(UnitRootTest, metaclass=AbstractDocStringInheritor):
    """
    Augmented Dickey-Fuller unit root test.

    Parameters
    ----------
    y : array_like
        The data to test for a unit root.
    lags : int, optional
        The number of lags to use in the ADF regression.  If omitted or None,
        `method` is used to automatically select the lag length with no more
        than `max_lags` lags included.
    trend : {"n", "c", "ct", "ctt"}, optional
        The trend component to include in the test. Not case sensitive.

        - "n" - No trend components
        - "c" - Include a constant
        - "ct" - Include a constant and linear time trend
        - "ctt" - Include a constant and linear and quadratic time trends

    max_lags : int, optional
        The maximum number of lags to use when selecting lag length. If
        omitted or None, the maximum number of lags is 12 * (nobs/100) ** (1/4),
        rounded up, reduced when needed in short samples.
    method : {"aic", "bic", "t-stat", "maic"}, optional
        The method to use when selecting the lag length. Not case sensitive.

        - "aic" - Select the minimum of the Akaike IC
        - "bic" - Select the minimum of the Schwarz/Bayesian IC
        - "t-stat" - Select the largest lag length for which the t-statistic
          of the last lag is significant, using a cut-off of 1.645 for the
          absolute value of the t-statistic
        - "maic" - Select the minimum of Ng and Perron's modified Akaike IC ([5]_)

    low_memory : bool, optional
        Flag indicating whether to use a low memory implementation of the
        lag selection algorithm. The low memory algorithm is slower than
        the standard algorithm but will use 2-4% of the memory required for
        the standard algorithm. This options allows automatic lag selection
        to be used in very long time series. If None, the low memory algorithm
        is used when the series has more than 100,000 observations.

    Raises
    ------
    TypeError
        If `y` cannot be converted to numbers, `lags` or `max_lags` is not an
        integer, `low_memory` is not a bool or None, or `trend` or `method` is not
        a str.
    ValueError
        If `y` is not 1-d or contains NaN or inf, `lags` or `max_lags` is
        negative, or `trend` or `method` is not one of the options.
    InfeasibleTestException
        If `y` is constant or has too few observations for `trend`, or `lags` or
        `max_lags` is larger than the observations can support. A regression with
        `lags` lags needs at least 3 + 2 * `lags` + the number of trend terms
        observations. This is also a ``ValueError``.

    Notes
    -----
    The null hypothesis of the Augmented Dickey-Fuller is that there is a unit
    root, with the alternative that there is no unit root. If the pvalue is
    above a critical size, then the null cannot be rejected and the series
    appears to be a unit root.

    The p-values are from an approximation of the asymptotic distribution of the
    statistic that follows the methodology of MacKinnon (1994), and are a smooth
    and increasing function of the statistic. The critical values are from
    response surface regressions that follow the methodology of MacKinnon (2010),
    and depend on the number of observations. Both are fit to the same new
    simulations, and the p-values of the asymptotic critical values are 1%, 5% and
    10%.
    If the p-value is close to significant, then the critical values should be
    used to judge whether to reject the null.

    The autolag option and maxlag for it are described in Greene [1]_.
    See Hamilton [2]_ for more on ADF tests. Critical value simulation based
    on MacKinnon [3]_ and [4]_.

    References
    ----------
    .. [1] Greene, W. H. 2011. Econometric Analysis. Prentice Hall: Upper
       Saddle River, New Jersey.

    .. [2] Hamilton, J. D. 1994. Time Series Analysis. Princeton: Princeton
       University Press.

    .. [3] MacKinnon, J.G. 1994.  "Approximate asymptotic distribution
       functions for unit-root and cointegration tests.  `Journal of
       Business and Economic Statistics` 12, 167-76.

    .. [4] MacKinnon, J.G. 2010. "Critical Values for Cointegration Tests."
       Queen's University, Dept of Economics, Working Papers.  Available at
       https://ideas.repec.org/p/qed/wpaper/1227.html
    .. [5] Ng, S., and P. Perron. 2001. "Lag Length Selection and the
       Construction of Unit Root Tests with Good Size and Power."
       Econometrica 69, 1519-1554.

    Examples
    --------
    >>> from arch.unitroot import ADF
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.macrodata.load().data
    >>> inflation = np.diff(np.log(data["cpi"]))
    >>> adf = ADF(inflation)
    >>> print(f"{adf.stat:0.4f}")
    -3.0931
    >>> print(f"{adf.pvalue:0.4f}")
    0.0271
    >>> adf.lags
    2
    >>> adf = ADF(inflation, trend="ct")
    >>> print(f"{adf.stat:0.4f}")
    -3.2111
    >>> print(f"{adf.pvalue:0.4f}")
    0.0822
    """

    def __init__(
        self,
        y: ArrayLike,
        lags: int | None = None,
        trend: UnitRootTrend = "c",
        max_lags: int | None = None,
        method: Literal["aic", "bic", "t-stat", "maic"] = "aic",
        low_memory: bool | None = None,
    ) -> None:
        valid_trends = ("n", "c", "ct", "ctt")
        super().__init__(y, lags, trend, valid_trends)
        self._max_lags = check_int("max_lags", max_lags, lower=0, allow_none=True)
        self._method = self._clean_method(method)
        self._test_name = "Augmented Dickey-Fuller"
        self._regression = None
        low_memory = check_bool("low_memory", low_memory, allow_none=True)
        self._low_memory: bool = self._nobs > 1e5 if low_memory is None else low_memory
        self._validate()

    def _select_lag(self) -> None:
        ic_best, best_lag = _df_select_lags(
            self._y,
            cast("UnitRootTrend", self._trend),
            self._max_lags,
            self._method,
            low_memory=self._low_memory,
        )
        self._ic_best = ic_best
        self._lags = best_lag

    def _check_specification(self) -> None:
        # The regression has nobs - 1 - lags rows and 1 + lags + trend_order columns,
        # and it needs at least one degree of freedom for the t-statistic
        trend_order = 0 if self._trend == "n" else len(self._trend)

        def limit(nobs: int) -> int:
            return (nobs - 3 - trend_order) // 2

        self._check_nobs("ADF", limit)
        _check_max_lags(self._max_lags, self._lags, self._nobs, limit(self._nobs))

    def _compute_statistic(self) -> None:
        if self._lags is None:
            self._select_lag()
        assert self._lags is not None
        y, trend, lags = self._y, self._trend, self._lags
        resols = _estimate_df_regression(y, cast("UnitRootTrend", trend), lags)
        self._regression = resols
        self._stat, *_ = (stat, *_) = resols.tvalues
        self._nobs = int(resols.nobs)
        self._pvalue = _mackinnonp(
            stat,
            regression=cast("Literal['n', 'c', 'ct', 'ctt']", trend),
            num_unit_roots=1,
            dist_type="adf-t",
        )
        critical_values = mackinnoncrit(
            num_unit_roots=1,
            regression=cast("Literal['n', 'c', 'ct', 'ctt']", trend),
            nobs=resols.nobs,
        )
        self._critical_values = {
            "1%": critical_values[0],
            "5%": critical_values[1],
            "10%": critical_values[2],
        }

    @property
    def regression(self) -> RegressionResults:
        """
        The OLS regression results from the ADF model estimated.

        If the trend includes a constant, the regression is estimated with the
        dependent variable and the other regressors centered on their means, and
        the results are then reported for the variables of the ADF regression, so that the
        estimates, including the constant, and their covariance are those of
        that regression. Centering does not change the test statistic. See
        :ref:`centered-regressors`.
        """
        self._compute_if_needed()
        return self._regression

    @property
    def max_lags(self) -> int | None:
        """The maximum lags used when automatically selecting lag length."""
        return self._max_lags


class DFGLS(UnitRootTest, metaclass=AbstractDocStringInheritor):
    """
    Elliott, Rothenberg and Stock's ([ers]_) GLS detrended Dickey-Fuller.

    Parameters
    ----------
    y : array_like
        The data to test for a unit root.
    lags : int, optional
        The number of lags to use in the ADF regression.  If omitted or None,
        `method` is used to automatically select the lag length with no more
        than `max_lags` lags included.
    trend : {"c", "ct"}, optional
        The trend component to include in the test. Not case sensitive.

        - "c" - Include a constant
        - "ct" - Include a constant and linear time trend

    max_lags : int, optional
        The maximum number of lags to use when selecting lag length. When using
        automatic lag length selection, the lag is selected using OLS
        detrending rather than GLS detrending ([pq]_). If omitted or None,
        the maximum number of lags is 12 * (nobs/100) ** (1/4), rounded up,
        reduced when needed in short samples.
    method : {"aic", "bic", "t-stat", "maic"}, optional
        The method to use when selecting the lag length. Not case sensitive.

        - "aic" - Select the minimum of the Akaike IC
        - "bic" - Select the minimum of the Schwarz/Bayesian IC
        - "t-stat" - Select the largest lag length for which the t-statistic
          of the last lag is significant, using a cut-off of 1.645 for the
          absolute value of the t-statistic
        - "maic" - Select the minimum of Ng and Perron's modified Akaike IC ([np]_)

    low_memory : bool, optional
        Flag indicating whether to use a low memory implementation of the
        lag selection algorithm. The low memory algorithm is slower than
        the standard algorithm but will use 2-4% of the memory required for
        the standard algorithm. This options allows automatic lag selection
        to be used in very long time series. If None, the low memory algorithm
        is used when the series has at least 100,000 observations.

    Raises
    ------
    TypeError
        If `y` cannot be converted to numbers, `lags` or `max_lags` is not an
        integer, `low_memory` is not a bool or None, or `trend` or `method` is not
        a str.
    ValueError
        If `y` is not 1-d or contains NaN or inf, `lags` or `max_lags` is
        negative, or `trend` or `method` is not one of the options.
    InfeasibleTestException
        If `y` is constant or has too few observations for `trend`, or `lags` or
        `max_lags` is larger than the observations can support. A regression with
        `lags` lags needs at least 3 + 2 * `lags` observations. This is also a
        ``ValueError``.

    Notes
    -----
    The null hypothesis of the Dickey-Fuller GLS is that there is a unit
    root, with the alternative that there is no unit root. If the pvalue is
    above a critical size, then the null cannot be rejected and the series
    appears to be a unit root.

    DFGLS differs from the ADF test in that an initial GLS detrending step
    is used before a trend-less ADF regression is run.

    The critical values and p-values are from simulations of this statistic for
    each trend. When trend is "c", its asymptotic distribution is that of the ADF
    statistic without trend components ("n"), and not that of the ADF statistic
    with a constant.

    The critical values depend on the number of observations. The p-values are
    asymptotic, and are too small in small samples. Without lags, a test that
    rejects when the p-value is below 5% rejects a random walk 17% of the time
    with 25 observations and 7.5% of the time with 100, while a test that uses
    the 5% critical value rejects it 5% of the time. Use the critical values to
    judge whether to reject the null unless the sample is large.

    References
    ----------
    .. [ers] Elliott, G. R., T. J. Rothenberg, and J. H. Stock. 1996. Efficient
           tests for an autoregressive unit root. Econometrica 64: 813-836
    .. [pq] Perron, P., & Qu, Z. (2007). A simple modification to improve the
           finite sample properties of Ng and Perron's unit root tests.
           Economics letters, 94(1), 12-19.
    .. [np] Ng, S., and P. Perron. 2001. "Lag Length Selection and the
           Construction of Unit Root Tests with Good Size and Power."
           Econometrica 69, 1519-1554.

    Examples
    --------
    >>> from arch.unitroot import DFGLS
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.macrodata.load().data
    >>> inflation = np.diff(np.log(data["cpi"]))
    >>> dfgls = DFGLS(inflation)
    >>> print(f"{dfgls.stat:0.4f}")
    -2.7611
    >>> print(f"{dfgls.pvalue:0.4f}")
    0.0058
    >>> dfgls.lags
    2
    >>> dfgls = DFGLS(inflation, trend = "ct")
    >>> print(f"{dfgls.stat:0.4f}")
    -2.9036
    >>> print(f"{dfgls.pvalue:0.4f}")
    0.0442
    """

    def __init__(
        self,
        y: ArrayLike,
        lags: int | None = None,
        trend: Literal["c", "ct"] = "c",
        max_lags: int | None = None,
        method: Literal["aic", "bic", "t-stat", "maic"] = "aic",
        low_memory: bool | None = None,
    ) -> None:
        valid_trends = ("c", "ct")
        super().__init__(y, lags, trend, valid_trends)
        self._max_lags = check_int("max_lags", max_lags, lower=0, allow_none=True)
        self._method = self._clean_method(method)
        self._regression = None
        low_memory = check_bool("low_memory", low_memory, allow_none=True)
        self._low_memory: bool = self._nobs >= 1e5 if low_memory is None else low_memory
        self._test_name = "Dickey-Fuller GLS"
        if self._trend == "c":
            self._c = -7.0
        else:
            self._c = -13.5
        self._validate()

    def _check_specification(self) -> None:
        # The regression of the detrended data has nobs - 1 - lags rows and 1 + lags
        # columns, and it needs at least one degree of freedom for the t-statistic
        trend_order = len(self._trend)

        def limit(nobs: int) -> int:
            return min(nobs - 3 - trend_order, (nobs - 3) // 2)

        self._check_nobs("DFGLS", limit)
        _check_max_lags(self._max_lags, self._lags, self._nobs, (self._nobs - 3) // 2)

    def _compute_statistic(self) -> None:
        """Core routine to estimate DF-GLS test statistic"""
        # 1. GLS detrend
        trend, c = self._trend, self._c

        nobs = self._y.shape[0]
        ct = c / nobs
        z = add_trend(nobs=nobs, trend=trend)

        delta_z = z.copy()
        delta_z[1:, :] = delta_z[1:, :] - (1 + ct) * delta_z[:-1, :]
        y = asarray(self._y, dtype=float64)
        delta_y = y.copy()[:, None]
        delta_y[1:] = delta_y[1:] - (1 + ct) * delta_y[:-1]
        detrend_coef = pinv(delta_z) @ delta_y
        y_detrended = y - (z @ detrend_coef).ravel()

        # 2. determine lag length, if needed
        if self._lags is None:
            max_lags, method = self._max_lags, self._method
            ols_detrend_coef = lstsq(z, y, rcond=None)[0]
            y_ols_detrend = y - z @ ols_detrend_coef
            _, bestlag = _df_select_lags(
                y_ols_detrend, "n", max_lags, method, low_memory=self._low_memory
            )
            self._lags = int(bestlag)

        # 3. Run Regression
        lags = self._lags

        resols = _estimate_df_regression(y_detrended, lags=lags, trend="n")
        self._regression = resols
        self._nobs = int(resols.nobs)
        self._stat, *_ = resols.tvalues
        assert self._stat is not None
        self._pvalue = _mackinnonp(
            self._stat,
            regression=cast("Literal['c', 'ct']", trend),
            num_unit_roots=1,
            dist_type="dfgls",
        )
        critical_values = mackinnoncrit(
            regression=cast("Literal['c', 'ct']", trend),
            nobs=self._nobs,
            dist_type="dfgls",
        )
        self._critical_values = {
            "1%": critical_values[0],
            "5%": critical_values[1],
            "10%": critical_values[2],
        }

    @property
    def trend(self) -> str:
        return self._trend

    @property
    def regression(self) -> RegressionResults:
        """The OLS regression results from the ADF model estimated."""
        self._compute_if_needed()
        return self._regression

    @property
    def max_lags(self) -> int | None:
        """The maximum lags used when automatically selecting lag length."""
        return self._max_lags


class PhillipsPerron(UnitRootTest, metaclass=AbstractDocStringInheritor):
    """
    Phillips-Perron unit root test.

    Parameters
    ----------
    y : array_like
        The data to test for a unit root.
    lags : int, optional
        The number of lags to use in the Newey-West estimator of the long-run
        covariance.  If omitted or None, the lag length is set automatically to
        12 * (nobs/100) ** (1/4), rounded up.
    trend : {"n", "c", "ct"}, optional
        The trend component to include in the test. Not case sensitive.

        - "n" - No trend components
        - "c" - Include a constant
        - "ct" - Include a constant and linear time trend

    test_type : {"tau", "rho"}, optional
        The test to use when computing the test statistic. Not case sensitive.
        "tau" is based on the t-stat and "rho" uses a test based on nobs times
        the re-centered regression coefficient.

    Raises
    ------
    TypeError
        If `y` cannot be converted to numbers, `lags` is not an integer, or
        `trend` or `test_type` is not a str.
    ValueError
        If `y` is not 1-d or contains NaN or inf, `lags` is negative, or `trend`
        or `test_type` is not one of the options.
    InfeasibleTestException
        If `y` is constant or has too few observations for `trend`, or `lags`
        (the default number of lags if it is None) is larger than the number of
        observations in y minus 1. This is also a ``ValueError``.

    Notes
    -----
    The null hypothesis of the Phillips-Perron (PP) test is that there is a
    unit root, with the alternative that there is no unit root. If the pvalue
    is above a critical size, then the null cannot be rejected and the series
    appears to be a unit root.

    Unlike the ADF test, the regression estimated includes only one lag of
    the dependent variable, in addition to trend terms. Any serial
    correlation in the regression errors is accounted for using a long-run
    variance estimator (currently Newey-West).

    See Philips and Perron for details [3]_. See Hamilton [1]_ for more on
    PP tests. Newey and West contains information about long-run variance
    estimation [2]_. The p-values are obtained through regression surface
    approximation using the methodology of MacKinnon [4]_ and [5]_, only
    using many more simulations.

    If the p-value is close to significant, then the critical values should be
    used to judge whether to reject the null.

    References
    ----------
    .. [1] Hamilton, J. D. 1994. Time Series Analysis. Princeton: Princeton
           University Press.

    .. [2] Newey, W. K., and K. D. West. 1987. "A simple, positive
           semidefinite, heteroskedasticity and autocorrelation consistent covariance
           matrix". Econometrica 55, 703-708.

    .. [3] Phillips, P. C. B., and P. Perron. 1988. "Testing for a unit root in
           time series regression". Biometrika 75, 335-346.

    .. [4] MacKinnon, J.G. 1994.  "Approximate asymptotic distribution
           functions for unit-root and cointegration tests".  Journal of
           Business and  Economic Statistics. 12, 167-76.

    .. [5] MacKinnon, J.G. 2010. "Critical Values for Cointegration Tests."
           Queen's University, Dept of Economics, Working Papers.  Available at
           https://ideas.repec.org/p/qed/wpaper/1227.html

    Examples
    --------
    >>> from arch.unitroot import PhillipsPerron
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.macrodata.load().data
    >>> inflation = np.diff(np.log(data["cpi"]))
    >>> pp = PhillipsPerron(inflation)
    >>> print(f"{pp.stat:0.4f}")
    -8.1356
    >>> print(f"{pp.pvalue:0.4f}")
    0.0000
    >>> pp.lags
    15
    >>> pp = PhillipsPerron(inflation, trend="ct")
    >>> print(f"{pp.stat:0.4f}")
    -8.2022
    >>> print(f"{pp.pvalue:0.4f}")
    0.0000
    >>> pp = PhillipsPerron(inflation, trend="ct", test_type="rho")
    >>> print(f"{pp.stat:0.4f}")
    -120.3271
    >>> print(f"{pp.pvalue:0.4f}")
    0.0000
    """

    def __init__(
        self,
        y: ArrayLike,
        lags: int | None = None,
        trend: Literal["n", "c", "ct"] = "c",
        test_type: Literal["tau", "rho"] = "tau",
    ) -> None:
        valid_trends = ("n", "c", "ct")
        super().__init__(y, lags, trend, valid_trends)
        self._test_type = check_option("test_type", test_type, ("tau", "rho"))
        self._stat_rho = None
        self._stat_tau = None
        self._test_name = "Phillips-Perron Test"
        self._regression = None
        self._validate()

    def _check_specification(self) -> None:
        # The regression has nobs - 1 residuals, and the long-run covariance
        # estimator can use at most that many lags
        trend_order = 0 if self._trend == "n" else len(self._trend)

        def limit(nobs: int) -> int:
            return nobs - 1 if nobs >= 3 + trend_order else -1

        self._check_nobs("Phillips-Perron", limit, _newey_west_lags)

    def _compute_statistic(self) -> None:
        """Core routine to estimate PP test statistics"""
        # 1. Estimate Regression
        y, trend = self._y, self._trend
        nobs = y.shape[0]

        if self._lags is None:
            self._lags = _newey_west_lags(nobs)
        lags = self._lags

        rhs = asarray(y, dtype=float)[:-1, None]
        rhs_df = _add_column_names(rhs, 0)
        lhs = y[1:, None]
        if trend != "n":
            rhs_df = add_trend(rhs_df, trend)
        # With a constant, the statistic does not depend on the level of y, and it is
        # computed from y less its mean. Otherwise a variation that is small compared
        # with the level loses precision, which gave a statistic of -150 for a random
        # walk with steps of 1e-6 around 1000, where the steps of 1 give -2.67
        lhs_stat, rhs_stat = lhs, rhs_df
        if trend != "n":
            centered = y - y.mean()
            lhs_stat = centered[1:, None]
            rhs_stat = rhs_df.copy()
            rhs_stat.iloc[:, 0] = centered[:-1]
        # The lagged level has the rounding errors of y, and the trend terms are exact
        y_scale = float(amax(abs(y)))
        resols = _fit_ols(
            lhs_stat,
            rhs_stat,
            "Phillips-Perron",
            scale=y_scale,
            column_scales=[y_scale] + [0.0] * (rhs_df.shape[1] - 1),
            hint=_UNIT_ROOT_SINGULAR,
        )
        # The regression of the specification of the test, with the level of y, which
        # is not used by the statistic. It is estimated with the lagged level centered
        # if there is a constant, and reported for the level, since statsmodels finds
        # the regression on the level rank-deficient when the variation of y is small
        # compared with its level
        self._regression = centered_ols(
            lhs, rhs_df, cov_type="HAC", cov_kwds={"maxlags": lags}
        )
        k = rhs_df.shape[1]
        n, u = resols.nobs, resols.resid
        lam2 = cov_nw(u, lags, demean=False)
        lam = sqrt(lam2)
        # 2. Compute components
        s2 = u @ u / (n - k)
        s = sqrt(s2)
        gamma0 = s2 * (n - k) / n
        sigma, *_ = resols.bse
        sigma2 = sigma**2.0
        if sigma <= 0:
            raise InfeasibleTestException(
                "The estimated variance of the coefficient in the Phillips-Perron "
                "regression is 0. This may occur if the series contains constant "
                "values or the residual variance in the regression is 0."
            )
        rho, *_ = resols.params
        # 3. Compute statistics
        self._stat_tau = sqrt(gamma0 / lam2) * ((rho - 1) / sigma) - 0.5 * (
            (lam2 - gamma0) / lam
        ) * (n * sigma / s)
        self._stat_rho = n * (rho - 1) - 0.5 * (n**2.0 * sigma2 / s2) * (lam2 - gamma0)

        self._nobs = int(resols.nobs)
        if self._test_type == "rho":
            self._stat = self._stat_rho
            dist_type = "adf-z"
        else:
            self._stat = self._stat_tau
            dist_type = "adf-t"
        assert self._stat is not None
        self._pvalue = _mackinnonp(
            self._stat, regression=trend, num_unit_roots=1, dist_type=dist_type
        )
        critical_values = mackinnoncrit(regression=trend, nobs=n, dist_type=dist_type)
        self._critical_values = {
            "1%": critical_values[0],
            "5%": critical_values[1],
            "10%": critical_values[2],
        }

        self._title = self._test_name + " (Z-" + self._test_type + ")"

    @property
    def test_type(self) -> str:
        """
        The test type returned by stat.

        Valid values are "tau" or "rho".
        """
        return self._test_type

    @property
    def regression(self) -> RegressionResults:
        """
        The OLS regression results for the specification used in the test.

        The results returned use a Newey-West covariance matrix with the same
        number of lags as are used in the test statistic. If the trend includes a
        constant, the regression is estimated with y, its lagged level and the trend
        terms centered on their means, and the results are then reported for the
        variables of the specification, as described in
        :ref:`centered-regressors`.
        """
        self._compute_if_needed()
        return self._regression


class KPSS(UnitRootTest, metaclass=AbstractDocStringInheritor):
    """
    Kwiatkowski, Phillips, Schmidt and Shin (KPSS) stationarity test.

    Parameters
    ----------
    y : array_like
        The data to test for stationarity.
    lags : int, optional
        The number of lags to use in the Newey-West estimator of the long-run
        covariance.  If omitted or None, the number of lags is calculated
        with the data-dependent method of Hobijn et al. (1998). See also
        Andrews (1991), Newey & West (1994), and Schwert (1989).
        Set lags=-1 to use the old method that only depends on the sample
        size, 12 * (nobs/100) ** (1/4).
    trend : {"c", "ct"}, optional
        The trend component to include in the test. Not case sensitive.

        - "c" - Include a constant
        - "ct" - Include a constant and linear time trend

    Raises
    ------
    TypeError
        If `y` cannot be converted to numbers, `lags` is not an integer or None,
        or `trend` is not a str.
    ValueError
        If `y` is not 1-d or contains NaN or inf, `lags` is less than -1, or
        `trend` is not one of the options.
    InfeasibleTestException
        If `y` is constant or has too few observations for `trend`, or `lags`
        (the number from the rule 12 * (nobs/100) ** (1/4) if it is -1) is
        larger than the number of observations in y. This is also a
        ``ValueError``.

    Notes
    -----
    The null hypothesis of the KPSS test is that the series is weakly
    stationary and the alternative is that it is non-stationary.
    If the p-value is above a critical size, then the null cannot be
    rejected and the series appears stationary.

    The p-values and critical values were computed using an extensive
    simulation based on 100,000,000 replications using series with 2,000
    observations. See [3]_ for the initial description of the KPSS test.
    Further details are available in [2]_ and [5]_. Details about the long-run
    covariance estimation can be found in [1]_ and [4]_.

    References
    ----------
    .. [1] Andrews, D.W.K. (1991). "Heteroskedasticity and autocorrelation
           consistent covariance matrix estimation". Econometrica, 59: 817-858.

    .. [2] Hobijn, B., Frances, B.H., & Ooms, M. (2004). Generalizations
           of the KPSS-test for stationarity. Statistica Neerlandica, 52: 483-502.

    .. [3] Kwiatkowski, D.; Phillips, P. C. B.; Schmidt, P.; Shin, Y. (1992).
           "Testing the null hypothesis of stationarity against the alternative of
           a unit root". Journal of Econometrics 54 (1-3), 159-178

    .. [4] Newey, W.K., & West, K.D. (1994). "Automatic lag selection in
           covariance matrix estimation". Review of Economic Studies, 61: 631-653.

    .. [5] Schwert, G. W. (1989). "Tests for unit roots: A Monte Carlo
           investigation". Journal of Business and Economic Statistics, 7 (2):
           147-159.

    Examples
    --------
    >>> from arch.unitroot import KPSS
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.macrodata.load().data
    >>> inflation = np.diff(np.log(data["cpi"]))
    >>> kpss = KPSS(inflation)
    >>> print(f"{kpss.stat:0.4f}")
    0.3916
    >>> print(f"{kpss.pvalue:0.4f}")
    0.0761
    >>> kpss = KPSS(inflation, trend="ct")
    >>> print(f"{kpss.stat:0.4f}")
    0.2802
    >>> print(f"{kpss.pvalue:0.4f}")
    0.0026
    """

    def __init__(
        self, y: ArrayLike, lags: int | None = None, trend: Literal["c", "ct"] = "c"
    ) -> None:
        valid_trends = ("c", "ct")
        self._legacy_lag_selection = False
        lags = check_int("lags", lags, lower=-1, allow_none=True)
        if lags == -1:
            self._legacy_lag_selection = True
            lags = None
        super().__init__(y, lags, trend, valid_trends)
        self._test_name = "KPSS Stationarity Test"
        self._null_hypothesis = "The process is weakly stationary."
        self._alternative_hypothesis = "The process contains a unit root."
        self._resids: ArrayLike1D | None = None
        self._validate()

    def _check_specification(self) -> None:
        # The long-run covariance estimator can use at most nobs lags. The default
        # number of lags is only known from nobs for the legacy selection.
        trend_order = len(self._trend)

        def limit(nobs: int) -> int:
            return nobs if nobs >= 1 + trend_order else -1

        default = _newey_west_lags if self._legacy_lag_selection else None
        self._check_nobs("KPSS", limit, default)

    def _compute_statistic(self) -> None:
        # 1. Estimate model with trend
        nobs, y, trend = self._nobs, self._y, self._trend
        z = add_trend(nobs=nobs, trend=trend)
        # The residuals do not depend on centering the trend
        res = centered_ols(y, z)
        # 2. Compute KPSS test
        self._resids = u = res.resid
        if self._lags is None:
            if self._legacy_lag_selection:
                self._lags = _newey_west_lags(nobs)
            else:
                self._autolag()
        assert self._lags is not None
        if u.shape[0] < self._lags:
            raise InfeasibleTestException(
                f"The number of observations {u.shape[0]} is less than the number of "
                f"lags in the long-run covariance estimator, {self._lags}. You must "
                "have lags <= nobs."
            )
        lam = cov_nw(u, self._lags, demean=False)
        s = cumsum(u)
        self._stat = 1 / (nobs**2.0) * (s**2.0).sum() / lam
        self._nobs = u.shape[0]
        assert self._stat is not None
        if trend == "c":
            lit_trend: Literal["c", "ct"] = "c"
        else:
            lit_trend = "ct"
        self._pvalue, critical_values = _kpss_crit(self._stat, lit_trend)
        self._critical_values = {
            "1%": critical_values[0],
            "5%": critical_values[1],
            "10%": critical_values[2],
        }

    def _autolag(self) -> None:
        """
        Computes the number of lags for covariance matrix estimation in KPSS
        test using method of Hobijn et al (1998). See also Andrews (1991),
        Newey & West (1994), and Schwert (1989). Assumes Bartlett / Newey-West
        kernel.

        Written by Jim Varanelli
        """
        resids = self._resids
        assert resids is not None
        _resids = to_array_1d(resids)
        covlags = int(power(self._nobs, 2.0 / 9.0))
        s0 = sum(_resids**2) / self._nobs
        s1 = 0.0
        nobs = float(self._nobs)
        for i in range(1, covlags + 1):
            resids_prod = float(_resids[i:] @ _resids[: self._nobs - i])
            resids_prod /= nobs / 2
            s0 += resids_prod
            s1 += i * resids_prod
        if not (np.isfinite(s0) and np.isfinite(s1)):
            # The squares of very large residuals overflow, and the number of lags
            # would be int(nan)
            raise InfeasibleTestException(
                "The autocovariances of the residuals are not finite, and so "
                "automatic bandwidth selection cannot be used. This happens when the "
                "values of y are too large in scale (such as 1e300)."
            )
        if s0 == 0:
            raise InfeasibleTestException(
                "Residuals are all zero and so automatic bandwidth selection cannot "
                "be used. This is usually an indication that the series being tested "
                "is too small or has constant values."
            )
        s_hat = s1 / s0
        pwr = 1.0 / 3.0
        gamma_hat = 1.1447 * power(s_hat * s_hat, pwr)
        autolags = amin([self._nobs, int(gamma_hat * power(self._nobs, pwr))])
        self._lags = int(autolags)


class ZivotAndrews(UnitRootTest, metaclass=AbstractDocStringInheritor):
    """
    Zivot-Andrews structural-break unit-root test.

    The Zivot-Andrews test can be used to test for a unit root in a
    univariate process in the presence of serial correlation and a
    single structural break.

    Parameters
    ----------
    y : array_like
        The data series.
    lags : int, optional
        The number of lags to use in the ADF regression.  If omitted or None,
        `method` is used to automatically select the lag length with no more
        than `max_lags` lags included.
    trend : {"c", "t", "ct"}, optional
        The trend component to include in the test. Not case sensitive.

        - "c" - Include a constant
        - "t" - Include a linear time trend
        - "ct" - Include a constant and linear time trend

    trim : float, optional
        Percentage of series at begin/end to exclude from break-period
        calculation in range [0, 0.333]. The number of observations that are
        excluded, int(nobs * trim), must be larger than the number of lags, so
        that trim cannot be 0.
    max_lags : int, optional
        The maximum number of lags to use when selecting lag length. If omitted
        or None, the maximum number of lags is 12 * (nobs/100) ** (1/4), rounded
        up. If more lags are selected than `trim` allows, which can happen in short
        samples, they are selected again using the largest maximum that it allows.
    method : {"aic", "bic", "t-stat", "maic"}, optional
        The method to use when selecting the lag length. Not case sensitive.

        - "aic" - Select the minimum of the Akaike IC
        - "bic" - Select the minimum of the Schwarz/Bayesian IC
        - "t-stat" - Select the largest lag length for which the t-statistic
          of the last lag is significant, using a cut-off of 1.645 for the
          absolute value of the t-statistic
        - "maic" - Select the minimum of Ng and Perron's modified Akaike IC

    Raises
    ------
    TypeError
        If `y` cannot be converted to numbers, `lags` or `max_lags` is not an
        integer, `trim` is not a real number, or `trend` or `method` is not a str.
    ValueError
        If `y` is not 1-d or contains NaN or inf, `lags` or `max_lags` is
        negative, `trim` is not in [0, 1/3], or `trend` or `method` is not one of
        the options.
    InfeasibleTestException
        If `y` is constant or has too few observations for `trend`, `lags` or
        `max_lags`, or int(nobs * trim) is too small for `lags` and `trend`. This
        is also a ``ValueError``.

    Notes
    -----
    H0 = unit root without a structural break

    H1 = trend stationary with a single structural break

    Algorithm follows Baum (2004/2015) approximation to original
    Zivot-Andrews method. Rather than performing an autolag regression at
    each candidate break period (as per the original paper), a single
    autolag regression is run up-front on the base model (constant + trend
    with no dummies) to determine the best lag length. This lag length is
    then used for all subsequent break-period regressions. This results in
    significant run time reduction but also slightly more pessimistic test
    statistics than the original Zivot-Andrews method.

    No attempt has been made to characterize the size/power trade-off.

    The p-values and critical values are simulated with trim=0.15 and no lags.
    They are approximate for other values of trim.

    Based on the description in Zivot and Andrews [3]_. See [2]_ for
    a general discussion of unit root tests. Code tested against Baum [1]_.

    References
    ----------
    .. [1] Baum, C.F. (2004). ZANDREWS: Stata module to calculate Zivot-Andrews
           unit root test in presence of structural break," Statistical Software
           Components S437301, Boston College Department of Economics, revised
           2015.

    .. [2] Schwert, G.W. (1989). Tests for unit roots: A Monte Carlo
           investigation. Journal of Business & Economic Statistics, 7: 147-159.

    .. [3] Zivot, E., and Andrews, D.W.K. (1992). Further evidence on the great
           crash, the oil-price shock, and the unit-root hypothesis. Journal of
           Business & Economic Studies, 10: 251-270.
    """

    def __init__(
        self,
        y: ArrayLike,
        lags: int | None = None,
        trend: Literal["c", "ct", "t"] = "c",
        trim: float = 0.15,
        max_lags: int | None = None,
        method: Literal["aic", "bic", "t-stat", "maic"] = "aic",
    ) -> None:
        super().__init__(y, lags, trend, ("c", "t", "ct"))
        self._trim = check_float("trim", trim, lower=0.0, upper=1 / 3)
        self._max_lags = check_int("max_lags", max_lags, lower=0, allow_none=True)
        self._method = self._clean_method(method)

        self._test_name = "Zivot-Andrews"
        self._all_stats = full(self._y.shape[0], nan)
        self._null_hypothesis = (
            "The process contains a unit root without a structural break."
        )
        self._alternative_hypothesis = "The process is trend and break stationary."
        self._validate()

    @staticmethod
    def _quick_ols(endog: Float64Array, exog: Float64Array) -> Float64Array:
        """
        Minimal implementation of LS estimator for internal use
        """
        xpxi = inv(exog.T @ exog)
        xpy = exog.T @ endog
        nobs, k_exog = exog.shape
        b = xpxi @ xpy
        e = endog - exog @ b
        sigma2 = e.T @ e / (nobs - k_exog)
        return b / sqrt(diag(sigma2 * xpxi))

    @property
    def _deterministic_terms(self) -> str:
        # Every Zivot-Andrews regression has a constant and a time trend
        return "ct"

    def _check_specification(self) -> None:
        # The regression has nobs - 1 - lags rows and basecols + lags columns, and it
        # needs at least one degree of freedom for the t-statistic
        trend_order = len(self._trend)
        basecols = 5 if self._trend == "ct" else 4
        nobs = self._nobs

        def limit(n: int) -> int:
            return min(n - 3 - trend_order, (n - 2 - basecols) // 2)

        self._check_nobs("Zivot-Andrews", limit)
        # The break dummies need observations before the first break date, which is
        # int(nobs * trim) + 1, that are not used by the lags
        lags = 0 if self._lags is None else self._lags
        required = lags + _ZA_MIN_BREAK_NOBS[self._trend]
        if int(nobs * self._trim) < required:
            raise InfeasibleTestException(
                f"trim must be large enough that int(nobs * trim) is at least "
                f"{required} for lags={lags} and trend {self._trend!r} with the "
                f"{nobs} observations in y; got {self._trim} (float)"
            )
        # An ADF with a constant and a trend selects the lags
        _check_max_lags(self._max_lags, self._lags, nobs, (nobs - 5) // 2)

    def _compute_statistic(self) -> None:
        """This is the core routine that computes the test statistic, computes
        the p-value and constructs the critical values.
        """
        trim = self._trim
        trend = self._trend

        y = self._y
        y_2d = asarray(ensure2d(y, "y"), dtype=float64)
        nobs = y_2d.shape[0]

        if self._lags is not None:
            baselags = self._lags
        else:
            adf = ADF(self._y, max_lags=self._max_lags, trend="ct", method=self._method)
            max_lags = int(nobs * trim) - _ZA_MIN_BREAK_NOBS[trend]
            if self._max_lags is None and adf.lags > max_lags:
                # The default maximum is too large for the first break date
                adf = ADF(self._y, max_lags=max_lags, trend="ct", method=self._method)
            self._lags = baselags = adf.lags

        trimcnt = int(nobs * trim)
        start_period = trimcnt
        end_period = nobs - trimcnt
        if trend == "ct":
            basecols = 5
        else:
            basecols = 4
        # first-diff y and standardize for numerical stability. Dividing by the
        # largest absolute value first keeps the sums of squares from underflowing
        # or overflowing, which gave inf for data of 1e-300 or 1e300, and the
        # statistic does not depend on the scale
        dy = diff(y_2d, axis=0)[:, 0]
        dy /= amax(abs(dy))
        dy /= sqrt(dy.T @ dy)
        y_2d = y_2d / amax(abs(y_2d))
        y_2d = y_2d / sqrt(y_2d.T @ y_2d)
        # reserve exog space
        exog = empty((dy[baselags:].shape[0], basecols + baselags))
        # normalize constant for stability in long time series
        c_const = 1 / sqrt(nobs)  # Normalize
        exog[:, 0] = c_const
        # lagged y and dy
        exog[:, basecols - 1] = y_2d[baselags : (nobs - 1), 0]
        exog[:, basecols:] = lagmat(dy, baselags, trim="none")[
            baselags : exog.shape[0] + baselags
        ]
        # better time trend: t_const @ t_const = 1 for large nobs
        t_const = arange(1.0, nobs + 2)
        t_const *= sqrt(3) / nobs ** (3 / 2)
        # iterate through the time periods
        stats = full(end_period + 1, inf)
        for bp in range(start_period + 1, end_period + 1):
            # update intercept dummy / trend / trend dummy
            cutoff = bp - (baselags + 1)
            if cutoff <= 0:
                raise InfeasibleTestException(
                    f"The number of observations is too small to use the Zivot-Andrews "
                    f"test with trend {trend}, trim {self._trim} and {self._lags} "
                    "lags."
                )
            if trend != "t":
                exog[:cutoff, 1] = 0
                exog[cutoff:, 1] = c_const
                exog[:, 2] = t_const[(baselags + 2) : (nobs + 1)]
                if trend == "ct":
                    exog[:cutoff, 3] = 0
                    exog[cutoff:, 3] = t_const[1 : (nobs - bp + 1)]
            else:
                exog[:, 1] = t_const[(baselags + 2) : (nobs + 1)]
                exog[: (cutoff - 1), 2] = 0
                exog[(cutoff - 1) :, 2] = t_const[0 : (nobs - bp + 1)]
            # check exog rank on first iteration
            if bp == start_period + 1:
                # LAPACK raises a ValueError for data that are not finite with some
                # NumPy versions, or does not return
                _check_finite_data(
                    "regressors of the Zivot-Andrews regression",
                    exog,
                    result="the test statistic cannot be computed",
                )
                rank = matrix_rank(exog)
                if rank < exog.shape[1]:
                    raise InfeasibleTestException(
                        "The regressor matrix is singular. This can happen if the data "
                        "contains regions of constant observations, if the number of "
                        f"lags ({self._lags}) is too large, or if the series is very "
                        "short."
                    )
            stats[bp] = self._quick_ols(dy[baselags:], exog)[basecols - 1]
        # return best seen
        self._all_stats[start_period + 1 : end_period + 1] = stats[
            start_period + 1 : end_period + 1
        ]
        # Every regression has the nobs - 1 - lags observations of dy after the lags
        self._nobs = exog.shape[0]
        self._stat = float(amin(stats))
        self._cv_interpolate()

    def _cv_interpolate(self) -> None:
        """
        Linear interpolation for Zivot-Andrews p-values and critical values

        Notes
        -----
        The p-values are linearly interpolated from the quantiles of the
        simulated ZA test statistic distribution
        """
        table = za_critical_values[self._trend]
        y = table[:, 0]
        x = table[:, 1]
        # ZA cv table contains quantiles multiplied by 100
        self._pvalue = float(interp(self.stat, x, y)) / 100.0
        cv = [1.0, 5.0, 10.0]
        crit_value = interp(cv, y, x)
        self._critical_values = {
            "1%": crit_value[0],
            "5%": crit_value[1],
            "10%": crit_value[2],
        }


class VarianceRatio(UnitRootTest, metaclass=AbstractDocStringInheritor):
    """
    Variance Ratio test of a random walk.

    Parameters
    ----------
    y : array_like
        The data to test for a random walk.
    lags : int, optional
        The number of periods to use in the multi-period variance, which is
        the numerator of the test statistic.  Must be at least 2.
    trend : {"n", "c"}, optional
        "c" allows for a non-zero drift in the random walk, while "n" requires
        that the increments to y are mean 0. Not case sensitive.
    debiased : bool, optional
        Indicates whether to use a debiased version of the test. Only
        applicable if overlap is True.
    robust : bool, optional
        Indicates whether to use heteroskedasticity robust inference.
    overlap : bool, optional
        Indicates whether to use all overlapping blocks.  If
        False, the number of observations in y minus 1 must be an exact
        multiple of lags.  If this condition is not satisfied, some values at
        the end of y will be discarded, and are not included in nobs.

    Raises
    ------
    TypeError
        If `y` cannot be converted to numbers, `lags` is not an integer, `debiased`,
        `robust` or `overlap` is not a bool, or `trend` is not a str.
    ValueError
        If `y` is not 1-d or contains NaN or inf, `lags` is less than 2, or `trend`
        is not one of the options.
    InfeasibleTestException
        If `y` is constant or has too few observations for `lags`. At least
        `lags` + 1 observations are needed (`lags` + 2 if `debiased`), or
        2 * `lags` if `overlap` is False. This is also a ``ValueError``.

    Notes
    -----
    The null hypothesis of a VR is that the process is a random walk, possibly
    plus drift.  Rejection of the null with a positive test statistic
    indicates the presence of positive serial correlation in the time series.
    See [1]_ for details about variance ratio testing.

    References
    ----------
    .. [1] Campbell, John Y., Lo, Andrew W. and MacKinlay, A. Craig. (1997) The
       Econometrics of Financial Markets. Princeton, NJ: Princeton University
       Press.

    Examples
    --------
    >>> import numpy as np
    >>> from arch.data.sp500 import load
    >>> from arch.unitroot import VarianceRatio
    >>> data = load()["Adj Close"].loc["2010-01-01":"2018-12-31"]
    >>> data = np.log(data.resample("ME").last())  # End of month
    >>> vr = VarianceRatio(data, lags=12)
    >>> print(f"{vr.pvalue:0.4f}")
    0.1504
    """

    # The multi-period variance needs lags of at least 2
    _min_lags = 2

    def __init__(
        self,
        y: ArrayLike,
        lags: int = 2,
        trend: Literal["n", "c"] = "c",
        debiased: bool = True,
        robust: bool = True,
        overlap: bool = True,
    ) -> None:
        lags = check_int("lags", lags, lower=2)
        valid_trends = ("n", "c")
        super().__init__(y, lags, trend, valid_trends)
        self._test_name = "Variance-Ratio Test"
        self._null_hypothesis = "The process is a random walk."
        self._alternative_hypothesis = "The process is not a random walk."
        self._robust = check_bool("robust", robust)
        self._debiased = check_bool("debiased", debiased)
        self._overlap = check_bool("overlap", overlap)
        self._vr: float | None = None
        self._stat_variance: float | None = None
        quantiles = array([0.01, 0.05, 0.1, 0.9, 0.95, 0.99])
        for q, cv in zip(quantiles, norm.ppf(quantiles), strict=False):
            self._critical_values[str(int(100 * q)) + "%"] = cv
        self._validate()

    @property
    def vr(self) -> float:
        """
        The ratio of the long block lags-period variance to the 1-period variance.
        """
        self._compute_if_needed()
        assert self._vr is not None
        return self._vr

    @property
    def overlap(self) -> bool:
        """
        Indicator to use overlapping returns in the long-period variance estimator.
        """
        return self._overlap

    @property
    def robust(self) -> bool:
        """
        Indicator to use a heteroskedasticity robust variance estimator.
        """
        return self._robust

    @property
    def debiased(self) -> bool:
        """Indicator to use debiased variances in the ratio."""
        return self._debiased

    def _check_specification(self) -> None:
        # Non-overlapping blocks need two blocks of lags observations. Overlapping
        # blocks need lags + 1 observations, and one more if debiased.
        overlap, debiased = self._overlap, self._debiased

        def limit(nobs: int) -> int:
            return nobs // 2 if not overlap else nobs - 1 - int(debiased)

        self._check_nobs("variance ratio", limit)

    def _compute_statistic(self) -> None:
        overlap, debiased, robust = self._overlap, self._debiased, self._robust
        # The length of y, since _nobs is set below to the observations that are used
        y, q, trend = self._y, self._lags, self._trend
        assert q is not None
        nq = y.shape[0] - 1
        if not overlap:
            # Check length of y
            if nq % q != 0:
                extra = nq % q
                y = cast("Float64Array1D", y[:-extra])
                warnings.warn(
                    invalid_length_doc.format(var="y", block=q, drop=extra),
                    InvalidLengthWarning,
                    stacklevel=2,
                )

        nobs = y.shape[0]
        # The observations dropped from the end of y are not used
        self._nobs = nobs
        if trend == "n":
            mu = 0.0
        else:
            mu = (y[-1] - y[0]) / (nobs - 1)

        delta_y = diff(y)
        nq = delta_y.shape[0]
        centered_1 = delta_y - mu

        if not overlap:
            delta_y_q = y[q::q] - y[0:-q:q]
            self._summary_text = ["Computed with non-overlapping blocks"]
        else:
            delta_y_q = y[q:] - y[:-q]
            self._summary_text = ["Computed with overlapping blocks"]
        centered_q = delta_y_q - q * mu

        # Rescale increments by an exact power of 2 before forming squares and
        # fourth powers so scale-invariant ratios avoid overflow/underflow
        # without introducing rounding error at ordinary scales.
        largest = float(amax(abs(centered_1)))
        if np.isfinite(largest) and largest > 0.0:
            exponent = -int(np.frexp(largest)[1])
            centered_1 = np.ldexp(centered_1, exponent)
            centered_q = np.ldexp(centered_q, exponent)

        sigma2_1 = sum(centered_1**2.0) / nq
        if not overlap:
            sigma2_q = sum(centered_q**2.0) / nq
        else:
            sigma2_q = sum(centered_q**2.0) / (nq * q)

        if debiased and overlap:
            if trend == "n":
                # The drift is known to be 0, so no degree of freedom is used to
                # estimate it, and the sums of squares have expected values nq and
                # q(nq - q + 1) times the variance
                m = q * (nq - q + 1)
            else:
                # Lo and MacKinlay's corrections for the estimated drift
                sigma2_1 *= nq / (nq - 1)
                m = q * (nq - q + 1) * (1 - (q / nq))
            sigma2_q *= (nq * q) / m
            self._summary_text = ["Computed with overlapping blocks (de-biased)"]

        if robust:
            z2 = centered_1**2.0
            scale = sum(z2) ** 2.0
            # GH 286, CLM 2.4.43. Without overlap, a share 1 - k / q of the pairs of
            # increments k apart is in the same block, and each pair is used once
            power = 2.0 if overlap else 1.0
            theta = 0.0
            for k in range(1, q):
                delta = nq * z2[k:] @ z2[:-k] / scale
                theta += 4 * (1 - k / q) ** power * delta
            self._stat_variance = theta
        elif not overlap:
            self._stat_variance = 2.0 * (q - 1)
        else:
            # GH 286, CLM 2.4.39
            self._stat_variance = (2 * (2 * q - 1) * (q - 1)) / (3 * q)
        self._vr = sigma2_q / sigma2_1
        assert self._vr is not None

        self._stat = sqrt(nq) * (self._vr - 1) / sqrt(self._stat_variance)
        assert self._stat is not None
        abs_stat = float(abs(self._stat))
        self._pvalue = 2 * norm.sf(abs_stat)


def mackinnonp(
    stat: float,
    regression: Literal["c", "n", "ct", "ctt"] = "c",
    num_unit_roots: int = 1,
    dist_type: Literal["adf-t", "adf-z", "dfgls"] = "adf-t",
) -> float:
    """
    Return MacKinnon's approximate p-value for test stat.

    Parameters
    ----------
    stat : float
        "T-value" from an Augmented Dickey-Fuller or DFGLS regression. It can be
        inf or -inf, but not NaN.
    regression : {"c", "n", "ct", "ctt"}, optional
        This is the method of regression that was used.  Following MacKinnon's
        notation, this can be "c" for constant, "n" for no constant, "ct" for
        constant and trend, and "ctt" for constant, trend, and trend-squared. Not
        case sensitive.
    num_unit_roots : int, optional
        The number of series believed to be I(1), from 1 to 6.  For
        (Augmented) Dickey-Fuller N = 1. Values larger than 1 are only available
        when `dist_type` is "adf-t".
    dist_type : {"adf-t", "adf-z", "dfgls"}, optional
        The test type to use when computing p-values.  Not case sensitive.
        Options include

        - "adf-t" - ADF t-stat based test
        - "adf-z" - ADF z test
        - "dfgls" - GLS detrended Dickey Fuller

    Returns
    -------
    p-value : float
        The approximate asymptotic p-value of the statistic.

    Raises
    ------
    TypeError
        If `stat` is not a real number, `num_unit_roots` is not an integer or
        `regression` or `dist_type` is not a str.
    ValueError
        If `stat` is NaN, `num_unit_roots` is not between 1 and 6, `regression` or
        `dist_type` is not one of the options, or `num_unit_roots` is larger than 1
        when `dist_type` is not "adf-t".

    Notes
    -----
    The values for the ADF t-test with one unit root, the ADF z-test and the DFGLS
    test are fit to new simulations following the methodology of MacKinnon (1994),
    and are smooth and increasing functions of the statistic. The values for the ADF
    t-test with more than one unit root are from MacKinnon (1994).

    References
    ----------
    MacKinnon, J.G. 1994  "Approximate Asymptotic Distribution Functions for
        Unit-Root and Cointegration Tests." Journal of Business & Economics
        Statistics, 12.2, 167-76.
    """
    stat = cast("float", check_float("stat", stat, allow_inf=True))
    dist_type, regression, num_unit_roots = _check_critical_value_options(
        regression, num_unit_roots, dist_type, 6
    )
    return _mackinnonp(stat, regression, num_unit_roots, dist_type)


def _check_critical_value_options(
    regression: str, num_unit_roots: int, dist_type: str, max_unit_roots: int
) -> tuple[Literal["adf-t", "adf-z", "dfgls"], Literal["c", "n", "ct", "ctt"], int]:
    """
    Check the options that mackinnonp and mackinnoncrit share

    max_unit_roots is the largest num_unit_roots of the ADF-t tables, which is 1 if
    regression is "n" and the function is mackinnoncrit.
    """
    dist_type = cast(
        "Literal['adf-t', 'adf-z', 'dfgls']",
        check_option("dist_type", dist_type, ("adf-t", "adf-z", "dfgls")),
    )
    valid_regression = ("c", "ct") if dist_type == "dfgls" else ("c", "n", "ct", "ctt")
    regression = cast(
        "Literal['c', 'n', 'ct', 'ctt']",
        check_option("regression", regression, valid_regression),
    )
    if regression == "n" and max_unit_roots > 6:
        max_unit_roots = 1  # The critical values for "n" are only available for 1
    num_unit_roots = cast(
        "int",
        check_int("num_unit_roots", num_unit_roots, lower=1, upper=max_unit_roots),
    )
    if num_unit_roots > 1 and dist_type != "adf-t":
        raise ValueError(
            f"num_unit_roots must be 1 for dist_type={dist_type!r}, since values for "
            f"more than one unit root are only available for 'adf-t'; got "
            f"{num_unit_roots} (int)"
        )
    return dist_type, regression, num_unit_roots


def _mackinnonp(
    stat: float,
    regression: Literal["c", "n", "ct", "ctt"],
    num_unit_roots: int,
    dist_type: Literal["adf-t", "adf-z", "dfgls"],
) -> float:
    """
    The p-value of mackinnonp for arguments that have been checked.

    A NaN statistic gives a NaN p-value here, which is how the tests report a
    statistic that could not be computed.
    """
    if dist_type == "adf-t" and num_unit_roots == 1:
        maxstat = adf_t_max[regression]
        minstat = adf_t_min[regression]
        starstat = adf_t_star[regression]
        small_p = adf_t_small_p[regression]
        large_p = adf_t_large_p[regression]
    elif dist_type == "adf-t":
        maxstat = tau_max[regression][num_unit_roots - 1]
        minstat = tau_min[regression][num_unit_roots - 1]
        starstat = tau_star[regression][num_unit_roots - 1]
        small_p = tau_small_p[regression][num_unit_roots - 1]
        large_p = tau_large_p[regression][num_unit_roots - 1]
    elif dist_type == "adf-z":
        maxstat = adf_z_max[regression]
        minstat = adf_z_min[regression]
        starstat = adf_z_star[regression]
        small_p = adf_z_small_p[regression]
        large_p = adf_z_large_p[regression]
    else:  # dist_type == "dfgls"
        maxstat = dfgls_tau_max[regression]
        minstat = dfgls_tau_min[regression]
        starstat = dfgls_tau_star[regression]
        small_p = dfgls_small_p[regression]
        large_p = dfgls_large_p[regression]

    # The bounds of some tables are infinite, and so -inf and inf would reach the
    # polynomials, which are nan there
    if stat > maxstat or stat == inf:
        return 1.0
    elif stat < minstat or stat == -inf:
        return 0.0
    if stat <= starstat:
        poly_coef = small_p
        if dist_type == "adf-z":
            stat = float(log(abs(stat)))  # Transform stat for small p ADF-z
    else:
        poly_coef = large_p
    # The polynomial overflows to -inf or inf for a very large statistic when a
    # bound is infinite, and the p-value is then 0 or 1
    with np.errstate(over="ignore"):
        return float(norm.cdf(polyval(poly_coef[::-1], stat)))


def mackinnoncrit(
    num_unit_roots: int = 1,
    regression: Literal["c", "n", "ct", "ctt"] = "c",
    nobs: float = inf,
    dist_type: Literal["adf-t", "adf-z", "dfgls"] = "adf-t",
) -> Float64Array:
    """
    Return the critical values for cointegrating and the ADF test.

    The critical values are from response surface regressions that follow the
    methodology of MacKinnon (2010), and depend on the number of observations.

    Parameters
    ----------
    num_unit_roots : int, optional
        The number of series of I(1) series for which the null of
        non-cointegration is being tested, from 1 to 12.  For the ADF test,
        N = 1. Values larger than 1 are only available when `dist_type` is
        "adf-t" and `regression` is not "n".
    regression : {"c", "ct", "ctt", "n"}, optional
        Following MacKinnon (1996), these stand for the type of regression run.
        "c" for constant and no trend, "ct" for constant with a linear trend,
        "ctt" for constant with a linear and quadratic trend, and "n" for
        no constant. Not case sensitive.
    nobs : int or float, optional
        This is the sample size, the number of observations in the regression of
        the test, which must be positive.  If the sample size is numpy.inf, then
        the asymptotic critical values are returned.
    dist_type : {"adf-t", "adf-z", "dfgls"}, optional
        Type of test statistic. Not case sensitive.

    Returns
    -------
    crit_vals : ndarray
        Three critical values corresponding to 1%, 5% and 10% cut-offs.

    Raises
    ------
    TypeError
        If `num_unit_roots` is not an integer, `nobs` is not a real number or
        `regression` or `dist_type` is not a str.
    ValueError
        If `num_unit_roots` is not between 1 and 12 (1 if `regression` is "n"),
        `nobs` is not positive or is NaN, `regression` or `dist_type` is not one of
        the options, or `num_unit_roots` is larger than 1 when `dist_type` is not
        "adf-t".

    Notes
    -----
    The values for the ADF t-test with one unit root and for the ADF z-test are fit
    to the same simulations as the p-values of mackinnonp, and the p-values of the
    asymptotic critical values are 1%, 5% and 10%. The values for the DFGLS test
    are also fit to new simulations. The values for the ADF t-test with more than
    one unit root are from MacKinnon (2010).

    References
    ----------
    MacKinnon, J.G. 1994  "Approximate Asymptotic Distribution Functions for
        Unit-Root and Cointegration Tests." Journal of Business & Economics
        Statistics, 12.2, 167-76.
    MacKinnon, J.G. 2010.  "Critical Values for Cointegration Tests."
        Queen's University, Dept of Economics Working Papers 1227.
        https://ideas.repec.org/p/qed/wpaper/1227.html
    """
    lower_dist_type, regression, num_unit_roots = _check_critical_value_options(
        regression, num_unit_roots, dist_type, 12
    )
    nobs = cast(
        "float", check_float("nobs", nobs, lower=0, inclusive="right", allow_inf=True)
    )

    if lower_dist_type == "adf-t" and num_unit_roots == 1:
        poly_coef = array(adf_t_cv_approx[regression]).T
        asymptotic_cv = array(adf_t_cv_approx[regression])[:, 0]
    elif lower_dist_type == "adf-t":
        asymptotic_cv = tau_2010[regression][num_unit_roots - 1, :, 0]
        poly_coef = tau_2010[regression][num_unit_roots - 1, :, :].T
    elif lower_dist_type == "adf-z":
        poly_coef = array(adf_z_cv_approx[regression]).T
        asymptotic_cv = array(adf_z_cv_approx[regression])[:, 0]
    else:  # lower_dist_type == "dfgls"
        poly_coef = dfgls_cv_approx[regression].T
        asymptotic_cv = dfgls_cv_approx[regression][:, 0]

    if nobs == inf:
        # Copy so that changing the result does not change the table
        return asymptotic_cv.copy()
    else:
        # Flip so that highest power to lowest power
        return polyval(poly_coef[::-1], 1.0 / nobs).astype(float)


def kpss_crit(
    stat: float, trend: Literal["c", "ct"] = "c"
) -> tuple[float, Float64Array]:
    """
    Linear interpolation for KPSS p-values and critical values.

    Parameters
    ----------
    stat : float
        The KPSS test statistic, which is not negative. It can be inf.
    trend : {"c", "ct"}, optional
        The trend used when computing the KPSS statistic. Not case sensitive.

    Returns
    -------
    pvalue : float
        The interpolated p-value.
    crit_val : ndarray
        Three element array containing the 1%, 5% and 10% critical values,
        in order.

    Raises
    ------
    TypeError
        If `stat` is not a real number or `trend` is not a str.
    ValueError
        If `stat` is negative or NaN, or `trend` is not one of the options.

    Notes
    -----
    The p-values are linear interpolated from the quantiles of the simulated
    KPSS test statistic distribution using 100,000,000 replications and 2000
    data points.
    """
    stat = cast("float", check_float("stat", stat, lower=0, allow_inf=True))
    trend = cast("Literal['c', 'ct']", check_option("trend", trend, ("c", "ct")))
    return _kpss_crit(stat, trend)


def _kpss_crit(stat: float, trend: Literal["c", "ct"]) -> tuple[float, Float64Array]:
    """
    The p-value and critical values of kpss_crit for arguments that have been checked.

    A NaN statistic gives a NaN p-value here, which is how the test reports a
    statistic that could not be computed.
    """
    table = kpss_critical_values[trend]
    y = table[:, 0]
    x = table[:, 1]
    # kpss.py contains quantiles multiplied by 100
    pvalue = float(interp(stat, x, y)) / 100.0
    cv = [1.0, 5.0, 10.0]
    crit_value = interp(cv, y[::-1], x[::-1])

    return pvalue, crit_value


def auto_bandwidth(
    y: Sequence[float | int] | ArrayLike1D,
    kernel: Literal[
        "ba", "bartlett", "nw", "pa", "parzen", "gallant", "qs", "andrews"
    ] = "ba",
) -> float:
    """
    Automatic bandwidth selection of Andrews (1991) and Newey & West (1994).

    Parameters
    ----------
    y : array_like
        Data on which to apply the bandwidth selection.
    kernel : {"ba", "pa", "qs"}, optional
        The kernel function to use for selecting the bandwidth. Not case sensitive.

        - "ba", "bartlett", "nw": Bartlett kernel
        - "pa", "parzen", "gallant": Parzen kernel
        - "qs", "andrews":  Quadratic Spectral kernel

    Returns
    -------
    float
        The estimated optimal bandwidth.

    Raises
    ------
    TypeError
        If `y` cannot be converted to numbers or `kernel` is not a str.
    ValueError
        If `y` is not 1-d, has fewer than 2 observations or contains NaN or inf,
        `kernel` is not one of the options, or the zero-frequency variance
        estimate is zero (for example when `y` is all zeros).
    """
    y_arr = to_array_1d(check_array("y", y, ndim=1, min_length=2))

    kernel = check_option(
        "kernel",
        kernel,
        {
            "ba": "ba",
            "bartlett": "ba",
            "nw": "ba",
            "pa": "pa",
            "parzen": "pa",
            "gallant": "pa",
            "qs": "qs",
            "andrews": "qs",
        },
    )
    largest = float(np.max(np.abs(y_arr)))
    if largest == 0.0:
        raise ValueError(
            "auto_bandwidth cannot estimate the bandwidth because y is all zeros"
        )
    # Scaling by a power of 2 is exact so normal-scale inputs keep identical ratios,
    # while very large or very small scales avoid overflow or underflow when squared.
    y_arr = np.ldexp(y_arr, -int(np.frexp(largest)[1]))

    n_power = {"ba": 2 / 9, "pa": 4 / 25, "qs": 2 / 25}[kernel]

    n = int(4 * ((len(y_arr) / 100) ** n_power))
    sig = [float(y_arr[i:] @ y_arr[: len(y_arr) - i]) for i in range(n + 1)]

    sigma_m1 = sig[1 : len(sig)]  # sigma without the 1st element
    s0 = sig[0] + 2 * sum(sigma_m1)
    if s0 == 0.0:
        raise ValueError(
            "auto_bandwidth cannot estimate the bandwidth because the "
            "long-run variance denominator is zero"
        )

    if kernel == "ba":
        s1 = 0.0
        for j in range(len(sigma_m1)):
            s1 += (j + 1) * sigma_m1[j]
        s1 *= 2
        q = 1
        t_power = 1 / (2 * q + 1)
        gamma = 1.1447 * (((s1 / s0) ** 2) ** t_power)
    else:
        s2 = 0.0
        for j in range(len(sigma_m1)):
            s2 += ((j + 1) ** 2) * sigma_m1[j]
        s2 *= 2
        q = 2
        t_power = 1 / (2 * q + 1)
        if kernel == "pa":
            gamma = 2.6614 * (((s2 / s0) ** 2) ** t_power)
        else:  # kernel == "qs":
            gamma = 1.3221 * (((s2 / s0) ** 2) ** t_power)

    bandwidth = gamma * power(len(y_arr), t_power)

    return bandwidth
