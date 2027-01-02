"""
Backtests of Value-at-Risk (VaR) forecasts.

The tests compare a series of VaR forecasts with the returns that were realized.
VaR is reported as a positive loss, and an observation is an exception if the loss
exceeds the VaR, ``-returns > var``. VaR is named by its confidence level, and ``p``
is always the probability of an exception, the size of the tail: ``p=0.05`` for a
95% VaR and ``p=0.01`` for a 99% VaR.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from arch._typing import ArrayLike1D, BoolArray, Float64Array1D
from arch.utility._validation import (
    _describe,
    _fail,
    check_array,
    check_bool,
    check_float,
    check_int,
    check_option,
)
from arch.utility.testing import WaldTestStatistic

__all__ = [
    "MaxUndetectableUnderstatementResult",
    "TrafficLightResult",
    "christoffersen_conditional_coverage",
    "christoffersen_independence",
    "kupiec_pof",
    "max_undetectable_understatement",
    "traffic_light",
    "var_exceptions",
]

# The tests that max_undetectable_understatement can select among, and the order in
# which failed and binding tests are reported
_UNDERSTATEMENT_TESTS = (
    "kupiec_pof",
    "christoffersen_independence",
    "christoffersen_conditional_coverage",
    "traffic_light",
)

# The cumulative probabilities that begin the yellow and the red zone (BCBS, 1996)
_YELLOW_PROBABILITY = 0.95
_RED_PROBABILITY = 0.9999


def _aligned(
    returns: ArrayLike1D | list[float],
    var: ArrayLike1D | list[float],
) -> tuple[Float64Array1D, Float64Array1D, pd.Index | None]:
    """
    Validate returns and var, and align them (on the index if both are Series).

    The index is that of the observations used, which is the index of returns if it
    is a pandas object, or of var if only var is, and None for arrays.
    """
    ret = check_array("returns", returns, ndim=1, min_length=1)
    var_arr = check_array("var", var, ndim=1, min_length=1)
    index: pd.Index | None = None
    if isinstance(returns, (pd.Series, pd.DataFrame)):
        index = returns.index
    elif isinstance(var, (pd.Series, pd.DataFrame)):
        index = var.index
    if isinstance(returns, pd.Series) and isinstance(var, pd.Series):
        if not returns.index.equals(var.index):
            if not (returns.index.is_unique and var.index.is_unique):
                raise ValueError(
                    "returns and var must have an index without duplicates to be "
                    "aligned on the index when the indices differ; got a duplicated "
                    f"index ({type(returns).__name__})"
                )
            # Keep the order of returns, which is the order of time
            pos = np.sort(
                returns.index.get_indexer(var.index.intersection(returns.index))
            )
            ret = ret[pos]
            var_arr = var_arr[var.index.get_indexer(returns.index[pos])]
            index = returns.index[pos]
    elif ret.shape[0] != var_arr.shape[0]:
        raise ValueError(
            f"var must be an array with the same length as returns ({ret.shape[0]}) "
            f"or aligned with returns on the index; got length {var_arr.shape[0]} "
            f"({type(var).__name__})"
        )
    return ret, var_arr, index


def _exceptions(
    returns: ArrayLike1D | list[float],
    var: ArrayLike1D | list[float],
    min_obs: int,
) -> tuple[BoolArray, pd.Index | None]:
    ret, var_arr, index = _aligned(returns, var)
    nobs = ret.shape[0]
    if nobs < min_obs:
        raise ValueError(
            f"returns must be aligned with var on at least {min_obs} observation"
            f"{'' if min_obs == 1 else 's'}; got {nobs} (int)"
        )
    return -ret > var_arr, index


def _lr_pof(exceptions: int, nobs: int, p: float) -> float:
    """
    Kupiec proportion-of-failures statistic.

    ``2 * [x log(x / (T p)) + (T - x) log((T - x) / (T (1 - p)))]`` where
    ``xlogy`` gives 0 log 0 = 0, so that no exceptions and all exceptions are
    handled by the limit of the likelihood.
    """
    failures = float(exceptions)
    successes = float(nobs - exceptions)
    total = float(nobs)
    stat = 2.0 * (
        xlogy(failures, failures / (total * p))
        + xlogy(successes, successes / (total * (1.0 - p)))
    )
    return max(float(stat), 0.0)


def _lr_independence(exceptions: BoolArray) -> float:
    """Christoffersen (1998) first-order Markov independence statistic."""
    previous = exceptions[:-1]
    current = exceptions[1:]
    n11 = float(np.sum(previous & current))
    n10 = float(np.sum(previous & ~current))
    n01 = float(np.sum(~previous & current))
    n00 = float(np.sum(~previous & ~current))
    from_clear = n00 + n01
    from_exception = n10 + n11
    pooled = (n01 + n11) / (from_clear + from_exception)
    # A conditional probability is only used when the state was visited, and then its
    # counts are multiplied by 0 otherwise, which xlogy treats as 0 log 0 = 0.
    pi01 = n01 / from_clear if from_clear > 0.0 else 0.0
    pi11 = n11 / from_exception if from_exception > 0.0 else 0.0
    markov = (
        xlogy(n00, 1.0 - pi01)
        + xlogy(n01, pi01)
        + xlogy(n10, 1.0 - pi11)
        + xlogy(n11, pi11)
    )
    iid = xlogy(n00 + n10, 1.0 - pooled) + xlogy(n01 + n11, pooled)
    return max(float(2.0 * (markov - iid)), 0.0)


def var_exceptions(
    returns: ArrayLike1D | list[float],
    var: ArrayLike1D | list[float],
) -> BoolArray | pd.Series:
    r"""
    Identify the exceptions of a VaR forecast.

    Parameters
    ----------
    returns : array_like
        Realized returns, a 1-d array of finite numbers.
    var : array_like
        VaR forecasts, a 1-d array of finite numbers. VaR is a positive loss,
        so that a VaR of 2.5 forecasts that the return is below -2.5 with the
        probability that the VaR is designed for. If both ``returns`` and ``var``
        are Series, they are aligned on the index and the observations that are
        in both are used, in the order of ``returns``. Otherwise, they must have
        the same length and are matched by position.

    Returns
    -------
    {ndarray, Series}
        A bool array that is True where the return is an exception, that is
        where the loss exceeds the VaR, ``-returns > var``. It is a Series named
        ``"exception"`` if ``returns`` or ``var`` is a pandas object, with the
        index of the observations that are used: the index of ``returns`` if it
        is a pandas object, and otherwise the index of ``var``.

    Raises
    ------
    TypeError
        If ``returns`` or ``var`` cannot be converted to numbers.
    ValueError
        If ``returns`` or ``var`` is not a 1-d array of finite numbers (NaN and
        inf raise), has no observations, has an index with duplicates that
        differs from the index of the other Series, or does not have the same
        length as the other input.

    Notes
    -----
    The sign convention is the same for all the functions of this module. VaR is
    reported as a positive loss, so that a 99% VaR of 2.5 is the loss that is
    exceeded with probability ``p=0.01``, and an observation is an exception if
    :math:`-r_t > \mathrm{VaR}_t`. A quantile of the distribution of returns,
    which is negative for the lower tail, must be negated first. A loss that
    equals the VaR is not an exception.

    Only two Series are aligned on the index. A DataFrame, an array, or a Series
    used with an array, is matched by position, so the VaR forecast for the
    return in position :math:`t` must be in position :math:`t`. The forecasts
    of :meth:`~arch.univariate.base.ARCHModelResult.forecast` are indexed by the
    date of the forecast origin by default, so that the one-step forecast for
    day :math:`t` has the label of day :math:`t-1`. Use
    ``forecast(..., align="target")``, or shift the VaR forward by one
    observation, so that each VaR has the label of the return that it is a
    forecast of.
    """
    exceptions, index = _exceptions(returns, var, 1)
    if index is None:
        return exceptions
    return pd.Series(exceptions, index=index, name="exception")


def kupiec_pof(
    returns: ArrayLike1D | list[float],
    var: ArrayLike1D | list[float],
    p: float = 0.05,
) -> WaldTestStatistic:
    r"""
    Kupiec proportion-of-failures test of the coverage of VaR.

    Parameters
    ----------
    returns : array_like
        Realized returns, a 1-d array of finite numbers.
    var : array_like
        VaR forecasts as positive losses, a 1-d array of finite numbers. See
        `var_exceptions` for the sign convention and for how the inputs are
        aligned.
    p : float, optional
        The probability of an exception that the VaR is designed for, which is
        the size of the tail, in the interval (0, 0.5]. It is 0.05 for a 95% VaR
        and 0.01 for a 99% VaR. The default is 0.05, a 95% VaR.

    Returns
    -------
    arch.utility.testing.WaldTestStatistic
        The likelihood-ratio statistic, which is asymptotically
        :math:`\chi^2_1` under the null that the probability of an exception is
        ``p``, with its p-value.

    Raises
    ------
    TypeError
        If ``returns`` or ``var`` cannot be converted to numbers, or ``p`` is
        not a real number.
    ValueError
        If ``returns`` or ``var`` is not valid, as in `var_exceptions`, or ``p``
        is not in (0, 0.5].

    See Also
    --------
    christoffersen_independence : Test of the independence of the exceptions.
    christoffersen_conditional_coverage : Joint test of coverage and independence.
    traffic_light : The Basel zone of the number of exceptions.

    Notes
    -----
    With :math:`x` exceptions in :math:`T` observations and
    :math:`\hat{\pi}=x/T`, the statistic of Kupiec (1995) [1]_ is

    .. math::

        LR_{uc} = -2\ln\left[\frac{(1-p)^{T-x}p^x}
                  {(1-\hat{\pi})^{T-x}\hat{\pi}^x}\right].

    The test is two-sided, so too few exceptions reject as well as too many.
    The terms :math:`0\ln 0` of a series with no exception, or only exceptions,
    are 0, which is the limit of the likelihood, so that the statistic is
    :math:`-2T\ln(1-p)` and :math:`-2T\ln p`.

    References
    ----------
    .. [1] Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk
       measurement models. The Journal of Derivatives, 3(2), 73-84.
    """
    p = check_float("p", p, lower=0.0, upper=0.5, inclusive="right")
    exceptions, _ = _exceptions(returns, var, 1)
    stat = _lr_pof(int(exceptions.sum()), exceptions.shape[0], p)
    return WaldTestStatistic(
        stat,
        df=1,
        null=f"The probability of an exception is {p:g}.",
        alternative=f"The probability of an exception is not {p:g}.",
        name="Kupiec Proportion of Failures Test",
    )


def christoffersen_independence(
    returns: ArrayLike1D | list[float],
    var: ArrayLike1D | list[float],
) -> WaldTestStatistic:
    r"""
    Christoffersen test of the independence of the exceptions of VaR.

    Parameters
    ----------
    returns : array_like
        Realized returns, a 1-d array of finite numbers with at least 2
        observations.
    var : array_like
        VaR forecasts as positive losses, a 1-d array of finite numbers. See
        `var_exceptions` for the sign convention and for how the inputs are
        aligned.

    Returns
    -------
    arch.utility.testing.WaldTestStatistic
        The likelihood-ratio statistic, which is asymptotically
        :math:`\chi^2_1` under the null that exceptions are independent, with its
        p-value.

    Raises
    ------
    TypeError
        If ``returns`` or ``var`` cannot be converted to numbers.
    ValueError
        If ``returns`` or ``var`` is not valid, as in `var_exceptions`, or there
        are fewer than 2 observations.

    See Also
    --------
    kupiec_pof : Test of the proportion of exceptions.
    christoffersen_conditional_coverage : Joint test of coverage and independence.

    Notes
    -----
    The null is that the probability of an exception does not depend on whether
    the previous day was an exception, against a first-order Markov chain. With
    :math:`n_{ij}` the number of days in state :math:`j` that follow a day in
    state :math:`i` (1 is an exception), :math:`\hat{\pi}_{i}=n_{i1}/(n_{i0}+n_{i1})`
    and :math:`\hat{\pi}=(n_{01}+n_{11})/\sum n_{ij}`, the statistic of
    Christoffersen (1998) [1]_ is

    .. math::

        LR_{ind} = -2\ln\left[\frac{(1-\hat{\pi})^{n_{00}+n_{10}}
                   \hat{\pi}^{n_{01}+n_{11}}}
                   {(1-\hat{\pi}_0)^{n_{00}}\hat{\pi}_0^{n_{01}}
                   (1-\hat{\pi}_1)^{n_{10}}\hat{\pi}_1^{n_{11}}}\right].

    The first observation is conditioned on, so the :math:`T-1` transitions are
    used. A term :math:`0\ln 0` is 0. If no day follows a state, for example when
    there is no exception before the last day, :math:`\hat{\pi}_i` is not defined
    and does not enter the statistic. The statistic is 0 for a series with no
    exceptions or only exceptions. A probability that is 0, because no exception
    follows an exception (:math:`n_{11}=0`), is evaluated at the limit.

    References
    ----------
    .. [1] Christoffersen, P. F. (1998). Evaluating interval forecasts.
       International Economic Review, 39(4), 841-862.
    """
    exceptions, _ = _exceptions(returns, var, 2)
    return WaldTestStatistic(
        _lr_independence(exceptions),
        df=1,
        null="Exceptions are independent over time.",
        alternative="Exceptions follow a first-order Markov chain.",
        name="Christoffersen Independence Test",
    )


def christoffersen_conditional_coverage(
    returns: ArrayLike1D | list[float],
    var: ArrayLike1D | list[float],
    p: float = 0.05,
) -> WaldTestStatistic:
    r"""
    Christoffersen test of the conditional coverage of VaR.

    Parameters
    ----------
    returns : array_like
        Realized returns, a 1-d array of finite numbers with at least 2
        observations.
    var : array_like
        VaR forecasts as positive losses, a 1-d array of finite numbers. See
        `var_exceptions` for the sign convention and for how the inputs are
        aligned.
    p : float, optional
        The probability of an exception that the VaR is designed for, which is
        the size of the tail, in the interval (0, 0.5]. It is 0.05 for a 95% VaR
        and 0.01 for a 99% VaR. The default is 0.05, a 95% VaR.

    Returns
    -------
    arch.utility.testing.WaldTestStatistic
        The likelihood-ratio statistic, which is asymptotically
        :math:`\chi^2_2` under the null that exceptions are independent and have
        probability ``p``, with its p-value.

    Raises
    ------
    TypeError
        If ``returns`` or ``var`` cannot be converted to numbers, or ``p`` is
        not a real number.
    ValueError
        If ``returns`` or ``var`` is not valid, as in `var_exceptions`, there
        are fewer than 2 observations, or ``p`` is not in (0, 0.5].

    See Also
    --------
    kupiec_pof : Test of the proportion of exceptions.
    christoffersen_independence : Test of the independence of the exceptions.

    Notes
    -----
    The statistic of Christoffersen (1998) [1]_ is the sum of the Kupiec statistic,
    computed with all the observations, and the independence statistic,
    :math:`LR_{cc}=LR_{uc}+LR_{ind}`. See `kupiec_pof` and
    `christoffersen_independence` for the statistics and for the handling of
    series with no exceptions or with only exceptions.

    References
    ----------
    .. [1] Christoffersen, P. F. (1998). Evaluating interval forecasts.
       International Economic Review, 39(4), 841-862.
    """
    p = check_float("p", p, lower=0.0, upper=0.5, inclusive="right")
    exceptions, _ = _exceptions(returns, var, 2)
    stat = _lr_pof(int(exceptions.sum()), exceptions.shape[0], p)
    stat += _lr_independence(exceptions)
    return WaldTestStatistic(
        stat,
        df=2,
        null=f"Exceptions are independent and have probability {p:g}.",
        alternative=(
            f"The probability of an exception is not {p:g}, or exceptions follow "
            "a first-order Markov chain."
        ),
        name="Christoffersen Conditional Coverage Test",
    )


@dataclass(frozen=True)
class TrafficLightResult:  # numpydoc ignore=PR02
    """
    Result of the Basel traffic light backtest of VaR.

    Parameters
    ----------
    zone : {"green", "yellow", "red"}
        The Basel zone of the number of exceptions.
    exceptions : int
        The number of exceptions in the window.
    probability : float
        The cumulative binomial probability of ``exceptions`` or fewer exceptions
        if the probability of an exception is ``p``.
    type1_error : float
        The binomial probability of ``exceptions`` or more exceptions if the
        probability of an exception is ``p``. It is the probability of rejecting
        an accurate model if a model with this number of exceptions is rejected,
        the type 1 error of Table 1 of the Basel framework.
    nobs : int
        The number of observations in the window.
    p : float
        The probability of an exception that the VaR is designed for, 0.01 for a
        99% VaR.

    Attributes
    ----------
    zone : {"green", "yellow", "red"}
        The Basel zone of the number of exceptions.
    exceptions : int
        The number of exceptions in the window.
    probability : float
        The cumulative binomial probability of ``exceptions`` or fewer exceptions
        if the probability of an exception is ``p``.
    type1_error : float
        The binomial probability of ``exceptions`` or more exceptions if the
        probability of an exception is ``p``. It is the probability of rejecting
        an accurate model if a model with this number of exceptions is rejected,
        the type 1 error of Table 1 of the Basel framework.
    nobs : int
        The number of observations in the window.
    p : float
        The probability of an exception that the VaR is designed for, 0.01 for a
        99% VaR.

    Notes
    -----
    The result is created by ``traffic_light``. The arguments of the
    constructor are not validated.
    """

    zone: str
    exceptions: int
    probability: float
    type1_error: float
    nobs: int
    p: float


def traffic_light(
    returns: ArrayLike1D | list[float],
    var: ArrayLike1D | list[float],
    p: float = 0.01,
    window: int = 250,
) -> TrafficLightResult:
    r"""
    Basel traffic light zone of the exceptions of VaR.

    Parameters
    ----------
    returns : array_like
        Realized returns, a 1-d array of finite numbers with at least ``window``
        observations.
    var : array_like
        VaR forecasts as positive losses, a 1-d array of finite numbers. See
        `var_exceptions` for the sign convention and for how the inputs are
        aligned.
    p : float, optional
        The probability of an exception that the VaR is designed for, which is
        the size of the tail, in the interval (0, 0.5]. It is 0.05 for a 95% VaR
        and 0.01 for a 99% VaR. The default is 0.01, the 99% VaR of the Basel
        framework.
    window : int, optional
        The number of the most recent observations that are counted. It must be
        positive and no larger than the number of observations. The default is
        250, about one year of daily data.

    Returns
    -------
    TrafficLightResult
        The zone, the number of exceptions in the window, the cumulative binomial
        probability of that number of exceptions or fewer, the probability of that
        number or more (the type 1 error), the number of observations in the window
        and ``p``.

    Raises
    ------
    TypeError
        If ``returns`` or ``var`` cannot be converted to numbers, ``p`` is not a
        real number or ``window`` is not an integer.
    ValueError
        If ``returns`` or ``var`` is not valid, as in `var_exceptions`, ``p`` is
        not in (0, 0.5], ``window`` is not positive, or there are fewer than
        ``window`` observations.

    See Also
    --------
    kupiec_pof : Test of the proportion of exceptions.

    Notes
    -----
    The framework of the Basel Committee on Banking Supervision (1996) [1]_ counts the
    exceptions in the last 250 days. If the probability of an exception is ``p``,
    the number of exceptions has a binomial distribution, and the cumulative
    probability :math:`P(X\leq x)` of the observed number :math:`x` sets the zone.
    The zone is green if the probability is below 95%, yellow if it is at least 95%
    and below 99.99%, and red if it is at least 99.99%, since the framework says
    that the yellow and the red zone begin where the probability equals or exceeds
    95% and 99.99%. For 250 observations and ``p=0.01``, green is 0 to 4
    exceptions, yellow is 5 to 9 and red is 10 or more, which are the boundaries of
    Table 2 of the framework. The framework deduces the boundaries for other sample
    sizes from the binomial distribution in the same way, as this function does.

    ``type1_error`` is :math:`P(X\geq x)`, the probability that an accurate model
    has :math:`x` or more exceptions. The two probabilities add up to more than 1
    by the probability of exactly :math:`x` exceptions.

    A series with no exception is always green. Its cumulative probability is the
    probability of the smallest number of exceptions, which is above 95% when
    ``window * p`` is small, but no exception is never a sign of understated risk.

    A series with fewer than ``window`` observations raises an error rather than
    being tested with the observations that there are, because the zones of the
    framework are defined for a sample of the specified size. Set ``window`` to
    the number of observations to test a shorter series.

    References
    ----------
    .. [1] Basel Committee on Banking Supervision (1996). Supervisory framework
       for the use of "backtesting" in conjunction with the internal models
       approach to market risk capital requirements.
    """
    p = check_float("p", p, lower=0.0, upper=0.5, inclusive="right")
    window = check_int("window", window, lower=1)
    exceptions, _ = _exceptions(returns, var, 1)
    nobs = exceptions.shape[0]
    if window > nobs:
        raise ValueError(
            f"window must be an integer no larger than the number of aligned "
            f"observations ({nobs}); got {window} (int)"
        )
    count = int(exceptions[-window:].sum())
    probability = float(stats.binom.cdf(count, window, p))
    type1_error = float(stats.binom.sf(count - 1, window, p))
    if count == 0 or probability < _YELLOW_PROBABILITY:
        zone = "green"
    elif probability < _RED_PROBABILITY:
        zone = "yellow"
    else:
        zone = "red"
    return TrafficLightResult(
        zone=zone,
        exceptions=count,
        probability=probability,
        type1_error=type1_error,
        nobs=window,
        p=p,
    )


@dataclass(frozen=True)
class MaxUndetectableUnderstatementResult:  # numpydoc ignore=PR02
    """
    Result of the maximum undetectable understatement backtest of VaR.

    Parameters
    ----------
    understatement : float
        The largest fraction by which ``var`` could have been scaled down such
        that it, and every smaller scaling down, passes every selected test.
        A value of 0.05 is a VaR that is 5% lower. It is 1 if no scaling down is
        rejected, and NaN if the reported VaR already fails a selected test.
    exceptions : int
        The number of exceptions of the reported VaR.
    extra_exceptions : int
        The number of additional exceptions produced by scaling ``var`` down by
        ``understatement``, beyond ``exceptions``. 0 if the reported VaR does
        not pass.
    binding : tuple of str
        The selected tests that reject a VaR scaled down by just beyond
        ``understatement``. Empty if ``var`` can be scaled to 0 without being
        rejected, and empty if the reported VaR does not pass, since no limit
        is computed.
    passes : bool
        Whether the reported VaR passes every selected test.
    failed : tuple of str
        The selected tests that reject the reported VaR. Empty if ``passes``.
    nobs : int
        The number of observations used.
    p : float
        The probability of an exception that the VaR is designed for.

    Attributes
    ----------
    understatement : float
        The largest fraction by which ``var`` could have been scaled down such
        that it, and every smaller scaling down, passes every selected test.
        A value of 0.05 is a VaR that is 5% lower. It is 1 if no scaling down is
        rejected, and NaN if the reported VaR already fails a selected test.
    exceptions : int
        The number of exceptions of the reported VaR.
    extra_exceptions : int
        The number of additional exceptions produced by scaling ``var`` down by
        ``understatement``, beyond ``exceptions``. 0 if the reported VaR does
        not pass.
    binding : tuple of str
        The selected tests that reject a VaR scaled down by just beyond
        ``understatement``. Empty if ``var`` can be scaled to 0 without being
        rejected, and empty if the reported VaR does not pass, since no limit
        is computed.
    passes : bool
        Whether the reported VaR passes every selected test.
    failed : tuple of str
        The selected tests that reject the reported VaR. Empty if ``passes``.
    nobs : int
        The number of observations used.
    p : float
        The probability of an exception that the VaR is designed for.

    Notes
    -----
    The result is created by ``max_undetectable_understatement``. The arguments of the
    constructor are not validated.
    """

    understatement: float
    exceptions: int
    extra_exceptions: int
    binding: tuple[str, ...]
    passes: bool
    failed: tuple[str, ...]
    nobs: int
    p: float


def max_undetectable_understatement(
    returns: ArrayLike1D | list[float],
    var: ArrayLike1D | list[float],
    p: float = 0.05,
    size: float = 0.05,
    tests: Sequence[str] = _UNDERSTATEMENT_TESTS,
    ignore_too_few: bool = True,
    window: int = 250,
) -> MaxUndetectableUnderstatementResult:
    r"""
    Maximum undetectable understatement of a VaR series.

    A passing backtest only says that a VaR was not rejected. It does not say
    how close it was. This function finds the largest fraction by which the
    whole VaR series could have been scaled down, with the same returns, such
    that it and every smaller scaling down are not rejected by the selected
    tests.

    Parameters
    ----------
    returns : array_like
        Realized returns, a 1-d array of finite numbers.
    var : array_like
        VaR forecasts as positive losses, a 1-d array of finite, strictly
        positive numbers. See `var_exceptions` for the sign convention and for
        how the inputs are aligned.
    p : float, optional
        The probability of an exception that the VaR is designed for, which is
        the size of the tail, in the interval (0, 0.5]. It is 0.05 for a 95%
        VaR and 0.01 for a 99% VaR. The default is 0.05, a 95% VaR. It is also
        used by `traffic_light`, whose own default is 0.01.
    size : float, optional
        The size of the Kupiec and the Christoffersen tests, in (0, 1). The
        default is 0.05. `traffic_light` does not use a size, since its zones
        are already defined at fixed probabilities.
    tests : sequence of str, optional
        The tests to pass, a subset of ``"kupiec_pof"`` [3]_,
        ``"christoffersen_independence"`` and
        ``"christoffersen_conditional_coverage"`` [2]_, and ``"traffic_light"`` [1]_.
        All four are selected by default.
    ignore_too_few : bool, optional
        If True, the default, the coverage part of a test is set aside when the
        rate of exceptions is below `p`, since too few exceptions are not
        evidence of an understated VaR. `kupiec_pof` is two-sided, and a VaR
        with too few exceptions is otherwise rejected for being too
        conservative, so it is not treated as a failure. For
        `christoffersen_conditional_coverage`, the coverage statistic is set to
        0 and the independence statistic is compared with the same
        :math:`\chi^2_2` distribution, so a rejection caused by clustered
        exceptions is still a failure. `christoffersen_independence` and
        `traffic_light` are not affected.
    window : int, optional
        The window of `traffic_light`, used only if it is selected. The
        default is 250.

    Returns
    -------
    MaxUndetectableUnderstatementResult
        The largest fraction by which `var` could have been understated, and
        supporting information. The fraction is NaN if the reported VaR already
        fails a selected test.

    Raises
    ------
    TypeError
        If `returns` or `var` cannot be converted to numbers, `p` or `size` is
        not a real number, `window` is not an integer, `ignore_too_few` is not
        a bool, or `tests` is not a sequence of str.
    ValueError
        If `returns` or `var` is not valid, as in `var_exceptions`, `var` is
        not strictly positive, `p` is not in (0, 0.5], `size` is not in (0, 1),
        `window` is not positive, `tests` is empty or has a value that is not
        one of the tests listed above, or there are too few observations for a
        selected test, as in `christoffersen_independence` or `traffic_light`.

    See Also
    --------
    kupiec_pof : Test of the proportion of exceptions.
    christoffersen_independence : Test of the independence of the exceptions.
    christoffersen_conditional_coverage : Joint test of coverage and independence.
    traffic_light : The Basel zone of the number of exceptions.

    Notes
    -----
    The search is over the proportional scalings :math:`(1-s)\mathrm{VaR}_t` for
    :math:`s` in :math:`[0, 1]`. An observation becomes an exception when
    :math:`s` exceeds :math:`1 - (-r_t/\mathrm{VaR}_t)`, so the exception set, and so
    every selected test, is constant between these breakpoints. The search evaluates
    the tests once at each distinct breakpoint, which is exact for this family
    of series and needs no optimizer.

    The scan starts at the reported VaR, :math:`s = 0`, and moves toward larger
    understatement, stopping at the first scaling that is rejected. The result is
    the largest :math:`s` such that every scaling from 0 to :math:`s` passes.
    The independence test, and so the conditional coverage test, is not monotone
    in :math:`s`, so a larger scaling beyond the first rejection can pass again,
    and is not reported. `binding` lists the tests that reject at that first
    rejected scaling.

    The Kupiec and the Christoffersen tests reject when the p-value is at most
    `size`, and `traffic_light` rejects when the zone is yellow or red. The Basel
    framework does not treat the yellow zone as a failed backtest, but it is where the
    exceptions begin to show that the VaR is understated. The same rules are used for
    the reported VaR and for every scaling.

    This is a lower bound on what a series that is not a proportional scaling
    of `var` could hide. A series that understates the VaR on some days and
    overstates it on others can produce the same, or a smaller, number of
    exceptions than a proportional scaling, and so can be harder to detect.

    Table 1 of [1]_ reports how often the traffic light accepts a VaR whose true
    coverage is lower than stated. This function asks a related question of one
    realised series: how much lower the VaR could have been before any selected
    test rejected it.

    References
    ----------
    .. [1] Basel Committee on Banking Supervision (1996). Supervisory framework
       for the use of "backtesting" in conjunction with the internal models
       approach to market risk capital requirements.
    .. [2] Christoffersen, P. F. (1998). Evaluating interval forecasts.
       International Economic Review, 39(4), 841-862.
    .. [3] Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk
       measurement models. The Journal of Derivatives, 3(2), 73-84.
    """
    p = check_float("p", p, lower=0.0, upper=0.5, inclusive="right")
    size = check_float("size", size, lower=0.0, upper=1.0, inclusive="neither")
    window = check_int("window", window, lower=1)
    ignore_too_few = check_bool("ignore_too_few", ignore_too_few)
    if isinstance(tests, str) or not isinstance(tests, Iterable):
        rule = "a sequence of str, not a single str"
        _fail(TypeError, "tests", rule, _describe(tests))
    tests_seq = list(tests)
    if not tests_seq:
        raise ValueError(
            "tests must be a non-empty sequence of 'kupiec_pof', "
            "'christoffersen_independence', 'christoffersen_conditional_coverage' "
            f"or 'traffic_light'; got {tests!r} ({type(tests).__name__})"
        )
    selected = frozenset(
        check_option("tests", test, _UNDERSTATEMENT_TESTS) for test in tests_seq
    )

    min_obs = (
        2
        if (
            "christoffersen_independence" in selected
            or "christoffersen_conditional_coverage" in selected
        )
        else 1
    )
    exceptions0, _ = _exceptions(returns, var, min_obs)
    ret, var_arr, _ = _aligned(returns, var)
    if not np.all(var_arr > 0.0):
        raise ValueError(
            "var must be strictly positive to compute a proportional "
            f"understatement; got a minimum of {float(var_arr.min()):g} (ndarray)"
        )
    nobs = ret.shape[0]

    if "traffic_light" in selected and window > nobs:
        raise ValueError(
            f"window must be an integer no larger than the number of aligned "
            f"observations ({nobs}); got {window} (int)"
        )

    def _rejects(stat: float, df: int) -> bool:
        # The rule of the public tests: reject when the p-value is at most size
        return bool(stats.chi2.sf(stat, df) <= size)

    # The tests are evaluated with the private likelihoods and the traffic light
    # boundaries directly, which avoids building a WaldTestStatistic or a
    # TrafficLightResult at every breakpoint. The p-values are the same as those of
    # the public tests, and the baseline and the search use the same gate.
    def _gate(hits: BoolArray) -> tuple[str, ...]:
        failed_now = []
        count = int(hits.sum())
        # Too few exceptions only sets aside the coverage part of a test, which is
        # the part that rejects a conservative VaR
        skip_coverage = ignore_too_few and (count / nobs) < p
        lr_pof = 0.0 if skip_coverage else _lr_pof(count, nobs, p)
        if "kupiec_pof" in selected and not skip_coverage:
            if _rejects(lr_pof, 1):
                failed_now.append("kupiec_pof")
        if (
            "christoffersen_independence" in selected
            or "christoffersen_conditional_coverage" in selected
        ):
            lr_ind = _lr_independence(hits)
            if "christoffersen_independence" in selected and _rejects(lr_ind, 1):
                failed_now.append("christoffersen_independence")
            if "christoffersen_conditional_coverage" in selected:
                if _rejects(lr_pof + lr_ind, 2):
                    failed_now.append("christoffersen_conditional_coverage")
        if "traffic_light" in selected:
            window_count = int(hits[-window:].sum())
            if window_count > 0:
                prob = float(stats.binom.cdf(window_count, window, p))
                if prob >= _YELLOW_PROBABILITY:
                    failed_now.append("traffic_light")
        return tuple(t for t in _UNDERSTATEMENT_TESTS if t in failed_now)

    n_reported = int(exceptions0.sum())
    failed = _gate(exceptions0)
    if failed:
        return MaxUndetectableUnderstatementResult(
            understatement=float("nan"),
            exceptions=n_reported,
            extra_exceptions=0,
            binding=(),
            passes=False,
            failed=failed,
            nobs=nobs,
            p=p,
        )

    # A scaling 1 - s turns observation t into an exception when the ratio
    # -r_t / VaR_t exceeds 1 - s, so the exceptions at a threshold thr = 1 - s are
    # ratio > thr, constant for thr in [b_k, b_k+1) between consecutive candidates.
    # The scan starts at the reported VaR (thr = 1) and moves down, toward larger
    # understatement, and stops at the first candidate that fails. The tests are not
    # monotone in thr, so a passing candidate below a failing one is not a limit.
    ratio = -ret / var_arr
    breakpoints = np.unique(ratio[(ratio > 0.0) & (ratio < 1.0)])
    candidates = np.concatenate(([0.0], breakpoints))[::-1]
    first_fail = next(
        (i for i, thr in enumerate(candidates) if _gate(ratio > thr)), None
    )
    binding: tuple[str, ...] = ()
    if first_fail is None:
        limit = 0.0
    else:
        binding = _gate(ratio > candidates[first_fail])
        limit = 1.0 if first_fail == 0 else float(candidates[first_fail - 1])
    hits_at_limit = ratio > limit if limit < 1.0 else exceptions0

    return MaxUndetectableUnderstatementResult(
        understatement=1.0 - limit,
        exceptions=n_reported,
        extra_exceptions=int(hits_at_limit.sum()) - n_reported,
        binding=binding,
        passes=True,
        failed=(),
        nobs=nobs,
        p=p,
    )
