"""
Core classes for ARCH models.
"""

from abc import ABCMeta, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
import datetime as dt
from functools import cached_property
from typing import Any, cast, overload
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import OptimizeResult, minimize
from statsmodels.iolib.summary import Summary, fmt_2cols, fmt_params
from statsmodels.iolib.table import SimpleTable
from statsmodels.tools.numdiff import approx_fprime, approx_hess
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.tsatools import lagmat

from arch._typing import (
    ArrayLike,
    ArrayLike1D,
    ArrayLike2D,
    DateLike,
    Float64Array,
    Float64Array1D,
    Float64Array2D,
    ForecastAlignment,
    ForecastingMethod,
    Label,
    Literal,
)
from arch.univariate.diagnostics import (
    _tail_probability,
    excess_kurtosis as _excess_kurtosis,
    hill_estimator as _hill_estimator,
    var_ratio as _var_ratio,
)
from arch.univariate.distribution import Distribution, Normal
from arch.univariate.volatility import (
    ConstantVariance,
    FixedVariance,
    VolatilityProcess,
)
from arch.utility._regression import centered_ols
from arch.utility._validation import (
    check_array,
    check_bool,
    check_callable,
    check_float,
    check_index,
    check_instance,
    check_int,
    check_option,
)
from arch.utility.array import append_same_type, ensure1d, to_array_1d
from arch.utility.exceptions import (
    ConvergenceWarning,
    DataScaleWarning,
    StartingValueWarning,
    ValueWarning,
    convergence_warning,
    data_scale_warning,
    starting_value_warning,
)
from arch.utility.testing import WaldTestStatistic

MPL_LT_310 = False
try:
    from matplotlib import __version__
    from matplotlib.figure import Figure
    from packaging.version import Version

    MPL_LT_310 = Version(__version__) < Version("3.10.0")
except ImportError:
    pass


__all__ = [
    "ARCHModel",
    "ARCHModelForecast",
    "ARCHModelResult",
    "constraint",
    "format_float_fixed",
    "implicit_constant",
]

CONVERGENCE_WARNING: str = """\
WARNING: The optimizer did not indicate successful convergence. The message was {msg}.
See convergence_flag.
"""

# Callback variables
_callback_info = {"iter": 0, "llf": 0.0, "count": 0, "display": 1}


def _callback(parameters: Float64Array1D) -> None:
    """
    Callback for use in optimization

    Parameters
    ----------
    parameters : ndarray
        Parameter value (not used by function).
    *args
        Any other arguments passed to the minimizer.

    Notes
    -----
    Uses global values to track iteration, iteration display frequency,
    log likelihood and function count
    """

    _callback_info["iter"] += 1
    disp = "Iteration: {0:>6},   Func. Count: {1:>6.3g},   Neg. LLF: {2}"
    if _callback_info["iter"] % _callback_info["display"] == 0:
        print(
            disp.format(
                _callback_info["iter"], _callback_info["count"], _callback_info["llf"]
            )
        )


def constraint(a: Float64Array, b: Float64Array) -> list[dict[str, object]]:
    """
    Generate constraints from arrays.

    Parameters
    ----------
    a : array_like
        Parameter loadings. A 2-d array of finite numbers.
    b : array_like
        Constraint bounds. A 1-d array of finite numbers with one element for each
        row of ``a``.

    Returns
    -------
    constraints : list of dict
        Dictionaries of inequality constraints, one for each row of a, with the
        constraint function in ``"fun"`` and its gradient in ``"jac"``.

    Raises
    ------
    TypeError
        If ``a`` or ``b`` cannot be converted to numbers.
    ValueError
        If ``a`` is not 2-d, ``b`` is not 1-d with one element for each row of
        ``a``, or either contains NaN or inf.

    Notes
    -----
    Parameter constraints satisfy a.dot(parameters) - b >= 0
    """
    a = check_array("a", a, ndim=2, squeeze=False)
    b = check_array("b", b, ndim=1, shape=(a.shape[0],), squeeze=False)

    def factory(coeff: Float64Array, val: float) -> dict[str, object]:
        def f(params: Float64Array, *args: Any) -> float:
            return np.dot(coeff, params) - val

        # The constraints are linear, so the gradient is the row of a. Without it
        # SLSQP approximates the gradient by finite differences at every iteration.
        def jac(params: Float64Array, *args: Any) -> Float64Array:
            return coeff

        return {"type": "ineq", "fun": f, "jac": jac}

    return [factory(a[i], b[i]) for i in range(a.shape[0])]


def format_float_fixed(x: float, max_digits: int = 10, decimal: int = 4) -> str:
    """
    Format a floating point number as a string.

    The number is converted using fixed-point notation if it can be well expressed
    using a string of ``max_digits`` characters, and otherwise it is expressed in
    scientific notation.

    Parameters
    ----------
    x : float
        The number to format. NaN and inf are formatted, as in a table of results
        where a value is not available.
    max_digits : int, optional
        The width of the formatted string, in characters. Must be at least 1.
    decimal : int, optional
        The number of digits after the decimal point. Must be at least 0.

    Returns
    -------
    str
        The formatted number.

    Raises
    ------
    TypeError
        If ``x`` is not a real number or ``max_digits`` or ``decimal`` is not an
        integer.
    ValueError
        If ``max_digits`` is less than 1 or ``decimal`` is less than 0.
    """
    x = check_float("x", x, allow_nan=True, allow_inf=True)
    max_digits = check_int("max_digits", max_digits, lower=1)
    decimal = check_int("decimal", decimal, lower=0)
    # basic_format = '{:0.' + str(digits) + 'g}'
    if x == 0:
        return ("{:0." + str(decimal) + "f}").format(0.0)
    scale = np.log10(np.abs(x))
    scale = np.sign(scale) * np.ceil(np.abs(scale))
    if scale > (max_digits - 2 - decimal) or scale < -(decimal - 2):
        formatted = ("{0:" + str(max_digits) + "." + str(decimal) + "e}").format(x)
    else:
        formatted = ("{0:" + str(max_digits) + "." + str(decimal) + "f}").format(x)
    return formatted


def implicit_constant(x: Float64Array) -> bool:
    """
    Test a matrix for an implicit constant.

    Parameters
    ----------
    x : array_like
        Array to be tested. A 2-d array of finite numbers.

    Returns
    -------
    constant : bool
        Flag indicating whether the array has an implicit constant - whether
        the array has a set of columns that adds to a constant value.

    Raises
    ------
    TypeError
        If ``x`` cannot be converted to numbers.
    ValueError
        If ``x`` is not 2-d or contains NaN or inf.
    """
    x = check_array("x", x, ndim=2)
    nobs, nvars = x.shape
    if nobs == 0 or nvars == 0:
        return False
    rank = np.linalg.matrix_rank(np.hstack((np.ones((nobs, 1)), x)))
    return bool(rank == np.linalg.matrix_rank(x))


def _plot_index(index: pd.Index) -> pd.Index:
    """
    Convert an index to one that matplotlib can plot

    Matplotlib cannot convert Period objects, so a PeriodIndex is replaced by
    the timestamps at the start of each period.
    """
    if isinstance(index, pd.PeriodIndex):
        return index.to_timestamp()
    return index


def _check_backcast(backcast: Any) -> float | Float64Array1D | None:
    """
    Check a backcast that is None, a positive scalar or a 1-d array of finite values.

    The volatility process decides whether the length of an array is correct and
    transforms the value to its own scale.
    """
    if backcast is None:
        return None
    if np.ndim(backcast) == 0:
        return check_float("backcast", backcast, lower=0, inclusive="neither")
    return check_array("backcast", backcast, ndim=1)


class ARCHModel(metaclass=ABCMeta):
    """
    Abstract base class for mean models in ARCH processes.

    Specifies the conditional mean process.

    All public methods that raise NotImplementedError should be overridden by
    any subclass.  Private methods that raise NotImplementedError are optional
    to override but recommended where applicable.

    Parameters
    ----------
    y : array_like or Series, optional
        The dependent variable.
    volatility : VolatilityProcess, optional
        Volatility process to use in the model.  If not specified, a constant
        variance is used.
    distribution : Distribution, optional
        Distribution of the standardized residuals.  If not specified, a standard
        normal is used.
    hold_back : int, optional
        Number of observations at the start of the sample to exclude when
        estimating model parameters.  Used when comparing models with different
        lag lengths to estimate on the common sample.  Must not be negative.
    rescale : bool, optional
        Flag indicating whether to automatically rescale data if the scale of the
        data is likely to produce convergence issues when estimating model parameters.
        If False, the model is estimated on the data without transformation.  If True,
        then y is rescaled and the new scale is reported in the estimation results.
        If None, the data is not rescaled and a warning is issued when its scale is
        likely to produce convergence issues.

    Raises
    ------
    TypeError
        If ``volatility`` is not a VolatilityProcess, ``distribution`` is not a
        Distribution, ``hold_back`` is not an integer or ``rescale`` is not a bool.
    ValueError
        If ``hold_back`` is negative or ``y`` contains NaN or inf.
    """

    # Whether the r-squared is centered, that is computed from the deviations of y
    # from its mean. Mean models without a constant use the uncentered r-squared.
    _r2_centered: bool = True
    # Backcast passed to fit, which forecasts must continue from. Set in the class
    # since models pickled with arch 9.0 do not have it.
    _fit_backcast: float | Float64Array1D | None = None

    def __init__(
        self,
        y: ArrayLike | None = None,
        volatility: VolatilityProcess | None = None,
        distribution: Distribution | None = None,
        hold_back: int | None = None,
        rescale: bool | None = None,
    ) -> None:
        self._name = "ARCHModel"
        self._is_pandas = isinstance(y, (pd.DataFrame, pd.Series))
        if y is not None:
            self._y_series = cast("pd.Series", ensure1d(y, "y", series=True))
        else:
            self._y_series = cast(
                "pd.Series", ensure1d(np.empty((0,)), "y", series=True)
            )
        self._y = to_array_1d(
            np.ascontiguousarray(self._y_series.to_numpy()).astype(float)
        )
        check_array("y", self._y, ndim=1)
        self._y_original = y

        self._fit_indices: list[int] = [0, int(self._y.shape[0])]
        self._fit_y = self._y

        # There is no upper bound: data can be appended to a model whose hold_back
        # is larger than the sample, and fit checks the sample that remains.
        hold_back = check_int("hold_back", hold_back, lower=0, allow_none=True)
        self.hold_back: int | None = hold_back
        self._hold_back = 0 if hold_back is None else hold_back

        self.rescale: bool | None = check_bool("rescale", rescale, allow_none=True)
        self.scale: float = 1.0

        self._backcast: float | Float64Array1D | None = None
        self._var_bounds: Float64Array | None = None

        volatility = check_instance(
            "volatility", volatility, VolatilityProcess, allow_none=True
        )
        self._volatility = ConstantVariance() if volatility is None else volatility

        distribution = check_instance(
            "distribution", distribution, Distribution, allow_none=True
        )
        self._distribution = Normal() if distribution is None else distribution

    @property
    def name(self) -> str:
        """The name of the model."""
        return self._name

    def _prepare_append(
        self, y: ArrayLike | float
    ) -> tuple[ArrayLike, pd.Series, Float64Array1D]:
        """
        Validate new observations and construct the extended data

        Parameters
        ----------
        y : {ndarray, Series, DataFrame, list, float}
            The new observations. See ``append``.

        Returns
        -------
        y_original : {ndarray, Series, DataFrame, list}
            The original data extended with the new observations.
        y_series : Series
            The extended data as a Series.
        y_new : ndarray
            The new observations, converted to floats and not rescaled.

        Notes
        -----
        The model is not modified so that a failure leaves it unchanged.
        """
        if self._y_original is None:
            raise RuntimeError("Cannot append to a model created without data.")
        nobs = self._y.shape[0]
        # y is a single sequence, and so may be stored as a row or a column
        y_original = append_same_type(self._y_original, y, sequence=True)
        y_series = cast("pd.Series", ensure1d(y_original, "y", series=True))
        y_values = to_array_1d(np.ascontiguousarray(y_series.to_numpy()).astype(float))
        y_new = to_array_1d(y_values[nobs:])
        check_array("y", y_new, ndim=1)
        if self._is_pandas:
            index = y_series.index
            old_index, new_index = index[:nobs], index[nobs:]
            if not new_index.is_unique:
                raise ValueError(
                    "The index of the appended data contains duplicate values."
                )
            if new_index.isin(old_index).any():
                raise ValueError(
                    "The index of the appended data overlaps the index of the "
                    "existing data."
                )
            if old_index.is_monotonic_increasing and not (
                index.is_monotonic_increasing
            ):
                raise ValueError(
                    "The index of the existing data is increasing, and so the "
                    "index of the appended data must be increasing and must come "
                    "after the last observation in the existing data."
                )
        return y_original, y_series, y_new

    def _commit_append(
        self,
        y_original: ArrayLike,
        y_series: pd.Series,
        y_new: Float64Array1D,
    ) -> None:
        """
        Update the data stored in the model using the output of _prepare_append
        """
        self._y_original = y_original
        self._y_series = y_series
        # Any rescaling that was applied when fitting must also be applied to new
        # data so that it is consistent with parameters estimated using the model
        self._y = to_array_1d(np.concatenate((self._y, self.scale * y_new)))

        # Everything computed using the previous sample is out-of-date
        self._backcast = None
        self._fit_backcast = None
        self._var_bounds = None
        self._fit_indices = [0, int(self._y.shape[0])]
        self._fit_y = self._y

    def append(
        self,
        y: ArrayLike | float,
        x: ArrayLike | ArrayLike2D | None = None,
    ) -> None:
        """
        Append observations to the model in-place.

        Parameters
        ----------
        y : ndarray, Series, DataFrame, list or float
            The observations to append. Must have the same type as the data
            used to construct the model. If the model was constructed using a
            pandas object, then the index of the new data must be unique and
            must not overlap the existing index. If the existing index is
            increasing, the index of the new data must also be increasing and
            must follow the existing observations. When the model was
            constructed using an ndarray or a list, a scalar can be appended
            to add a single observation.
        x : ndarray, Series or DataFrame, optional
            The values of the exogenous regressors for the new observations.
            The base class does not include exogenous regressors, and so this
            must be None. Models that include exogenous regressors override
            this method.

        Raises
        ------
        TypeError
            If the type of ``y`` differs from the type of the data in the model.
        ValueError
            If ``y`` is empty, contains non-finite values or, when using pandas,
            has an index that is not unique, overlaps the existing index, or
            does not follow an increasing index of the existing data. Also
            raised if ``x`` is not None.
        RuntimeError
            If the model was created without data.

        Notes
        -----
        Parameters are not re-estimated. Use ``fit`` to re-estimate the model
        using the extended sample, or ``fix`` or ``forecast`` to use parameters
        estimated previously. Appending resets the estimation sample to the
        complete extended sample and clears values that were computed using the
        previous sample, such as the backcast. Results objects returned before
        appending are not affected.

        If the data was rescaled when fitting the model, the new data is
        rescaled using the same factor.

        Subclasses that store data derived from ``y`` must override this method
        to update these values.
        """
        y_original, y_series, y_new = self._prepare_append(y)
        if x is not None:
            raise ValueError(
                f"{type(self).__name__} does not include exogenous regressors, "
                "and so x cannot be appended."
            )
        self._commit_append(y_original, y_series, y_new)

    def constraints(self) -> tuple[Float64Array, Float64Array1D]:
        """
        Construct linear constraint arrays for use in non-linear optimization.

        Returns
        -------
        a : ndarray
            Number of constraints by number of parameters loading array.
        b : ndarray
            Number of constraints array of lower bounds.

        Notes
        -----
        Parameters satisfy a.dot(parameters) - b >= 0
        """
        return np.empty((0, self.num_params)), np.empty(0)

    def bounds(self) -> list[tuple[float, float]]:
        """
        Construct bounds for parameters to use in non-linear optimization.

        Returns
        -------
        bounds : list of tuple of float
            Bounds for parameters to use in estimation, as a list of (lower, upper)
            pairs.
        """
        num_params = self.num_params
        return [(-np.inf, np.inf)] * num_params

    @property
    def y(self) -> ArrayLike | None:
        """The dependent variable."""
        return self._y_original

    @property
    def volatility(self) -> VolatilityProcess:
        """
        Get or set the volatility process.

        Volatility processes must be a subclass of VolatilityProcess. Setting a
        value of another type raises a TypeError.
        """
        return self._volatility

    @volatility.setter
    def volatility(self, value: VolatilityProcess) -> None:
        self._set_volatility(check_instance("volatility", value, VolatilityProcess))

    def _set_volatility(self, value: VolatilityProcess) -> None:
        self._volatility = value
        # The backcasts of the previous process do not apply to the new one
        self._backcast = None
        self._fit_backcast = None

    @property
    def distribution(self) -> Distribution:
        """
        Get or set the error distribution.

        Distributions must be a subclass of Distribution. Setting a value of
        another type raises a TypeError.
        """
        return self._distribution

    @distribution.setter
    def distribution(self, value: Distribution) -> None:
        self._distribution = check_instance("distribution", value, Distribution)

    def _check_scale(self, resids: ArrayLike1D) -> None:
        check = self.rescale in (None, True)
        if not check:
            return
        orig_scale = scale = float(np.var(resids))
        rescale = 1.0
        while not 0.1 <= scale < 10000.0 and scale > 0:
            if scale < 1.0:
                rescale *= 10
            else:
                rescale /= 10
            scale = orig_scale * rescale**2
        if rescale == 1.0:
            return
        if self.rescale is None:
            warnings.warn(
                data_scale_warning.format(orig_scale, rescale),
                DataScaleWarning,
                stacklevel=2,
            )
            return
        self.scale = rescale

    def _rescale_backcast(
        self, backcast: float | Float64Array1D
    ) -> float | Float64Array1D:
        if self.scale == 1.0:
            return backcast
        scaled = backcast * self.scale**2
        if np.ndim(scaled) == 0:
            return float(scaled)
        return to_array_1d(scaled)

    def _parameter_scale(
        self,
        params: Float64Array1D,
        resids: ArrayLike1D,
        backcast: float | Float64Array1D,
        var_bounds: Float64Array2D,
    ) -> Float64Array1D:
        """
        Scale of the parameters in the optimizer and the numerical derivatives

        Their steps suit parameters near 1, and are too large for much smaller ones,
        such as the constant in the variance of daily returns in decimals.

        Parameters
        ----------
        params
            All model parameters
        resids
            Residuals at the starting values of the mean model
        backcast
            Value to use for pre-sample observations
        var_bounds
            Bounds on the conditional variance

        Returns
        -------
        scale
            Ones, unless the data are poorly scaled. Then the change in a parameter
            that changes the standardized residuals (mean parameters) or the log of
            the variance (volatility parameters) by about 1.
        """
        scale = np.ones(params.shape[0])
        var = float(np.var(resids))
        if 0.1 <= var < 10000.0 or var == 0.0:
            # The cases where _check_scale does not recommend a different scale
            return scale

        def effects(x: Float64Array1D) -> Float64Array2D:
            e, sigma2 = self._fitted_resids_variance(x, backcast, var_bounds)
            return np.column_stack((e / np.sqrt(var), np.log(sigma2)))

        # A parameter can be 0, or close to it by chance
        step = 1e-6 * np.maximum(np.abs(params), min(var, 1.0))
        jac = approx_fprime(params, effects, epsilon=step)
        rms = np.sqrt(np.mean(jac.reshape((2, -1, params.shape[0])) ** 2, axis=1))
        km = int(self.num_params)
        effect = np.r_[rms[0, :km], rms[1, km:]]
        # The parameters of the distribution have no effect. The limit is for those
        # with almost none, for example an asymmetry if the ARCH coefficient is near 0
        has_effect = effect > 0
        scale[has_effect] = np.minimum(1 / effect[has_effect], max(var, 1.0))
        return scale

    @abstractmethod
    def _scale_changed(self) -> None:
        """
        Called when the scale has changed.  This allows the model
        to update any values that are affected by the scale changes,
        e.g., any logged values.
        """

    def _r2(
        self, params: ArrayLike1D, resids: Float64Array1D | None = None
    ) -> float | None:
        """
        Computes the model r-square.  Optional to over-ride.  Must match
        signature.

        If provided, resids are the residuals at params. Otherwise they are
        computed from the mean model.
        """
        raise NotImplementedError("Subclasses optionally may provide.")

    def _fitted_resids_variance(
        self,
        params: Float64Array1D,
        backcast: float | Float64Array1D,
        var_bounds: Float64Array2D,
    ) -> tuple[Float64Array1D, Float64Array1D]:
        """
        Residuals and conditional variance at params

        Parameters
        ----------
        params
            All model parameters
        backcast
            Value to use for pre-sample observations
        var_bounds
            Bounds on the conditional variance

        Returns
        -------
        resids
            Residuals
        variance
            Conditional variance

        Notes
        -----
        Models where the residuals depend on the conditional variance must
        override this method so that both are computed jointly.
        """
        mp, vp, _ = self._parse_parameters(params)
        resids = to_array_1d(self.resids(mp))
        variance = np.zeros(resids.shape[0], dtype=float)
        self.volatility.compute_variance(vp, resids, variance, backcast, var_bounds)
        return resids, variance

    @abstractmethod
    def _fit_no_arch_normal_errors_params(self) -> Float64Array1D:
        """
        Must be overridden with closed form estimator the return parameters ony
        """

    @abstractmethod
    def _fit_no_arch_normal_errors(
        self, cov_type: Literal["robust", "classic"] = "robust"
    ) -> "ARCHModelResult":
        """
        Must be overridden with closed form estimator
        """

    @staticmethod
    def _static_gaussian_loglikelihood(resids: Float64Array1D) -> float:
        nobs = resids.shape[0]
        sigma2 = resids.dot(resids) / nobs

        loglikelihood = -0.5 * nobs * np.log(2 * np.pi)
        loglikelihood -= 0.5 * nobs * np.log(sigma2)
        loglikelihood -= 0.5 * nobs

        return loglikelihood

    def _fit_parameterless_model(
        self,
        cov_type: Literal["robust", "classic"],
        backcast: float | Float64Array1D,
    ) -> "ARCHModelResult":
        """
        When models have no parameters, fill return values

        Returns
        -------
        results : ARCHModelResult
            Model result from parameterless model
        """
        y = self._fit_y
        # Fake convergence results, see GH #87
        opt = cast("Any", OptimizeResult())
        opt.status = 0
        opt.message = ""

        params = np.empty(0)
        param_cov = np.empty((0, 0))
        first_obs, last_obs = self._fit_indices
        resids_final = np.full(self._y.shape, np.nan)
        resids_final[first_obs:last_obs] = y

        var_bounds = self.volatility.variance_bounds(y)
        vol = np.zeros(y.shape, dtype=float)
        self.volatility.compute_variance(params, y, vol, backcast, var_bounds)
        vol = cast("Float64Array1D", np.sqrt(vol))

        # Reshape resids vol
        vol_final = np.full(self._y.shape, np.nan, dtype=float)
        vol_final[first_obs:last_obs] = vol

        names = self._all_parameter_names()
        r2 = self._r2(params)
        fit_start, fit_stop = self._fit_indices
        loglikelihood = -1.0 * self._loglikelihood(
            params,
            cast("Float64Array1D", vol**2 * np.ones(fit_stop - fit_start)),
            backcast,
            var_bounds,
        )

        assert isinstance(r2, float)
        return ARCHModelResult(
            params,
            param_cov,
            r2,
            resids_final,
            vol_final,
            cov_type,
            self._y_series,
            names,
            loglikelihood,
            self._is_pandas,
            opt,
            fit_start,
            fit_stop,
            deepcopy(self),
        )

    @overload
    def _loglikelihood(
        self,
        parameters: Float64Array1D,
        sigma2: Float64Array1D,
        backcast: float | Float64Array1D,
        var_bounds: Float64Array2D,
    ) -> float:  # pragma: no cover
        ...  # pragma: no cover

    @overload
    def _loglikelihood(
        self,
        parameters: Float64Array1D,
        sigma2: Float64Array1D,
        backcast: float | Float64Array1D,
        var_bounds: Float64Array2D,
        individual: Literal[False] = ...,
    ) -> float:  # pragma: no cover
        ...  # pragma: no cover

    @overload
    def _loglikelihood(
        self,
        parameters: Float64Array1D,
        sigma2: Float64Array1D,
        backcast: float | Float64Array1D,
        var_bounds: Float64Array2D,
        individual: Literal[True] = ...,
    ) -> Float64Array1D:  # pragma: no cover
        ...  # pragma: no cover

    def _loglikelihood(
        self,
        parameters: Float64Array1D,
        sigma2: Float64Array1D,
        backcast: float | Float64Array1D,
        var_bounds: Float64Array2D,
        individual: bool = False,
    ) -> float | Float64Array1D:
        """
        Computes the log-likelihood using the entire model

        Parameters
        ----------
        parameters
        sigma2
        backcast
        individual : bool, optional

        Returns
        -------
        neg_llf : float
            Negative of model loglikelihood
        """
        # Parse parameters
        _callback_info["count"] += 1

        # 1. Resids
        mp, vp, dp = self._parse_parameters(parameters)
        _resids = self.resids(mp)

        # 2. Compute sigma2 using VolatilityModel
        sigma2 = self.volatility.compute_variance(
            vp, _resids, sigma2, backcast, var_bounds
        )
        # 3. Compute log likelihood using Distribution
        llf = self.distribution.loglikelihood(dp, _resids, sigma2, individual)

        if not individual:
            _callback_info["llf"] = llf_f = -float(llf)
            return llf_f

        return cast("np.ndarray", -llf)

    def _all_parameter_names(self) -> list[str]:
        """Returns a list containing all parameter names from the mean model,
        volatility model and distribution"""

        names = self.parameter_names()
        names.extend(self.volatility.parameter_names())
        names.extend(self.distribution.parameter_names())

        return names

    def _parse_parameters(
        self,
        x: ArrayLike1D | Sequence[float],
    ) -> tuple[Float64Array1D, Float64Array1D, Float64Array1D]:
        """Return the parameters of each model in a tuple"""
        _x = to_array_1d(np.asarray(x, dtype=float))
        km, kv = int(self.num_params), int(self.volatility.num_params)
        return (
            to_array_1d(_x[:km]),
            to_array_1d(_x[km : km + kv]),
            to_array_1d(_x[km + kv :]),
        )

    def _analytic_asym_weight(
        self, method: str, distribution_params: ArrayLike1D | Sequence[float]
    ) -> float:
        """
        Weight on the variance in the asymmetric term of analytic forecasts

        Returns E[z^2 1(z<0)] of the distribution when the volatility process is
        asymmetric and the forecast is analytic, and 0.5 otherwise.
        """
        vol = self._volatility
        asymmetric = bool(getattr(vol, "o", 0)) or bool(getattr(vol, "_asym", False))
        # A method that is not a string is rejected by the volatility process
        if (
            not isinstance(method, str)
            or method.lower() != "analytic"
            or not asymmetric
        ):
            return 0.5
        return float(self._distribution.partial_moment(2, 0.0, distribution_params))

    def _check_sample(
        self, first_obs: int | DateLike | None, last_obs: int | DateLike | None
    ) -> tuple[int | None, int | None]:
        """
        Check the first and last observations and convert them to positions

        Parameters
        ----------
        first_obs : {int, str, datetime, datetime64, Timestamp, Period}, optional
            First observation to use.
        last_obs : {int, str, datetime, datetime64, Timestamp, Period}, optional
            Last observation to use.

        Returns
        -------
        first_obs : int or None
            The position of the first observation, or None if not given.
        last_obs : int or None
            The position of the last observation, or None if not given.

        Notes
        -----
        Positions are in [-nobs, nobs] and dates must be in the index. A negative
        position counts from the end, as in a slice, and the positions returned are
        not negative. Whether the positions leave any observation after hold_back is
        checked when the sample is set.
        """
        nobs = int(self._y.shape[0])
        index = self._y_series.index
        first = check_index("first_obs", first_obs, nobs, index=index)
        last = check_index("last_obs", last_obs, nobs, index=index)
        return first, last

    def fix(
        self,
        params: ArrayLike1D | Sequence[float],
        first_obs: int | DateLike | None = None,
        last_obs: int | DateLike | None = None,
    ) -> "ARCHModelFixedResult":
        """
        Construct an ARCHModelFixedResult from fixed parameters.

        Parameters
        ----------
        params : array_like
            User specified parameters to use when generating the result. Must
            have the correct number of parameters for a given choice of mean
            model, volatility model and distribution, and be finite.
        first_obs : int, str, date, datetime, Timestamp or Period, optional
            First observation to use when fixing model. Dates, strings and
            periods can only be used with pandas inputs that have a
            DatetimeIndex or a PeriodIndex. An integer must be in [-nobs, nobs],
            and a date must be in the index. A negative integer counts from the
            end, as in a slice, so that ``first_obs=-100`` uses the last 100
            observations.
        last_obs : int, str, date, datetime, Timestamp or Period, optional
            Last observation to use when fixing model. An integer must be in
            [-nobs, nobs], and a date must be in the index. As in a slice, the
            observation at ``last_obs`` is not used, and a negative integer
            counts from the end, so that ``last_obs=-1`` drops the last
            observation.

        Returns
        -------
        results : ARCHModelFixedResult
            Object containing model results.

        Raises
        ------
        TypeError
            If ``params`` cannot be converted to numbers, or ``first_obs`` or
            ``last_obs`` is not an integer or a date.
        ValueError
            If ``params`` does not have one element for each parameter of the
            model or contains NaN or inf, or ``first_obs`` or ``last_obs`` is
            outside the sample.

        Notes
        -----
        Parameters are not checked against model-specific constraints.
        """
        v = self.volatility

        num_params = int(self.num_params + v.num_params + self.distribution.num_params)
        values = check_array("params", params, ndim=1, shape=(num_params,))
        first_obs, last_obs = self._check_sample(first_obs, last_obs)

        self._adjust_sample(first_obs, last_obs)
        resids = self.resids(self.starting_values())
        sigma2 = np.zeros(resids.shape[0], dtype=float)
        backcast = v.backcast(resids)
        self._backcast = backcast
        self._fit_backcast = None

        var_bounds = v.variance_bounds(resids)

        loglikelihood = -1.0 * self._loglikelihood(values, sigma2, backcast, var_bounds)
        assert isinstance(loglikelihood, float)

        resids, vol = self._fitted_resids_variance(values, backcast, var_bounds)
        vol = to_array_1d(np.sqrt(vol))

        names = self._all_parameter_names()
        # Reshape resids and vol
        first_obs, last_obs = self._fit_indices
        resids_final = np.full(self._y.shape, np.nan, dtype=float)
        resids_final[first_obs:last_obs] = resids
        vol_final = np.full(self._y.shape, np.nan, dtype=float)
        vol_final[first_obs:last_obs] = vol

        model_copy = deepcopy(self)
        return ARCHModelFixedResult(
            values,
            resids_final,
            vol_final,
            self._y_series,
            names,
            loglikelihood,
            self._is_pandas,
            model_copy,
        )

    @abstractmethod
    def _adjust_sample(
        self,
        first_obs: int | DateLike | None,
        last_obs: int | DateLike | None,
    ) -> None:
        """
        Performs sample adjustment for estimation

        Parameters
        ----------
        first_obs : {int, str, datetime, datetime64, Timestamp}
            First observation to use when estimating model
        last_obs : {int, str, datetime, datetime64, Timestamp}
            Last observation to use when estimating model

        Notes
        -----
        Adjusted sample must follow Python semantics of first_obs:last_obs
        """

    def fit(
        self,
        update_freq: int = 1,
        disp: Literal["off", "final"] | bool = "final",
        starting_values: ArrayLike1D | None = None,
        cov_type: Literal["robust", "classic"] = "robust",
        show_warning: bool = True,
        first_obs: int | DateLike | None = None,
        last_obs: int | DateLike | None = None,
        tol: float | None = None,
        options: dict[str, Any] | None = None,
        backcast: float | Float64Array1D | None = None,
    ) -> "ARCHModelResult":
        r"""
        Estimate model parameters.

        Parameters
        ----------
        update_freq : int, optional
            Frequency of iteration updates.  Output is generated every
            `update_freq` iterations. Set to 0 to disable iterative output.
            Must not be negative.
        disp : bool or {"off", "final"}, optional
            Either 'final' to print optimization result or 'off' to display
            nothing. Not case sensitive. If using a boolean, False is "off" and
            True is "final". The integers 0 and 1 are accepted as booleans.
        starting_values : array_like, optional
            Array of starting values to use.  If not provided, starting values
            are constructed by the model components. Must have one finite element
            for each parameter of the model. Starting values that do not
            satisfy the constraints and bounds of the model are ignored, and a
            StartingValueWarning is issued.
        cov_type : {"robust", "classic"}, optional
            Estimation method of parameter covariance.  Supported options are
            'robust', which does not assume the Information Matrix Equality
            holds and 'classic' which does.  In the ARCH literature, 'robust'
            corresponds to Bollerslev-Wooldridge covariance estimator. Not case
            sensitive. Any other value raises a ValueError.
        show_warning : bool, optional
            Flag indicating whether convergence warnings and warnings about the
            estimated parameters should be shown.
        first_obs : int, str, date, datetime, Timestamp or Period, optional
            First observation to use when estimating model. Dates, strings and
            periods can only be used with pandas inputs that have a
            DatetimeIndex or a PeriodIndex. A date without a time zone is a time
            in the time zone of the index. An integer must be in [-nobs, nobs],
            and a date must be in the index. A negative integer counts from the
            end, as in a slice, so that ``first_obs=-100`` uses the last 100
            observations.
        last_obs : int, str, date, datetime, Timestamp or Period, optional
            Last observation to use when estimating model. An integer must be in
            [-nobs, nobs], and a date must be in the index. As in a slice, the
            observation at ``last_obs`` is not used, and a negative integer
            counts from the end, so that ``last_obs=-1`` drops the last
            observation.
        tol : float, optional
            Tolerance for termination. Must not be negative.
        options : dict, optional
            Options to pass to `scipy.optimize.minimize`.  Valid entries
            include 'ftol', 'eps', 'disp', and 'maxiter'.
        backcast : float or array_like, optional
            Value to use as backcast. Should be measure :math:`\sigma^2_0`
            since model-specific non-linear transformations are applied to
            value before computing the variance recursions. A float must be
            positive, and an array must contain finite values.

        Returns
        -------
        results : ARCHModelResult
            Object containing model results.

        Raises
        ------
        RuntimeError
            If the model was created without data.
        TypeError
            If an argument is not of the documented type, for example a float for
            ``update_freq`` or ``disp``.
        ValueError
            If ``update_freq`` is negative, ``tol`` is negative or not finite,
            ``backcast`` is not positive and finite, ``starting_values`` does not
            have one finite element for each parameter, ``first_obs`` or
            ``last_obs`` is outside the sample, ``cov_type`` or ``disp`` is not one
            of the options (``disp`` can also be an integer other than 0 and 1), or
            the model has more parameters than the number of observations used to
            estimate it.

        Notes
        -----
        A ConvergenceWarning is raised if SciPy's optimizer indicates
        difficulty finding the optimum. A ValueWarning is raised if the
        estimated parameters of the volatility process are problematic, for
        example an NGARCH process with a persistence of 1 or more.

        Parameters are optimized using SLSQP. If the variance of the residuals is
        below 0.1 or at least 10,000, the optimizer uses scaled parameters. The
        results are in the units of the data.
        """
        if self._y_original is None:
            raise RuntimeError("Cannot estimate model without data.")
        update_freq = check_int("update_freq", update_freq, lower=0)
        # A bool is "off" or "final". A string is not case sensitive.
        if isinstance(disp, str):
            disp = cast(
                "Literal['off', 'final']",
                check_option("disp", disp, ("off", "final")),
            )
        else:
            disp = "final" if check_bool("disp", disp) else "off"
        cov_type = cast(
            "Literal['robust', 'classic']",
            check_option("cov_type", cov_type, ("robust", "classic")),
        )
        show_warning = check_bool("show_warning", show_warning)
        tol = check_float("tol", tol, lower=0, allow_none=True)
        options = check_instance("options", options, Mapping, allow_none=True)
        backcast = _check_backcast(backcast)
        # 1. Check in ARCH or Non-normal dist.  If no ARCH and normal,
        # use closed form
        v, d = self.volatility, self.distribution
        offsets = np.array((self.num_params, v.num_params, d.num_params), dtype=int)
        total_params = int(sum(offsets))
        starting_values = check_array(
            "starting_values",
            starting_values,
            ndim=1,
            shape=(total_params,),
            allow_none=True,
        )
        first_obs, last_obs = self._check_sample(first_obs, last_obs)

        # Closed form is applicable when model has no parameters
        # Or when distribution is normal and constant variance
        has_closed_form = (
            v.closed_form and d.num_params == 0 and isinstance(v, ConstantVariance)
        )

        if self.scale != 1.0:
            # Choose the scale of each estimation sample in the original units.
            self.scale = 1.0
            self._y = to_array_1d(self._y_series.to_numpy(dtype=float, copy=True))
            self._scale_changed()
        self._adjust_sample(first_obs, last_obs)

        resids = self.resids(self.starting_values())
        nobs_fit = int(resids.shape[0])
        if total_params > nobs_fit:
            raise ValueError(
                "the number of parameters must be at most the number of observations "
                f"used to estimate the model ({nobs_fit}); got {total_params} (int)"
            )
        self._check_scale(resids)
        if isinstance(v, FixedVariance):
            v._rescale(self.scale)
        if self.scale != 1.0:
            # Scale changed, rescale data and reset model
            self._y = to_array_1d(
                self.scale * ensure1d(self._y_original, "y", series=False)
            )
            self._scale_changed()
            self._adjust_sample(first_obs, last_obs)
            resids = self.resids(self.starting_values())

        if backcast is None:
            backcast = v.backcast(resids)
            self._fit_backcast = None
        else:
            assert backcast is not None
            backcast = v.backcast_transform(self._rescale_backcast(backcast))
            self._fit_backcast = backcast

        if has_closed_form:
            try:
                return self._fit_no_arch_normal_errors(cov_type=cov_type)
            except NotImplementedError:
                pass
        assert backcast is not None
        if total_params == 0:
            return self._fit_parameterless_model(cov_type=cov_type, backcast=backcast)

        sigma2 = np.zeros(resids.shape[0], dtype=float)
        self._backcast = backcast
        sv_volatility = v.starting_values(resids)
        self._var_bounds = var_bounds = v.variance_bounds(resids)
        v.compute_variance(sv_volatility, resids, sigma2, backcast, var_bounds)
        std_resids = resids / np.sqrt(sigma2)

        # 2. Construct constraint matrices from all models and distribution
        constraints = (
            self.constraints(),
            self.volatility.constraints(),
            self.distribution.constraints(),
        )
        num_cons = []
        for c in constraints:
            assert c is not None
            num_cons.append(c[0].shape[0])
        num_constraints = np.array(num_cons, dtype=int)
        num_params = offsets.sum()
        a = np.zeros((int(num_constraints.sum()), int(num_params)))
        b = np.zeros(int(num_constraints.sum()))

        for i, c in enumerate(constraints):
            assert c is not None
            r_en = num_constraints[: i + 1].sum()
            c_en = offsets[: i + 1].sum()
            r_st = r_en - num_constraints[i]
            c_st = c_en - offsets[i]

            if r_en - r_st > 0:
                a[r_st:r_en, c_st:c_en] = c[0]
                b[r_st:r_en] = c[1]

        bounds = self.bounds()
        bounds.extend(v.bounds(resids))
        bounds.extend(d.bounds(std_resids))

        # 3. Construct starting values from all models
        sv: Float64Array1D | None = None
        if starting_values is not None:
            user_sv = starting_values
            valid = True
            if a.shape[0] > 0:
                satisfies_constraints = a.dot(user_sv) - b >= 0
                valid = bool(satisfies_constraints.all())
            if valid:
                for i, bound in enumerate(bounds):
                    valid = valid and bool(bound[0] <= user_sv[i] <= bound[1])
            if valid:
                sv = to_array_1d(user_sv)
            else:
                warnings.warn(
                    starting_value_warning, StartingValueWarning, stacklevel=2
                )
        if sv is None:
            sv = to_array_1d(
                np.hstack(
                    [
                        self.starting_values(),
                        sv_volatility,
                        d.starting_values(std_resids),
                    ]
                )
            )

        # 4. Estimate models using constrained optimization
        _callback_info["count"], _callback_info["iter"] = 0, 0
        if update_freq <= 0 or disp == "off":
            _callback_info["display"] = 2**31

        else:
            _callback_info["display"] = update_freq
        disp_flag = True if disp == "final" else False

        scale = self._parameter_scale(sv, resids, backcast, var_bounds)

        # The best point of the line searches, which is returned if the optimizer
        # fails at a worse one. A point that differs from the last point of a line
        # search in one parameter is a step of the numerical gradient.
        best: list[Any] = [np.inf, sv / scale]
        last = [sv / scale]

        def func(x: Float64Array1D, *args: Any) -> float:
            llf = self._loglikelihood(x * scale, *args)
            if np.count_nonzero(x != last[0]) != 1:
                last[0] = x.copy()
                if llf < best[0] and np.all(a.dot(x * scale) - b >= 0):
                    best[:] = llf, last[0]
            return llf

        args = (sigma2, backcast, var_bounds)
        ineq_constraints = constraint(a * scale, b)

        # Copy so that the caller's dict is not modified
        options = {} if options is None else dict(options)
        options.setdefault("disp", disp_flag)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                "Values in x were outside bounds during a minimize step",
                RuntimeWarning,
            )
            opt = minimize(  # type: ignore[call-overload]
                func,
                sv / scale,
                args=args,
                method="SLSQP",
                bounds=np.asarray(bounds, dtype=float) / scale[:, None],
                constraints=ineq_constraints,
                tol=tol,
                callback=_callback,
                options=options,
            )

        if opt.status != 0 and best[0] < opt.fun:
            opt.fun, opt.x = best
        if opt.status != 0 and show_warning:
            warnings.warn(
                convergence_warning.format(code=opt.status, string_message=opt.message),
                ConvergenceWarning,
                stacklevel=2,
            )

        # 5. Return results
        opt.x, opt.jac = opt.x * scale, opt.jac / scale  # Undo the scaling
        params = opt.x
        loglikelihood = -1.0 * opt.fun

        mp, vp, _ = self._parse_parameters(params)
        fit_warning = v._fit_warning(vp)
        if fit_warning is not None and show_warning:
            warnings.warn(fit_warning, ValueWarning, stacklevel=2)

        resids, vol = self._fitted_resids_variance(params, backcast, var_bounds)
        vol = cast("Float64Array1D", np.sqrt(vol))

        try:
            r2 = self._r2(mp, resids)
        except NotImplementedError:
            r2 = np.nan

        names = self._all_parameter_names()
        # Reshape resids and vol
        first_obs, last_obs = self._fit_indices
        resids_final = np.full(self._y.shape, np.nan, dtype=float)
        resids_final[first_obs:last_obs] = resids
        vol_final = np.full(self._y.shape, np.nan, dtype=float)
        vol_final[first_obs:last_obs] = vol

        fit_start, fit_stop = self._fit_indices
        model_copy = deepcopy(self)
        assert isinstance(r2, float)
        return ARCHModelResult(
            params,
            None,
            r2,
            resids_final,
            vol_final,
            cov_type,
            self._y_series,
            names,
            loglikelihood,
            self._is_pandas,
            opt,
            fit_start,
            fit_stop,
            model_copy,
        )

    @abstractmethod
    def parameter_names(self) -> list[str]:
        """
        Return the names of the parameters of the mean model.

        Returns
        -------
        names : list of str
            List of variable names for the mean model.
        """

    def starting_values(self) -> Float64Array1D:
        """
        Return starting values for the mean model.

        The starting values are often the same as the values returned from fit.

        Returns
        -------
        sv : ndarray
            Starting values.
        """
        return self._fit_no_arch_normal_errors_params()

    @cached_property
    @abstractmethod
    def num_params(self) -> int:
        """
        Number of parameters in the model.
        """

    @abstractmethod
    def simulate(
        self,
        params: ArrayLike1D | Sequence[float],
        nobs: int,
        burn: int = 500,
        initial_value: float | None = None,
        x: ArrayLike | None = None,
        initial_value_vol: float | None = None,
    ) -> pd.DataFrame:
        """
        Simulate data from the model.

        Parameters
        ----------
        params : array_like
            Parameters to use when simulating the model.  Parameter order is
            [mean volatility distribution]. Must have one finite element for
            each parameter of the model.
        nobs : int
            Length of series to simulate. Must be positive.
        burn : int, optional
            Number of values to simulate to initialize the model and remove
            dependence on initial values. Must not be negative.
        initial_value : float or array_like, optional
            Initial values to use when initializing the mean model.  The valid
            values depend on the mean model.
        x : array_like or DataFrame, optional
            Exogenous variables to include in the simulation, if the mean model
            includes exogenous variables.  The valid values depend on the mean
            model.
        initial_value_vol : float or array_like, optional
            An array or scalar to use when initializing the volatility process.
            It is not always a variance. The units depend on the volatility
            process, see
            :meth:`~arch.univariate.volatility.VolatilityProcess.simulate`.

        Returns
        -------
        simulated_data : DataFrame
            DataFrame with columns data containing the simulated values,
            volatility, containing the conditional volatility and errors
            containing the errors used in the simulation.

        Raises
        ------
        TypeError
            If ``nobs`` or ``burn`` is not an integer, or ``params`` cannot be
            converted to numbers.
        ValueError
            If ``nobs`` is not positive, ``burn`` is negative, or ``params`` does
            not have one finite element for each parameter of the model.
        """

    @abstractmethod
    def resids(
        self,
        params: Float64Array1D,
        y: ArrayLike1D | None = None,
        regressors: ArrayLike2D | None = None,
    ) -> ArrayLike1D:
        """
        Compute model residuals.

        Parameters
        ----------
        params : array_like
            Model parameters. Must have one finite element for each parameter of
            the mean model.
        y : array_like, optional
            Alternative values to use when computing model residuals.
        regressors : array_like, optional
            Alternative regressor values to use when computing model residuals.

        Returns
        -------
        resids : ndarray
            Model residuals.

        Raises
        ------
        TypeError
            If ``params``, ``y`` or ``regressors`` cannot be converted to numbers.
        ValueError
            If ``params`` does not have one finite element for each parameter of
            the mean model.
        """

    def compute_param_cov(
        self,
        params: Float64Array1D,
        backcast: float | Float64Array1D | None = None,
        robust: bool = True,
    ) -> Float64Array:
        r"""
        Compute parameter covariances using numerical derivatives.

        Parameters
        ----------
        params : array_like
            Model parameters. Must have one finite element for each parameter of
            the model.
        backcast : float or array_like, optional
            Value to use for pre-sample observations. Should measure
            :math:`\sigma^2_0` since model-specific non-linear transformations
            are applied to the value before computing the variance recursions.
            If not provided, the backcast stored in the model is used and, if
            the model has none, it is computed from the residuals. A float must
            be positive, and an array must contain finite values.
        robust : bool, optional
            Flag indicating whether to use robust standard errors (True) or
            classic MLE (False).

        Returns
        -------
        ndarray
            The covariance matrix of the parameters.

        Raises
        ------
        TypeError
            If ``params`` or ``backcast`` cannot be converted to numbers, or
            ``robust`` is not a bool.
        ValueError
            If ``params`` does not have one finite element for each parameter of
            the model, or ``backcast`` is not positive and finite.
        """
        num_params = int(
            self.num_params + self.volatility.num_params + self.distribution.num_params
        )
        params = check_array("params", params, ndim=1, shape=(num_params,))
        backcast = _check_backcast(backcast)
        robust = check_bool("robust", robust)
        resids = self.resids(self.starting_values())
        var_bounds = self.volatility.variance_bounds(resids)
        nobs = resids.shape[0]
        if backcast is None and self._backcast is None:
            backcast = self.volatility.backcast(resids)
            self._backcast = backcast
        elif backcast is None:
            backcast = self._backcast
        else:
            backcast = self.volatility.backcast_transform(
                self._rescale_backcast(backcast)
            )
        assert backcast is not None

        kwargs = {
            "sigma2": np.zeros(resids.shape[0], dtype=float),
            "backcast": backcast,
            "var_bounds": var_bounds,
            "individual": False,
        }

        scale = self._parameter_scale(params, resids, backcast, var_bounds)

        def func(x: Float64Array1D, **kwargs: Any) -> float | Float64Array1D:
            return self._loglikelihood(x * scale, **kwargs)

        hess = approx_hess(params / scale, func, kwargs=kwargs)
        hess /= nobs
        inv_hess = np.linalg.inv(hess)
        if robust:
            kwargs["individual"] = True
            scores = approx_fprime(
                params / scale, func, kwargs=kwargs
            )  # type: np.ndarray
            score_cov = np.cov(scores.T)
            param_cov = inv_hess.dot(score_cov).dot(inv_hess) / nobs
        else:
            param_cov = inv_hess / nobs
        return param_cov * np.outer(scale, scale)

    @abstractmethod
    def forecast(
        self,
        params: ArrayLike1D,
        horizon: int = 1,
        start: int | DateLike | None = None,
        align: ForecastAlignment = "origin",
        method: ForecastingMethod = "analytic",
        simulations: int = 1000,
        rng: Callable[[int | tuple[int, ...]], Float64Array] | None = None,
        random_state: np.random.RandomState | None = None,
        *,
        reindex: bool = False,
        x: dict[Label, ArrayLike] | ArrayLike | None = None,
    ) -> "ARCHModelForecast":
        """
        Construct forecasts from estimated model.

        Parameters
        ----------
        params : array_like
            Parameters required to forecast. Must be identical in
            shape to the parameters computed by fitting the model.
        horizon : int, optional
            Number of steps to forecast. Must be positive.
        start : int, str, date, datetime, datetime64, Timestamp or Period, optional
            First forecast origin. An integer must be in [-nobs, nobs], where a
            negative integer counts from the end of the input data. With an
            increasing, unique DatetimeIndex or PeriodIndex, a date within its
            range selects the first observation at or after that date.

            The default is the last observation of the data, including any added
            by ``append``. After a call to ``fit`` or ``fix`` that uses
            ``last_obs``, it is the last observation of that sample, until
            ``append`` resets the sample to all of the data or the model is fit
            again.

            The origin can be at most one observation before the first one in
            the estimation sample, so the earliest position is
            ``max(0, first_obs + hold_back - 1)``. By default, ``hold_back`` is
            the largest lag of ``y`` in the mean, or 0 if there are none. An
            earlier origin raises a ValueError. The volatility process does not
            affect this limit. Bootstrap forecasts can require a later origin.
        align : {"origin", "target", "horizon"}, optional
            With 'origin', row t contains forecasts made using data through t
            for t+1, t+2, ..., t+h. With 'target', row t contains the one-step
            forecast from t-1, the two-step forecast from t-2, and so on. This
            aligns forecasts with the corresponding observations. The options
            are case insensitive. 'horizon' is an alias of 'target'.
        method : {"analytic", "simulation", "bootstrap"}, optional
            Method to use when producing the forecast. The default is analytic.
            The method only affects the variance forecast generation.  Not all
            volatility models support all methods. In particular, volatility
            models that do not evolve in squares such as EGARCH or TARCH do not
            support the 'analytic' method for horizons > 1. Not case sensitive.
        simulations : int, optional
            Number of simulations to run when computing the forecast using
            either simulation or bootstrap. Must be positive for every method.
        rng : callable, optional
            Custom random number generator to use in simulation-based forecasts.
            Must produce random samples using the syntax `rng(size)` where size
            the 2-element tuple (simulations, horizon).
        random_state : RandomState, optional
            NumPy RandomState instance to use when method is 'bootstrap'.
        reindex : bool, optional
            Whether to use the full index of the original data and fill added
            rows with NaN. By default, the output index starts at the first
            forecast origin. The integers 0 and 1 are accepted as flags.

            .. versionchanged:: 6.2

               The default has been changed to False.

        x : dict of array_like or array_like, optional
            Values to use for exogenous regressors if any are included in the
            model. Three formats are accepted:

            * 2-d array-like: This format can be used when there is a single
              exogenous variable. The input must have shape (nforecast, horizon)
              or (nobs, horizon) where nforecast is the number of forecasting
              periods and nobs is the original shape of y. For example, if a
              single series of forecasts are made from the end of the sample
              with a horizon of 10, then the input can be (1, 10). Alternatively,
              if the original data had 1000 observations, then the input can be
              (1000, 10), and only the final row is used to produce forecasts.
              When using an (nobs, horizon) array, the values much be aligned
              so that all values in row t are all out-of-sample at time-t.
            * A dictionary of 2-d array-like: This format is identical to the
              previous except that the dictionary keys must match the names of
              the exog variables.  Requires that the exog variables were
              passed as a pandas DataFrame.
            * A 3-d NumPy array (or equivalent). In this format, each panel
              (0th axis) is a 2-d array that must have shape (nforecast, horizon)
              or (nobs,horizon). The array x[j] corresponds to the j-th column of
              the exogenous variables.

            Due to the complexity required to accommodate all scenarios, please
            see the example notebook that demonstrates the valid formats for
            x, and discusses alignment.

            .. versionadded:: 4.19

        Returns
        -------
        arch.univariate.base.ARCHModelForecast
            Container for forecasts. Key properties are ``mean``,
            ``variance`` and ``residual_variance``.

        Raises
        ------
        TypeError
            If ``horizon`` or ``simulations`` is not an integer, ``reindex`` is not
            a boolean or integer flag, ``rng`` is not callable, ``random_state``
            is not a RandomState, ``start`` is not an integer or a date, or
            ``align`` or ``method`` is not a string.
        ValueError
            If ``horizon`` or ``simulations`` is less than 1, ``params`` does not
            have one finite element for each parameter of the model, ``start``
            is outside the allowed range or gives a date that cannot be used
            with the index, ``reindex`` is an integer other than 0 or 1, or
            ``align`` or ``method`` is not one of the options.

        Notes
        -----
        If the model contains exogenous variables (``model.x is not None``),
        then `x` must be provided with the expected values of the exogenous
        variables for each step of the forecast horizon. Forecasts for any
        horizon are available.

        For example, with ``reindex=True`` and ``align='origin'``, the forecast
        at position [100, 2] uses data through ``y[100]`` to predict ``y[103]``
        three steps ahead. With ``align='target'``, the same forecast is at
        [103, 2] if that row exists.

        Examples
        --------
        >>> import pandas as pd
        >>> from arch import arch_model
        >>> am = arch_model(None,mean='har',lags=[1,5,22],vol='constant')
        >>> sim_data = am.simulate([0.1,0.4,0.3,0.2,1.0], 250)
        >>> sim_data.index = pd.date_range('2000-01-01',periods=250)
        >>> am = arch_model(sim_data['data'],mean='har',lags=[1,5,22],  vol='constant')
        >>> res = am.fit()
        >>> fig = res.hedgehog_plot()
        """


class _SummaryRepr:
    """Base class for returning summary as repr and str."""

    def summary(self) -> Summary:
        raise NotImplementedError("Subclasses must implement")

    def __repr__(self) -> str:
        out = self.__str__() + "\n"
        out += self.__class__.__name__
        out += f", id: {hex(id(self))}"
        return out

    def __str__(self) -> str:
        return self.summary().as_text()


class ARCHModelFixedResult(_SummaryRepr):
    """
    Results for fixed parameters for an ARCHModel model.

    Parameters
    ----------
    params : ndarray
        Estimated parameters.
    resid : ndarray
        Residuals from model.  Residuals have same shape as original data and
        contain nan-values in locations not used in estimation.
    volatility : ndarray
        Conditional volatility from model.
    dep_var : Series
        Dependent variable.
    names : list of str
        Model parameter names.
    loglikelihood : float
        Loglikelihood at specified parameters.
    is_pandas : bool
        Whether the original input was pandas.
    model : ARCHModel
        The model object used to estimate the parameters.

    Notes
    -----
    The results are created by ``ARCHModel.fix``. The arguments of the constructor
    are not validated.
    """

    def __init__(
        self,
        params: Float64Array1D,
        resid: Float64Array1D,
        volatility: Float64Array1D,
        dep_var: pd.Series,
        names: list[str],
        loglikelihood: float,
        is_pandas: bool,
        model: ARCHModel,
    ) -> None:
        self._params = params
        self._resid = resid
        self._is_pandas = is_pandas
        self._model = model
        self._datetime = dt.datetime.now()
        self._dep_var = dep_var
        self._dep_name = str(dep_var.name)
        self._names = list(names)
        self._loglikelihood = loglikelihood
        self._nobs = self.model._fit_y.shape[0]
        self._index = dep_var.index
        self._volatility = volatility

    def summary(self) -> Summary:
        """
        Construct a summary of the results from a fit model.

        Returns
        -------
        summary : statsmodels.iolib.summary.Summary
            Object that contains tables and facilitated export to text, html or
            latex.
        """
        # Summary layout
        # 1. Overall information
        # 2. Mean parameters
        # 3. Volatility parameters
        # 4. Distribution parameters
        # 5. Notes

        model = self.model
        model_name = model.name + " - " + model.volatility.name

        # Summary Header
        top_left = [
            ("Dep. Variable:", self._dep_name),
            ("Mean Model:", model.name),
            ("Vol Model:", model.volatility.name),
            ("Distribution:", model.distribution.name),
            ("Method:", "User-specified Parameters"),
            ("", ""),
            ("Date:", self._datetime.strftime("%a, %b %d %Y")),
            ("Time:", self._datetime.strftime("%H:%M:%S")),
        ]

        top_right = [
            ("R-squared:", "--"),
            ("Adj. R-squared:", "--"),
            ("Log-Likelihood:", f"{self.loglikelihood:#10.6g}"),
            ("AIC:", f"{self.aic:#10.6g}"),
            ("BIC:", f"{self.bic:#10.6g}"),
            ("No. Observations:", f"{self._nobs}"),
            ("", ""),
            ("", ""),
        ]

        title = model_name + " Model Results"
        stubs = []
        vals = []
        for stub, val in top_left:
            stubs.append(stub)
            vals.append([val])
        table = SimpleTable(vals, txt_fmt=fmt_2cols, title=title, stubs=stubs)

        # create summary table instance
        smry = Summary()
        # Top Table
        # Parameter table
        fmt = fmt_2cols
        fmt["data_fmts"][1] = "%18s"

        top_right = [("%-21s" % ("  " + k), v) for k, v in top_right]
        stubs = []
        vals = []
        for stub, val in top_right:
            stubs.append(stub)
            vals.append([val])
        table.extend_right(SimpleTable(vals, stubs=stubs))
        smry.tables.append(table)

        stubs = list(self._names)
        header = ["coef"]
        param_table_data = [[format_float_fixed(param, 10, 4)] for param in self.params]

        mc = self.model.num_params
        vc = self.model.volatility.num_params
        dc = self.model.distribution.num_params
        counts = (mc, vc, dc)
        titles = ("Mean Model", "Volatility Model", "Distribution")
        total = 0
        for title, count in zip(titles, counts, strict=False):
            if count == 0:
                continue

            table_data = param_table_data[total : total + count]
            table_stubs = stubs[total : total + count]
            total += count
            table = SimpleTable(
                table_data,
                stubs=table_stubs,
                txt_fmt=fmt_params,
                headers=header,
                title=title,
            )
            smry.tables.append(table)

        extra_text = [
            "Results generated with user-specified parameters.",
            "Std. errors not available when the model is not estimated, ",
        ]
        smry.add_extra_txt(extra_text)
        return smry

    @cached_property
    def model(self) -> ARCHModel:
        """
        Model instance used to produce the fit.
        """
        return self._model

    @cached_property
    def loglikelihood(self) -> float:
        """Model loglikelihood."""
        return self._loglikelihood

    @cached_property
    def aic(self) -> float:
        """
        Akaike Information Criteria.

        -2 * loglikelihood + 2 * num_params
        """
        return -2 * self.loglikelihood + 2 * self.num_params

    @cached_property
    def num_params(self) -> int:
        """Number of parameters in model."""
        return len(self.params)

    @cached_property
    def bic(self) -> float:
        """
        Schwarz/Bayesian Information Criteria.

        -2 * loglikelihood + log(nobs) * num_params
        """
        return -2 * self.loglikelihood + np.log(self.nobs) * self.num_params

    @cached_property
    def params(self) -> pd.Series:
        """Model parameters."""
        return pd.Series(self._params, index=self._names, name="params")

    @cached_property
    def conditional_volatility(self) -> Float64Array1D | pd.Series:
        """
        Estimated conditional volatility.

        Returns
        -------
        conditional_volatility : ndarray or Series
            Array with nobs elements containing the conditional volatility (square
            root of conditional variance).  The values are aligned with the
            input data so that the value in the t-th position is the variance
            of t-th error, which is computed using time-(t-1) information.
        """
        if self._is_pandas:
            return pd.Series(self._volatility, name="cond_vol", index=self._index)
        else:
            return self._volatility

    @cached_property
    def nobs(self) -> int:
        """
        Number of data points used to estimate model.
        """
        return self._nobs

    @cached_property
    def resid(self) -> Float64Array1D | pd.Series:
        """
        Model residuals.
        """
        if self._is_pandas:
            return pd.Series(self._resid, name="resid", index=self._index)
        else:
            return self._resid

    @cached_property
    def std_resid(self) -> Float64Array1D | pd.Series:
        """
        Standardized residuals, the residuals divided by the conditional volatility.
        """
        std_res = self.resid / self.conditional_volatility
        if isinstance(std_res, pd.Series):
            std_res.name = "std_resid"
        return std_res

    @cached_property
    def excess_kurtosis(self) -> float:
        """
        Sample excess kurtosis of standardized residuals.
        """
        return _excess_kurtosis(self.std_resid)

    def hill_estimator(self, k: int | None = None) -> float:
        """
        Compute the Hill tail-index estimator of standardized residuals.

        Parameters
        ----------
        k : int, optional
            Number of upper order statistics to use. If not provided, uses
            ``int(sqrt(n))`` where ``n`` is the number of finite standardized
            residuals. Must be at least 1 and less than the number of non-zero
            finite standardized residuals.

        Returns
        -------
        float
            Inverse Hill estimate of the tail index.

        Raises
        ------
        TypeError
            If ``k`` is not an integer.
        ValueError
            If ``k`` is outside the allowed range.
        """
        return _hill_estimator(self.std_resid, k)

    def var_ratio(self, p: float | None = None) -> float:
        """
        Compute the ratio of Gaussian VaR to model-distribution VaR.

        Parameters
        ----------
        p : float, optional
            The probability of an exception that the VaR is designed for, which
            is the size of the tail, in the open interval (0, 0.5). It is 0.05
            for a 95% VaR and 0.01 for a 99% VaR. The default is 0.001, a 99.9%
            VaR.

        Returns
        -------
        float
            Ratio of the Gaussian left-tail VaR to the VaR implied by the
            fitted model distribution.

        Raises
        ------
        TypeError
            If ``p`` is not a real number.
        ValueError
            If ``p`` is not in (0, 0.5).
        """
        p = _tail_probability(p)
        _, _, dp = self.model._parse_parameters(self._params)
        return _var_ratio(p, distribution=self.model.distribution, parameters=dp)

    def plot(
        self, annualize: str | None = None, scale: float | None = None
    ) -> "Figure":
        """
        Plot standardized residuals and conditional volatility.

        Parameters
        ----------
        annualize : {"d", "w", "m"}, optional
            String containing frequency of data that indicates plot should
            contain annualized volatility.  Supported values are 'd' (daily),
            'w' (weekly) and 'm' (monthly), which scale variance by 252, 52,
            and 12, respectively. Not case sensitive.
        scale : float, optional
            Value to use when scaling returns to annualize.  If scale is
            provided, annualize is not used, and the value in scale is used.
            Must be finite and positive.

        Returns
        -------
        fig : Figure
            Handle to the figure.

        Raises
        ------
        TypeError
            If ``annualize`` is not a string or ``scale`` is not a real number.
        ValueError
            If ``annualize`` is not one of the options, even if ``scale`` is
            provided, or ``scale`` is not finite and positive.

        Examples
        --------
        >>> from arch import arch_model
        >>> am = arch_model(None)
        >>> sim_data = am.simulate([0.0, 0.01, 0.07, 0.92], 2520)
        >>> am = arch_model(sim_data['data'])
        >>> res = am.fit(update_freq=0, disp='off')
        >>> fig = res.plot()

        Produce a plot with annualized volatility

        >>> fig = res.plot(annualize='d')

        Override the usual scale of 252 to use 360 for an asset that trades
        most days of the year

        >>> fig = res.plot(scale=360)
        """
        from matplotlib.axes import Axes  # noqa: PLC0415
        from matplotlib.pyplot import figure  # noqa: PLC0415

        scales = {"d": 252, "w": 52, "m": 12}
        if annualize is not None:
            annualize = check_option("annualize", annualize, tuple(scales))
        scale = check_float(
            "scale", scale, lower=0, inclusive="neither", allow_none=True
        )

        def _set_tight_x(axis: Axes, index: pd.Index) -> None:
            try:
                axis.set_xlim(index[0], index[-1])
            except ValueError:
                pass

        fig = figure()
        index = _plot_index(self._index)

        ax = fig.add_subplot(2, 1, 1)
        ax.plot(index.values, self.resid / self.conditional_volatility)
        ax.set_title("Standardized Residuals")
        ax.set_xticklabels([])
        _set_tight_x(ax, index)

        ax = fig.add_subplot(2, 1, 2)
        vol = self.conditional_volatility
        title = "Annualized Conditional Volatility"
        if scale is not None:
            vol = vol * np.sqrt(scale)
        elif annualize is not None:
            vol = vol * np.sqrt(scales[annualize])
        else:
            title = "Conditional Volatility"

        ax.plot(index.values, vol)
        _set_tight_x(ax, index)
        ax.set_title(title)

        return fig

    def forecast(
        self,
        params: ArrayLike1D | None = None,
        horizon: int = 1,
        start: int | DateLike | None = None,
        align: ForecastAlignment = "origin",
        method: ForecastingMethod = "analytic",
        simulations: int = 1000,
        rng: Callable[[int | tuple[int, ...]], Float64Array] | None = None,
        random_state: np.random.RandomState | None = None,
        *,
        reindex: bool = False,
        x: dict[Label, ArrayLike] | ArrayLike | None = None,
    ) -> "ARCHModelForecast":
        """
        Construct forecasts from estimated model.

        Parameters
        ----------
        params : array_like, optional
            Alternative parameters to use.  If not provided, the parameters
            estimated when fitting the model are used.  Must be identical in
            shape to the parameters computed by fitting the model.
        horizon : int, optional
            Number of steps to forecast. Must be positive.
        start : int, str, date, datetime, datetime64, Timestamp or Period, optional
            First forecast origin. An integer must be in [-nobs, nobs], where a
            negative integer counts from the end of the input data. With an
            increasing, unique DatetimeIndex or PeriodIndex, a date within its
            range selects the first observation at or after that date.

            The default is the last observation used in estimation. Appending
            observations to the original model does not change it.

            The origin can be at most one observation before the first one used
            in estimation, so the earliest position is
            ``max(0, first_obs + hold_back - 1)``. By default, ``hold_back`` is
            the largest lag of ``y`` in the mean, or 0 if there are none. An
            earlier origin raises a ValueError. The volatility process does not
            affect this limit. Bootstrap forecasts can require a later origin.
        align : {"origin", "target", "horizon"}, optional
            With 'origin', row t contains forecasts made using data through t
            for t+1, t+2, ..., t+h. With 'target', row t contains the one-step
            forecast from t-1, the two-step forecast from t-2, and so on. This
            aligns forecasts with the corresponding observations. The options
            are case insensitive. 'horizon' is an alias of 'target'.
        method : {"analytic", "simulation", "bootstrap"}, optional
            Method to use when producing the forecast. The default is analytic.
            The method only affects the variance forecast generation, except in
            :class:`~arch.univariate.ARCHInMean` models, where it also affects the
            mean.  Not all volatility models support all methods. In particular,
            volatility models that do not evolve in squares such as EGARCH or TARCH,
            and ARCHInMean models with a form other than "var", do not support the
            'analytic' method for horizons > 1. Not case sensitive.
        simulations : int, optional
            Number of simulations to run when computing the forecast using
            either simulation or bootstrap. Must be positive for every method.
        rng : callable, optional
            Custom random number generator to use in simulation-based forecasts.
            Must produce random samples using the syntax `rng(size)` where size
            the 2-element tuple (simulations, horizon).
        random_state : RandomState, optional
            NumPy RandomState instance to use when method is 'bootstrap'.
        reindex : bool, optional
            Whether to use the full index of the original data and fill added
            rows with NaN. By default, the output index starts at the first
            forecast origin. The integers 0 and 1 are accepted as flags.

            .. versionchanged:: 6.2

               The default has been changed to False.

        x : dict of array_like or array_like, optional
            Values to use for exogenous regressors if any are included in the
            model. Three formats are accepted:

            * 2-d array-like: This format can be used when there is a single
              exogenous variable. The input must have shape (nforecast, horizon)
              or (nobs, horizon) where nforecast is the number of forecasting
              periods and nobs is the original shape of y. For example, if a
              single series of forecasts are made from the end of the sample
              with a horizon of 10, then the input can be (1, 10). Alternatively,
              if the original data had 1000 observations, then the input can be
              (1000, 10), and only the final row is used to produce forecasts.
            * A dictionary of 2-d array-like: This format is identical to the
              previous except that the dictionary keys must match the names of
              the exog variables.  Requires that the exog variables were passed
              as a pandas DataFrame.
            * A 3-d NumPy array (or equivalent). In this format, each panel
              (0th axis) is a 2-d array that must have shape (nforecast, horizon)
              or (nobs,horizon). The array x[j] corresponds to the j-th column of
              the exogenous variables.

            Due to the complexity required to accommodate all scenarios, please
            see the example notebook that demonstrates the valid formats for
            x.

            .. versionadded:: 4.19

        Returns
        -------
        arch.univariate.base.ARCHModelForecast
            Container for forecasts. Key properties are ``mean``,
            ``variance`` and ``residual_variance``.

        Raises
        ------
        TypeError
            If ``horizon`` or ``simulations`` is not an integer, ``reindex`` is not
            a boolean or integer flag, ``rng`` is not callable, ``random_state``
            is not a RandomState, ``start`` is not an integer or a date, or
            ``align`` or ``method`` is not a string.
        ValueError
            If ``horizon`` or ``simulations`` is less than 1, ``params`` does not
            have one finite element for each parameter of the model, ``start``
            is outside the allowed range or gives a date that cannot be used
            with the index, ``reindex`` is an integer other than 0 or 1, or
            ``align`` or ``method`` is not one of the options.

        Notes
        -----
        If the model contains exogenous variables (``model.x is not None``),
        then `x` must be provided with the expected values of the exogenous
        variables for each step of the forecast horizon. Forecasts for any
        horizon are available.

        For example, with ``reindex=True`` and ``align='origin'``, the forecast
        at position [100, 2] uses data through ``y[100]`` to predict ``y[103]``
        three steps ahead. With ``align='target'``, the same forecast is at
        [103, 2] if that row exists.
        """
        nobs = int(self.model._y.shape[0])
        if params is None:
            params = self._params
        else:
            params = check_array(
                "params", params, ndim=1, shape=(np.asarray(self._params).size,)
            )
        horizon = check_int("horizon", horizon, lower=1)
        start = check_index("start", start, nobs, index=self._index)
        align = cast(
            "Literal['origin', 'target']",
            _check_align(align),
        )
        method = cast(
            "ForecastingMethod",
            check_option("method", method, ("analytic", "simulation", "bootstrap")),
        )
        simulations = check_int("simulations", simulations, lower=1)
        rng = check_callable("rng", rng, allow_none=True)
        random_state = check_instance(
            "random_state", random_state, np.random.RandomState, allow_none=True
        )
        reindex = check_bool("reindex", reindex)
        return self.model.forecast(
            params,
            horizon,
            start,
            align,
            method,
            simulations,
            rng,
            random_state,
            reindex=reindex,
            x=x,
        )

    def hedgehog_plot(
        self,
        params: ArrayLike1D | None = None,
        horizon: int = 10,
        step: int = 10,
        start: int | DateLike | None = None,
        plot_type: Literal["volatility", "mean"] = "volatility",
        method: ForecastingMethod = "analytic",
        simulations: int = 1000,
    ) -> "Figure":
        """
        Plot forecasts from estimated model.

        Parameters
        ----------
        params : array_like, optional
            Alternative parameters to use.  If not provided, the parameters
            computed by fitting the model are used.  Must be 1-d and identical
            in shape to the parameters computed by fitting the model.
        horizon : int, optional
            Number of steps to forecast. Must be positive.
        step : int, optional
            Number of forecasts to skip between spines. Must be positive.
        start : int, datetime or str, optional
            An integer, datetime or str indicating the first observation to
            produce the forecast for.  Datetimes can only be used with pandas
            inputs that have a datetime index.  Strings must be convertible
            to a date time, such as in '1945-01-01'.  If not provided, the start
            is set to the earliest forecastable date. An integer must be in
            [-nobs, nobs], and a date must be in the index. A negative integer
            counts from the end, as in Python indexing, so that ``start=-1`` is
            the last observation.
        plot_type : {"volatility", "mean"}, optional
            Quantity to plot, the forecast volatility or the forecast mean. Not case
            sensitive.
        method : {"analytic", "simulation", "bootstrap"}, optional
            Method to use when producing the forecast. The default is analytic.
            The method only affects the variance forecast generation, except in
            :class:`~arch.univariate.ARCHInMean` models, where it also affects the
            mean.  Not all volatility models support all methods. In particular,
            volatility models that do not evolve in squares such as EGARCH or TARCH,
            and ARCHInMean models with a form other than "var", do not support the
            'analytic' method for horizons > 1. For these models,
            hedgehog_plot raises a ValueError unless horizon is 1 or method is
            'simulation' or 'bootstrap'. Not case sensitive.
        simulations : int, optional
            Number of simulations to run when computing the forecast using
            either simulation or bootstrap. Must be positive.

        Returns
        -------
        fig : Figure
            Handle to the figure.

        Raises
        ------
        TypeError
            If ``horizon``, ``step`` or ``simulations`` is not an integer, or
            ``start`` is not an integer or a date.
        ValueError
            If ``horizon``, ``step`` or ``simulations`` is less than 1, ``params``
            does not have one finite element for each parameter of the model,
            ``start`` is outside the sample, or ``plot_type`` or ``method`` is not
            one of the options.

        Examples
        --------
        >>> import pandas as pd
        >>> from arch import arch_model
        >>> am = arch_model(None,mean='har',lags=[1,5,22],vol='constant')
        >>> sim_data = am.simulate([0.1,0.4,0.3,0.2,1.0], 250)
        >>> sim_data.index = pd.date_range('2000-01-01',periods=250)
        >>> am = arch_model(sim_data['data'],mean='har',lags=[1,5,22],  vol='constant')
        >>> res = am.fit()
        >>> fig = res.hedgehog_plot(plot_type='mean')
        """
        import matplotlib.pyplot as plt  # noqa: PLC0415

        plot_mean = (
            check_option("plot_type", plot_type, ("volatility", "mean")) == "mean"
        )
        method = cast(
            "ForecastingMethod",
            check_option("method", method, ("analytic", "simulation", "bootstrap")),
        )
        horizon = check_int("horizon", horizon, lower=1)
        step = check_int("step", step, lower=1)
        simulations = check_int("simulations", simulations, lower=1)
        start = check_index(
            "start", start, int(self.model._y.shape[0]), index=self._index
        )
        if params is not None:
            params = check_array(
                "params", params, ndim=1, shape=(np.asarray(self._params).size,)
            )
        search_start = start is None
        if start is None:
            # The earliest origin for which the model can produce a forecast
            start = max(0, self.model._fit_indices[0] - 1)
        while True:
            try:
                forecasts = self.forecast(
                    params,
                    horizon,
                    start,
                    method=method,
                    simulations=simulations,
                    reindex=True,
                )
                break
            except ValueError:
                # Only bootstrap forecasts depend on the origin: they need a
                # minimum number of initial observations. Any other error does
                # not depend on start and is raised.
                if not (
                    search_start
                    and method == "bootstrap"
                    and start < self.model._y.shape[0] - 1
                ):
                    raise
                start += 1

        fig, ax = plt.subplots(1, 1)
        plot_index = _plot_index(self._dep_var.index)
        use_date = isinstance(plot_index, pd.DatetimeIndex)
        plot_fn: Callable[..., Any] = ax.plot
        if MPL_LT_310 and hasattr(ax, "plot_date") and use_date:

            def _plot_date(
                x: Any, y: Any, linestyle: str = "-", marker: str = "", **kwargs: Any
            ) -> Any:
                # The default fmt of plot_date, "o", conflicts with the linestyle and
                # marker keywords, so the style is passed as fmt
                return ax.plot_date(x, y, fmt=linestyle + marker, **kwargs)

            plot_fn = _plot_date
        x_values = np.array(plot_index)
        if plot_mean:
            # The forecasts are in the units of the rescaled data
            y_values = self.model.scale * np.asarray(self._dep_var)
        else:
            y_values = np.asarray(self.conditional_volatility)

        plot_fn(x_values, y_values, linestyle="-", marker="")
        valid_obs = np.where(np.logical_not(np.isnan(forecasts.mean)))[0]
        spines = []
        if valid_obs.size > 0:
            first_obs = int(np.min(valid_obs))
            t = forecasts.mean.shape[0]
            for i in range(first_obs, t, step):
                if i + horizon + 1 > x_values.shape[0]:
                    continue
                temp_x = x_values[i : i + horizon + 1]
                if plot_mean:
                    spine_data = np.asarray(forecasts.mean.iloc[i], dtype=float)
                else:
                    spine_data = np.asarray(
                        np.sqrt(forecasts.variance.iloc[i]), dtype=float
                    )
                temp_y = np.hstack([y_values[i], spine_data])
                line = plot_fn(temp_x, temp_y, linewidth=3, linestyle="-", marker="")
                spines.append(line)
        if spines:
            color = spines[0][0].get_color()
            for spine in spines[1:]:
                spine[0].set_color(color)
        plot_title = "Mean" if plot_mean else "Volatility"
        ax.set_title(self._dep_name + " " + plot_title + " Forecast Hedgehog Plot")

        return fig

    def arch_lm_test(
        self, lags: int | None = None, standardized: bool = False
    ) -> WaldTestStatistic:
        r"""
        Perform an ARCH LM test for conditional heteroskedasticity.

        Parameters
        ----------
        lags : int, optional
            Number of lags to include in the model. Must be a positive integer
            (a Python or NumPy integer; floats and Booleans are rejected).
            If not specified, uses $\lceil 12 (T/100)^{1/4} \rceil$, where T
            is the number of non-missing residuals. In all cases the number of
            lags is limited to $\lfloor T/2 \rfloor - 1$.
        standardized : bool, optional
            Flag indicating to test the model residuals divided by their
            conditional standard deviations.  If False, directly tests the
            estimated residuals.

        Returns
        -------
        result : arch.utility.testing.WaldTestStatistic
            Result of ARCH-LM test.

        Raises
        ------
        TypeError
            If ``lags`` is not an integer or ``standardized`` is not a bool.
        ValueError
            If ``lags`` is less than 1 or there are fewer than 3 non-missing
            residuals.

        Notes
        -----
        The test statistic is :math:`T R^2`, where :math:`R^2` is the
        coefficient of determination from the auxiliary regression of the
        squared residuals on a constant and their own lags, and :math:`T` is
        the total number of non-missing residuals. The regression uses the
        :math:`T - \text{lags}` observations for which all lags are available,
        so the statistic is :math:`T/(T-\text{lags})` times the statistic that
        scales :math:`R^2` by the number of observations in the regression, as
        in :func:`statsmodels.stats.diagnostic.het_arch`. The statistic has an
        asymptotic :math:`\chi^2_{\text{lags}}` distribution under the null.
        The auxiliary regression is estimated with the squared residuals and
        their lags centered on their means, which does not change :math:`R^2`.
        """
        lags = check_int("lags", lags, lower=1, allow_none=True)
        standardized = check_bool("standardized", standardized)
        resids = self.resid
        if standardized:
            resids = resids / np.asarray(self.conditional_volatility)
        # GH 599: drop missing observations
        resids = resids[~np.isnan(resids)]
        nobs = resids.shape[0]
        resid2 = resids**2
        lags = (
            int(np.ceil(12.0 * np.power(nobs / 100.0, 1 / 4.0)))
            if lags is None
            else lags
        )
        lags = max(min(resids.shape[0] // 2 - 1, lags), 1)
        if resid2.shape[0] < 3:
            raise ValueError("Test requires at least 3 non-nan observations")
        lag, lead = lagmat(resid2, lags, "both", "sep", False)
        lag = add_constant(lag)
        # The R-squared does not depend on centering the lags
        res = centered_ols(lead, lag)
        stat = nobs * res.rsquared
        test_type = "R" if not standardized else "Standardized r"
        null = f"{test_type}esiduals are homoskedastic."
        alt = f"{test_type}esiduals are conditionally heteroskedastic."
        return WaldTestStatistic(
            stat, df=lags, null=null, alternative=alt, name="ARCH-LM Test"
        )


class ARCHModelResult(ARCHModelFixedResult):
    """
    Results from estimation of an ARCHModel model.

    Parameters
    ----------
    params : ndarray
        Estimated parameters.
    param_cov : ndarray or None
        Estimated variance-covariance matrix of params.  If none, calls method
        to compute variance from model when parameter covariance is first used
        from result.
    r2 : float
        Model R-squared.
    resid : ndarray
        Residuals from model.  Residuals have same shape as original data and
        contain nan-values in locations not used in estimation.
    volatility : ndarray
        Conditional volatility from model.
    cov_type : str
        String describing the covariance estimator used.
    dep_var : Series
        Dependent variable.
    names : list of str
        Model parameter names.
    loglikelihood : float
        Loglikelihood at estimated parameters.
    is_pandas : bool
        Whether the original input was pandas.
    optim_output : OptimizeResult
        Result of log-likelihood optimization.
    fit_start : int
        Integer index of the first observation used to fit the model.
    fit_stop : int
        Integer index of the last observation used to fit the model using
        slice notation `fit_start:fit_stop`.
    model : ARCHModel
        The model object used to estimate the parameters.

    Notes
    -----
    The results are created by ``ARCHModel.fit``. The arguments of the constructor
    are not validated.
    """

    def __init__(
        self,
        params: Float64Array1D,
        param_cov: Float64Array | None,
        r2: float,
        resid: Float64Array1D,
        volatility: Float64Array1D,
        cov_type: str,
        dep_var: pd.Series,
        names: list[str],
        loglikelihood: float,
        is_pandas: bool,
        optim_output: OptimizeResult,
        fit_start: int,
        fit_stop: int,
        model: ARCHModel,
    ) -> None:
        super().__init__(
            params, resid, volatility, dep_var, names, loglikelihood, is_pandas, model
        )

        self._fit_indices = (fit_start, fit_stop)
        self._param_cov = param_cov
        self._r2 = r2
        self.cov_type: str = cov_type
        self._optim_output = optim_output

    @cached_property
    def scale(self) -> float:
        """
        The scale applied to the original data before estimating the model.

        If scale=1.0, the the data have not been rescaled.  Otherwise, the
        model parameters have been estimated on scale * y.
        """
        return self.model.scale

    def li_mak_test(self, lags: int | None = None) -> WaldTestStatistic:
        r"""
        Li-Mak test for remaining ARCH effects in the standardized residuals.

        Tests that the first ``lags`` autocorrelations of the squared standardized
        residuals are all zero. The test accounts for the estimation of the model
        parameters, which makes these autocorrelations less variable than those of
        the true errors.

        Parameters
        ----------
        lags : int, optional
            Number of autocorrelations to include. Must be at least 1 and less than
            the number of observations used to estimate the model, T. If not
            specified, uses :math:`\lceil 12 (T/100)^{1/4} \rceil`, limited to
            :math:`\lfloor T/2 \rfloor - 1`.

        Returns
        -------
        result : arch.utility.testing.WaldTestStatistic
            Result of the Li-Mak test.

        Raises
        ------
        TypeError
            If ``lags`` is not an integer.
        ValueError
            If ``lags`` is less than 1 or is not less than the number of
            observations used to estimate the model.

        See Also
        --------
        arch_lm_test
            Test for ARCH effects in the residuals, or the standardized residuals,
            that ignores the estimation of the parameters.

        Notes
        -----
        The test statistic is :math:`T \hat{r}^\prime \hat{V}^{-1} \hat{r}`, where
        :math:`\hat{r}` contains the autocorrelations and :math:`\hat{V}` estimates
        the covariance of :math:`\sqrt{T}\hat{r}` when the errors are independent and
        identically distributed. The statistic has an asymptotic
        :math:`\chi^2_{\text{lags}}` distribution under the null. A test that ignores
        the estimation of the parameters, such as ``arch_lm_test`` with
        ``standardized=True``, rejects a correctly specified model too rarely if the
        errors are normal. Both reject somewhat too often if the errors have fat tails
        and ``lags`` is large.

        Li and Mak [1]_ derive :math:`V` for normal errors and the parameters of the
        conditional variance. Here it allows for all estimated parameters, including
        those of the mean and the distribution, and the errors do not need to have
        the distribution of the model. If no parameters are estimated, the statistic
        is close to that of ``arch_lm_test`` with ``standardized=True``.

        References
        ----------
        .. [1] Li, W. K. and Mak, T. K. (1994). On the Squared Residual
               Autocorrelations in Non-Linear Time Series with Conditional
               Heteroskedasticity. *Journal of Time Series Analysis*,
               15(6), 627-636.

        Examples
        --------
        >>> from arch import arch_model
        >>> from arch.data.sp500 import load
        >>> returns = 100 * load()["Adj Close"].pct_change().dropna()
        >>> res = arch_model(returns).fit(disp="off")
        >>> li_mak = res.li_mak_test(lags=10)
        """
        z = np.asarray(self.std_resid, dtype=float)
        z = to_array_1d(z[~np.isnan(z)])
        nobs = z.shape[0]
        lags = check_int("lags", lags, lower=1, upper=nobs - 1, allow_none=True)
        if lags is None:
            lags = int(np.ceil(12.0 * np.power(nobs / 100.0, 1 / 4.0)))
            lags = min(lags, nobs // 2 - 1)
        z2 = z**2 - np.mean(z**2)
        z2_var = z2.dot(z2) / nobs
        z2_lags = lagmat(z2, lags, "forward")
        autocorr = z2 @ z2_lags / (nobs * z2_var)
        if self.params.shape[0] > 0:
            cov = self._squared_autocorr_cov(z, z2, z2_lags / z2_var)
        else:
            cov = z2_lags.T @ z2_lags / (nobs * z2_var)
        stat = nobs * autocorr @ np.linalg.solve(cov, autocorr)
        return WaldTestStatistic(
            float(stat),
            df=lags,
            null="Squared standardized residuals are uncorrelated.",
            alternative="Squared standardized residuals are autocorrelated.",
            name="Li-Mak Test",
        )

    def _squared_autocorr_cov(
        self, z: Float64Array1D, z2: Float64Array1D, z2_lags: Float64Array2D
    ) -> Float64Array2D:
        """
        Covariance of the autocorrelations of the squared standardized residuals

        Parameters
        ----------
        z
            Standardized residuals
        z2
            Squared standardized residuals minus their mean
        z2_lags
            Lags of z2, with zeros before the first observation, divided by the
            variance of z2

        Returns
        -------
        cov
            Covariance of the autocorrelations times the square root of the number
            of observations, which includes the effect of the estimated parameters

        Notes
        -----
        The effect of observation t on the autocorrelations, directly and through the
        estimated parameters, is the sum of products of a function of the error at t
        and a function of the past. The moments of the two are estimated separately,
        as the error is independent of the past under the null. The moments of the
        products would need far more observations if the errors have fat tails.
        """
        model = self.model
        nobs, lags = z2_lags.shape
        params = to_array_1d(self.params)
        dist_params = model._parse_parameters(params)[2]
        resids = model.resids(model.starting_values())
        var_bounds = model.volatility.variance_bounds(resids)
        backcast = model._backcast
        if backcast is None:
            backcast = model.volatility.backcast(resids)
        scale = model._parameter_scale(params, resids, backcast, var_bounds)

        def neg_llf(x: Float64Array1D) -> float:
            sigma2 = np.zeros(nobs)
            return model._loglikelihood(x * scale, sigma2, backcast, var_bounds)

        def resids_log_var(x: Float64Array1D) -> Float64Array2D:
            e, sigma2 = model._fitted_resids_variance(x * scale, backcast, var_bounds)
            return np.column_stack((e, np.log(sigma2)))

        def neg_llf_errors(x: Float64Array1D) -> float | Float64Array1D:
            # Parameters of the distribution and a shift of the standardized residuals
            dist = model.distribution
            return -dist.loglikelihood(x[:-1], z + x[-1], np.ones(nobs), True)

        x = params / scale
        hess = approx_hess(x, neg_llf) / nobs
        vol = np.exp(resids_log_var(x)[:, 1] / 2)
        jac = approx_fprime(x, resids_log_var, centered=True)
        d_mean, d_log_var = jac.reshape((2, nobs, x.shape[0]))
        d_mean = d_mean / vol[:, None]
        scores = approx_fprime(np.r_[dist_params, 0.0], neg_llf_errors, centered=True)
        scores = scores.reshape((nobs, dist_params.shape[0] + 1))
        d_z = scores[:, -1]

        # Change in the autocorrelations for a change in the score of each parameter
        loadings = np.linalg.solve(hess, d_log_var.T @ z2_lags / nobs)
        errors = np.column_stack((z2, (1 - z * d_z) / 2, d_z, scores[:, :-1]))
        past = [z2_lags, d_log_var @ loadings, d_mean @ loadings]
        first = x.shape[0] - dist_params.shape[0]
        past.extend(np.tile(loading, (nobs, 1)) for loading in loadings[first:])
        weighted = np.tensordot(errors.T @ errors / nobs, np.array(past), axes=1)
        return np.vstack(past).T @ weighted.reshape((-1, lags)) / nobs

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        """
        Compute parameter confidence intervals.

        Parameters
        ----------
        alpha : float, optional
            Size (prob.) to use when constructing the confidence interval. Must be
            finite and in (0, 1).

        Returns
        -------
        ci : DataFrame
            Array where the ith row contains the confidence interval  for the
            ith parameter.

        Raises
        ------
        TypeError
            If ``alpha`` is not a real number.
        ValueError
            If ``alpha`` is not in (0, 1).
        """
        alpha = check_float("alpha", alpha, lower=0, upper=1, inclusive="neither")
        cv = stats.norm.ppf(1.0 - alpha / 2.0)
        se = self.std_err
        params = self.params

        return pd.DataFrame(
            np.vstack((params - cv * se, params + cv * se)).T,
            columns=["lower", "upper"],
            index=self._names,
        )

    def summary(self) -> Summary:
        """
        Construct a summary of the results from a fit model.

        Returns
        -------
        summary : statsmodels.iolib.summary.Summary
            Object that contains tables and facilitated export to text, html or
            latex.
        """
        # Summary layout
        # 1. Overall information
        # 2. Mean parameters
        # 3. Volatility parameters
        # 4. Distribution parameters
        # 5. Notes

        model = self.model
        model_name = model.name + " - " + model.volatility.name

        # Summary Header
        top_left = [
            ("Dep. Variable:", self._dep_name),
            ("Mean Model:", model.name),
            ("Vol Model:", model.volatility.name),
            ("Distribution:", model.distribution.name),
            ("Method:", "Maximum Likelihood"),
            ("", ""),
            ("Date:", self._datetime.strftime("%a, %b %d %Y")),
            ("Time:", self._datetime.strftime("%H:%M:%S")),
        ]

        top_right = [
            ("R-squared:", f"{self.rsquared:#8.3f}"),
            ("Adj. R-squared:", f"{self.rsquared_adj:#8.3f}"),
            ("Log-Likelihood:", f"{self.loglikelihood:#10.6g}"),
            ("AIC:", f"{self.aic:#10.6g}"),
            ("BIC:", f"{self.bic:#10.6g}"),
            ("No. Observations:", f"{self._nobs}"),
            ("Df Residuals:", f"{self.nobs - self.model.num_params}"),
            ("Df Model:", f"{self.model.num_params}"),
        ]

        title = model_name + " Model Results"
        stubs = []
        vals = []
        for stub, val in top_left:
            stubs.append(stub)
            vals.append([val])
        table = SimpleTable(vals, txt_fmt=fmt_2cols, title=title, stubs=stubs)

        # create summary table instance
        smry = Summary()
        # Top Table
        # Parameter table
        fmt = fmt_2cols
        fmt["data_fmts"][1] = "%18s"

        top_right = [("%-21s" % ("  " + k), v) for k, v in top_right]
        stubs = []
        vals = []
        for stub, val in top_right:
            stubs.append(stub)
            vals.append([val])
        table.extend_right(SimpleTable(vals, stubs=stubs))
        smry.tables.append(table)

        conf_int = np.asarray(self.conf_int())
        conf_int_str = [
            "["
            + format_float_fixed(c[0], 7, 3)
            + ","
            + format_float_fixed(c[1], 7, 3)
            + "]"
            for c in conf_int
        ]

        stubs = list(self._names)
        header = ["coef", "std err", "t", "P>|t|", "95.0% Conf. Int."]
        table_vals: tuple[np.ndarray | pd.Series, ...] = (
            np.asarray(self.params),
            np.asarray(self.std_err),
            np.asarray(self.tvalues),
            np.asarray(self.pvalues),
            pd.Series(conf_int_str, dtype=object),
        )
        # (0,0) is a dummy format
        formats = [(10, 4), (9, 3), (9, 3), (9, 3), (0, 0)]
        param_table_data = []
        for pos in range(len(table_vals[0])):
            row = []
            for i, table_val in enumerate(table_vals):
                val = table_val[pos]
                if isinstance(val, (np.double, float)):
                    converted = format_float_fixed(val, *formats[i])
                else:
                    converted = val
                row.append(converted)
            param_table_data.append(row)

        mc = self.model.num_params
        vc = self.model.volatility.num_params
        dc = self.model.distribution.num_params
        counts = (mc, vc, dc)
        titles = ("Mean Model", "Volatility Model", "Distribution")
        total = 0
        for title, count in zip(titles, counts, strict=False):
            if count == 0:
                continue

            table_data = param_table_data[total : total + count]
            table_stubs = stubs[total : total + count]
            total += count
            table = SimpleTable(
                table_data,
                stubs=table_stubs,
                txt_fmt=fmt_params,
                headers=header,
                title=title,
            )
            smry.tables.append(table)

        extra_text = ["Covariance estimator: " + self.cov_type]

        if self.convergence_flag:
            string_message = self._optim_output.message
            extra_text.append(CONVERGENCE_WARNING.format(msg=string_message))

        smry.add_extra_txt(extra_text)
        return smry

    @cached_property
    def param_cov(self) -> pd.DataFrame:
        """Parameter covariance."""
        if self._param_cov is not None:
            param_cov = self._param_cov
        else:
            params = to_array_1d(self.params)
            if self.cov_type == "robust":
                param_cov = self.model.compute_param_cov(params)
            else:
                param_cov = self.model.compute_param_cov(params, robust=False)
        return pd.DataFrame(param_cov, columns=self._names, index=self._names)

    @cached_property
    def rsquared(self) -> float:
        """
        R-squared.
        """
        return self._r2

    @cached_property
    def fit_start(self) -> int:
        """Start of sample used to estimate parameters."""
        return self._fit_indices[0]

    @cached_property
    def fit_stop(self) -> int:
        """End of sample used to estimate parameters."""
        return self._fit_indices[1]

    @cached_property
    def rsquared_adj(self) -> float:
        """
        Degree of freedom adjusted R-squared.
        """
        # The total sum of squares of an uncentered r-square has nobs degrees of
        # freedom, since no mean is estimated
        df_total = self.nobs - int(self.model._r2_centered)
        df_resid = self.nobs - self.model.num_params
        if df_resid <= 0:
            return np.nan
        return 1 - (1 - self.rsquared) * df_total / df_resid

    @cached_property
    def pvalues(self) -> pd.Series:
        """
        Array of p-values for the t-statistics.
        """
        pvals = np.asarray(stats.norm.sf(np.abs(self.tvalues)) * 2, dtype=float)
        return pd.Series(pvals, index=self._names, name="pvalues")

    @cached_property
    def std_err(self) -> pd.Series:
        """
        Array of parameter standard errors.
        """
        se = np.asarray(np.sqrt(np.diag(self.param_cov)), dtype=float)
        return pd.Series(se, index=self._names, name="std_err")

    @cached_property
    def tvalues(self) -> pd.Series:
        """
        Array of t-statistics testing the null that the coefficient are 0.
        """
        tvalues = self.params / self.std_err
        tvalues.name = "tvalues"
        return tvalues

    @cached_property
    def convergence_flag(self) -> int:
        """
        The scipy.optimize.minimize result flag.
        """
        return self._optim_output.status

    @property
    def optimization_result(self) -> OptimizeResult:
        """
        Information about the convergence of the loglikelihood optimization.

        Returns
        -------
        optim_result : OptimizeResult
            Result from numerical optimization of the log-likelihood.
        """
        return self._optim_output


_ALIGN_OPTIONS = {"origin": "origin", "target": "target", "horizon": "target"}


def _check_align(align: Any) -> str:
    """
    Check ``align`` of the forecasts and return it as "origin" or "target".

    "horizon" is an alias of "target", and the options are not case sensitive.
    """
    return check_option("align", align, _ALIGN_OPTIONS, display=tuple(_ALIGN_OPTIONS))


def _align_forecast(f: pd.DataFrame, align: ForecastAlignment) -> pd.DataFrame:
    align = _check_align(align)
    if align == "origin":
        return f
    for i, col in enumerate(f):
        f[col] = f[col].shift(i + 1)
    return f


def _format_forecasts(
    values: Float64Array, index: list[Label] | pd.Index, start_index: int
) -> pd.DataFrame:
    horizon = values.shape[1]
    format_str = "{0:>0" + str(int(np.ceil(np.log10(horizon + 0.5)))) + "}"
    columns = ["h." + format_str.format(h + 1) for h in range(horizon)]
    forecasts = pd.DataFrame(
        values, index=index[start_index:], columns=columns, dtype="float"
    )
    return forecasts


class ARCHModelForecastSimulation:
    """
    Container for a simulation or bootstrap-based forecasts from an ARCH Model.

    Parameters
    ----------
    index : list or Index
        The index aligned to dimension 0 of the simulation paths.
    values : ndarray or None
        Simulated values of the process.  A 3-d array with dimensions (number of
        forecast origins, number of simulations, horizon).
    residuals : ndarray or None
        Simulated residuals used to produce the values.  A 3-d array with the same
        dimensions as ``values``.
    variances : ndarray or None
        Simulated variances of the values.  A 3-d array with the same dimensions
        as ``values``.
    residual_variances : ndarray or None
        Simulated variances of the residuals.  A 3-d array with the same
        dimensions as ``values``.

    Notes
    -----
    The container is created by the forecasting methods. The arguments of the
    constructor are not validated.
    """

    def __init__(
        self,
        index: list[Label] | pd.Index,
        values: Float64Array | None,
        residuals: Float64Array | None,
        variances: Float64Array | None,
        residual_variances: Float64Array | None,
    ) -> None:
        self._index = pd.Index(index)
        self._values = values
        self._residuals = residuals
        self._variances = variances
        self._residual_variances = residual_variances

    @property
    def index(self) -> pd.Index:
        """The index aligned to dimension 0 of the simulation paths."""
        return self._index

    @property
    def values(self) -> Float64Array | None:
        """The values of the process."""
        return self._values

    @property
    def residuals(self) -> Float64Array | None:
        """Simulated residuals used to produce the values."""
        return self._residuals

    @property
    def variances(self) -> Float64Array | None:
        """Simulated variances of the values."""
        return self._variances

    @property
    def residual_variances(self) -> Float64Array | None:
        """Simulated variance of the residuals."""
        return self._residual_variances


def _reindex(
    a: Float64Array | None, idx: list[Label] | pd.Index
) -> Float64Array | None:
    if a is None:
        return a
    assert a is not None
    actual = len(idx)
    obs = a.shape[0]
    if actual > obs:
        addition = np.full((actual - obs,) + a.shape[1:], np.nan)
        a = np.concatenate([addition, a])
    return a


class ARCHModelForecast:
    """
    Container for forecasts from an ARCH Model.

    Parameters
    ----------
    index : list or Index
        The index of the data used to produce the forecasts.
    start_index : int
        The position in ``index`` of the first row of the forecasts.
    mean : ndarray
        Forecasts of the conditional mean.  A 2-d array with one row for each
        forecast origin and one column for each step of the forecast horizon.
    variance : ndarray
        Forecasts of the conditional variance, with the same dimensions as
        ``mean``.
    residual_variance : ndarray
        Forecasts of the conditional variance of the residuals, with the same
        dimensions as ``mean``.
    simulated_paths : ndarray, optional
        Simulated paths of the process.  A 3-d array with dimensions (number of
        forecast origins, number of simulations, horizon).
    simulated_variances : ndarray, optional
        Simulated variances of the process, with the same dimensions as
        ``simulated_paths``.
    simulated_residual_variances : ndarray, optional
        Simulated variances of the residuals, with the same dimensions as
        ``simulated_paths``.
    simulated_residuals : ndarray, optional
        Simulated residuals, with the same dimensions as ``simulated_paths``.
    align : {"origin", "target", "horizon"}, optional
        Alignment of the forecasts.  See the ``align`` parameter of the
        ``forecast`` method. 'horizon' is an alias of 'target'.
    reindex : bool, optional
        Whether to reindex the forecasts to have the same dimension as the series
        being forecast.

    Notes
    -----
    The container is created by the forecasting methods. The arguments of the
    constructor are not validated.
    """

    def __init__(
        self,
        index: list[Label] | pd.Index,
        start_index: int,
        mean: Float64Array,
        variance: Float64Array,
        residual_variance: Float64Array,
        simulated_paths: Float64Array | None = None,
        simulated_variances: Float64Array | None = None,
        simulated_residual_variances: Float64Array | None = None,
        simulated_residuals: Float64Array | None = None,
        align: ForecastAlignment = "origin",
        *,
        reindex: bool = False,
    ) -> None:
        mean_df = _format_forecasts(mean, index, start_index)
        variance_df = _format_forecasts(variance, index, start_index)
        residual_variance_df = _format_forecasts(residual_variance, index, start_index)
        if reindex:
            mean_df = mean_df.reindex(index)
            variance_df = variance_df.reindex(index)
            residual_variance_df = residual_variance_df.reindex(index)
        self._mean = _align_forecast(mean_df, align=align)
        self._variance = _align_forecast(variance_df, align=align)
        self._residual_variance = _align_forecast(residual_variance_df, align=align)

        if reindex:
            sim_index = index
            simulated_paths = _reindex(simulated_paths, index)
            simulated_residuals = _reindex(simulated_residuals, index)
            simulated_variances = _reindex(simulated_variances, index)
            simulated_residual_variances = _reindex(simulated_residual_variances, index)
        else:
            sim_index = index[start_index:]

        self._sim = ARCHModelForecastSimulation(
            sim_index,
            simulated_paths,
            simulated_residuals,
            simulated_variances,
            simulated_residual_variances,
        )

    @property
    def mean(self) -> pd.DataFrame:
        """Forecast values for the conditional mean of the process."""
        return self._mean

    @property
    def variance(self) -> pd.DataFrame:
        """Forecast values for the conditional variance of the process."""
        return self._variance

    @property
    def residual_variance(self) -> pd.DataFrame:
        """Forecast values for the conditional variance of the residuals."""
        return self._residual_variance

    @property
    def simulations(self) -> "ARCHModelForecastSimulation":
        """
        Detailed simulation results if using a simulation-based method.

        Returns
        -------
        ARCHModelForecastSimulation
            Container for simulation results.
        """
        return self._sim
