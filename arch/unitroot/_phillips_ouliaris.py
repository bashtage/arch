from typing import cast
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.iolib.summary import Summary
from statsmodels.iolib.table import SimpleTable
from statsmodels.regression.linear_model import RegressionResults

from arch._typing import ArrayLike1D, ArrayLike2D, Literal, UnitRootTrend
from arch.covariance.kernel import (
    CovarianceEstimator,
    _check_bandwidth_method,
    get_kernel_estimator,
)
from arch.unitroot._shared import (
    ResidualCointegrationTestResult,
    _check_cointegrating_regression,
    _check_finite_statistic,
    _cross_section,
    _infeasible_on_error,
)
from arch.unitroot.critical_values.phillips_ouliaris import (
    CV_PARAMETERS,
    CV_TAU_MIN,
    PVAL_LARGE_P,
    PVAL_SMALL_P,
    PVAL_SMALL_P_LOG,
    PVAL_TAU_MAX,
    PVAL_TAU_MIN,
    PVAL_TAU_STAR,
)
from arch.unitroot.unitroot import TREND_DESCRIPTION
from arch.utility._validation import check_bool, check_float, check_option
from arch.utility.io import str_format
from arch.utility.timeseries import add_trend


class CriticalValueWarning(RuntimeWarning):
    pass


# The tests
_TEST_TYPES = ("za", "zt", "pu", "pz")
# The names of the tests in the results, which are also the keys of the tables of
# critical values and p-value parameters
_TEST_NAMES = {"za": "Za", "zt": "Zt", "pu": "Pu", "pz": "Pz"}


def _check_num_trends(num: int) -> None:
    if not 2 <= num <= 13:
        raise ValueError(
            "The number of stochastic trends must be between 2 and 12 (inclusive)"
        )


@_infeasible_on_error("Phillips-Ouliaris")
def _po_ptests(
    z: pd.DataFrame,
    xsection: RegressionResults,
    test_type: Literal["pu", "pz"],
    trend: UnitRootTrend,
    kernel_est: type[CovarianceEstimator],
    bandwidth: float | None,
    force_int: bool,
    bandwidth_method: str = "newey-west",
) -> "PhillipsOuliarisTestResults":
    if trend == "n":
        # Subtract the first observation, as in the simulation of the critical values,
        # so that the initial value has no effect
        z = z - np.asarray(z)[:1]
    nobs = z.shape[0]
    z_lead = z.iloc[1:]
    z_lag = add_trend(z.iloc[:-1], trend=trend)
    phi = np.linalg.lstsq(z_lag, z_lead, rcond=None)[0]
    xi = z_lead - np.asarray(z_lag @ phi)

    cov_est = kernel_est(
        xi,
        bandwidth=bandwidth,
        center=False,
        force_int=force_int,
        bandwidth_method=bandwidth_method,
    )
    cov = cov_est.cov
    # Rescale to match definition in PO
    omega = (nobs - 1) / nobs * np.asarray(cov.long_run)

    if test_type == "pu":
        u = np.asarray(xsection.resid)
        if trend == "n":
            u = np.asarray(_cross_section(z.iloc[:, 0], z.iloc[:, 1:], trend).resid)
        denom = u.T @ u / nobs
        omega21 = omega[0, 1:]
        omega22 = omega[1:, 1:]
        omega22_inv = np.linalg.inv(omega22)
        omega112 = omega[0, 0] - np.squeeze(omega21.T @ omega22_inv @ omega21)
        test_stat = nobs * float(np.squeeze(omega112 / denom))
    else:
        # returning p_z
        _z = np.asarray(z)
        if trend != "n":
            tr = add_trend(nobs=_z.shape[0], trend=trend)
            _z = _z - tr @ np.linalg.lstsq(tr, _z, rcond=None)[0]
        m_zz = _z.T @ _z / nobs
        test_stat = nobs * float(np.squeeze((omega @ np.linalg.inv(m_zz)).trace()))
    cv = phillips_ouliaris_cv(test_type, trend, z.shape[1], z.shape[0])
    pval = phillips_ouliaris_pval(test_stat, test_type, trend, z.shape[1])
    _check_finite_statistic(test_stat, pval, "Phillips-Ouliaris")
    return PhillipsOuliarisTestResults(
        test_stat,
        pval,
        cv,
        trend=trend,
        order=z.shape[1],
        xsection=xsection,
        test_type=test_type,
        kernel_est=cov_est,
    )


@_infeasible_on_error("Phillips-Ouliaris")
def _po_ztests(
    yx: pd.DataFrame,
    xsection: RegressionResults,
    test_type: Literal["za", "zt"],
    trend: UnitRootTrend,
    kernel_est: type[CovarianceEstimator],
    bandwidth: float | None,
    force_int: bool,
    bandwidth_method: str = "newey-west",
) -> "PhillipsOuliarisTestResults":
    # Za and Zt tests
    u = np.asarray(xsection.resid)[:, None]
    nobs = u.shape[0]
    # Rescale to match definition in PO
    k_scale = (nobs - 1) / nobs
    alpha = np.linalg.lstsq(u[:-1], u[1:, 0], rcond=None)[0]
    k = u[1:] - alpha * u[:-1]
    u2 = np.squeeze(u[:-1].T @ u[:-1])
    cov_est = kernel_est(
        k,
        bandwidth=bandwidth,
        center=False,
        force_int=force_int,
        bandwidth_method=bandwidth_method,
    )
    cov = cov_est.cov
    one_sided_strict = k_scale * cov.one_sided_strict

    z = float(np.squeeze((alpha - 1) - nobs * one_sided_strict / u2))
    if test_type == "za":
        test_stat = nobs * z
    else:
        long_run = k_scale * np.squeeze(cov.long_run)
        avar = long_run / u2
        se = np.sqrt(avar)
        test_stat = z / se
    cv = phillips_ouliaris_cv(test_type, trend, yx.shape[1], yx.shape[0])
    pval = phillips_ouliaris_pval(test_stat, test_type, trend, yx.shape[1])
    _check_finite_statistic(test_stat, pval, "Phillips-Ouliaris")
    return PhillipsOuliarisTestResults(
        test_stat,
        pval,
        cv,
        trend=trend,
        order=yx.shape[1],
        xsection=xsection,
        test_type=test_type,
        kernel_est=cov_est,
    )


def phillips_ouliaris(
    y: ArrayLike1D,
    x: ArrayLike2D,
    trend: UnitRootTrend = "c",
    *,
    test_type: Literal["za", "zt", "pu", "pz"] = "zt",
    kernel: str = "bartlett",
    bandwidth: float | None = None,
    force_int: bool = False,
    bandwidth_method: str = "newey-west",
) -> "PhillipsOuliarisTestResults":
    r"""
    Test for cointegration within a set of time series.

    Parameters
    ----------
    y : array_like
        The left-hand-side variable in the cointegrating regression. It must be
        1-d and contain only finite values.
    x : array_like
        The right-hand-side variables in the cointegrating regression. It must
        be 1-d or 2-d with the same number of rows as y, between 1 and 12 columns,
        the same index as y if both are pandas objects, and contain only finite
        values. The number of rows must be at least two more than the number of
        parameters in the cointegrating regression (the number of columns of x
        and the number of terms in trend).
    trend : {"n", "c", "ct", "ctt"}, optional
        Trend to include in the cointegrating regression. Not case sensitive.
        Trends are:

        * "n": No deterministic terms
        * "c": Constant
        * "ct": Constant and linear trend
        * "ctt": Constant, linear and quadratic trends

    test_type : {"za", "zt", "pu", "pz"}, optional
        The test statistic to compute. Not case sensitive. Supported options are:

        * "za": The Zα test based on the debiased AR(1) coefficient.
        * "zt": The Zt test based on the t-statistic from an AR(1).
        * "pu": The Pᵤ variance-ratio test.
        * "pz": The Pz test of the trace of the product of an estimate of the
          long-run residual variance and the inverse of the second moment matrix
          of the data.

        See the notes for details on the test.
    kernel : str, optional
        The string name of any known kernel-based long-run
        covariance estimator. Common choices are "bartlett" for the
        Bartlett kernel (Newey-West), "parzen" for the Parzen kernel
        and "quadratic-spectral" for the Quadratic Spectral kernel. Not case
        sensitive.
    bandwidth : float, optional
        The bandwidth to use. It must be a finite non-negative number. If not
        provided, the optimal bandwidth is estimated from the data. Setting the
        bandwidth to 0 produces White's covariance estimator.
    force_int : bool, optional
        Whether to force the estimated optimal bandwidth to be an integer.
    bandwidth_method : {"newey-west", "andrews"}, optional
        The method used to estimate the bandwidth when bandwidth is None.
        "newey-west" uses the nonparametric estimate of Newey and West (1994)
        and "andrews" uses the AR(1) plug-in estimate of Andrews (1991), see
        ``opt_bandwidth`` of the kernel estimators. Not case sensitive, and
        hyphens and underscores are ignored as in the names of kernels.
        Ignored if bandwidth is provided.

    Returns
    -------
    PhillipsOuliarisTestResults
        Results of the Phillips-Ouliaris test.

    Raises
    ------
    TypeError
        If y or x cannot be converted to float64, bandwidth is not a real number
        or None, force_int is not a bool, or trend, test_type, kernel or
        bandwidth_method is not a string.
    ValueError
        If y or x contains NaN or inf, does not have the required dimensions, the
        same number of rows or the same index, or has too few rows. Also if x has
        more than 12 columns, bandwidth is negative, NaN or inf, trend,
        test_type, kernel or bandwidth_method is not one of the options, or
        bandwidth_method is "andrews" and the AR(1) cannot be fitted to the
        residuals.
    InfeasibleTestException
        If y is constant. This is also a ``ValueError``.

    See Also
    --------
    arch.unitroot.ADF
        Augmented Dickey-Fuller testing.
    arch.unitroot.PhillipsPerron
        Phillips & Perron's unit root test.
    arch.unitroot.cointegration.engle_granger
        Engle & Granger's cointegration test.

    Notes
    -----
    Supports 4 distinct tests.

    Define the cross-sectional regression

    .. math::

       y_t = x_t \beta + d_t \gamma + u_t

    where :math:`d_t` are any included deterministic terms and T is the number of
    observations. Let
    :math:`\hat{u}_t = y_t - x_t \hat{\beta} - d_t \hat{\gamma}`.

    The Zα and Zt statistics are defined as

    .. math::

       \hat{Z}_\alpha & = T \times z \\
       \hat{Z}_t & =  \frac{\hat{\sigma}_u}{\hat{\omega}} \times \sqrt{T} z \\
       z & = (\hat{\alpha} - 1) - \hat{\omega}^2_1 / \hat{\sigma}^2_u

    where :math:`\hat{\alpha}` is the OLS estimate in
    :math:`\hat{u}_t = \alpha \hat{u}_{t-1} + k_t`,
    :math:`\hat{\sigma}^2_u=T^{-1}\sum_{t=2}^T \hat{u}_{t-1}^2`,
    :math:`\hat{\omega}^2_1` is an estimate of the one-sided strict
    autocovariance of the residuals :math:`\hat{k}_t`, which uses the lags 1 and
    higher, and :math:`\hat{\omega}^2` is an estimate of the long-run variance of
    :math:`\hat{k}_t`. The autocovariances in both are divided by T.

    The :math:`\hat{P}_u` variance-ratio statistic is defined as

    .. math::

       \hat{P}_u = T \frac{\hat{\omega}_{11\cdot2}}{\tilde{\sigma}^2_u}

    where :math:`\tilde{\sigma}^2_u=T^{-1}\sum_{t=1}^T \hat{u}_t^2` and

    .. math::

       \hat{\omega}_{11\cdot 2} = \hat{\omega}_{11}
                                 - \hat{\omega}'_{21} \hat{\Omega}_{22}^{-1}
                                   \hat{\omega}_{21}

    and

    .. math::

       \hat{\Omega}=\left[\begin{array}{cc} \hat{\omega}_{11} & \hat{\omega}'_{21}\\
                                            \hat{\omega}_{21} & \hat{\Omega}_{22}
                    \end{array}\right]

    is an estimate of the long-run covariance of :math:`\xi_t`, the residuals
    from a VAR(1) on :math:`z_t=[y_t,x_t]` that includes any trends included
    in the test. The autocovariances are divided by T.

    .. math::

       z_t = \Phi z_{t-1} + \Psi d_t + \xi_t

    The final test statistic is defined

    .. math::

       \hat{P}_z = T \times \mathrm{tr}(\hat{\Omega} M_{zz}^{-1})

    where :math:`M_{zz} = T^{-1}\sum_{t=1}^T \tilde{z}'_t \tilde{z}_t`,
    :math:`\tilde{z}_t` is the vector of data :math:`z_t=[y_t,x_t]` detrended
    using any trend terms included in the test,
    :math:`\tilde{z}_t = z_t - d_t \hat{\kappa}` and :math:`\hat{\Omega}` is
    defined above.

    The specification of the :math:`\hat{P}_u` and :math:`\hat{P}_z` test statistics
    when trend is "n" differs from the expressions in [1]_. We recenter :math:`z_t`
    by subtracting the first observation, so that :math:`\tilde{z}_t = z_t - z_1`,
    in :math:`M_{zz}`, in the VAR(1) and in the regression that produces the residuals
    in :math:`\tilde{\sigma}^2_u`. This is needed to ensure that the initial value does
    not affect the test statistics. The :math:`\hat{Z}_\alpha` and :math:`\hat{Z}_t`
    test statistics are those in [1]_, and their critical values when trend is "n"
    assume that the initial value is 0. When the trend is anything other than "n",
    this step is not needed and the test statistics are identical whether the first
    observation is subtracted or not.

    References
    ----------
    .. [1] Phillips, P. C., & Ouliaris, S. (1990). Asymptotic properties of
       residual based tests for cointegration. Econometrica: Journal of the
       Econometric Society, 165-193.
    """
    test_type = cast(
        "Literal['za', 'zt', 'pu', 'pz']",
        check_option("test_type", test_type, _TEST_TYPES),
    )
    kernel_est = get_kernel_estimator(kernel)
    bandwidth = check_float("bandwidth", bandwidth, lower=0.0, allow_none=True)
    force_int = check_bool("force_int", force_int)
    bandwidth_method = _check_bandwidth_method(bandwidth_method)
    setup = _check_cointegrating_regression(y, x, trend)
    _check_num_trends(setup.x.shape[1] + 1)
    trend = setup.trend
    xsection = _cross_section(setup.y, setup.x, trend)
    data = xsection.model.data
    x_df = data.orig_exog.iloc[:, : setup.x.shape[1]]
    z = pd.concat([data.orig_endog, x_df], axis=1)
    if test_type in ("pu", "pz"):
        return _po_ptests(
            z,
            xsection,
            cast("Literal['pu', 'pz']", test_type),
            trend,
            kernel_est,
            bandwidth,
            force_int,
            bandwidth_method,
        )
    return _po_ztests(
        z,
        xsection,
        cast("Literal['za', 'zt']", test_type),
        trend,
        kernel_est,
        bandwidth,
        force_int,
        bandwidth_method,
    )


class PhillipsOuliarisTestResults(ResidualCointegrationTestResult):
    """
    Results class for Phillips-Ouliaris cointegration tests.

    Parameters
    ----------
    stat : float
        The Phillips-Ouliaris test statistic.
    pvalue : float
        The pvalue of the Phillips-Ouliaris test statistic.
    crit_vals : Series
        The critical values of the Phillips-Ouliaris test specific to the sample
        size and model dimension.
    null : str, optional
        The null hypothesis.
    alternative : str, optional
        The alternative hypothesis.
    trend : str, optional
        The model's trend description.
    order : int, optional
        The number of stochastic trends in the null distribution.
    xsection : RegressionResults, optional
        The OLS results used in the cross-sectional regression. They must be
        provided.
    test_type : str, optional
        The type of the test, one of "za", "zt", "pu" and "pz". Not case sensitive.
    kernel_est : CovarianceEstimator, optional
        The long-run covariance estimator used to compute the test statistic.
        It must be provided.
    rho : float, optional
        Not used.

    Notes
    -----
    The results are created by ``phillips_ouliaris``. The arguments of the
    constructor are not validated.
    """

    def __init__(
        self,
        stat: float,
        pvalue: float,
        crit_vals: pd.Series,
        null: str = "No Cointegration",
        alternative: str = "Cointegration",
        trend: str = "c",
        order: int = 2,
        xsection: RegressionResults | None = None,
        test_type: str = "za",
        kernel_est: CovarianceEstimator | None = None,
        rho: float = 0.0,
    ) -> None:
        super().__init__(
            stat, pvalue, crit_vals, null, alternative, trend, order, xsection=xsection
        )
        name = _TEST_NAMES.get(test_type.lower(), test_type)
        self.name = f"Phillips-Ouliaris {name} Cointegration Test"
        self._test_type = test_type
        assert kernel_est is not None
        self._kernel_est = kernel_est
        self._rho = rho
        self._additional_info.update(
            {
                "Kernel": self.kernel,
                "Bandwidth": str_format(kernel_est.bandwidth),
                "Trend": self.trend,
                "Distribution Order": self.distribution_order,
            }
        )

    @property
    def kernel(self) -> str:
        """Name of the long-run covariance estimator."""
        return self._kernel_est.__class__.__name__

    @property
    def bandwidth(self) -> float:
        """Bandwidth used by the long-run covariance estimator."""
        return self._kernel_est.bandwidth

    def summary(self) -> Summary:
        """
        Summary of test, containing statistic, p-value and critical values.

        Returns
        -------
        statsmodels.iolib.summary.Summary
            A summary instance with methods that support export to text, csv
            or latex.
        """
        if self.bandwidth == int(self.bandwidth):
            bw = str(int(self.bandwidth))
        else:
            bw = f"{self.bandwidth:0.3f}"
        table_data = [
            ("Test Statistic", f"{self.stat:0.3f}"),
            ("P-value", f"{self.pvalue:0.3f}"),
            ("Kernel", f"{self.kernel}"),
            ("Bandwidth", bw),
        ]
        title = self.name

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
        for val in self.critical_values.keys():
            p = str(int(val)) + "%"
            cv_string += f"{self.critical_values[val]:0.2f}"
            cv_string += " (" + p + ")"
            cv_string += ", "
        # Remove trailing ,<space>
        cv_string = cv_string[:-2]

        extra_text = [
            "Trend: " + TREND_DESCRIPTION[self._trend],
            cv_string,
            "Null Hypothesis: " + self.null_hypothesis,
            "Alternative Hypothesis: " + self.alternative_hypothesis,
            "Distribution Order: " + str(self.distribution_order),
        ]

        smry.add_extra_txt(extra_text)
        return smry


def phillips_ouliaris_cv(
    test_type: Literal["za", "zt", "pu", "pz"],
    trend: UnitRootTrend,
    num: int,
    nobs: int,
) -> pd.Series:
    """
    Critical values for Phillips-Ouliaris tests.

    Parameters
    ----------
    test_type : {"za", "zt", "pu", "pz"}
        The test type. Not case sensitive.
    trend : {"n", "c", "ct", "ctt"}
        The trend included in the model. Not case sensitive.
    num : int
        Number of assumed stochastic trends in the model under the null. Must
        be between 2 and 13.
    nobs : int
        The number of observations in the time series.

    Returns
    -------
    Series
        The critical values for 1, 5 and 10%.
    """
    test_type_key = check_option("test_type", test_type, _TEST_TYPES)
    trend = cast("UnitRootTrend", check_option("trend", trend, ("n", "c", "ct", "ctt")))
    _check_num_trends(num)
    key = (_TEST_NAMES[test_type_key], trend, num)
    tbl = CV_PARAMETERS[key]
    min_size = CV_TAU_MIN[key]
    if nobs < min_size:

        warnings.warn(
            "The sample size is smaller than the smallest sample size used "
            "to construct the critical value tables. Interpret test "
            "results with caution.",
            CriticalValueWarning,
            stacklevel=2,
        )

    crit_vals = {}
    for size in (10, 5, 1):
        params = tbl[size]
        x = 1.0 / (nobs ** np.arange(4.0))
        crit_vals[size] = x @ params
    return pd.Series(crit_vals)


def phillips_ouliaris_pval(
    stat: float,
    test_type: Literal["za", "zt", "pu", "pz"],
    trend: UnitRootTrend,
    num: int,
) -> float:
    """
    Asymptotic P-values for Phillips-Ouliaris t-tests.

    Parameters
    ----------
    stat : float
        The test statistic.
    test_type : {"za", "zt", "pu", "pz"}
        The test type. Not case sensitive.
    trend : {"n", "c", "ct", "ctt"}
        The trend included in the model. Not case sensitive.
    num : int
        Number of assumed stochastic trends in the model under the null. Must
        be between 2 and 13.

    Returns
    -------
    float
        The asymptotic p-value.
    """
    test_type_key = check_option("test_type", test_type, _TEST_TYPES)
    trend = cast("UnitRootTrend", check_option("trend", trend, ("n", "c", "ct", "ctt")))
    _check_num_trends(num)
    key = (_TEST_NAMES[test_type_key], trend, num)
    if test_type_key in ("pu", "pz"):
        # These are upper tail, so we multiply by -1 to make lower tail
        stat = -1 * stat
    tau_max = PVAL_TAU_MAX[key]
    tau_min = PVAL_TAU_MIN[key]
    tau_star = PVAL_TAU_STAR[key]
    # The bounds of some tables are infinite, and so -inf and inf would reach the
    # polynomials, which are nan there
    if stat > tau_max or stat == np.inf:
        return 1.0
    elif stat < tau_min or stat == -np.inf:
        return 0.0
    if stat > tau_star:
        params = np.array(PVAL_LARGE_P[key])
    else:
        params = np.array(PVAL_SMALL_P[key])
        if PVAL_SMALL_P_LOG[key[0]]:
            # tau_star is negative when the small p polynomial is in log|stat|
            stat = float(np.log(abs(stat)))
    # Horner's method overflows to -inf or inf for a very large statistic, which
    # gives a p-value of 0 or 1, while the powers of the statistic can give inf - inf
    with np.errstate(over="ignore"):
        return float(stats.norm.cdf(np.polyval(params[::-1], stat)))
