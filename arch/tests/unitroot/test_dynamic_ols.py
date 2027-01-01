import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from arch.covariance.kernel import KERNELS as ALL_KERNELS, get_kernel_estimator
from arch.unitroot.cointegration import DynamicOLS


@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
@pytest.mark.parametrize("lags", [None, 2])
@pytest.mark.parametrize("leads", [None, 3])
@pytest.mark.parametrize("common", [True, False])
@pytest.mark.parametrize("max_lag", [None, 7])
@pytest.mark.parametrize("method", ["aic", "bic", "hqic"])
def test_smoke(data, trend, lags, leads, common, max_lag, method):
    y, x = data
    if common:
        leads = lags
    mod = DynamicOLS(y, x, trend, lags, leads, common, max_lag, max_lag, method)
    mod.fit()


@pytest.mark.parametrize("cov_type", ["unadjusted", "robust"])
@pytest.mark.parametrize("kernel", ["bartlett", "parzen", "quadratic-spectral"])
@pytest.mark.parametrize("bandwidth", [None, 0, 5])
@pytest.mark.parametrize("force_int", [True, False])
@pytest.mark.parametrize("df_adjust", [True, False])
def test_smoke_fit(data, cov_type, kernel, bandwidth, force_int, df_adjust):
    y, x = data
    mod = DynamicOLS(y, x, "ct", 3, 5, False)
    res = mod.fit(cov_type, kernel, bandwidth, force_int, df_adjust)
    assert isinstance(res.leads, int)
    assert isinstance(res.lags, int)
    assert isinstance(res.bandwidth, (int, float))
    assert isinstance(res.params, pd.Series)
    assert isinstance(res.cov_type, str)
    assert isinstance(res.resid, pd.Series)
    assert isinstance(res.cov, pd.DataFrame)
    assert isinstance(res.kernel, str)
    assert isinstance(res.summary().as_text(), str)
    assert isinstance(res.summary(True).as_text(), str)


def test_mismatch_lead_lag(data):
    y, x = data
    with pytest.raises(ValueError, match=r"common is specified but leads"):
        DynamicOLS(y, x, "c", 4, 5, True)
    with pytest.raises(ValueError, match=r"common is specified but max_lead"):
        DynamicOLS(y, x, max_lag=6, max_lead=7, common=True)


def test_invalid_input(data):
    y, x = data
    with pytest.raises(ValueError, match=r"method must be one of"):
        DynamicOLS(y, x, method="unknown")
    with pytest.raises(
        ValueError, match=r"trend must be one of 'n', 'c', 'ct' or 'ctt'"
    ):
        DynamicOLS(y, x, trend="cttt")


def test_invalid_fit_options(data):
    y, x = data
    with pytest.raises(ValueError, match=r"kernel must be one of "):
        DynamicOLS(y, x).fit(kernel="unknown")
    with pytest.raises(ValueError, match=r"cov_type must be one of "):
        DynamicOLS(y, x).fit(cov_type="unknown")


def test_basic(trivariate_data):
    # Tested against Eviews. Note: bandwidth is 1 less than Eviews bandwidth (2)
    y, x = trivariate_data
    res = DynamicOLS(y, x, leads=1, lags=1).fit(bandwidth=1, df_adjust=True)
    assert_allclose(res.params, [-11.65535, 2.301629, 91.65392], rtol=1e-4)
    assert_allclose(res.std_errors, [0.102846, 0.017243, 1.341955], rtol=1e-4)
    assert_allclose(res.tvalues, [-113.3279, 133.4834, 68.29882], rtol=1e-4)
    assert_allclose(res.pvalues, [0.0000, 0.0000, 0.0000], atol=1e-5)
    assert_allclose(res.long_run_variance, 39.35663, rtol=1e-4)
    assert_allclose(np.sqrt(res.residual_variance), 4.759419, rtol=1e-4)
    assert_allclose(res.rsquared, 0.998438, atol=1e-5)
    assert_allclose(res.rsquared_adj, 0.998425, atol=1e-5)


def test_difference_names():
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(50, 2)).cumsum(axis=0), columns=["a", "b"])
    y = x.sum(axis=1) + rng.normal(size=50)
    res = DynamicOLS(y, x, trend="n", lags=1, leads=1).fit(bandwidth=0)
    diffs = ["D.a.LAG1", "D.b.LAG1", "D.a", "D.b", "D.a.LEAD1", "D.b.LEAD1"]
    assert list(res.full_params.index) == ["a", "b", *diffs]


LEADS_LAGS = (
    ([0, 0], ((-11.16047, 0.131134), (2.218772, 0.021983), (85.28087, 1.712124))),
    ([0, 1], ((-11.47526, 0.118405), (2.271718, 0.019851), (89.31582, 1.545362))),
    ([1, 0], ((-11.48150, 0.112980), (2.272349, 0.018941), (89.43907, 1.474557))),
    ([7, 3], ((-11.98434, 0.068532), (2.356085, 0.011497), (96.03174, 0.893012))),
)


@pytest.mark.parametrize("config", LEADS_LAGS)
def test_direct_eviews(trivariate_data, config):
    # Tested against Eviews. Note: bandwidth is 1 less than Eviews bandwidth (2)
    y, x = trivariate_data
    leads, lags = config[0]
    expected = np.array(config[1])
    params = expected[:, 0]
    se = expected[:, 1]
    res = DynamicOLS(y, x, leads=leads, lags=lags).fit(bandwidth=1, df_adjust=True)
    assert res.leads == leads
    assert res.lags == lags
    assert_allclose(res.params, params, rtol=1e-4)
    assert_allclose(res.std_errors, se, rtol=1e-4)


AUTO = ([10, 4], ((-12.00320, 0.066865), (2.359063, 0.011222), (96.33288, 0.870645)))


@pytest.mark.parametrize("config", [AUTO])
def test_auto_eviews(trivariate_data, config):
    y, x = trivariate_data
    leads, lags = config[0]
    expected = np.array(config[1])
    params = expected[:, 0]
    se = expected[:, 1]
    res = DynamicOLS(y, x).fit(bandwidth=1, df_adjust=True)
    assert res.leads == leads
    assert res.lags == lags
    assert_allclose(res.params, params, rtol=1e-4)
    assert_allclose(res.std_errors, se, rtol=1e-4)


TRENDS = (
    (
        "ct",
        (11, 4),
        (
            (-12.25629, 0.102684),
            (2.398460, 0.016533),
            (97.79006, 0.970597),
            (0.004077, 0.001256),
        ),
        2.553272040644449,
        0.999443,
    ),
    (
        "ctt",
        (10, 4),
        (
            (-12.18877, 0.098193),
            (2.389796, 0.015789),
            (95.88975, 0.959303),
            (0.014283, 0.001882),
            (-1.32e-05, 1.83e-06),
        ),
        3.927197694670395,
        0.999492,
    ),
)


@pytest.mark.parametrize("config", TRENDS)
def test_auto_trends_eviews(trivariate_data, config):
    y, x = trivariate_data
    trend = config[0]
    leads, lags = config[1]
    expected = np.array(config[2])
    params = expected[:, 0]
    se = expected[:, 1]
    final_resid = config[3]
    r2 = config[4]
    res = DynamicOLS(y, x, trend=trend).fit(bandwidth=1, df_adjust=True)
    assert res.leads == leads
    assert res.lags == lags
    # Trends not checked since trends intrepreted differently
    assert_allclose(res.params.iloc[:2], params[:2], rtol=1e-4)
    assert_allclose(res.std_errors[:2], se[:2], rtol=1e-4)
    # Check resid to verify equivalent
    assert_allclose(res.resid.iloc[-1], final_resid, rtol=1e-4)
    assert_allclose(res.rsquared, r2, rtol=1e-5)


KERNELS = (("parzen", 2.821334, 42.75669), ("quadratic-spectral", 2.821334, 56.04873))


@pytest.mark.parametrize("config", KERNELS)
def test_kernels_eviews(trivariate_data, config):
    y, x = trivariate_data
    kernel = config[0]
    ser = float(config[1])
    lrvar = config[2]
    bw = 9 if kernel == "parzen" else 10
    res = DynamicOLS(y, x).fit(kernel=kernel, bandwidth=bw, df_adjust=True)
    assert_allclose(res.residual_variance, ser**2.0, rtol=1e-5)
    assert_allclose(res.long_run_variance, lrvar, rtol=1e-5)


HAC = (((-12.00320, 0.097762), (2.359063, 0.016323), (96.33288, 1.331138)),)


@pytest.mark.parametrize("config", HAC)
def test_hac_eviews(trivariate_data, config):
    y, x = trivariate_data
    res = DynamicOLS(y, x).fit(bandwidth=9, df_adjust=True, cov_type="robust")
    expected = np.array(config)
    se = expected[:, 1]
    assert_allclose(res.std_errors, se, rtol=1e-4)


def test_error(trivariate_data):
    y, x = trivariate_data
    if isinstance(x, pd.DataFrame):
        y = y.iloc[:20]
        x = x.iloc[:20]
    else:
        y = y[:20]
        x = x[:20]
    with pytest.raises(ValueError, match=r"max_lag and max_lead are too large"):
        DynamicOLS(y, x, max_lag=10, max_lead=10)


def test_fixed_orders_use_available_rows():
    """With both orders fixed at zero, only differencing costs a row."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=12).cumsum()
    y = x + rng.normal(size=12)
    res = DynamicOLS(y, x, lags=0, leads=0).fit(bandwidth=0)
    design = np.column_stack([x[1:], np.ones(11), np.diff(x)])
    expected = np.linalg.lstsq(design, y[1:], rcond=None)[0]
    assert (res.lags, res.leads) == (0, 0)
    assert_allclose(res.full_params, expected)
    assert_allclose(res.resid, y[1:] - design @ expected)


@pytest.mark.parametrize(
    ("nobs", "seed", "options", "nparam"),
    [
        (36, 1, {"max_lag": 8, "max_lead": 8}, 19),
        (40, 7, {"max_lag": 10, "max_lead": 10}, 23),
    ],
)
def test_common_order_too_large(nobs, seed, options, nparam):
    """Both searches leave 19 rows."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=nobs).cumsum()
    y = x + rng.normal(size=nobs)
    with pytest.raises(ValueError, match=rf"19 observations.*{nparam} parameters"):
        DynamicOLS(y, x, common=True, **options)


def test_orders_too_large():
    """With three regressors, 12 lags and leads are too many."""
    rng = np.random.default_rng(1076)
    x = rng.normal(size=(100, 3)).cumsum(axis=0)
    y = x.sum(axis=1) + rng.normal(size=100)
    with pytest.raises(ValueError, match=r"75 observations.*79 parameters"):
        DynamicOLS(y, x, max_lag=12, max_lead=12)


@pytest.mark.parametrize(
    ("nobs", "num_x", "options", "limits"),
    [
        (40, 1, {}, (5, 5)),
        (70, 2, {}, (5, 5)),
        (300, 2, {}, (16, 16)),
        # A given order changes what is left for the other one
        (60, 1, {"lags": 0}, (0, 11)),
        (40, 1, {"max_lag": 10}, (10, 1)),
    ],
)
def test_default_max_orders(nobs, num_x, options, limits):
    """12 * (nobs / 100) ** (1 / 4), or less to have 2 rows per parameter."""
    rng = np.random.default_rng(91)
    x = rng.normal(size=(nobs, num_x)).cumsum(axis=0)
    y = x.sum(axis=1) + rng.normal(size=nobs)
    mod = DynamicOLS(y, x, **options)
    assert mod._order_limits() == limits
    assert_allclose(mod.fit().params.iloc[:num_x], 1, atol=0.25)


def test_common_order_selection():
    """One more observation makes the search up to order 8 feasible."""
    rng = np.random.default_rng(1)
    nobs, cap = 37, 8
    x = rng.normal(size=nobs).cumsum()
    y = x + rng.normal(size=nobs)

    def design(t, order):
        diffs = [x[t + i] - x[t + i - 1] for i in range(-order, order + 1)]
        return np.column_stack([x[t], np.ones(t.size), *diffs])

    # Order 8 has 19 parameters on the 20-row comparison sample.
    t = np.arange(cap + 1, nobs - cap)
    scores = []
    for order in range(cap + 1):
        z = design(t, order)
        q, _ = np.linalg.qr(z)
        resid = y[t] - q @ (q.T @ y[t])
        scores.append(
            np.log(resid @ resid / t.size) + z.shape[1] * np.log(t.size) / t.size
        )
    order = int(np.argmin(scores))
    res = DynamicOLS(y, x, common=True, max_lag=cap, max_lead=cap).fit(bandwidth=0)
    assert (res.lags, res.leads) == (order, order)
    # The final fit uses the selected order on all available rows.
    t = np.arange(order + 1, nobs - order)
    z = design(t, order)
    expected = np.linalg.lstsq(z, y[t], rcond=None)[0]
    assert_allclose(res.full_params, expected)
    assert_allclose(res.resid, y[t] - z @ expected)


def test_fixed_lag_search_leads():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(24, 2)).cumsum(axis=0)
    y = x.sum(axis=1) + rng.normal(size=24)
    # With two lags and up to three leads the comparison uses rows 3:21.
    # The constant, levels and differences give 9 + 2 * leads parameters.
    t = np.arange(3, 21)
    scores = []
    for leads in range(4):
        diffs = [x[t + i] - x[t + i - 1] for i in range(-2, leads + 1)]
        z = np.column_stack([x[t], np.ones(t.size), *diffs])
        q, _ = np.linalg.qr(z)
        resid = y[t] - q @ (q.T @ y[t])
        scores.append(np.log(resid @ resid / t.size) + 2 * z.shape[1] / t.size)
    res = DynamicOLS(y, x, lags=2, max_lead=3, method="aic").fit(bandwidth=0)
    assert (res.lags, res.leads) == (2, np.argmin(scores))
    assert res.resid.index.equals(pd.RangeIndex(3, 24 - res.leads))


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_all_kernels(data, kernel):
    y, x = data
    res = DynamicOLS(y, x).fit(cov_type="robust", kernel=kernel)
    # The names of the kernels are the names of the classes
    assert res.kernel == kernel


@pytest.mark.parametrize("kernel", ["bartlett", "parzen", "quadratic-spectral"])
@pytest.mark.parametrize("cov_type", ["unadjusted", "robust"])
def test_bandwidth_method(trivariate_data, kernel, cov_type):
    y, x = trivariate_data
    mod = DynamicOLS(y, x, lags=2, leads=2)
    default = mod.fit(cov_type=cov_type, kernel=kernel)
    newey_west = mod.fit(
        cov_type=cov_type, kernel=kernel, bandwidth_method="newey-west"
    )
    assert_allclose(default.bandwidth, newey_west.bandwidth, rtol=1e-13)
    assert_allclose(default.cov, newey_west.cov, rtol=1e-12)
    res = mod.fit(cov_type=cov_type, kernel=kernel, bandwidth_method="andrews")
    assert_allclose(res.params, default.params, rtol=1e-14)
    # The bandwidth of the kernel estimator built on the residuals (unadjusted) or
    # the scores (robust)
    _, rhs = mod._format_variables(res.leads, res.lags)
    eps = np.asarray(res.resid)[:, None]
    data = eps if cov_type == "unadjusted" else np.asarray(rhs) * eps
    kernel_est = get_kernel_estimator(kernel)
    expected = kernel_est(data, center=False, bandwidth_method="andrews")
    assert_allclose(res.bandwidth, expected.bandwidth, rtol=1e-12)
    assert abs(res.bandwidth - default.bandwidth) > 0.01
    # An explicit bandwidth is used whatever the method
    fixed = mod.fit(cov_type=cov_type, kernel=kernel, bandwidth=4.0)
    fixed_andrews = mod.fit(
        cov_type=cov_type, kernel=kernel, bandwidth=4.0, bandwidth_method="andrews"
    )
    assert fixed_andrews.bandwidth == 4.0
    assert_allclose(fixed_andrews.cov, fixed.cov, rtol=1e-12)


@pytest.mark.parametrize(
    ("spelling", "canonical"),
    [
        ("Newey-West", "newey-west"),
        ("newey_west", "newey-west"),
        ("NEWEYWEST", "newey-west"),
        ("Andrews", "andrews"),
    ],
)
def test_bandwidth_method_spellings(trivariate_data, spelling, canonical):
    y, x = trivariate_data
    mod = DynamicOLS(y, x, lags=2, leads=2)
    res = mod.fit(bandwidth_method=spelling)
    expected = mod.fit(bandwidth_method=canonical)
    assert_allclose(res.bandwidth, expected.bandwidth, rtol=1e-13)
    assert_allclose(res.cov, expected.cov, rtol=1e-14)
