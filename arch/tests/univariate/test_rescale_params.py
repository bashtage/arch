from functools import partial

import numpy as np
from numpy.testing import assert_allclose
import pytest

from arch.univariate import (
    APARCH,
    ARCH,
    ARCHInMean,
    ARX,
    ConstantMean,
    ConstantVariance,
    EGARCH,
    EWMAVariance,
    FIAPARCH,
    FIGARCH,
    FixedVariance,
    GARCH,
    HARCH,
    HARX,
    MAMean,
    MIDASHyperbolic,
    NGARCH,
    Normal,
    RiskMetrics2006,
    ZeroMean,
)
from arch.univariate.volatility import VolatilityProcess


@pytest.fixture(scope="module")
def small_garch_data():
    """Returns simulated from a GARCH(1,1) at a small scale (var ~ 1e-6)."""
    rs = np.random.RandomState([2389280, 238901, 382908031])
    mod = ZeroMean(None, volatility=GARCH(), distribution=Normal(seed=rs))
    sim = mod.simulate([1e-3, 0.05, 0.90], initial_value_vol=1e-3 / 0.05, nobs=1500)
    return sim.data


def _check_descale_via_fix(model_cls, y, **kwargs):
    """
    Fit with rescale=True, descale the parameters, and check that the
    descaled parameters reproduce the fit on the original data exactly:
    the conditional volatility path (divided by the scale) and the
    log-likelihood (up to the -n*log(scale) Jacobian term of the density).
    """
    mod_scaled = model_cls(y, rescale=True, **kwargs)
    res_scaled = mod_scaled.fit(disp="off")
    scale = res_scaled.scale
    assert scale > 1.0
    params_orig = res_scaled.params_original_scale.values

    mod_orig = model_cls(y, rescale=False, **kwargs)
    fixed = mod_orig.fix(params_orig)
    nobs = mod_orig._fit_y.shape[0]

    assert_allclose(
        np.asarray(fixed.conditional_volatility),
        np.asarray(res_scaled.conditional_volatility) / scale,
        rtol=1e-6,
        atol=1e-12,
        equal_nan=True,
    )
    assert_allclose(
        np.asarray(fixed.resid),
        np.asarray(res_scaled.resid) / scale,
        rtol=1e-6,
        atol=1e-12,
        equal_nan=True,
    )
    # llf on scaled data is llf on the original data minus n*log(scale)
    assert_allclose(
        fixed.loglikelihood,
        res_scaled.loglikelihood + nobs * np.log(scale),
        rtol=1e-8,
        atol=1e-6,
    )
    return res_scaled


# Mean models, all with a GARCH volatility
@pytest.mark.parametrize(
    "model_cls",
    [ZeroMean, ConstantMean, ARX, HARX, MAMean],
)
def test_descale_mean_models(small_garch_data, model_cls):
    if model_cls is ARX:
        cls = lambda y, rescale: ARX(y, lags=1, volatility=GARCH(), rescale=rescale)  # noqa: E731
    elif model_cls is HARX:
        cls = lambda y, rescale: HARX(y, lags=1, volatility=GARCH(), rescale=rescale)  # noqa: E731
    elif model_cls is MAMean:
        cls = lambda y, rescale: MAMean(y, lags=1, volatility=GARCH(), rescale=rescale)  # noqa: E731
    else:
        cls = lambda y, rescale: model_cls(y, volatility=GARCH(), rescale=rescale)  # noqa: E731
    _check_descale_via_fix(cls, small_garch_data)


# Volatility models, all with a ConstantMean
VOL_MODELS = [
    ("garch", GARCH),
    ("garch-power-1.5", partial(GARCH, power=1.5)),
    ("arch", ARCH),
    ("harch", HARCH),
    ("midas", MIDASHyperbolic),
    ("figarch", FIGARCH),
    ("fiaparch-fixed", partial(FIAPARCH, delta=1.5)),
    ("fiaparch-est", FIAPARCH),
    ("aparch-fixed", partial(APARCH, delta=1.5)),
    ("aparch-est", APARCH),
    ("ngarch", NGARCH),
    ("egarch", EGARCH),
    ("constant-variance", ConstantVariance),
    ("ewma", EWMAVariance),
    ("riskmetrics", RiskMetrics2006),
]


@pytest.mark.parametrize(("name", "vol"), VOL_MODELS, ids=[v[0] for v in VOL_MODELS])
def test_descale_vol_models(small_garch_data, name, vol):
    cls = lambda y, rescale: ConstantMean(y, volatility=vol(), rescale=rescale)  # noqa: E731
    _check_descale_via_fix(cls, small_garch_data)


def test_descale_fixed_variance(small_garch_data):
    # FixedVariance has a "scale" parameter unless unit_scale is set
    nobs = small_garch_data.shape[0]
    cls = lambda y, rescale: ConstantMean(  # noqa: E731
        y, volatility=FixedVariance(np.full(nobs, 1e-6)), rescale=rescale
    )
    _check_descale_via_fix(cls, small_garch_data)


def test_descale_fixed_variance_unit_scale(small_garch_data):
    # unit_scale has no variance parameter, so descaling it is the identity:
    # only the mean constant divides by the scale. (The fix-based check does
    # not apply here: the fixed variance is 1.0 on both scales, so the two
    # fits are not the same model on rescaled data.)
    nobs = small_garch_data.shape[0]
    mod = ConstantMean(
        small_garch_data,
        volatility=FixedVariance(np.full(nobs, 1.0), unit_scale=True),
        rescale=True,
    )
    res = mod.fit(disp="off")
    assert res.scale > 1.0
    # The only parameter is the mean, so the descaled vector is just the
    # fitted vector divided by the scale.
    assert_allclose(res.params_original_scale.values, res.params.values / res.scale)


@pytest.mark.parametrize("bad_scale", [0.0, -1.0, np.nan, np.inf])
def test_descale_invalid_scale_raises(small_garch_data, bad_scale):
    mod = ConstantMean(small_garch_data, volatility=GARCH(), rescale=False)
    with pytest.raises(ValueError, match="positive, finite"):
        mod.descale_parameters([0.0, 0.01, 0.05, 0.9], scale=bad_scale)


@pytest.mark.parametrize("form", ["vol", "var", 1.5, "log"])
def test_descale_arch_in_mean(small_garch_data, form):
    cls = lambda y, rescale: ARCHInMean(  # noqa: E731
        y, lags=1, form=form, volatility=GARCH(), rescale=rescale
    )
    _check_descale_via_fix(cls, small_garch_data)


@pytest.mark.parametrize("form", ["vol", "var", 1.5])
def test_descale_arch_in_mean_no_constant(small_garch_data, form):
    # Without a constant there is no shift for kappa to absorb in the
    # non-log forms; only kappa itself rescales.
    cls = lambda y, rescale: ARCHInMean(  # noqa: E731
        y, lags=1, form=form, constant=False, volatility=GARCH(), rescale=rescale
    )
    _check_descale_via_fix(cls, small_garch_data)


def test_descale_arch_in_mean_log_no_constant_raises(small_garch_data):
    mod = ARCHInMean(
        small_garch_data,
        lags=1,
        form="log",
        constant=False,
        volatility=GARCH(),
        rescale=True,
    )
    res = mod.fit(disp="off")
    assert res.scale > 1.0
    with pytest.raises(NotImplementedError):
        _ = res.params_original_scale


def test_descale_scale_one_is_identity(small_garch_data):
    mod = ARX(small_garch_data, lags=1, volatility=GARCH(), rescale=False)
    res = mod.fit(disp="off")
    assert res.scale == 1.0
    assert_allclose(res.params_original_scale, res.params)
    assert_allclose(res.std_err_original_scale, res.std_err)
    assert_allclose(res.tvalues_original_scale, res.tvalues)
    assert_allclose(res.pvalues_original_scale, res.pvalues)
    assert_allclose(res.conf_int(original_scale=True), res.conf_int())


def test_descale_fit_round_trip(small_garch_data):
    # Follow the pattern of test_rescale.py::test_blank: simulate from known
    # parameters and start the unscaled fit there, so both fits find the
    # same optimum and can be compared directly.
    mod = ARX(small_garch_data, lags=1, volatility=GARCH(), rescale=True)
    res_scaled = mod.fit(disp="off")
    params_orig = res_scaled.params_original_scale

    mod_orig = ARX(small_garch_data, lags=1, volatility=GARCH(), rescale=False)
    res_orig = mod_orig.fit(starting_values=params_orig.values, disp="off")
    assert_allclose(params_orig, res_orig.params, rtol=1e-2, atol=1e-8)
    assert_allclose(
        res_scaled.std_err_original_scale, res_orig.std_err, rtol=1e-2, atol=1e-8
    )
    assert_allclose(
        res_scaled.conf_int(original_scale=True),
        res_orig.conf_int(),
        rtol=1e-2,
        atol=1e-8,
    )


def test_descale_unsupported_volatility_raises(small_garch_data):
    # A volatility process without a descale implementation raises
    class NoDescale(VolatilityProcess):
        def parameter_names(self):
            return []

        def compute_variance(self, *args, **kwargs):
            raise NotImplementedError

        def _analytic_forecast(self, *args, **kwargs):
            raise NotImplementedError

        def _check_forecasting_method(self, *args, **kwargs):
            raise NotImplementedError

        def _simulation_forecast(self, *args, **kwargs):
            raise NotImplementedError

        def bounds(self, *args, **kwargs):
            return []

        def constraints(self, *args, **kwargs):
            raise NotImplementedError

        def simulate(self, *args, **kwargs):
            raise NotImplementedError

        def starting_values(self, *args, **kwargs):
            return np.empty(0)

    mod = ConstantMean(small_garch_data, volatility=NoDescale())
    # Exercise the stub's trivial methods so they are covered too.
    assert mod.volatility.parameter_names() == []
    assert mod.volatility.bounds() == []
    assert mod.volatility.starting_values().shape == (0,)
    with pytest.raises(NotImplementedError):
        mod.descale_parameters([0.0], scale=1000.0)
