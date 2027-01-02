import numpy as np
from numpy.testing import assert_allclose
import pytest

from arch.data import sp500
from arch.univariate import EGARCH, GARCH, ConstantMean, RiskMetrics2006


@pytest.mark.parametrize("volatility", [GARCH, EGARCH, RiskMetrics2006])
def test_rescale_user_backcast(volatility):
    y = sp500.load()["Adj Close"].pct_change().dropna().iloc[:500]
    process = volatility()
    backcast = float(np.var(y.to_numpy()))
    if isinstance(process, RiskMetrics2006):
        backcast = np.linspace(0.5, 1.5, process.kmax) * backcast
    original = np.copy(backcast)

    result = ConstantMean(y, volatility=process, rescale=True).fit(
        disp="off", backcast=backcast
    )
    assert_allclose(backcast, original)
    scale = result.scale
    assert scale != 1.0
    direct = ConstantMean(scale * y, volatility=volatility(), rescale=False).fit(
        disp="off", backcast=scale**2 * backcast
    )

    assert_allclose(result.loglikelihood, direct.loglikelihood, rtol=1e-6)
    assert_allclose(result.params, direct.params, rtol=1e-5, atol=1e-6)
    assert_allclose(
        result.conditional_volatility, direct.conditional_volatility, rtol=1e-5
    )
    cov = result.model.compute_param_cov(result.params.to_numpy(), backcast=backcast)
    assert_allclose(cov, direct.param_cov, rtol=1e-4, atol=1e-6)
    assert_allclose(result.forecast().variance, direct.forecast().variance, rtol=1e-5)
