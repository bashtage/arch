from math import prod, ulp

import numpy as np
from numpy.random import RandomState, default_rng
from numpy.testing import (
    assert_allclose,
    assert_almost_equal,
    assert_array_equal,
    assert_equal,
)
import pytest
from scipy import stats
from scipy.special import gamma, gammaln

from arch.univariate.distribution import (
    GeneralizedError,
    Normal,
    SkewStudent,
    StudentsT,
)


@pytest.fixture(params=[GeneralizedError, SkewStudent, StudentsT])
def distribution(request):
    return request.param


@pytest.fixture(params=[None, 12345, RandomState, default_rng])
def seed(request):
    if isinstance(request.param, int) or request.param is None:
        return request.param
    else:
        return request.param(12345)


class TestDistributions:
    @classmethod
    def setup_class(cls):
        cls.rng = RandomState(12345)
        cls.T = 1000
        cls.resids = cls.rng.standard_normal(cls.T)
        cls.sigma2 = 1 + cls.rng.random_sample(cls.resids.shape)

    def test_normal(self, seed):
        dist = Normal(seed=seed)
        ll1 = dist.loglikelihood([], self.resids, self.sigma2)
        scipy_dist = stats.norm
        ll2 = scipy_dist.logpdf(self.resids, scale=np.sqrt(self.sigma2)).sum()
        assert_almost_equal(ll1, ll2)

        assert_equal(dist.num_params, 0)

        bounds = dist.bounds(self.resids)
        assert_equal(len(bounds), 0)

        a, _ = dist.constraints()
        assert_equal(len(a), 0)

        assert_array_equal(dist.starting_values(self.resids), np.empty((0,)))

    def test_studentst(self, seed):
        dist = StudentsT(seed=seed)
        v = 4.0
        ll1 = dist.loglikelihood(np.array([v]), self.resids, self.sigma2)
        # Direct calculation of PDF, then log
        constant = np.exp(gammaln(0.5 * (v + 1)) - gammaln(0.5 * v))
        pdf = constant / np.sqrt(np.pi * (v - 2) * self.sigma2)
        pdf *= (1 + self.resids**2.0 / (self.sigma2 * (v - 2))) ** (-(v + 1) / 2)
        ll2 = np.log(pdf).sum()
        assert_almost_equal(ll1, ll2)

        assert_equal(dist.num_params, 1)

        bounds = dist.bounds(self.resids)
        assert_equal(len(bounds), 1)

        a, _ = dist.constraints()
        assert_equal(a.shape, (2, 1))

        k = stats.kurtosis(self.resids, fisher=False)
        sv = max((4.0 * k - 6.0) / (k - 3.0) if k > 3.75 else 12.0, 4.0)
        assert_array_equal(dist.starting_values(self.resids), np.array([sv]))

        with pytest.raises(
            ValueError, match=r"The shape parameter must be larger than 2"
        ):
            dist.simulate(np.array([1.5]))
        sim = dist.simulate(8.0)
        assert isinstance(sim(100), np.ndarray)

    def test_skewstudent(self, seed):
        dist = SkewStudent(seed=seed)
        assert dist.parameter_names() == ["eta", "lambda"]
        eta, lam = 4.0, 0.5
        ll1 = dist.loglikelihood(np.array([eta, lam]), self.resids, self.sigma2)
        # Direct calculation of PDF, then log
        const_c = gamma((eta + 1) / 2) / ((np.pi * (eta - 2)) ** 0.5 * gamma(eta / 2))
        const_a = 4 * lam * const_c * (eta - 2) / (eta - 1)
        const_b = (1 + 3 * lam**2 - const_a**2) ** 0.5

        resids = self.resids / self.sigma2**0.5
        power = -(eta + 1) / 2
        pdf = (
            const_b
            * const_c
            / self.sigma2**0.5
            * (
                1
                + 1
                / (eta - 2)
                * (
                    (const_b * resids + const_a)
                    / (1 + np.sign(resids + const_a / const_b) * lam)
                )
                ** 2
            )
            ** power
        )

        ll2 = np.log(pdf).sum()
        assert_almost_equal(ll1, ll2)

        assert_equal(dist.num_params, 2)

        bounds = dist.bounds(self.resids)
        assert_equal(len(bounds), 2)

        a, _ = dist.constraints()
        assert_equal(a.shape, (4, 2))

        k = stats.kurtosis(self.resids, fisher=False)
        sv = max((4.0 * k - 6.0) / (k - 3.0) if k > 3.75 else 12.0, 4.0)
        assert_array_equal(dist.starting_values(self.resids), np.array([sv, 0.0]))

        with pytest.raises(ValueError, match=r"The shape parameter must be larger"):
            dist.simulate(np.array([1.5, 0.0]))
        with pytest.raises(
            ValueError, match=r"The skew parameter must be smaller than 1"
        ):
            dist.simulate(np.array([4.0, 1.5]))
        with pytest.raises(
            ValueError, match=r"The skew parameter must be smaller than 1"
        ):
            dist.simulate(np.array([4.0, -1.5]))
        with pytest.raises(
            ValueError, match=r"The shape parameter must be larger than 2"
        ):
            dist.simulate(np.array([1.5, 1.5]))

        sim = dist.simulate([8.0, -0.2])
        assert isinstance(sim(100), np.ndarray)

    def test_ged(self, seed):
        dist = GeneralizedError(seed=seed)
        nu = 1.7
        ll1 = dist.loglikelihood(np.array([nu]), self.resids, self.sigma2)

        sigma = np.sqrt(self.sigma2)
        x = self.resids

        c = (2 ** (-2 / nu) * gamma(1 / nu) / gamma(3 / nu)) ** 0.5
        pdf = nu / (c * gamma(1 / nu) * 2 ** (1 + 1 / nu) * sigma)
        pdf *= np.exp(-(1 / 2) * np.abs(x / (c * sigma)) ** nu)
        ll2 = np.log(pdf).sum()
        assert_almost_equal(ll1, ll2)
        lls1 = dist.loglikelihood(
            np.array([nu]), self.resids, self.sigma2, individual=True
        )
        assert_almost_equal(lls1, np.log(pdf))

        assert_equal(dist.num_params, 1)

        bounds = dist.bounds(self.resids)
        assert_equal(len(bounds), 1)

        a, _ = dist.constraints()
        assert_equal(a.shape, (2, 1))

        assert_array_equal(dist.starting_values(self.resids), np.array([1.5]))

        with pytest.raises(
            ValueError, match=r"The shape parameter must be larger than 1"
        ):
            dist.simulate(np.array([0.9]))
        simulator = dist.simulate(1.5)
        rvs = simulator(1000)
        assert rvs.shape[0] == 1000
        assert str(hex(id(dist))) in dist.__repr__()
        assert dist.parameter_names() == ["nu"]


@pytest.mark.parametrize("rng", [default_rng, RandomState])
def test_ged_simulation_ordinary_shape(rng):
    nu = 1.5
    dist = GeneralizedError(seed=rng(233))
    sample = dist.simulate(nu)(100_000)
    cutoffs = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    expected = GeneralizedError().cdf(cutoffs, [nu])
    empirical = (sample[:, None] <= cutoffs).mean(axis=0)
    # The DKW bound at 0.01 is below 5e-9. A scale of sqrt(3), the limit for
    # large shapes, changes the CDF by 0.085 at -1 and 1.
    assert_allclose(empirical, expected, rtol=0, atol=0.01)


@pytest.mark.parametrize("rng", [default_rng, RandomState])
def test_ged_simulation_large_shape(rng):
    dist = GeneralizedError(seed=rng(233))
    sample = dist.simulate(500.0)((300, 100))
    assert sample.shape == (300, 100)
    cutoffs = np.array([-1.0, -0.31, 0.0, 0.31, 1.0])
    # Quadrature of the standardized density, which is flat to float64
    # precision over these cutoffs. The DKW bound at 0.018 is below 8e-9.
    expected = 0.5 + 0.2886779726625274 * cutoffs
    empirical = (sample.ravel()[:, None] <= cutoffs).mean(axis=0)
    assert_allclose(empirical, expected, rtol=0, atol=0.018)
    assert not np.any(sample == 0)


def test_ged_simulation_maximum_shape():
    dist = GeneralizedError(seed=233)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        draw = dist.simulate(np.finfo(float).max)(())
    assert isinstance(draw, np.float64)
    assert -np.sqrt(3.0) <= draw <= np.sqrt(3.0)


def test_bad_input():
    with pytest.raises(TypeError, match=r"Normal.__init__\(\) got an unexpected"):
        Normal(random_state="random_state")


DISTRIBUTIONS = [
    (Normal, ()),
    (StudentsT, (8.0,)),
    (StudentsT, (3.0,)),
    (GeneralizedError, (1.5,)),
    (GeneralizedError, (2.1,)),
    (SkewStudent, (8.0, -0.5)),
]


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_roundtrip_cdf_ppf(distribution):
    pits = np.arange(1, 100.0) / 100.0
    dist, param = distribution
    dist = dist()
    x = dist.ppf(pits, param)
    p = dist.cdf(x, param)
    assert_almost_equal(pits, p)

    pits = 0.3
    x = dist.ppf(pits, param)
    p = dist.cdf(x, param)
    assert_almost_equal(pits, p)


@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize(
    ("skew", "probability", "expected"),
    [
        (-0.9, np.nextafter(1.0, 0.0), 12.535601810976443),
        (0.9, np.nextafter(1.0, 0.0), 312.48964170109026),
        (-0.2, np.nextafter(1.0, 0.0), 145.0769272661238),
        (-0.999999, np.nextafter(1.0, 0.0), 1.1896026481430079),
        (-0.9, 1 - 1e-12, 4.768586495068847),
        (0.9, 1 - 1e-12, 99.30472268897068),
    ],
)
def test_skew_student_upper_tail_quantile(skew, probability, expected, scalar):
    # Reference quantiles use 100-digit inversion of the incomplete beta integral.
    pits = probability if scalar else np.array([probability])
    actual = SkewStudent().ppf(pits, [8.0, skew])
    assert_allclose(actual, expected, rtol=2e-10)


@pytest.mark.parametrize("skew", [-1.0, -0.999999, -0.9, 0.0, 0.9, 1.0])
def test_skew_student_quantile_endpoints(skew):
    support = 1.1895773785772162
    expected = [
        -support if skew == 1.0 else -np.inf,
        support if skew == -1.0 else np.inf,
    ]
    with np.errstate(all="raise"):
        actual = SkewStudent().ppf([0.0, 1.0], [8.0, skew])
    assert_allclose(actual, expected, rtol=1e-13)


@pytest.mark.parametrize("eta", [2.05, 8.0, 300.0])
@pytest.mark.parametrize("skew", [-1.0, 1.0])
def test_skew_student_cdf_support_boundary(eta, skew):
    dist = SkewStudent()
    parameters = [eta, skew]
    probability = 0.0 if skew == 1.0 else 1.0
    outside = -np.inf if skew == 1.0 else np.inf
    endpoint = dist.ppf(probability, parameters)
    values = [outside, np.nextafter(endpoint, outside), endpoint]

    with np.errstate(divide="raise", invalid="raise"):
        actual = dist.cdf(values, parameters)
        scalar = dist.cdf(endpoint, parameters)
    assert_array_equal(actual, np.full(3, probability))
    assert isinstance(scalar, float)
    assert scalar == probability


@pytest.mark.parametrize("skew", [-1.0, 1.0])
def test_skew_student_cdf_matches_standardized_half_t(skew):
    eta = 8.0
    ordinary_t = stats.t(df=eta)
    half_t_mean = 2 * ordinary_t.expect(lb=0.0)
    half_t_scale = np.sqrt(ordinary_t.var() - half_t_mean**2)
    positive_values = np.array([0.125, 0.5, 1.0, 4.0, np.inf])
    values = skew * (positive_values - half_t_mean) / half_t_scale
    tail = 2 * ordinary_t.sf(positive_values)
    expected = 1 - tail if skew == 1.0 else tail

    with np.errstate(divide="raise", invalid="raise"):
        actual = SkewStudent().cdf(values, [eta, skew])
    assert_allclose(actual, expected, atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize("skew", [np.nextafter(-1.0, 0.0), np.nextafter(1.0, 0.0)])
def test_skew_student_cdf_near_boundary_roundtrip(skew):
    dist = SkewStudent()
    parameters = [8.0, skew]
    probabilities = np.array([0.0, 1e-10, 0.01, 0.5, 0.95, 1.0 - 1e-10, 1.0])
    with np.errstate(divide="raise", invalid="raise"):
        actual = dist.cdf(dist.ppf(probabilities, parameters), parameters)
    # The round trip includes the numerical error of SciPy's t quantile.
    assert_allclose(actual, probabilities, atol=1e-10, rtol=0)


@pytest.mark.parametrize("eta", [2.01, 400.0])
@pytest.mark.parametrize("skew", [-1.0, -0.3, 0.0, 0.3, 1.0])
def test_skew_student_simulate_full_eta_domain(eta, skew):
    dist = SkewStudent(seed=default_rng(12345))
    draws = dist.simulate([eta, skew])(10)
    assert isinstance(draws, np.ndarray)
    assert draws.shape == (10,)
    assert draws.dtype == np.float64
    assert np.all(np.isfinite(draws))

    if skew == 0.0:
        uniforms = default_rng(12345).random(size=10)
        expected = stats.t(eta, scale=np.sqrt((eta - 2.0) / eta)).ppf(uniforms)
        assert_allclose(draws, expected, rtol=1e-12)

    with pytest.raises(
        ValueError, match=r"parameters\[0\] \(eta\) must be a finite float in"
    ):
        dist.ppf(0.5, [eta, skew])


@pytest.mark.parametrize("rng_cls", [default_rng, RandomState])
@pytest.mark.parametrize(
    ("eta", "skew"),
    [(10.0, 0.0), (10.0, -1.0), (10.0, 1.0), (2.01, -0.5), (400.0, 0.5)],
)
def test_skew_student_simulate_zero_dim(rng_cls, eta, skew):
    dist = SkewStudent(seed=rng_cls(12345))
    draw = dist.simulate([eta, skew])(())
    assert isinstance(draw, np.ndarray)
    assert draw.shape == ()
    assert draw.dtype == np.float64
    assert np.isfinite(draw)

    if 2.05 <= eta <= 300.0:
        rng = rng_cls(12345)
        u = (
            rng.random(size=())
            if rng_cls is default_rng
            else rng.random_sample(size=())
        )
        assert_allclose(draw, dist.ppf(u, [eta, skew]), rtol=1e-12)


def test_invalid_params():
    pits = np.arange(1, 100.0) / 100.0
    dist = Normal()
    with pytest.raises(ValueError, match=r"parameters must have 0 elements"):
        dist.ppf(pits, [1.0])
    dist = StudentsT()
    with pytest.raises(
        ValueError, match=r"parameters\[0\] \(nu\) must be a finite float in"
    ):
        dist.ppf(pits, [1.0])


def test_no_parameters_error(distribution):
    dist = distribution()
    pits = np.arange(1, 100.0) / 100.0
    with pytest.raises(ValueError, match=r"parameters must have"):
        dist.ppf(pits, None)
    with pytest.raises(ValueError, match=r"parameters must have"):
        dist.cdf(pits, None)


def test_random_state_seed_transition():
    with pytest.raises(TypeError, match=r"seed must be None, a non-negative integer"):
        Normal(seed="1234")


@pytest.mark.parametrize(
    ("dist", "expected"),
    [
        (Normal(), []),
        (StudentsT(), [12.0]),
        (SkewStudent(), [12.0, 0.0]),
        (GeneralizedError(), [1.5]),
    ],
)
def test_starting_values_non_finite_std_resid(dist, expected):
    # A model fit to a constant series can produce 0/0 standardized residuals, as on
    # macOS on x86-64, and fit must still be able to compute starting values
    std_resid = np.full(100, np.nan)
    assert_array_equal(dist.starting_values(std_resid), expected)
    std_resid[:50] = np.inf
    assert_array_equal(dist.starting_values(std_resid), expected)


@pytest.mark.parametrize("n", range(7))
@pytest.mark.parametrize(
    "z",
    [-np.inf, -1e300, -1e150, -50.0, 50.0, 1e150, 1e300, np.inf],
)
def test_normal_partial_moment_extreme_bounds(n, z):
    dist = Normal()
    expected = dist.moment(n) if z > 0 else 0.0
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        actual = dist.partial_moment(n, z)
    assert_allclose(actual, expected, atol=1e-15, rtol=1e-15)


@pytest.mark.parametrize("z", [-3.0, -1.5, 0.0, 1.5, 3.0])
def test_normal_partial_moment_finite_bounds(z):
    dist = Normal()
    phi = stats.norm.pdf(z)
    Phi = stats.norm.cdf(z)
    expected = {
        0: Phi,
        1: -phi,
        2: Phi - z * phi,
        3: -(z**2 + 2) * phi,
        4: 3 * Phi - (z**3 + 3 * z) * phi,
        5: -(z**4 + 4 * z**2 + 8) * phi,
        6: 15 * Phi - (z**5 + 5 * z**3 + 15 * z) * phi,
    }
    for n, ref in expected.items():
        assert_allclose(dist.partial_moment(n, z), ref, atol=1e-14, rtol=1e-13)


@pytest.mark.parametrize(
    ("n", "z", "nu", "expected", "rtol", "atol"),
    [
        (0, -0.31, 500, 0.41050982847461616, 2e-14, 0),
        (0, 0.31, 500, 0.5894901715253838, 2e-14, 0),
        (2, 0.31, 500, 0.5028666684945298, 2e-14, 0),
        (3, 0.31, 500, -0.6488589133488237, 2e-14, 0),
        (1, 12.0, 2, -2.1463837356630603e-32, 1e-13, 0),
        (2, -38.5, 2, 2.09e-321, 0, 5e-324),
        (2, -38.3, 2, 4.5007856e-318, 0, 5e-324),
        (174, 0.0, 1.01, 4.8106929748245785e286, 2e-12, 0),
        (1600, -1.758, 500, 1.1909224466789309e-30, 4e-9, 0),
        (2, 1e300, 500, 1.0, 2e-14, 0),
    ],
)
def test_ged_partial_moment_numeric_stability(n, z, nu, expected, rtol, atol):
    # Reference values integrate the standardized density in high precision or
    # evaluate its incomplete gamma integral before rounding to float64.
    with np.errstate(over="raise", invalid="raise"):
        actual = GeneralizedError().partial_moment(n, z, [nu])
    assert_allclose(actual, expected, rtol=rtol, atol=atol)


def test_ged_complete_moment_numeric_stability():
    with np.errstate(over="raise", invalid="raise"):
        actual = GeneralizedError().moment(174, [1.01])
    assert_allclose(actual, 9.621385949649157e286, rtol=2e-12, atol=0)


def test_ged_complete_moment_float64_overflow():
    # At nu=2 the GED is standard normal, with even moments (n - 1)!!.
    # Order 300 is the last even order with a finite float64 moment.
    dist = GeneralizedError()
    assert_allclose(
        dist.moment(300, [2.0]), float(prod(range(1, 300, 2))), rtol=1e-12, atol=0
    )
    assert_equal(dist.moment(302, [2.0]), np.inf)


@pytest.mark.parametrize(("cutoff", "expected"), [(38.5, -11 * ulp(0.0)), (38.6, -0.0)])
def test_ged_first_partial_moment_float64_underflow(cutoff, expected):
    # At nu=2 the first partial moment is -phi(z), where phi is the
    # standard normal density. Both signs approach zero from below.
    dist = GeneralizedError()
    for z in (-cutoff, cutoff):
        actual = dist.partial_moment(1, z, [2.0])
        assert_equal(actual, expected)
        assert np.signbit(actual)


@pytest.mark.parametrize("nu", [1.01, 2.0, 8.0, 500.0])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 16])
def test_ged_partial_moment_symmetry_and_limits(n, nu):
    dist = GeneralizedError()
    params = [nu]
    full = dist.moment(n, params)
    assert_allclose(dist.partial_moment(n, np.inf, params), full, rtol=2e-14)
    assert_equal(dist.partial_moment(n, -np.inf, params), 0)
    left = dist.partial_moment(n, -0.31, params)
    right = dist.partial_moment(n, 0.31, params)
    assert_allclose(right, full - (-1) ** n * left, rtol=2e-14, atol=0)
