"""Unit tests of the simulation engine, statistics and model definitions on small synthetic inputs."""

import numpy as np
import pytest

from data import generate_synthetic as gs
from src import euler, models, stats, strong_convexity, timedep


def _engine(sigma, x0, clocks, dt, seed=1, drift=None):
    rng = gs.make_rng(seed)
    proc = euler.Process(np.asarray(x0, float), sigma, drift)
    return euler.simulate([proc], clocks, dt, gs.normal_stream(rng))[0]


def test_brownian_motion_terminal_moments():
    n = 100_000
    rec = _engine(models.homogeneous(models.sigma_const), [0.0, 1.0], np.full((1, n), 0.5), 0.01)
    assert rec.shape == (1, 2, n)
    assert abs(rec[0, 0].mean()) < 4 * np.sqrt(0.5 / n)
    assert rec[0, 0].var() == pytest.approx(0.5, rel=0.03)
    assert rec[0, 1].mean() == pytest.approx(1.0, abs=0.01)


def test_random_clock_interpolates_between_grid_times():
    n = 100_000
    clocks = np.full((1, n), 0.255)
    rec = _engine(models.homogeneous(models.sigma_const), [0.0], clocks, 0.01)
    assert rec[0, 0].var() == pytest.approx(0.255, rel=0.03)


def test_common_random_numbers_across_starting_points():
    rec = _engine(models.homogeneous(models.sigma_const), [0.0, 2.0], np.full((1, 1000), 1.0), 0.05)
    assert np.allclose(rec[0, 1] - rec[0, 0], 2.0)


def test_martingale_property_state_dependent_sigma():
    n = 100_000
    rec = _engine(models.homogeneous(models.sigma_tanh), [0.7], np.full((1, n), 1.0), 0.01)
    assert rec[0, 0].mean() == pytest.approx(0.7, abs=4 * rec[0, 0].std() / np.sqrt(n))


def test_drift_enters_euler_step():
    rec = _engine(lambda t, x: 0.0 * x, [0.0], np.full((1, 10), 1.0), 0.1, drift=lambda t, x: 2.0 + 0 * x)
    assert np.allclose(rec, 2.0)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        _engine(models.homogeneous(models.sigma_const), [0.0], np.full((1, 5), 1.0), -0.1)
    with pytest.raises(ValueError):
        euler.simulate([euler.Process(np.zeros((1, 3)), models.homogeneous(models.sigma_const))],
                       np.full((1, 5), 1.0), 0.1, gs.normal_stream(gs.make_rng(0)))


def test_moments_merge_equals_full_sample():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(3, 1000))
    m = stats.Moments()
    m.update(data[:, :300])
    m.update(data[:, 300:])
    assert np.allclose(m.mean, data.mean(axis=1))
    assert np.allclose(m.variance, data.var(axis=1, ddof=1))
    assert np.allclose(m.se, data.std(axis=1, ddof=1) / np.sqrt(1000))


def test_second_difference_of_quadratic_is_exact():
    x = np.arange(-2, 2.01, 0.25)
    assert np.allclose(stats.second_difference(x[None, :] ** 2, 0.25), 2.0)


def test_streams_reproducible_and_distinct():
    a, b = gs.make_rng(5, 0).standard_normal(4), gs.make_rng(5, 0).standard_normal(4)
    c = gs.make_rng(5, 1).standard_normal(4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_erlang_clock_moments():
    t = gs.erlang_clock(gs.make_rng(3), 10, 1.0, 200_000)
    assert t.mean() == pytest.approx(1.0, abs=0.01)
    assert t.var() == pytest.approx(1.0 / 10, rel=0.03)


def test_exponential_clock_mean_and_validation():
    tau = gs.exponential_clock(gs.make_rng(3), 4.0, 200_000)
    assert tau.mean() == pytest.approx(0.25, rel=0.02)
    with pytest.raises(ValueError):
        gs.exponential_clock(gs.make_rng(3), 0.0, 10)


def test_volatility_ranges_match_paper_design():
    x = np.linspace(-30, 30, 20001)
    assert models.sigma_arctan(x).min() >= 0.8 and models.sigma_arctan(x).max() <= 1.2
    assert models.sigma_tanh(x).min() >= 0.6 and models.sigma_tanh(x).max() <= 1.4
    s = models.sigma_sqrt2sin(x)
    assert s.min() >= 1.0 - 1e-9 and s.max() <= np.sqrt(3) + 1e-9


def test_second_derivatives_match_numerical_differences():
    x = np.linspace(-2, 2, 41)
    h = 1e-3
    for g, d2 in ((models.g2, models.d2_g2), (models.g3, models.d2_g3), (models.g4, models.d2_g4)):
        fd = (g(x + h) - 2 * g(x) + g(x - h)) / h**2
        assert np.allclose(fd, d2(x), atol=1e-3)


def test_exp6_functions_are_convex_with_linear_growth():
    x = np.linspace(-5, 5, 101)
    for f in models.exp6_functions().values():
        assert (stats.second_difference(f(x)[None, :], x[1] - x[0]) >= -1e-9).all()


def test_semiconvexity_and_ranges_of_corollary_2_10():
    assert strong_convexity.semiconvexity_parameter("sqrt2sin") == pytest.approx(-1.0, abs=1e-6)
    lo, hi = strong_convexity.sigma2_range("tanh")
    assert lo / hi == pytest.approx(0.36 / 1.96, abs=1e-3)


def test_time_dependent_coefficients_satisfy_design_constraints():
    c = timedep.exp4_coeffs()
    t, x = np.meshgrid(np.linspace(0, 1, 50), np.linspace(-5, 5, 50))
    assert timedep.sigma2(c, t, x).min() >= 1.3 - 1e-9
    c5 = timedep.exp5_coeffs()
    assert timedep.integral_rho(c5, 1.0) == pytest.approx(-1.0, abs=1e-6)
    assert timedep.min_rho(c5, 1.0) == pytest.approx(-1.3, abs=1e-3)
