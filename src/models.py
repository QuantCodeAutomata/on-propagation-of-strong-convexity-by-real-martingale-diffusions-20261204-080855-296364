"""Volatility coefficients and test functions used by the experiments.

Time-homogeneous volatilities are functions ``sigma(x)``; every Euler process
uses the time-dependent signature ``sigma(t, x)`` (see ``homogeneous``).
"""

from typing import Callable

import numpy as np

from src import config

Array = np.ndarray
Sigma = Callable[[float, Array], Array]


# ----------------------------------------------------------------------------
# Time-homogeneous volatilities sigma(x)
# ----------------------------------------------------------------------------
def sigma_const(x: Array) -> Array:
    """sigma(x) = 1 (Brownian motion)."""
    return np.ones_like(x)


def sigma_arctan(x: Array) -> Array:
    """sigma_B(x) = 1 + (0.4/pi) arctan(x), values in [0.8, 1.2] (exp 1)."""
    return 1.0 + (config.EXP1_ARCTAN_AMPLITUDE / np.pi) * np.arctan(x)


def sigma_tanh(x: Array) -> Array:
    """sigma(x) = 1 + 0.4 tanh(x), values in (0.6, 1.4) (exp 2, exp 3 case A)."""
    return 1.0 + 0.4 * np.tanh(x)


def sigma_sqrt2sin(x: Array) -> Array:
    """sigma(x) = sqrt(2 + sin x), values in [1, sqrt 3] (exp 2, exp 3 case B)."""
    return np.sqrt(2.0 + np.sin(x))


def sigma_sqrt_theta(theta: float) -> Callable[[Array], Array]:
    """sigma_bar(x) = sqrt(1 + theta (1 + sin x)) (exp 6 sensitivity to the volatility gap)."""

    def sigma(x: Array) -> Array:
        return np.sqrt(1.0 + theta * (1.0 + np.sin(x)))

    return sigma


def sigma_bar_pair1(x: Array) -> Array:
    """sigma_bar(x) = sqrt(2 + sin x) (exp 6 pair 1, equals theta = 1)."""
    return np.sqrt(2.0 + np.sin(x))


HOMOGENEOUS_SIGMAS: dict[str, Callable[[Array], Array]] = {
    "const": sigma_const,
    "arctan": sigma_arctan,
    "tanh": sigma_tanh,
    "sqrt2sin": sigma_sqrt2sin,
}


def homogeneous(sigma: Callable[[Array], Array]) -> Sigma:
    """Wrap a time-homogeneous sigma(x) into the engine signature sigma(t, x)."""

    def wrapped(t: float, x: Array) -> Array:
        return sigma(x)

    return wrapped


def sigma2_homogeneous(name: str, x: Array) -> Array:
    """sigma^2(x) of a named time-homogeneous volatility."""
    return HOMOGENEOUS_SIGMAS[name](x) ** 2


# ----------------------------------------------------------------------------
# Time-inhomogeneous volatilities sigma(t, x)  (exp 4 and exp 5)
# ----------------------------------------------------------------------------
def exp4_coefficients(t: float | Array) -> tuple[float | Array, float | Array, float | Array, float | Array]:
    """(a, b, a', b') of sigma^2(t,x) = a(t) + b(t) sin x, a = 2 + 0.4 cos(2 pi t/T), b = 0.3 cos(2 pi t/T)."""
    w = 2.0 * np.pi / config.EXP4_T
    c, s = np.cos(w * t), np.sin(w * t)
    a = config.EXP4_A_MEAN + config.EXP4_A_AMPLITUDE * c
    b = config.EXP4_B_AMPLITUDE * c
    da = -config.EXP4_A_AMPLITUDE * w * s
    db = -config.EXP4_B_AMPLITUDE * w * s
    return a, b, da, db


def exp4_sigma2(t: float | Array, x: Array) -> Array:
    """sigma^2(t,x) = a(t) + b(t) sin x."""
    a, b, _, _ = exp4_coefficients(t)
    return a + b * np.sin(x)


def exp4_sigma(t: float, x: Array) -> Array:
    """sigma(t,x) = sqrt(a(t) + b(t) sin x)."""
    return np.sqrt(exp4_sigma2(t, x))


def exp4_dt_log_sigma2(t: float | Array, x: Array) -> Array:
    """d/dt log sigma^2(t,x) = (a' + b' sin x) / (a + b sin x)."""
    a, b, da, db = exp4_coefficients(t)
    s = np.sin(x)
    return (da + db * s) / (a + b * s)


def exp4_dxdt_log_sigma2(t: float | Array, x: Array) -> Array:
    """d/dx d/dt log sigma^2(t,x) = cos x (a b' - a' b) / (a + b sin x)^2 (Lipschitz constant K, Assumption 3.6)."""
    a, b, da, db = exp4_coefficients(t)
    return np.cos(x) * (a * db - da * b) / (a + b * np.sin(x)) ** 2


def piece_start(t: float, n_pieces: int, horizon: float) -> float:
    """Left end t_{k-1} of the piece of the uniform partition containing the step starting at t."""
    width = horizon / n_pieces
    k = np.floor(t / width + 1e-9)
    return float(min(k, n_pieces - 1) * width)


def snapshot_sigma(sigma_full: Sigma, n_pieces: int, horizon: float) -> Sigma:
    """Snapshot approximation sigma^(n)(t,x) = sigma(t_{k-1}, x) on (t_{k-1}, t_k] (Lemma 3.1, Theorem 3.7)."""

    def sigma(t: float, x: Array) -> Array:
        return sigma_full(piece_start(t, n_pieces, horizon), x)

    return sigma


def local_average_sigma(n_pieces: int, horizon: float) -> Sigma:
    """Local-average approximation sigma^(n)(t,x) = (n/T int_{piece} sigma^2(s,x) ds)^{1/2} (Lemma 3.2).

    For sigma^2 = a(t) + b(t) sin x the integral over a piece is closed form because only
    cos(2 pi s / T) depends on s: mean over [u, v] of cos(w s) = (sin(w v) - sin(w u)) / (w (v - u)).
    """
    width = horizon / n_pieces
    w = 2.0 * np.pi / config.EXP4_T

    def sigma(t: float, x: Array) -> Array:
        u = piece_start(t, n_pieces, horizon)
        mean_cos = (np.sin(w * (u + width)) - np.sin(w * u)) / (w * width)
        a = config.EXP4_A_MEAN + config.EXP4_A_AMPLITUDE * mean_cos
        b = config.EXP4_B_AMPLITUDE * mean_cos
        return np.sqrt(a + b * np.sin(x))

    return sigma


def exp5_a(t: float | Array) -> float | Array:
    """a(t) = 1 + 0.3 cos(2 pi t / period); sigma^2(t,x) = a(t) (2 + sin x), rho(t) = -a(t)."""
    return 1.0 + config.EXP5_A_AMPLITUDE * np.cos(2.0 * np.pi * t / config.EXP5_PERIOD)


def exp5_sigma2(t: float | Array, x: Array) -> Array:
    """sigma^2(t,x) = a(t) (2 + sin x)."""
    return exp5_a(t) * (2.0 + np.sin(x))


def exp5_sigma(t: float, x: Array) -> Array:
    """sigma(t,x) = sqrt(a(t) (2 + sin x))."""
    return np.sqrt(exp5_sigma2(t, x))


def exp5_dt_log_sigma2(t: float | Array, x: Array) -> Array:
    """d/dt log sigma^2(t,x) = a'(t)/a(t) (independent of x)."""
    w = 2.0 * np.pi / config.EXP5_PERIOD
    da = -config.EXP5_A_AMPLITUDE * w * np.sin(w * t)
    return da / exp5_a(t) * np.ones_like(x)


def exp5_drift(t: float, x: Array) -> Array:
    """Drift d(sigma^2)/dx = a(t) cos x of the change-of-measure diffusion (Remark 3.10)."""
    return exp5_a(t) * np.cos(x)


def exp5_half_dxx_sigma2(t: float, x: Array) -> Array:
    """(1/2) d^2 sigma^2 / dx^2 = -(1/2) a(t) sin x (Eq. 47)."""
    return -0.5 * exp5_a(t) * np.sin(x)


# ----------------------------------------------------------------------------
# Test functions
# ----------------------------------------------------------------------------
def f_abs(x: Array) -> Array:
    """f1(x) = |x|."""
    return np.abs(x)


def f_call(x: Array) -> Array:
    """f2(x) = max(x - 1, 0)."""
    return np.maximum(x - 1.0, 0.0)


def f_square(x: Array) -> Array:
    """f3(x) = x^2."""
    return x**2


def g1(x: Array) -> Array:
    """g1(x) = x^2/2."""
    return 0.5 * x**2


def g2(x: Array) -> Array:
    """g2(x) = x^4/12."""
    return x**4 / 12.0


def g3(x: Array) -> Array:
    """g3(x) = log(1 + x^2), sign-changing second derivative."""
    return np.log1p(x**2)


def g4(x: Array) -> Array:
    """g4(x) = |x|^3/6."""
    return np.abs(x) ** 3 / 6.0


def d2_g1(x: Array) -> Array:
    """g1'' = 1."""
    return np.ones_like(x)


def d2_g2(x: Array) -> Array:
    """g2'' = x^2."""
    return x**2


def d2_g3(x: Array) -> Array:
    """g3'' = 2 (1 - x^2) / (1 + x^2)^2."""
    return 2.0 * (1.0 - x**2) / (1.0 + x**2) ** 2


def d2_g4(x: Array) -> Array:
    """g4'' = |x|."""
    return np.abs(x)


G_FUNCTIONS: dict[str, tuple[Callable[[Array], Array], Callable[[Array], Array]]] = {
    "g1": (g1, d2_g1),
    "g2": (g2, d2_g2),
    "g3": (g3, d2_g3),
    "g4": (g4, d2_g4),
}

CONVEX_FUNCTIONS: dict[str, Callable[[Array], Array]] = {
    "abs": f_abs,
    "call_K1": f_call,
    "square": f_square,
}


def exp6_functions() -> dict[str, Callable[[Array], Array]]:
    """Convex test functions of linear growth used in exp 6."""
    return {
        "|x|": lambda x: np.abs(x),
        "max(x,0)": lambda x: np.maximum(x, 0.0),
        "(x-1)+": lambda x: np.maximum(x - 1.0, 0.0),
        "(x+1)+": lambda x: np.maximum(x + 1.0, 0.0),
        "max(-x,0)": lambda x: np.maximum(-x, 0.0),
    }


def exp5_f_quartic(x: Array) -> Array:
    """f(x) = x^2/2 + w x^4/12 with f'' = 1 + w x^2 (non-trivial Eq. 47 check)."""
    return 0.5 * x**2 + config.EXP5_QUARTIC_WEIGHT * x**4 / 12.0


def exp5_d2_f_quartic(x: Array) -> Array:
    """f'' = 1 + w x^2."""
    return 1.0 + config.EXP5_QUARTIC_WEIGHT * x**2


def x_grid() -> Array:
    """Grid of starting points {-2, -1.75, ..., 2}."""
    n = int(round((config.X_GRID_MAX - config.X_GRID_MIN) / config.X_GRID_STEP)) + 1
    return np.linspace(config.X_GRID_MIN, config.X_GRID_MAX, n)
