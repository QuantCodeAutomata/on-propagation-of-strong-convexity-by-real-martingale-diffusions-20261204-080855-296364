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
