"""Time-dependent volatilities sigma^2(t, x) = alpha(t) + beta(t) sin x (paper Section 3 designs).

Experiment 4: alpha(t) = 2 + 0.4 cos(2 pi t / T), beta(t) = 0.3 cos(2 pi t / T).
Experiment 5: sigma^2(t, x) = a(t) (2 + sin x) with a(t) = 1 + 0.3 cos(2 pi t / period), i.e. alpha = 2a, beta = a.
Piecewise-constant-in-time approximations of Lemma 3.1 / 3.2 are built from any such coefficient set.
"""

from typing import Callable, NamedTuple

import numpy as np

from src import config

Array = np.ndarray
TimeFn = Callable[[Array | float], Array | float]
SigmaFn = Callable[[float, Array], Array]

_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(8)  # exact for the smooth cosines used here


class Coeffs(NamedTuple):
    """sigma^2(t, x) = alpha(t) + beta(t) sin x with the time derivatives d_alpha, d_beta."""

    alpha: TimeFn
    beta: TimeFn
    d_alpha: TimeFn
    d_beta: TimeFn


def exp4_coeffs() -> Coeffs:
    """a(t) = 2 + 0.4 cos(2 pi t / T), b(t) = 0.3 cos(2 pi t / T), sigma^2 = a + b sin x >= 1.3."""
    w = 2.0 * np.pi / config.EXP4_T
    am, aa, ba = config.EXP4_A_MEAN, config.EXP4_A_AMPLITUDE, config.EXP4_B_AMPLITUDE
    return Coeffs(
        alpha=lambda t: am + aa * np.cos(w * t),
        beta=lambda t: ba * np.cos(w * t),
        d_alpha=lambda t: -aa * w * np.sin(w * t),
        d_beta=lambda t: -ba * w * np.sin(w * t),
    )


def exp5_coeffs() -> Coeffs:
    """sigma^2(t, x) = a(t) (2 + sin x), a(t) = 1 + 0.3 cos(2 pi t / period)."""
    w = 2.0 * np.pi / config.EXP5_PERIOD
    amp = config.EXP5_A_AMPLITUDE
    a = lambda t: 1.0 + amp * np.cos(w * t)
    da = lambda t: -amp * w * np.sin(w * t)
    return Coeffs(alpha=lambda t: 2.0 * a(t), beta=a, d_alpha=lambda t: 2.0 * da(t), d_beta=da)


def sigma2(c: Coeffs, t: float | Array, x: Array) -> Array:
    """sigma^2(t, x)."""
    return c.alpha(t) + c.beta(t) * np.sin(x)


def d2_sigma2_dx2(c: Coeffs, t: float | Array, x: Array) -> Array:
    """Second spatial derivative -beta(t) sin x of sigma^2."""
    return -c.beta(t) * np.sin(x)


def dlog_sigma2_dt(c: Coeffs, t: float | Array, x: Array) -> Array:
    """d/dt log sigma^2(t, x) = (alpha' + beta' sin x) / sigma^2 (integrand of Eq. 36)."""
    return (c.d_alpha(t) + c.d_beta(t) * np.sin(x)) / sigma2(c, t, x)


def sigma_full(c: Coeffs) -> SigmaFn:
    """sigma(t, x) = sqrt(sigma^2(t, x)) (original diffusion)."""
    return lambda t, x: np.sqrt(sigma2(c, t, x))


def _piece_start(t: float, horizon: float, n_pieces: int) -> float:
    """Left end t_{k-1} of the piece (t_{k-1}, t_k] of the uniform partition containing the Euler step time t."""
    width = horizon / n_pieces
    return float(np.floor(t / width + 1e-9) * width)


def sigma_snapshot(c: Coeffs, horizon: float, n_pieces: int) -> SigmaFn:
    """sigma^{(n)}(t, x) = sigma(t_{k-1}, x) on (t_{k-1}, t_k] (Lemma 3.1, proof of Theorem 3.7)."""

    def sigma(t: float, x: Array) -> Array:
        return np.sqrt(sigma2(c, _piece_start(t, horizon, n_pieces), x))

    return sigma


def piece_average_coeffs(c: Coeffs, horizon: float, n_pieces: int) -> list[tuple[float, float]]:
    """(avg alpha, avg beta) over each piece: (n/T) int alpha(s) ds, Gauss-Legendre quadrature."""
    width = horizon / n_pieces
    out = []
    for k in range(n_pieces):
        s = k * width + 0.5 * width * (_GAUSS_NODES + 1.0)
        w = 0.5 * _GAUSS_WEIGHTS
        out.append((float(np.sum(w * c.alpha(s))), float(np.sum(w * c.beta(s)))))
    return out


def sigma_local_average(c: Coeffs, horizon: float, n_pieces: int) -> SigmaFn:
    """sigma^{(n)}(t, x) = ((n/T) int_{piece} sigma^2(s, x) ds)^{1/2} on each piece (Lemma 3.2)."""
    averages = piece_average_coeffs(c, horizon, n_pieces)
    width = horizon / n_pieces

    def sigma(t: float, x: Array) -> Array:
        k = min(int(np.floor(t / width + 1e-9)), n_pieces - 1)
        alpha, beta = averages[k]
        return np.sqrt(alpha + beta * np.sin(x))

    return sigma


def assumption_constants(c: Coeffs, horizon: float, n_grid: int, x_range: float) -> dict[str, float]:
    """Numerical constants of Assumption 3.6 and of condition (32) on a fine (t, x) grid.

    M = max |d_t log sigma^2|; K = max |d_x d_t log sigma^2| (Lipschitz constant in x);
    min_sigma2 = min sigma^2 (strict positivity); ratio32_n(max) = max_{k,x} sigma^2(t_{k-1},x)/sigma^2(t_k,x)
    for the uniform partitions used by the experiments, bounded by exp(M T / n).
    """
    t = np.linspace(0.0, horizon, n_grid)[:, None]
    x = np.linspace(-x_range, x_range, n_grid)[None, :]
    u, v = c.d_alpha(t) + c.d_beta(t) * np.sin(x), sigma2(c, t, x)
    dx_u, dx_v = c.d_beta(t) * np.cos(x), c.beta(t) * np.cos(x)
    out = {
        "M": float(np.abs(u / v).max()),
        "K": float(np.abs((dx_u * v - u * dx_v) / v**2).max()),
        "min_sigma2": float(v.min()),
        "max_sigma2": float(v.max()),
    }
    for n in config.EXP4_L2_PIECES:
        tk = np.linspace(0.0, horizon, n + 1)
        ratios = [(sigma2(c, tk[k - 1], x) / sigma2(c, tk[k], x)).max() for k in range(1, n + 1)]
        out[f"ratio32_n{n}"] = float(max(ratios))
        out[f"ratio32_bound_n{n}"] = float(np.exp(out["M"] * horizon / n))
    return out


def semiconvexity_rho(c: Coeffs, t: float | Array) -> Array:
    """rho(t) = inf_x d^2 sigma^2(t, x)/dx^2 = -|beta(t)| (sigma^2(t, .) is rho(t)-semiconvex, Proposition 3.9)."""
    return -np.abs(c.beta(t))


def integral_rho(c: Coeffs, horizon: float, n: int = 20001) -> float:
    """int_0^T rho(t) dt (trapezoidal rule on a fine grid)."""
    t = np.linspace(0.0, horizon, n)
    return float(np.trapz(semiconvexity_rho(c, t), t))


def min_rho(c: Coeffs, horizon: float, n: int = 20001) -> float:
    """rho_min = min_{t in [0, T]} rho(t) (worst-case constant semiconvexity parameter)."""
    return float(semiconvexity_rho(c, np.linspace(0.0, horizon, n)).min())
