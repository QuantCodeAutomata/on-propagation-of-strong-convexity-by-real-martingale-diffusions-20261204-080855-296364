"""Time-inhomogeneous strong convexity (paper Proposition 3.9) and the change of measure of Remark 3.10 (Eq. 47).

For sigma^2(t, .) rho(t)-semiconvex and f mu-strongly convex, (P_T f)'' >= mu exp((1/2) int_0^T rho(t) dt).
Eq. (47): (P_T f)''(x) = E[f''(X_T^x) exp(int_0^T (1/2) d^2_x sigma^2(s, X_s^x) ds)] with
dX = sigma(t, X) dB + d_x sigma^2(t, X) dt.
"""

import numpy as np
import pandas as pd

from data.generate_synthetic import normal_stream
from src import euler, timedep
from src.identities import OFFSETS, central_second_difference, shifted_starts, split_blocks
from src.inhomogeneous import Func, pair_identity
from src.stats import Moments, combine_chunks

Array = np.ndarray


def _hook_integral(proc_index: int, n_steps: int, dt: float, base: slice, integrand, acc: dict[str, Array]) -> euler.Hook:
    """Left Riemann sum of ``integrand(t, state)`` over [0, T] on the Euler grid for the base starting points."""

    def hook(k: int, t: float, states: list[Array]) -> None:
        m = states[proc_index][base]
        if k == 0:
            acc["sum"] = np.zeros_like(m)
        if k < n_steps:
            acc["sum"] += integrand(t, m) * dt

    return hook


def run_strong(
    c: timedep.Coeffs, x: Array, h: float, functions: dict[str, Func], horizon: float, n_steps: int, n_paths: int,
    chunk: int, seed: int,
) -> dict[str, Moments]:
    """Moments of both sides of Eq. (36) (martingale diffusion) and Eq. (47) (drifted diffusion).

    Keys ``eq36:<g>:*`` and ``eq47:<g>:*`` as in ``pair_identity`` (layout (n_x,)); the left-hand side is the
    second difference of x -> E f(M_T^x) from the martingale diffusion, so both identities are paired with it.
    """
    dt = horizon / n_steps
    n_x = len(x)
    starts5, base = shifted_starts(x, h), slice(2 * n_x, 3 * n_x)
    sigma0 = timedep.sigma2(c, 0.0, x)
    drift = lambda t, m: c.beta(t) * np.cos(m)  # d_x sigma^2 = beta(t) cos x
    processes = [euler.Process(starts5, timedep.sigma_full(c)), euler.Process(x, timedep.sigma_full(c), drift)]

    def chunk_fn(size: int, rng: np.random.Generator) -> dict[str, Array]:
        acc36: dict[str, Array] = {}
        acc47: dict[str, Array] = {}
        hooks = [
            _hook_integral(0, n_steps, dt, base, lambda t, m: timedep.dlog_sigma2_dt(c, t, m), acc36),
            _hook_integral(1, n_steps, dt, slice(None), lambda t, m: 0.5 * timedep.d2_sigma2_dx2(c, t, m), acc47),
        ]
        records = euler.simulate(processes, np.full((1, size), horizon), dt, normal_stream(rng), hooks)
        m_36, x_47 = records[0][0], records[1][0]
        out: dict[str, Array] = {}
        weight36 = timedep.sigma2(c, horizon, m_36[base]) / sigma0[:, None] * np.exp(-acc36["sum"])
        weight47 = np.exp(acc47["sum"])
        pair_identity(out, "eq36", m_36, x, h, functions, lambda d2g: weight36 * d2g(m_36[base]))
        pair_identity(out, "eq47", m_36, x, h, functions, lambda d2g: weight47 * d2g(x_47))
        return out

    return combine_chunks(chunk_fn, seed, n_paths, chunk)


def bound_rows(
    bag: dict[str, Moments], c: timedep.Coeffs, x: Array, horizon: float, mu: float, g: str,
) -> pd.DataFrame:
    """Grid minimum of (P_T f)'' (finite-difference and Eq. 36 estimates) against Proposition 3.9 and the naive bound.

    Proposition 3.9 bound: mu exp((1/2) int_0^T rho(t) dt); naive bound: mu exp(rho_min T / 2), rho_min = min_t rho(t).
    """
    rows = []
    for source, key in (("fd_richardson", f"eq36:{g}:d2r"), ("eq36", f"eq36:{g}:rhs"), ("eq47", f"eq47:{g}:rhs")):
        m = bag[key]
        i = int(np.argmin(m.mean))
        rows.append({
            "T": horizon, "g": g, "estimator": source, "argmin_x": x[i], "min_d2": m.mean[i], "se": m.se[i],
            "ci95_low": m.mean[i] - 1.96 * m.se[i], "ci95_high": m.mean[i] + 1.96 * m.se[i],
            "bound_prop39": mu * float(np.exp(0.5 * timedep.integral_rho(c, horizon))),
            "bound_naive": mu * float(np.exp(0.5 * timedep.min_rho(c, horizon) * horizon)),
            "n_below_prop39_by_3se": int(np.sum(m.mean < mu * np.exp(0.5 * timedep.integral_rho(c, horizon)) - 3.0 * m.se)),
        })
    return pd.DataFrame(rows)
