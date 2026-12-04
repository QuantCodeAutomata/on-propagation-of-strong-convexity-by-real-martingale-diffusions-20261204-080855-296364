"""Erlang method of stages (paper Section 2, Lemma 2.4 and Theorem 2.5).

R^n_{n/T} f(x) = E[f(M^x_{T_n})] with T_n ~ Gamma(n, rate n/T) independent of the
Brownian motion converges to P_T f(x) = E[f(M^x_T)] (Lemma 2.4); convexity of f is
inherited by every R^n_{n/T} f and by P_T f (Theorem 2.5).
"""

from typing import Callable

import numpy as np
import pandas as pd
from scipy import integrate, stats as sps

from data.generate_synthetic import erlang_clock, normal_stream
from src import config, euler, models
from src.stats import Moments, combine_chunks, second_difference, z_score

Array = np.ndarray


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
def erlang_clocks(rng: np.random.Generator, stages: tuple[int, ...], horizon: float, n_paths: int) -> Array:
    """Clock matrix (1 + len(stages), n_paths): row 0 is the deterministic T, then T_n for each n."""
    rows = [np.full(n_paths, horizon)] + [erlang_clock(rng, n, horizon, n_paths) for n in stages]
    return np.vstack(rows)


def sample_states(
    model: str, x0: Array, clocks: Array, rng: np.random.Generator, dt: float, exact: bool
) -> Array:
    """States (n_clocks, n_x, n_paths) at the clocks.

    ``exact=True`` (sigma = 1 only): M^x_{c} = x + sqrt(c) Z with one Z per path (Brownian motion
    sampled exactly at an independent time). Otherwise vectorised Euler-Maruyama with linear
    interpolation of the path at the clock.
    """
    n_paths = clocks.shape[1]
    if exact:
        if model != "const":
            raise ValueError("exact sampling is only available for sigma = 1")
        z = rng.standard_normal(n_paths)
        return x0[None, :, None] + np.sqrt(clocks)[:, None, :] * z[None, None, :]
    sigma = models.homogeneous(models.HOMOGENEOUS_SIGMAS[model])
    (states,) = euler.simulate([euler.Process(x0, sigma)], clocks, dt, normal_stream(rng))
    return states


def run_erlang(
    model: str,
    functions: dict[str, Callable[[Array], Array]],
    stages: tuple[int, ...],
    horizon: float,
    n_paths: int,
    chunk: int,
    seed: int,
    dt: float,
    exact: bool,
) -> dict[str, Moments]:
    """Monte Carlo moments of f(M_clock) for P_T f and R^n_{n/T} f on the grid of starting points.

    Names (per test function f): ``f:val`` (n_clocks, n_x) value of P_T f (clock 0) and R^n f;
    ``f:diff`` (n_stages, n_x) paired difference R^n f - P_T f (common random numbers);
    ``f:d2`` (n_clocks, n_x - 2) second difference v(x-h) - 2 v(x) + v(x+h) with h the grid spacing.
    """
    x0 = models.x_grid()

    def chunk_fn(size: int, rng: np.random.Generator) -> dict[str, Array]:
        clocks = erlang_clocks(rng, stages, horizon, size)
        states = sample_states(model, x0, clocks, rng, dt, exact)
        out: dict[str, Array] = {}
        for name, f in functions.items():
            v = f(states)
            out[f"{name}:val"] = v
            out[f"{name}:diff"] = v[1:] - v[:1]
            out[f"{name}:d2"] = second_difference(v, 1.0)
        return out

    return combine_chunks(chunk_fn, seed, n_paths, chunk)


# ----------------------------------------------------------------------------
# Closed forms for sigma = 1 (Bachelier / heat kernel) and deterministic Erlang mixture
# ----------------------------------------------------------------------------
def bm_closed_form(name: str, x: Array, t: float | Array) -> Array:
    """P_t f(x) = E[f(x + sqrt(t) Z)] for f in {abs, call_K1, square}."""
    x = np.asarray(x, dtype=float)
    s = np.sqrt(t)
    if name == "abs":  # folded normal mean
        return 2.0 * s * sps.norm.pdf(x / s) + x * (2.0 * sps.norm.cdf(x / s) - 1.0)
    if name == "call_K1":  # Bachelier: sqrt(t) phi(d) + (x-1) Phi(d), d = (x-1)/sqrt(t)
        d = (x - 1.0) / s
        return s * sps.norm.pdf(d) + (x - 1.0) * sps.norm.cdf(d)
    if name == "square":
        return x**2 + t
    raise KeyError(name)


def erlang_exact(name: str, x: float, n_stages: int, horizon: float) -> float:
    """R^n_{n/T} f(x) = int Gamma(n, scale T/n)(dt) P_t f(x) for sigma = 1 by quadrature."""
    law = sps.gamma(a=n_stages, scale=horizon / n_stages)
    lo, hi = law.ppf(1e-14), law.ppf(1.0 - 1e-14)
    value, _ = integrate.quad(lambda t: law.pdf(t) * float(bm_closed_form(name, x, t)), lo, hi, limit=400)
    return float(value)


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def convergence_table(bag: dict[str, Moments], name: str, stages: tuple[int, ...], x: Array) -> pd.DataFrame:
    """Long table (x, n) of R^n f(x), P_T f(x), paired difference and its standard error."""
    val, diff = bag[f"{name}:val"], bag[f"{name}:diff"]
    rows = []
    for j, n in enumerate(stages):
        for i, xi in enumerate(x):
            rows.append(
                {
                    "f": name,
                    "n": n,
                    "x": xi,
                    "P_T_f": val.mean[0, i],
                    "R_n_f": val.mean[j + 1, i],
                    "diff": diff.mean[j, i],
                    "se_diff": diff.se[j, i],
                }
            )
    return pd.DataFrame(rows)


def convergence_slope(n: Array, rms_diff: Array, rms_se: Array) -> float:
    """Log-log slope of the noise-corrected rms error against n.

    The squared error is debiased by the squared standard error; only points whose rms error exceeds
    three standard errors enter the fit. Returns NaN when fewer than two points qualify.
    """
    n, rms_diff, rms_se = (np.asarray(a, dtype=float) for a in (n, rms_diff, rms_se))
    keep = rms_diff > 3.0 * rms_se
    if keep.sum() < 2:
        return float("nan")
    debiased = np.sqrt(rms_diff[keep] ** 2 - rms_se[keep] ** 2)
    return float(np.polyfit(np.log(n[keep]), np.log(debiased), 1)[0])


def convexity_table(
    bag: dict[str, Moments], name: str, clock_labels: list[str], clock_index: list[int], x: Array, threshold: float
) -> pd.DataFrame:
    """Second differences of x -> value at the given clocks at interior grid points (Theorem 2.5 check)."""
    d2 = bag[f"{name}:d2"]
    rows = []
    for c, label in zip(clock_index, clock_labels):
        for i, xi in enumerate(x[1:-1]):
            mean, se = d2.mean[c, i], d2.se[c, i]
            rows.append(
                {
                    "f": name,
                    "operator": label,
                    "x": xi,
                    "D2": mean,
                    "se": se,
                    "z": float(z_score(mean, 0.0, se)),
                    "ok": bool(mean >= -threshold * se),
                }
            )
    return pd.DataFrame(rows)
