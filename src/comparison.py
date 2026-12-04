"""Convex-order comparison of martingale diffusions with ordered volatilities (paper Section 4).

For sigma^2 <= sigma_bar^2 and M_0 <=_c M_bar_0, E f(M_T) <= E f(M_bar_T) for convex f of linear growth.
The diffusions are driven by the same Brownian increments; the coupling only reduces the variance of the
paired differences (the comparison concerns marginal laws).
"""

import numpy as np
import pandas as pd

from data.generate_synthetic import discrete_initial_law, normal_stream
from src import config, euler
from src.stats import Moments, combine_chunks, z_score

Array = np.ndarray
SigmaFn = euler.SigmaFn


def sigma_pair2_bar(t: float, x: Array) -> Array:
    """Pair 2: sigma_bar^2(t, x) = 1.5 + 0.5 cos(2 pi t / T) in [1, 2], independent of x."""
    value = np.sqrt(config.EXP6_PAIR2_MEAN + config.EXP6_PAIR2_AMPLITUDE * np.cos(2.0 * np.pi * t / config.EXP6_T))
    return np.full_like(x, value, dtype=float)


def run_pair(
    sigma_small: SigmaFn, sigmas_big: dict[str, SigmaFn], functions: dict[str, "np.ufunc"], horizon: float, dt: float,
    n_paths: int, chunk: int, seed: int, spread: tuple[tuple[float, ...], tuple[float, ...]] | None,
) -> dict[str, Moments]:
    """Moments of E f(M_T), E f(M_bar_T) and the paired differences, started from delta_0.

    Keys (layout (1,)): ``small:<f>``; for each big volatility b: ``<b>:<f>:level``, ``<b>:<f>:gap`` =
    f(M_bar_T) - f(M_T) and, when ``spread`` is given, ``<b>:<f>:spread`` = f(M_bar_T^{mu_bar}) - f(M_bar_T^{delta_0})
    where mu_bar is the finitely supported law ``spread`` = (points, weights).
    """
    names = list(sigmas_big)

    def chunk_fn(size: int, rng: np.random.Generator) -> dict[str, Array]:
        zero = np.zeros(1)
        processes = [euler.Process(zero, sigma_small)] + [euler.Process(zero, sigmas_big[b]) for b in names]
        if spread is not None:
            law = discrete_initial_law(rng, spread[0], spread[1], size)[None, :]
            processes += [euler.Process(law, sigmas_big[b]) for b in names]
        records = euler.simulate(processes, np.full((1, size), horizon), dt, normal_stream(rng))
        small = records[0][0]
        out: dict[str, Array] = {}
        for name, f in functions.items():
            out[f"small:{name}"] = f(small)
            for j, b in enumerate(names):
                big = records[1 + j][0]
                out[f"{b}:{name}:level"] = f(big)
                out[f"{b}:{name}:gap"] = f(big) - f(small)
                if spread is not None:
                    out[f"{b}:{name}:spread"] = f(records[1 + len(names) + j][0]) - f(big)
        return out

    return combine_chunks(chunk_fn, seed, n_paths, chunk)


def comparison_table(
    bag: dict[str, Moments], pair: str, bigs: list[str], functions: tuple[str, ...], kind: str, z_threshold: float,
) -> pd.DataFrame:
    """Rows (pair, big, f, kind): mean difference, paired se, z-score, 95% one-sided lower bound, acceptance flag.

    ``kind`` is ``gap`` (volatility step, Section 4 main claim) or ``spread`` (initial-law step); ``ok`` iff
    Delta_f >= -z_threshold se.
    """
    rows = []
    for b in bigs:
        for f in functions:
            m = bag[f"{b}:{f}:{kind}"]
            delta, se = float(m.mean[0]), float(m.se[0])
            rows.append({"pair": pair, "big": b, "f": f, "kind": kind, "delta": delta, "se": se,
                         "z": float(z_score(delta, 0.0, se)), "lower95_one_sided": delta - 1.645 * se,
                         "ok": bool(delta >= -z_threshold * se)})
    return pd.DataFrame(rows)
