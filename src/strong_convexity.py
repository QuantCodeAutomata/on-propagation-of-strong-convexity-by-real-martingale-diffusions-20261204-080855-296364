"""Propagation of strong convexity (paper Corollary 2.10 and Eq. 22), time-homogeneous case.

For mu-strongly convex f, (P_t f)'' >= mu c(t) with c(t) = inf_x E[sigma^2(M_t^x)/sigma^2(x)], and
  (2) c(t) >= inf sigma^2 / sup sigma^2 when sigma^2 is bounded and elliptic,
  (3) c(t) >= exp(rho t / 2) when sigma^2 is rho-semiconvex (Eq. 22: E[sigma^2(M_t^x)] >= sigma^2(x) exp(rho t/2)).
For f(x) = x^2/2 (mu = 1, f'' = 1) Eq. (18) gives (P_t f)''(x) = r(t, x) := E[sigma^2(M_t^x)] / sigma^2(x).
"""

import numpy as np
import pandas as pd

from src import models
from src.erlang import sample_states
from src.identities import OFFSETS, central_second_difference, shifted_starts, split_blocks
from src.stats import Moments, combine_chunks

Array = np.ndarray


def semiconvexity_parameter(sigma_name: str, half_width: float = 30.0, n: int = 600_001) -> float:
    """rho = inf_x (sigma^2)''(x), by central differences on a fine grid (sigma^2 smooth, periodic or saturating)."""
    x = np.linspace(-half_width, half_width, n)
    h = x[1] - x[0]
    s2 = models.sigma2_homogeneous(sigma_name, x)
    return float(((s2[:-2] - 2.0 * s2[1:-1] + s2[2:]) / h**2).min())


def sigma2_range(sigma_name: str, half_width: float = 30.0, n: int = 600_001) -> tuple[float, float]:
    """(inf, sup) of sigma^2 over a wide grid (closure of the range; both volatilities saturate or are periodic)."""
    s2 = models.sigma2_homogeneous(sigma_name, np.linspace(-half_width, half_width, n))
    return float(s2.min()), float(s2.max())


def run_strong_convexity(
    sigma_name: str, x: Array, times: tuple[float, ...], h: float, n_paths: int, chunk: int, seed: int,
    dt: float,
) -> dict[str, Moments]:
    """Moments (layout (n_times, n_x)) of ``ratio`` = sigma^2(M_t^x)/sigma^2(x) (Eq. 18 estimator of (P_t f)'')
    and ``d2fd`` = central second difference (step h) of x -> f(M_t^x) with f(x) = x^2/2, same paths."""
    starts = shifted_starts(x, h)
    sigma2_x = models.sigma2_homogeneous(sigma_name, x)
    n_x = len(x)

    def chunk_fn(size: int, rng: np.random.Generator) -> dict[str, Array]:
        clocks = np.repeat(np.asarray(times)[:, None], size, axis=1)
        states = sample_states(sigma_name, starts, clocks, rng, dt, exact=False)
        blocks = split_blocks(states, n_x)
        base = blocks[OFFSETS.index(0)]
        ratio = models.sigma2_homogeneous(sigma_name, base) / sigma2_x[None, :, None]
        d2_h, _ = central_second_difference([0.5 * b**2 for b in blocks], h)
        return {"ratio": ratio, "d2fd": d2_h}

    return combine_chunks(chunk_fn, seed, n_paths, chunk)


def bound_table(
    bag: dict[str, Moments], case: str, sigma_name: str, x: Array, times: tuple[float, ...], mu: float,
    rho: float, z_threshold: float,
) -> pd.DataFrame:
    """Per (t, x): estimates of (P_t f)'' (Eq. 18 and finite differences) and the three lower bounds."""
    inf_s2, sup_s2 = sigma2_range(sigma_name)
    ratio, d2fd = bag["ratio"], bag["d2fd"]
    rows = []
    for j, t in enumerate(times):
        bound_ratio, bound_rho = mu * inf_s2 / sup_s2, mu * float(np.exp(rho * t / 2.0))
        for i, xi in enumerate(x):
            est, se = mu * ratio.mean[j, i], mu * ratio.se[j, i]
            rows.append(
                {
                    "case": case, "t": t, "x": xi, "d2_identity": est, "se_identity": se,
                    "d2_fd": d2fd.mean[j, i], "se_fd": d2fd.se[j, i],
                    "bound_ratio": bound_ratio, "bound_semiconvex": bound_rho,
                    "violates_ratio": bool(est < bound_ratio - z_threshold * se),
                    "violates_semiconvex": bool(est < bound_rho - z_threshold * se),
                }
            )
    return pd.DataFrame(rows)


def summary_by_time(table: pd.DataFrame, z_threshold: float) -> pd.DataFrame:
    """Per (case, t): minimum over the grid of (P_t f)'' with 95% CI, c(t), the bounds and the gaps."""
    rows = []
    for (case, t), grp in table.groupby(["case", "t"], sort=False):
        k = grp["d2_identity"].idxmin()
        row = grp.loc[k]
        rows.append(
            {
                "case": case, "t": t, "argmin_x": row["x"], "min_d2": row["d2_identity"],
                "ci95_low": row["d2_identity"] - 1.96 * row["se_identity"],
                "ci95_high": row["d2_identity"] + 1.96 * row["se_identity"],
                "min_d2_fd": grp["d2_fd"].min(),
                "c_t_grid": row["d2_identity"],
                "bound_ratio": row["bound_ratio"], "bound_semiconvex": row["bound_semiconvex"],
                "gap_to_ratio_bound": row["d2_identity"] / row["bound_ratio"],
                "gap_to_semiconvex_bound": row["d2_identity"] / row["bound_semiconvex"],
                "n_violations_ratio": int(grp["violates_ratio"].sum()),
                "n_violations_semiconvex": int(grp["violates_semiconvex"].sum()),
                "max_abs_z_identity_vs_fd": float(
                    ((grp["d2_identity"] - grp["d2_fd"]).abs() / np.hypot(grp["se_identity"], grp["se_fd"])).max()
                ),
            }
        )
    return pd.DataFrame(rows)
