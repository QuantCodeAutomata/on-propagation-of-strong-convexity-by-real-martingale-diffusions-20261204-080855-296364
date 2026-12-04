"""Time-inhomogeneous diffusions (paper Section 3): Lemma 3.1, Lemma 3.2, Lemma 3.5 (Eq. 33), Theorem 3.7 (Eq. 36).

All processes are driven by the same Gaussian increments (common random numbers across starting
points, diffusions and approximations). Euler step: X_{k+1} = X_k + sigma(t_k, X_k) sqrt(dt) Z_k.
"""

from typing import Callable

import numpy as np
import pandas as pd

from data.generate_synthetic import normal_stream
from src import euler, models, timedep
from src.identities import OFFSETS, SE_FLOOR, central_second_difference, shifted_starts, split_blocks, truncation_allowance
from src.stats import Moments, combine_chunks, second_difference, z_score

Array = np.ndarray
Func = tuple[Callable[[Array], Array], Callable[[Array], Array]]

CONVEX_BATTERY = ("abs", "call_K1", "g2")  # convex test functions of the Lemma 3.1 check
CONVEX_FUNCS: dict[str, Callable[[Array], Array]] = {
    "abs": models.f_abs,
    "call_K1": models.f_call,
    "g2": models.g2,
}


def _product_hook(
    c: timedep.Coeffs, proc_index: int, n_pieces: int, steps_per_piece: int, horizon: float, base: slice,
    acc: dict[str, Array],
) -> euler.Hook:
    """Accumulate prod_k sigma_k^2(M_{t_k}) / sigma_k^2(M_{t_{k-1}}) (Eq. 33), sigma_k = sigma(t_{k-1}, .)."""
    width = horizon / n_pieces

    def hook(k: int, t: float, states: list[Array]) -> None:
        m = states[proc_index][base]
        if k == 0:
            acc["prev"], acc["prod"] = m.copy(), np.ones_like(m)
        elif k % steps_per_piece == 0:
            t_left = (k // steps_per_piece - 1) * width
            acc["prod"] *= timedep.sigma2(c, t_left, m) / timedep.sigma2(c, t_left, acc["prev"])
            acc["prev"] = m.copy()

    return hook


def _riemann_hook(c: timedep.Coeffs, proc_index: int, dt: float, n_steps: int, base: slice, acc: dict[str, Array]) -> euler.Hook:
    """Left Riemann sum of int_0^T d_t log sigma^2(t, M_t) dt along the Euler path (integrand of Eq. 36)."""

    def hook(k: int, t: float, states: list[Array]) -> None:
        m = states[proc_index][base]
        if k == 0:
            acc["sum"] = np.zeros_like(m)
        if k < n_steps:
            acc["sum"] += timedep.dlog_sigma2_dt(c, t, m) * dt

    return hook


def run_main(
    c: timedep.Coeffs, x: Array, h: float, h_convex: float, functions: dict[str, Func], n_steps: int, horizon: float,
    convexity_pieces: tuple[int, ...], product_pieces: tuple[int, ...], n_paths: int, chunk: int, seed: int,
) -> dict[str, Moments]:
    """Monte Carlo moments for Lemma 3.1 (convexity), Eq. (33) and Eq. (36).

    Keys: ``eq36:<g>:{d2,d2r,rhs,diff,diffr}`` and ``eq33_n<n>:<g>:{d2,d2r,rhs,diff,diffr}`` (layout (n_x,)),
    ``convex_n<n>:<f>`` (layout (n_x - 2,)): paired second differences (step ``h_convex`` = grid spacing)
    of x -> E[f(M_T^{(n),x})] at the interior grid points.
    """
    dt = horizon / n_steps
    n_x = len(x)
    starts5, base = shifted_starts(x, h), slice(2 * n_x, 3 * n_x)
    assert OFFSETS[2] == 0
    extra = tuple(n for n in convexity_pieces if n not in product_pieces)
    processes = [euler.Process(starts5, timedep.sigma_full(c))]
    processes += [euler.Process(starts5, timedep.sigma_snapshot(c, horizon, n)) for n in product_pieces]
    processes += [euler.Process(x, timedep.sigma_snapshot(c, horizon, n)) for n in extra]
    sigma2_0 = timedep.sigma2(c, 0.0, x)

    def chunk_fn(size: int, rng: np.random.Generator) -> dict[str, Array]:
        acc_riemann: dict[str, Array] = {}
        acc_prod = [dict() for _ in product_pieces]
        hooks = [_riemann_hook(c, 0, dt, n_steps, base, acc_riemann)]
        for j, n in enumerate(product_pieces):
            hooks.append(_product_hook(c, 1 + j, n, n_steps // n, horizon, base, acc_prod[j]))
        clocks = np.full((1, size), horizon)
        records = euler.simulate(processes, clocks, dt, normal_stream(rng), hooks)
        out: dict[str, Array] = {}
        terminal = [r[0] for r in records]  # (n_starts, size) at T
        m_t = terminal[0][base]
        weight = timedep.sigma2(c, horizon, m_t) / sigma2_0[:, None] * np.exp(-acc_riemann["sum"])
        pair_identity(out, "eq36", terminal[0], x, h, functions, weight_rhs=lambda d2g: weight * d2g(m_t))
        for j, n in enumerate(product_pieces):
            m_n = terminal[1 + j][base]
            pair_identity(out, f"eq33_n{n}", terminal[1 + j], x, h, functions, weight_rhs=lambda d2g, m=m_n, p=acc_prod[j]["prod"]: p * d2g(m))
        for j, n in enumerate(product_pieces):
            for name, f in CONVEX_FUNCS.items():
                out[f"convex_n{n}:{name}"] = second_difference(f(terminal[1 + j][base])[None], h_convex)[0]
        for j, n in enumerate(extra):
            for name, f in CONVEX_FUNCS.items():
                out[f"convex_n{n}:{name}"] = second_difference(f(terminal[1 + len(product_pieces) + j])[None], h_convex)[0]
        return out

    return combine_chunks(chunk_fn, seed, n_paths, chunk)


def pair_identity(
    out: dict[str, Array], prefix: str, terminal: Array, x: Array, h: float, functions: dict[str, Func],
    weight_rhs: Callable[[Callable[[Array], Array]], Array],
) -> None:
    """Store D2_h, Richardson, the MC right-hand side and the paired differences for each test function."""
    for name, (g, d2g) in functions.items():
        blocks = split_blocks(g(terminal)[None], len(x))
        d2_h, d2_r = central_second_difference([b[0] for b in blocks], h)
        rhs = weight_rhs(d2g)
        out[f"{prefix}:{name}:d2"], out[f"{prefix}:{name}:d2r"], out[f"{prefix}:{name}:rhs"] = d2_h, d2_r, rhs
        out[f"{prefix}:{name}:diff"], out[f"{prefix}:{name}:diffr"] = d2_h - rhs, d2_r - rhs


def identity_rows(bag: dict[str, Moments], prefix: str, label: str, functions: tuple[str, ...], x: Array, z_threshold: float) -> pd.DataFrame:
    """Long table (identity, g, variant, x): both sides, paired difference, se, z-score, acceptance flag.

    ``fd`` is the step-h central difference (its O(h^2) bias is estimated by the distance to the Richardson
    combination and added to the acceptance band); ``richardson`` is the O(h^4) combination.
    """
    rows = []
    for g in functions:
        for variant, d2_key, diff_key in (("fd", "d2", "diff"), ("richardson", "d2r", "diffr")):
            lhs, rhs, diff = bag[f"{prefix}:{g}:{d2_key}"], bag[f"{prefix}:{g}:rhs"], bag[f"{prefix}:{g}:{diff_key}"]
            se = np.maximum(diff.se, SE_FLOOR)
            z = z_score(diff.mean, 0.0, se)
            trunc = truncation_allowance(bag[f"{prefix}:{g}:d2"].mean, bag[f"{prefix}:{g}:d2r"].mean, variant)
            ok = np.abs(diff.mean) <= z_threshold * se + trunc
            for i, xi in enumerate(x):
                rows.append({"identity": label, "g": g, "variant": variant, "x": xi, "lhs": lhs.mean[i], "rhs": rhs.mean[i],
                             "diff": diff.mean[i], "se": diff.se[i], "z": z[i], "trunc": trunc[i], "ok": bool(ok[i])})
    return pd.DataFrame(rows)


def convexity_rows(bag: dict[str, Moments], pieces: tuple[int, ...], x: Array, z_threshold: float) -> pd.DataFrame:
    """Lemma 3.1: discrete second differences of x -> E f(M_T^{(n),x}) with paired se; ``ok`` iff D2 >= -z se."""
    rows = []
    for n in pieces:
        for name in CONVEX_FUNCS:
            m = bag[f"convex_n{n}:{name}"]
            for i, xi in enumerate(x[1:-1]):
                rows.append({"n": n, "f": name, "x": xi, "d2": m.mean[i], "se": m.se[i], "z": m.mean[i] / max(m.se[i], SE_FLOOR),
                             "ok": bool(m.mean[i] >= -z_threshold * m.se[i])})
    return pd.DataFrame(rows)


def run_l2(
    c: timedep.Coeffs, starts: Array, pieces: tuple[int, ...], n_steps: int, horizon: float, n_paths: int, chunk: int,
    seed: int,
) -> dict[str, Moments]:
    """Paired squared errors (M_T^{(n),x} - M_T^x)^2 of the snapshot and local-average approximations.

    Keys ``snapshot_n<n>`` and ``average_n<n>`` (layout (n_starts,)); all diffusions share the Brownian path.
    """
    dt = horizon / n_steps
    processes = [euler.Process(starts, timedep.sigma_full(c))]
    processes += [euler.Process(starts, timedep.sigma_snapshot(c, horizon, n)) for n in pieces]
    processes += [euler.Process(starts, timedep.sigma_local_average(c, horizon, n)) for n in pieces]

    def chunk_fn(size: int, rng: np.random.Generator) -> dict[str, Array]:
        records = euler.simulate(processes, np.full((1, size), horizon), dt, normal_stream(rng))
        ref = records[0][0]
        out = {}
        for j, n in enumerate(pieces):
            out[f"snapshot_n{n}"] = (records[1 + j][0] - ref) ** 2
            out[f"average_n{n}"] = (records[1 + len(pieces) + j][0] - ref) ** 2
        return out

    return combine_chunks(chunk_fn, seed, n_paths, chunk)


def l2_table(bag: dict[str, Moments], pieces: tuple[int, ...], starts: Array) -> pd.DataFrame:
    """Long table (scheme, n, x): E|M^{(n)}_T - M_T|^2 with its Monte Carlo standard error."""
    rows = []
    for scheme in ("snapshot", "average"):
        for n in pieces:
            m = bag[f"{scheme}_n{n}"]
            for i, xi in enumerate(starts):
                rows.append({"scheme": scheme, "n": n, "x": xi, "l2_error": m.mean[i], "se": m.se[i]})
    return pd.DataFrame(rows)


def summarize_identities(table: pd.DataFrame) -> pd.DataFrame:
    """Per (identity, g, variant): number of grid points, number accepted, max |z| and the largest |lhs - rhs|."""
    return (
        table.groupby(["identity", "g", "variant"], sort=False)
        .agg(n_points=("x", "size"), n_ok=("ok", "sum"), max_abs_z=("z", lambda v: float(np.max(np.abs(v)))),
             max_abs_diff=("diff", lambda v: float(np.max(np.abs(v)))), max_se=("se", "max"))
        .reset_index()
    )
