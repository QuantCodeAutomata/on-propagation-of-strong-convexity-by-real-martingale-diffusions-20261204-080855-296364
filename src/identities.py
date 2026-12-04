"""Second-derivative identities for time-homogeneous martingale diffusions (paper Section 2).

* Eq. (13), Lemma 2.2:  (R_lambda f)'' = 2 lambda / sigma^2 (R_lambda f - f)
* Eq. (15), Lemma 2.7:  (R_lambda f)''(x) = E[sigma^2(M_tau^x)/sigma^2(x) f''(M_tau^x)], tau ~ Exp(lambda)
* Eq. (18), Lemma 2.8:  (P_t f)''(x)      = E[sigma^2(M_t^x)/sigma^2(x) f''(M_t^x)]

The left-hand sides are central second differences (step h) of Monte Carlo estimates over the starting
point; the right-hand sides are direct Monte Carlo expectations along the same paths, so that
left-minus-right is a paired statistic with a propagated standard error.
"""

from typing import Callable

import numpy as np
import pandas as pd

from src import config, models
from src.erlang import sample_states
from src.stats import Moments, combine_chunks, z_score

Array = np.ndarray

OFFSETS = (-2, -1, 0, 1, 2)  # multiples of h at which the starting point is shifted
SE_FLOOR = 1e-9  # numerical resolution of second differences (double-precision rounding amplified by 1/h^2)


def truncation_allowance(d2_h: Array, d2_richardson: Array, variant: str) -> Array:
    """Allowance for the deterministic finite-difference bias of a second difference.

    D2_h - Richardson = a h^2 estimates the O(h^2) bias a h^2 of ``fd``. The O(h^4) remainder b h^4 of the
    ``richardson`` variant is bounded by the same quantity times (2h)^2, the ratio of consecutive error terms
    of the Taylor expansion for the step 2h that the combination uses (heuristic scale, checked on the
    closed-form case sigma = 1 in the tests).
    """
    gap = np.abs(d2_h - d2_richardson)
    return gap if variant == "fd" else (2.0 * config.FD_STEP) ** 2 * gap


def shifted_starts(x: Array, h: float) -> Array:
    """Starting points x + k h for k in OFFSETS, stacked block by block (block k has len(x) entries)."""
    return np.concatenate([x + k * h for k in OFFSETS])


def split_blocks(values: Array, n_x: int) -> list[Array]:
    """Blocks of ``values`` (n_clocks, 5 n_x, ...) in the order of OFFSETS."""
    return [values[:, i * n_x : (i + 1) * n_x] for i in range(len(OFFSETS))]


def central_second_difference(blocks: list[Array], h: float) -> tuple[Array, Array]:
    """(D2_h, Richardson) second differences at the base points from shifted blocks.

    D2_h = (v(x-h) - 2 v(x) + v(x+h)) / h^2 has O(h^2) truncation error; the Richardson combination
    (4 D2_h - D2_{2h}) / 3 with D2_{2h} = (v(x-2h) - 2 v(x) + v(x+2h)) / (4 h^2) has O(h^4).
    """
    m2, m1, c, p1, p2 = blocks
    d2_h = (m1 - 2.0 * c + p1) / h**2
    d2_2h = (m2 - 2.0 * c + p2) / (4.0 * h**2)
    return d2_h, (4.0 * d2_h - d2_2h) / 3.0


def run_identities(
    sigma_name: str,
    functions: dict[str, tuple[Callable[[Array], Array], Callable[[Array], Array]]],
    x: Array,
    times: tuple[float, ...],
    lambdas: tuple[float, ...],
    h: float,
    n_paths: int,
    chunk: int,
    seed: int,
    dt: float,
    exact: bool,
) -> dict[str, Moments]:
    """Monte Carlo moments of both sides of Eqs. (13), (15), (18).

    Clocks are ordered ``times`` then Exp(``lambdas``). For every test function name ``g`` the returned
    Moments (statistics over paths, array layout (n_clocks, n_x)) are
    ``g:d2`` (D2_h), ``g:d2r`` (Richardson), ``g:rhs`` (E[sigma^2(M_c)/sigma^2(x) g''(M_c)]),
    ``g:diff`` (D2_h - rhs, paired), ``g:diffr`` (Richardson - rhs, paired) and, with layout
    (n_lambdas, n_x), ``g:res`` (2 lambda / sigma^2(x) (g(M_tau) - g(x)), the Eq. (13) right-hand side),
    ``g:diff13`` (D2_h - res, paired) and ``g:diff13r`` (Richardson - res, paired).
    """
    starts = shifted_starts(x, h)
    n_x, n_t = len(x), len(times)
    lam = np.asarray(lambdas, dtype=float)
    sigma2_x = models.sigma2_homogeneous(sigma_name, x)
    sigma_fn = models.HOMOGENEOUS_SIGMAS[sigma_name]

    def chunk_fn(size: int, rng: np.random.Generator) -> dict[str, Array]:
        taus = np.vstack([rng.exponential(1.0 / l, size) for l in lam])
        clocks = np.vstack([np.full((n_t, size), 1.0) * np.asarray(times)[:, None], taus])
        states = sample_states(sigma_name, starts, clocks, rng, dt, exact)
        base = split_blocks(states, n_x)[OFFSETS.index(0)]
        ratio = sigma_fn(base) ** 2 / sigma2_x[None, :, None]
        out: dict[str, Array] = {}
        for name, (g, d2g) in functions.items():
            blocks = split_blocks(g(states), n_x)
            d2_h, d2_r = central_second_difference(blocks, h)
            rhs = ratio * d2g(base)
            res = 2.0 * lam[:, None, None] / sigma2_x[None, :, None] * (blocks[2][n_t:] - g(x)[None, :, None])
            out[f"{name}:d2"], out[f"{name}:d2r"], out[f"{name}:rhs"] = d2_h, d2_r, rhs
            out[f"{name}:diff"], out[f"{name}:diffr"] = d2_h - rhs, d2_r - rhs
            out[f"{name}:res"] = res
            out[f"{name}:diff13"], out[f"{name}:diff13r"] = d2_h[n_t:] - res, d2_r[n_t:] - res
        return out

    return combine_chunks(chunk_fn, seed, n_paths, chunk)


def identity_table(
    bag: dict[str, Moments], sigma_name: str, function_names: tuple[str, ...], x: Array,
    times: tuple[float, ...], lambdas: tuple[float, ...], z_threshold: float,
) -> pd.DataFrame:
    """Long table (sigma, g, identity, parameter, x): both sides, paired difference, se and z-score.

    Identities: ``eq18`` (clock t), ``eq15`` and ``eq13`` (clock Exp(lambda)); variants ``fd`` (central
    difference with step h) and ``richardson`` (O(h^4) combination of steps h and 2h). ``ok`` means
    |diff| <= z_threshold se + trunc, where trunc is the finite-difference bias allowance of ``truncation_allowance``.
    """
    n_t = len(times)
    rows = []
    for g in function_names:
        for c in range(n_t + len(lambdas)):
            for ident, rhs_key, param in _identity_layout(c, n_t, times, lambdas):
                for variant, d2_key, diff_key in (("fd", "d2", "diff"), ("richardson", "d2r", "diffr")):
                    if ident == "eq13":
                        j = c - n_t
                        lhs, rhs = bag[f"{g}:{d2_key}"], bag[f"{g}:res"]
                        diff = bag[f"{g}:diff13{'r' if variant == 'richardson' else ''}"]
                        lhs_m, rhs_m, diff_m, diff_se = lhs.mean[c], rhs.mean[j], diff.mean[j], diff.se[j]
                    else:
                        lhs, rhs, diff = bag[f"{g}:{d2_key}"], bag[f"{g}:rhs"], bag[f"{g}:{diff_key}"]
                        lhs_m, rhs_m, diff_m, diff_se = lhs.mean[c], rhs.mean[c], diff.mean[c], diff.se[c]
                    se_eff = np.maximum(diff_se, SE_FLOOR)
                    z = z_score(diff_m, 0.0, se_eff)
                    # the step-h difference has an O(h^2) bias, estimated by its distance to the O(h^4) combination
                    trunc = truncation_allowance(bag[f"{g}:d2"].mean[c], bag[f"{g}:d2r"].mean[c], variant)
                    ok = np.abs(diff_m) <= z_threshold * se_eff + trunc
                    for i, xi in enumerate(x):
                        rows.append(
                            {"sigma": sigma_name, "g": g, "identity": ident, "variant": variant, "param": param,
                             "x": xi, "lhs": lhs_m[i], "rhs": rhs_m[i], "diff": diff_m[i], "se": diff_se[i], "z": z[i],
                             "trunc": float(np.broadcast_to(trunc, z.shape)[i]), "ok": bool(ok[i])}
                        )
    return pd.DataFrame(rows)


def _identity_layout(c: int, n_t: int, times: tuple[float, ...], lambdas: tuple[float, ...]) -> list[tuple[str, str, float]]:
    if c < n_t:
        return [("eq18", "rhs", times[c])]
    return [("eq15", "rhs", lambdas[c - n_t]), ("eq13", "res", lambdas[c - n_t])]
