"""Vectorised Euler-Maruyama engine for coupled one-dimensional diffusions.

All processes advance with the *same* Gaussian increments (common random
numbers across starting points, test functions and coupled diffusions).

Each path carries one or more *clocks* (deterministic times, Exp(lambda) times
or Erlang times T_n). The state of every process is recorded at each clock; off
the time grid the recorded value is the linear interpolation of the Euler path.
A path stops once its largest clock has been reached, so the cost of random
clocks is the expected clock length, not the maximal one.

Euler step: X_{k+1} = X_k + b(t_k, X_k) dt + sigma(t_k, X_k) sqrt(dt) Z_k.
Custom implementation (no SDE library covers the clock recording).
"""

from typing import Callable, NamedTuple, Optional, Sequence

import numpy as np

Array = np.ndarray
SigmaFn = Callable[[float, Array], Array]
Hook = Callable[[int, float, list[Array]], None]
_TOL = 1e-9


class Process(NamedTuple):
    """One diffusion dX = drift(t,X) dt + sigma(t,X) dB started from ``x0``.

    ``x0`` has shape (n_x,) (same starts for every path) or (n_x, n_paths)
    (path-dependent starts, e.g. a random initial law).
    """

    x0: Array
    sigma: SigmaFn
    drift: Optional[SigmaFn] = None


def _initial_state(x0: Array, n_paths: int) -> Array:
    x0 = np.asarray(x0, dtype=float)
    if x0.ndim == 1:
        return np.repeat(x0[:, None], n_paths, axis=1)
    if x0.ndim == 2 and x0.shape[1] == n_paths:
        return x0.copy()
    raise ValueError("x0 must have shape (n_x,) or (n_x, n_paths)")


def simulate(
    processes: Sequence[Process],
    clocks: Array,
    dt: float,
    normal_draw: Callable[[int], Array],
    hooks: Sequence[Hook] = (),
) -> list[Array]:
    """Simulate coupled processes and record them at the clocks.

    Parameters
    ----------
    processes : coupled diffusions driven by the same Brownian increments.
    clocks : array (n_clocks, n_paths) of positive recording times (one row per clock).
    dt : Euler step.
    normal_draw : ``normal_draw(n)`` returns n i.i.d. N(0,1) increments.
    hooks : callables ``hook(k, t_k, states)`` invoked with the states of all
        processes at every grid time t_k = k dt, k = 0..K. Hooks need all
        paths alive during the whole run, i.e. identical largest clocks.

    Returns
    -------
    One array of shape (n_clocks, n_x, n_paths) per process, in the order of the
    input paths.
    """
    clocks = np.atleast_2d(np.asarray(clocks, dtype=float))
    if dt <= 0 or clocks.min() <= 0:
        raise ValueError("dt and clocks must be positive")
    n_clocks, n_paths = clocks.shape
    max_clock = clocks.max(axis=0)
    if hooks and not np.allclose(max_clock, max_clock[0], rtol=0, atol=_TOL):
        raise ValueError("hooks require identical largest clocks on all paths")

    order = np.arange(n_paths) if hooks else np.argsort(max_clock, kind="stable")  # alive paths form a suffix
    max_sorted = max_clock[order]
    clocks_int = clocks[:, order]
    n_steps = int(np.ceil(max_sorted[-1] / dt - _TOL))
    alive_start = np.searchsorted(max_sorted, (np.arange(n_steps) * dt) * (1 + _TOL) + _TOL * dt, side="right")

    # step index (1-based) in which each clock falls, and interpolation weight within that step
    step_of = np.maximum(np.ceil(clocks_int / dt - _TOL).astype(int), 1)
    weight = clocks_int / dt - (step_of - 1)
    clock_order = [np.argsort(step_of[c], kind="stable") for c in range(n_clocks)]
    clock_bounds = [
        np.searchsorted(step_of[c][clock_order[c]], np.arange(1, n_steps + 2)) for c in range(n_clocks)
    ]

    states = [_initial_state(p.x0, n_paths)[:, order] for p in processes]
    records = [np.empty((n_clocks, s.shape[0], n_paths)) for s in states]
    sqrt_dt = np.sqrt(dt)

    for hook in hooks:
        hook(0, 0.0, states)
    for k in range(1, n_steps + 1):
        t = (k - 1) * dt
        start = alive_start[k - 1]
        z = normal_draw(n_paths - start) * sqrt_dt
        recorded: list[tuple[int, Array, list[Array]]] = []
        for c in range(n_clocks):
            lo, hi = clock_bounds[c][k - 1], clock_bounds[c][k]
            if hi > lo:
                idx = clock_order[c][lo:hi]
                recorded.append((c, idx, [s[:, idx] for s in states]))
        for state, proc in zip(states, processes):
            view = state[:, start:]
            increment = proc.sigma(t, view) * z
            if proc.drift is not None:
                increment += proc.drift(t, view) * dt
            view += increment
        for c, idx, old in recorded:
            w = weight[c][idx]
            for p, state in enumerate(states):
                new = state[:, idx]
                records[p][c][:, order[idx]] = old[p] + (new - old[p]) * w
        for hook in hooks:
            hook(k, k * dt, states)
    return records
