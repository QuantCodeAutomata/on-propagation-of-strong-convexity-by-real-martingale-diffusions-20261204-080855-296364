"""Synthetic randomness for the Monte Carlo experiments.

Every experiment is fully simulated; this module is the only place where random
numbers are drawn: Brownian increments, the independent random clocks of the
Erlang method of stages (paper Section 2) and the initial laws of Section 4.
"""

from typing import Callable

import numpy as np


def make_rng(seed: int, *stream: int) -> np.random.Generator:
    """PCG64 generator for the stream identified by ``(seed, *stream)``."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, *stream])))


def normal_stream(rng: np.random.Generator) -> Callable[[int], np.ndarray]:
    """Return ``draw(n)`` giving n i.i.d. N(0,1) variables (one Brownian increment per path)."""

    def draw(n_paths: int) -> np.ndarray:
        return rng.standard_normal(n_paths)

    return draw


def exponential_clock(rng: np.random.Generator, rate: float, n_paths: int) -> np.ndarray:
    """tau ~ Exp(rate) (mean 1/rate), independent of the Brownian motion."""
    if rate <= 0:
        raise ValueError("rate must be positive")
    return rng.exponential(scale=1.0 / rate, size=n_paths)


def erlang_clock(rng: np.random.Generator, n_stages: int, horizon: float, n_paths: int) -> np.ndarray:
    """T_n ~ Gamma(shape=n, scale=T/n): sum of n i.i.d. Exp(rate n/T) variables (paper Section 2)."""
    if n_stages < 1 or horizon <= 0:
        raise ValueError("n_stages must be >= 1 and horizon positive")
    return rng.gamma(shape=n_stages, scale=horizon / n_stages, size=n_paths)


def discrete_initial_law(
    rng: np.random.Generator, points: tuple[float, ...], weights: tuple[float, ...], n_paths: int
) -> np.ndarray:
    """Sample a finitely supported initial law (Section 4 mean-preserving spread)."""
    if abs(sum(weights) - 1.0) > 1e-12:
        raise ValueError("weights must sum to one")
    return rng.choice(np.asarray(points, dtype=float), size=n_paths, p=np.asarray(weights))
