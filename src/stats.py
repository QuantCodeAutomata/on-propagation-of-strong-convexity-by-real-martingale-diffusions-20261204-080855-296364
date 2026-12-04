"""Monte Carlo statistics: streaming moments, z-scores and second differences."""

from typing import Callable, Iterator

import numpy as np

from data.generate_synthetic import make_rng

Array = np.ndarray


class Moments:
    """Streaming mean and variance over the last (path) axis, merged chunk by chunk (Chan et al.)."""

    def __init__(self) -> None:
        self.n = 0
        self.mean: Array | None = None
        self._m2: Array | None = None

    def update(self, values: Array) -> None:
        """Add ``values`` of shape (..., n_paths); statistics are over the last axis."""
        values = np.asarray(values, dtype=float)
        m = values.shape[-1]
        chunk_mean = values.mean(axis=-1)
        chunk_m2 = ((values - chunk_mean[..., None]) ** 2).sum(axis=-1)
        if self.n == 0:
            self.n, self.mean, self._m2 = m, chunk_mean, chunk_m2
            return
        total = self.n + m
        delta = chunk_mean - self.mean
        self._m2 = self._m2 + chunk_m2 + delta**2 * self.n * m / total
        self.mean = self.mean + delta * m / total
        self.n = total

    @property
    def variance(self) -> Array:
        """Unbiased sample variance of one path's value."""
        return self._m2 / (self.n - 1)

    @property
    def se(self) -> Array:
        """Monte Carlo standard error of the mean: sample std / sqrt(N)."""
        return np.sqrt(np.maximum(self.variance, 0.0) / self.n)


def chunk_sizes(n_paths: int, chunk: int) -> list[int]:
    """Split ``n_paths`` into chunks of at most ``chunk`` paths."""
    full, rest = divmod(n_paths, chunk)
    return [chunk] * full + ([rest] if rest else [])


def chunk_streams(seed: int, n_paths: int, chunk: int) -> Iterator[tuple[int, np.random.Generator]]:
    """Yield (chunk size, independent PCG64 stream) per chunk; fixed seeds make runs reproducible."""
    for i, size in enumerate(chunk_sizes(n_paths, chunk)):
        yield size, make_rng(seed, i)


def z_score(estimate: Array, reference: Array, se: Array) -> Array:
    """(estimate - reference) / se; zero where both the difference and se vanish, +-inf where only se does."""
    diff = np.asarray(estimate, dtype=float) - np.asarray(reference, dtype=float)
    se = np.asarray(se, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = diff / se
    return np.where(se > 0, z, np.where(diff == 0, 0.0, np.sign(diff) * np.inf))


def second_difference(values: Array, h: float = 1.0) -> Array:
    """Central second difference along axis 1 of values (n_clocks, n_x, ...), spacing h between rows.

    Returns (v[i-1] - 2 v[i] + v[i+1]) / h^2 at interior points i = 1..n_x-2.
    """
    return (values[:, :-2] - 2.0 * values[:, 1:-1] + values[:, 2:]) / h**2


def triple_starts(x: Array, h: float) -> Array:
    """Stack the starting points (x - h, x, x + h) into one vector of length 3 n_x."""
    return np.concatenate([x - h, x, x + h])


def triple_second_difference(values: Array, n_x: int, h: float) -> Array:
    """Central second difference at the n_x base points from states started at ``triple_starts``.

    ``values`` has the starting-point axis at position 1: (..., 3 n_x, n_paths).
    """
    lo, mid, hi = values[:, :n_x], values[:, n_x : 2 * n_x], values[:, 2 * n_x :]
    return (lo - 2.0 * mid + hi) / h**2


def combine_chunks(chunk_fn: Callable[[int, np.random.Generator], dict[str, Array]], seed: int, n_paths: int, chunk: int) -> dict[str, Moments]:
    """Run ``chunk_fn(size, rng)`` per chunk; it returns named arrays (..., size) accumulated as Moments."""
    bag: dict[str, Moments] = {}
    for size, rng in chunk_streams(seed, n_paths, chunk):
        for name, values in chunk_fn(size, rng).items():
            bag.setdefault(name, Moments()).update(values)
    return bag
