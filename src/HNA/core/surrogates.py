"""Surrogate generators by name, for the null distribution of a coupling value.

    from HNA.core.surrogates import make_surrogate, list_surrogates

Each generator keeps some properties of the signal and destroys the relation
with the other signal in a specific way. The choice depends on the signal.

- ``phase_shuffle``: keeps the power spectrum, draws new Fourier phases.
  Suited to broadband signals. A signal dominated by one sinusoid keeps that
  sinusoid, so a phase-locking value stays high under this null.
- ``time_shift``: circular shift by a random lag. Keeps the whole waveform.
  Suited to aperiodic signals. A periodic signal stays locked at any lag.
- ``block_shuffle``: cuts the signal in blocks and permutes them. Keeps the
  structure inside a block and breaks slower relations.
- ``frequency_shift``: moves every frequency by a small random offset (single
  sideband modulation of the analytic signal). Keeps the envelope and the
  spectral shape, and makes the phase drift against the original. This is the
  null for a tagged or other narrow-band response, where the question is
  whether locking is specific to the stimulus frequency.

``phase_shuffle`` and ``time_shift`` are the functions of ``HNA.surrogates``.
A new generator is a function ``fn(x, rng, fs=None, **params) -> array``
with ``@register_surrogate("name")``.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
from scipy.signal import hilbert

from ..surrogates import phase_shuffle as _phase_shuffle, time_shift as _time_shift

__all__ = ["register_surrogate", "list_surrogates", "make_surrogate", "surrogate_null"]

_SURROGATES: Dict[str, Callable] = {}


def register_surrogate(name: str):
    def deco(fn):
        _SURROGATES[name] = fn
        return fn
    return deco


def list_surrogates() -> List[str]:
    return sorted(_SURROGATES)


def make_surrogate(x, method: str = "phase_shuffle", rng=None, fs: Optional[float] = None, **params):
    """One surrogate copy of ``x``."""
    if method not in _SURROGATES:
        raise KeyError(f"unknown surrogate {method!r}, known: {list_surrogates()}")
    rng = np.random.default_rng() if rng is None else rng
    return _SURROGATES[method](np.asarray(x, float), rng, fs=fs, **params)


@register_surrogate("phase_shuffle")
def _ps(x, rng, fs=None):
    return _phase_shuffle(x, rng=rng)


@register_surrogate("time_shift")
def _ts(x, rng, fs=None, min_shift=None):
    return _time_shift(x, rng=rng, min_shift=min_shift)


@register_surrogate("block_shuffle")
def _bs(x, rng, fs=None, block_s: float = 2.0, n_blocks: Optional[int] = None):
    n = len(x)
    if n_blocks is None:
        if not fs:
            raise TypeError("block_shuffle needs fs (or n_blocks)")
        n_blocks = max(2, int(n / (block_s * fs)))
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    order = rng.permutation(n_blocks)
    return np.concatenate([x[edges[i]:edges[i + 1]] for i in order])


@register_surrogate("frequency_shift")
def _fs(x, rng, fs=None, min_hz: Optional[float] = None, max_hz: Optional[float] = None):
    if not fs:
        raise TypeError("frequency_shift needs fs")
    n = len(x)
    T = n / fs
    lo = 3.0 / T if min_hz is None else float(min_hz)
    hi = max(1.0, 2 * lo) if max_hz is None else float(max_hz)
    delta = rng.uniform(lo, hi) * rng.choice((-1.0, 1.0))
    mean = x.mean()
    z = hilbert(x - mean)
    t = np.arange(n) / fs
    return np.real(z * np.exp(2j * np.pi * delta * t)) + mean


def surrogate_null(stat: Callable, x, y, n: int = 200, method: str = "phase_shuffle",
                   fs: Optional[float] = None, higher_is_stronger: bool = True,
                   seed: Optional[int] = 0, **params):
    """``(observed, null, p, z)`` of ``stat(x, y)`` against ``n`` surrogates of ``y``.

    The p-value is one-sided with the add-one correction, as in
    ``HNA.surrogates.surrogate_test``, and the two give the same numbers for
    ``phase_shuffle`` and ``time_shift`` at the same seed.
    """
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    observed = float(stat(x, y))
    null = np.array([stat(x, make_surrogate(y, method, rng, fs=fs, **params)) for _ in range(n)], float)
    hits = np.sum(null >= observed) if higher_is_stronger else np.sum(null <= observed)
    p = float((hits + 1) / (n + 1))
    sd = float(np.nanstd(null))
    z = float((observed - np.nanmean(null)) / sd) if sd > 0 else float("nan")
    return observed, null, p, z
