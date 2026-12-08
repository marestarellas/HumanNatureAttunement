"""One entry point for every single-signal feature.

    from HNA.features import extract, list_features

    extract(sig)                                   # every feature, whole signal
    extract(sig, ["dfa_alpha", "spectral_exponent"], win_sec=30, step_sec=5)
    extract(eeg)                                   # one row per channel

A feature is a function ``fn(x, fs, **params)`` that returns a number or a
dict of numbers. Registering it makes it available to ``extract``::

    from HNA.features import register_feature

    @register_feature("my_feature", family="complexity")
    def my_feature(x, fs=None):
        return value
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np

from ..core.signal import Signal
from ..core.spectral import spectral_exponent as _spectral_exponent
from ..core.windowing import sliding
from .entropy import lzc, perm_entropy, spectral_entropy, svd_entropy, sample_entropy
from .fractal import higuchi_fd, katz_fd, petrosian_fd, dfa_alpha, hurst_rs
from .psd import EEG_BANDS, welch_band_powers

__all__ = ["Feature", "register_feature", "list_features", "extract", "FEATURE_FAMILIES"]

FEATURE_FAMILIES = ("spectral", "entropy", "fractal")


@dataclass(frozen=True)
class Feature:
    name: str
    family: str
    fn: Callable
    needs_fs: bool = False
    doc: str = ""
    module: str = ""      # optional package the feature imports

    @property
    def available(self) -> bool:
        from importlib.util import find_spec
        return not self.module or find_spec(self.module) is not None


_FEATURES: Dict[str, Feature] = {}


def register_feature(name: str, family: str, needs_fs: bool = False, module: str = ""):
    """Decorator that adds ``fn(x, fs, **params)`` to the registry.

    ``module`` names an optional package the feature imports. ``extract``
    leaves the feature out of its default list while that package is missing.
    """
    def deco(fn):
        _FEATURES[name] = Feature(name, family, fn, needs_fs,
                                  (fn.__doc__ or "").strip().split("\n")[0], module)
        return fn
    return deco


def list_features(family: Optional[str] = None) -> List[str]:
    return [n for n, f in _FEATURES.items() if family in (None, f.family)]


def _one(x: np.ndarray, fs: Optional[float], names: List[str], params: dict) -> dict:
    row = {}
    for n in names:
        f = _FEATURES[n]
        try:
            v = f.fn(x, fs, **params.get(n, {}))
        except Exception:  # noqa: BLE001
            v = float("nan")
        if isinstance(v, dict):
            row.update({f"{n}.{k}": float(val) for k, val in v.items()})
        else:
            row[n] = float(v)
    return row


def extract(x, features: Optional[Iterable[str]] = None, fs: Optional[float] = None,
            win_sec: Optional[float] = None, step_sec: Optional[float] = None,
            params: Optional[dict] = None):
    """Features of a signal.

    ``x`` is a Signal or a 1-D array with ``fs``. The result is a dict for one
    channel without windows, and a pandas table otherwise (one row per channel
    and window, with ``channel`` and ``time_s`` columns). ``features`` defaults
    to all registered features that the input allows (those that need ``fs``
    are left out when it is unknown). ``params`` maps a feature name to its
    own parameters.
    """
    params = params or {}
    sig = x if isinstance(x, Signal) else Signal(np.asarray(x, float), fs or 1.0)
    have_fs = isinstance(x, Signal) or fs is not None
    names = list(features) if features is not None else [
        n for n, f in _FEATURES.items() if (have_fs or not f.needs_fs) and f.available]
    for n in names:
        if n not in _FEATURES:
            raise KeyError(f"unknown feature {n!r}, known: {sorted(_FEATURES)}")
        if _FEATURES[n].needs_fs and not have_fs:
            raise TypeError(f"{n} needs the sampling rate fs")
        if not _FEATURES[n].available:
            raise ImportError(f"{n} needs the package {_FEATURES[n].module!r}")
    f_s = sig.fs if have_fs else None
    if sig.n_channels == 1 and win_sec is None:
        return _one(sig.channel(0).data if sig.data.ndim == 2 else sig.data, f_s, names, params)
    import pandas as pd
    rows = []
    for ch in sig.iter_channels():
        label = ch.channels[0] if ch.channels else (ch.name or "signal")
        if win_sec is None:
            rows.append(dict(channel=label, **_one(ch.data, f_s, names, params)))
            continue
        step = step_sec if step_sec is not None else win_sec / 2
        times, res = sliding(lambda seg: _one(seg, f_s, names, params), ch.data,
                             fs=sig.fs, win_sec=win_sec, step_sec=step, skip_nan=True)
        rows += [dict(channel=label, time_s=sig.t0 + t, **r) for t, r in zip(times, res) if r is not None]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Built-in features
# ---------------------------------------------------------------------------
@register_feature("spectral_exponent", "spectral", needs_fs=True)
def _f_exponent(x, fs, f_lo: Optional[float] = None, f_hi: Optional[float] = None, exclude_hz=()):
    """Exponent beta of a 1/f^beta fit to the Welch spectrum."""
    lo = f_lo if f_lo is not None else max(4.0 * fs / len(x), fs / 500.0)
    hi = f_hi if f_hi is not None else 0.4 * fs
    return _spectral_exponent(x, fs, lo, hi, exclude_hz=exclude_hz)


@register_feature("band_power", "spectral", needs_fs=True)
def _f_bands(x, fs, bands=EEG_BANDS):
    """Welch power in each band of ``bands`` (name to (lo, hi) in Hz)."""
    return welch_band_powers(x, fs=fs, bands=bands)


@register_feature("aperiodic", "spectral", needs_fs=True, module="fooof")
def _f_aperiodic(x, fs, freq_range=None, aperiodic_mode: str = "fixed"):
    """Aperiodic offset and exponent of the specparam model (1 to 50 Hz, or up to 0.45 fs)."""
    from .aperiodic import aperiodic_features
    if freq_range is None:
        freq_range = (1.0, min(50.0, 0.45 * fs))
    r = aperiodic_features(x, fs=fs, freq_range=freq_range, aperiodic_mode=aperiodic_mode)
    return {"exponent": r["aperiodic_exponent"], "offset": r["aperiodic_offset"],
            "r_squared": r["r_squared"]}


@register_feature("spectral_entropy", "entropy", needs_fs=True)
def _f_spec_ent(x, fs):
    """Entropy of the normalised power spectrum."""
    return spectral_entropy(x, fs)


for _name, _fn, _fam in (("lzc", lzc, "entropy"), ("perm_entropy", perm_entropy, "entropy"),
                         ("svd_entropy", svd_entropy, "entropy"),
                         ("sample_entropy", sample_entropy, "entropy"),
                         ("higuchi_fd", higuchi_fd, "fractal"), ("katz_fd", katz_fd, "fractal"),
                         ("petrosian_fd", petrosian_fd, "fractal"), ("dfa_alpha", dfa_alpha, "fractal"),
                         ("hurst_rs", hurst_rs, "fractal")):
    _FEATURES[_name] = Feature(_name, _fam, (lambda f: lambda x, fs=None, **kw: f(x, **kw))(_fn),
                               False, (_fn.__doc__ or "").strip().split("\n")[0])
