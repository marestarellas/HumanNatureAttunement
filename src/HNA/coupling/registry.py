"""One entry point for every coupling method.

    from HNA.coupling import couple, couple_all, list_methods

    r = couple(env, body, "plv", f0=0.1)                  # whole signals
    r = couple(env, body, "plv", win_sec=120, step_sec=30)  # sliding windows
    r = couple(env, body, "coherence", n_surrogates=200)  # with a surrogate test
    table = to_frame(couple_all(env, body))               # every method

``x`` and ``y`` are Signals (aligned for you) or arrays on one grid with
``fs``. By convention ``x`` is the environment and ``y`` the body, and
directed methods measure the influence of ``x`` on ``y``.

A method is a function ``fn(x, y, fs, **params)`` that returns a number, or a
number and a dict of extra outputs. Registering it gives it windowing,
surrogate tests, signal alignment and a place in ``couple_all``::

    from HNA.coupling import register

    @register("my_measure", family="information")
    def my_measure(x, y, fs, k=3):
        return value, {"detail": other}

The functions of the four family modules keep their own signatures and
return types. The entries below call them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..core.signal import as_pair
from ..core.windowing import sliding
from ..dsp import interpolate_nan
from ..core.surrogates import surrogate_null
from .linear import windowed_xcorr
from .oscillatory import (band_coherence, plv_phase_sync, wpli_phase_sync,
                          tort_modulation_index, canolty_mvl)
from .information import (windowed_mi, effective_mi, granger_bivariate,
                          transfer_entropy)
from .complexity import exponent_matching, fluctuation_matching, mse_matching
from .cross_complexity import dcca_rho, cross_sample_entropy

__all__ = ["CouplingResult", "Method", "register", "get_method", "list_methods",
           "couple", "couple_all", "to_frame", "FAMILIES"]

FAMILIES = ("linear", "oscillatory", "information", "complexity")


@dataclass
class CouplingResult:
    """Output of ``couple``, the same for every method.

    ``value`` is the coupling over the whole signals, or the mean over windows
    when ``win_sec`` was given (``times_s`` and ``values`` then hold the time
    course). ``p``, ``z`` and ``null`` are filled by the surrogate test.
    ``extras`` holds what the method reports besides its value (preferred lag,
    peak frequency, the reverse direction, and so on).
    """

    method: str
    family: str
    value: float
    higher_is_stronger: bool = True
    times_s: Optional[np.ndarray] = None
    values: Optional[np.ndarray] = None
    p: Optional[float] = None
    z: Optional[float] = None
    null: Optional[np.ndarray] = field(default=None, repr=False)
    extras: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)

    def to_row(self) -> dict:
        """Flat dict for a table: method, family, value, p, z, scalar extras."""
        row = dict(method=self.method, family=self.family, value=self.value, p=self.p, z=self.z,
                   n_windows=None if self.values is None else int(np.size(self.values)))
        for k, v in self.extras.items():
            if np.isscalar(v):
                row[k] = v
        return row


@dataclass(frozen=True)
class Method:
    name: str
    family: str
    fn: Callable
    needs_fs: bool = True
    higher_is_stronger: bool = True
    directed: bool = False
    requires: tuple = ()
    doc: str = ""

    def __call__(self, x, y, fs=None, **params):
        missing = [k for k in self.requires if k not in params]
        if missing:
            raise TypeError(f"{self.name} needs {', '.join(missing)}")
        if self.needs_fs and not fs:
            raise TypeError(f"{self.name} needs the sampling rate fs")
        out = self.fn(x, y, fs, **params)
        if isinstance(out, tuple):
            return float(out[0]), dict(out[1])
        return float(out), {}


_REGISTRY: Dict[str, Method] = {}


def register(name: str, family: str, needs_fs: bool = True, higher_is_stronger: bool = True,
             directed: bool = False, requires: Sequence[str] = ()):
    """Decorator that adds ``fn(x, y, fs, **params)`` to the registry."""
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")

    def deco(fn):
        _REGISTRY[name] = Method(name, family, fn, needs_fs, higher_is_stronger, directed,
                                 tuple(requires), (fn.__doc__ or "").strip().split("\n")[0])
        return fn
    return deco


def get_method(name: str) -> Method:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown coupling method {name!r}, known: {sorted(_REGISTRY)}") from None


def list_methods(family: Optional[str] = None) -> List[str]:
    return [n for n, m in _REGISTRY.items() if family in (None, m.family)]


def couple(x, y, method: str = "xcorr", fs: Optional[float] = None,
           win_sec: Optional[float] = None, step_sec: Optional[float] = None,
           n_surrogates: int = 0, surrogate: str = "phase_shuffle", seed: Optional[int] = 0,
           surrogate_params: Optional[dict] = None, **params) -> CouplingResult:
    """Coupling between ``x`` and ``y`` with one registered method.

    Parameters
    ----------
    x, y : Signal or 1-D array. Signals are put on one grid first.
    method : name from ``list_methods()``
    fs : sampling rate, needed with arrays for methods that use time
    win_sec, step_sec : with ``win_sec``, the method runs on sliding windows
        (``step_sec`` defaults to half a window)
    n_surrogates : above 0, a surrogate test of ``value`` (``y`` is replaced
        by ``surrogate`` copies, a name from ``HNA.core.surrogates``:
        ``"phase_shuffle"`` for broadband signals, ``"time_shift"`` for
        aperiodic ones, ``"frequency_shift"`` for tagged or narrow-band
        responses, ``"block_shuffle"``). ``surrogate_params`` go to it.
    params : passed to the method
    """
    m = get_method(method)
    x, y, fs = as_pair(x, y, fs)
    x, y = interpolate_nan(x), interpolate_nan(y)
    times = values = None

    def scalar(a, b):
        return m(a, b, fs, **params)[0]

    if win_sec is None:
        value, extras = m(x, y, fs, **params)
        stat = scalar
    else:
        if not fs:
            raise TypeError("windows need the sampling rate fs")
        step = step_sec if step_sec is not None else win_sec / 2

        def stat(a, b):
            _, v = sliding(scalar, a, b, fs=fs, win_sec=win_sec, step_sec=step)
            return float(np.nanmean(v))

        times, res = sliding(lambda a, b: m(a, b, fs, **params), x, y,
                             fs=fs, win_sec=win_sec, step_sec=step)
        values = np.array([r[0] for r in res], float)
        value = float(np.nanmean(values)) if values.size else float("nan")
        keys = res[0][1].keys() if res else ()
        extras = {k: np.array([r[1].get(k, np.nan) for r in res]) for k in keys
                  if np.isscalar(res[0][1][k])}
    p = z = null = None
    if n_surrogates > 0:
        _, null, p, z = surrogate_null(stat, x, y, n=n_surrogates, method=surrogate, fs=fs,
                                       higher_is_stronger=m.higher_is_stronger, seed=seed,
                                       **(surrogate_params or {}))
    return CouplingResult(method=m.name, family=m.family, value=float(value),
                          higher_is_stronger=m.higher_is_stronger, times_s=times, values=values,
                          p=p, z=z, null=null, extras=extras,
                          params=dict(params, fs=fs, win_sec=win_sec, step_sec=step_sec))


def couple_all(x, y, fs: Optional[float] = None, methods: Optional[Iterable[str]] = None,
               families: Optional[Iterable[str]] = None, params: Optional[dict] = None,
               skip_errors: bool = True, **common) -> List[CouplingResult]:
    """Run several methods on one pair.

    ``methods`` defaults to every registered method that needs no required
    parameter, or those of ``families``. ``params`` maps a method name to its
    own parameters, and ``common`` (``win_sec``, ``n_surrogates``, ...) goes to
    every call. A method that raises is skipped with a warning.
    """
    import warnings
    params = params or {}
    fam = set(families) if families else None
    if methods is None:
        methods = [n for n, m in _REGISTRY.items()
                   if (fam is None or m.family in fam) and all(k in params.get(n, {}) for k in m.requires)]
    out = []
    for name in methods:
        try:
            out.append(couple(x, y, name, fs=fs, **common, **params.get(name, {})))
        except Exception as e:  # noqa: BLE001
            if not skip_errors:
                raise
            warnings.warn(f"{name} skipped: {type(e).__name__}: {e}")
    return out


def to_frame(results: Iterable[CouplingResult]):
    """Results as a pandas table, one row per method."""
    import pandas as pd
    return pd.DataFrame([r.to_row() for r in results])


# ---------------------------------------------------------------------------
# Linear
# ---------------------------------------------------------------------------
@register("pearson", "linear", needs_fs=False)
def _pearson(x, y, fs=None):
    """Pearson correlation at zero lag."""
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


@register("xcorr", "linear")
def _xcorr(x, y, fs, max_lag_sec: Optional[float] = None, detrend: bool = True):
    """Peak of the normalised cross-correlation within ``max_lag_sec``."""
    dur = len(x) / fs
    lag = min(max_lag_sec if max_lag_sec is not None else 30.0, dur / 4)
    r = windowed_xcorr(x, y, fs, win_sec=dur, step_sec=dur, max_lag_sec=lag, detrend=detrend)
    return r.peak_r[0], {"peak_lag_s": float(r.peak_lag_s[0])}


# ---------------------------------------------------------------------------
# Oscillatory
# ---------------------------------------------------------------------------
@register("coherence", "oscillatory")
def _coherence(x, y, fs, fmin: float = 0.05, fmax: float = 0.5, nperseg: Optional[int] = None):
    """Mean magnitude-squared coherence between ``fmin`` and ``fmax``.

    The default segment is a fifth of the signal, about 9 half-overlapping
    segments, which keeps the bias of unrelated signals near 0.1.
    """
    if nperseg is None:
        nperseg = int(min(len(x), max(64, len(x) // 5)))
    r = band_coherence(x, y, fs, fmin=fmin, fmax=fmax, nperseg=nperseg, windowed=False)
    return r.band_avg_coh, {"peak_f": float(r.peak_f), "peak_coh": float(r.peak_coh)}


def _phase_kw(f0, bw_hz, fmin_search, fmax_search):
    return dict(f0=f0, bw_hz=bw_hz, fmin_search=fmin_search, fmax_search=fmax_search)


@register("plv", "oscillatory")
def _plv(x, y, fs, f0: Optional[float] = None, bw_hz: float = 0.12,
         fmin_search: float = 0.05, fmax_search: float = 0.5):
    """Phase-locking value in a band around ``f0`` (default the dominant frequency of x)."""
    r = plv_phase_sync(x, y, fs, **_phase_kw(f0, bw_hz, fmin_search, fmax_search))
    return r.plv, {"f0": float(r.f0), "mean_phase_diff": float(r.mean_phase_diff),
                   "preferred_lag_s": float(r.preferred_lag_s)}


@register("wpli", "oscillatory")
def _wpli(x, y, fs, f0: Optional[float] = None, bw_hz: float = 0.12,
          fmin_search: float = 0.05, fmax_search: float = 0.5):
    """Weighted phase-lag index in a band around ``f0``."""
    r = wpli_phase_sync(x, y, fs, **_phase_kw(f0, bw_hz, fmin_search, fmax_search))
    return r.wpli, {"f0": float(r.f0)}


@register("pac_tort", "oscillatory", directed=True, requires=("low_band", "high_band"))
def _pac_tort(x, y, fs, low_band=None, high_band=None, n_bins: int = 18):
    """Tort modulation index: phase of x in ``low_band``, amplitude of y in ``high_band``."""
    r = tort_modulation_index(x, y, fs, low_band=low_band, high_band=high_band, n_bins=n_bins)
    return r.mi, {}


@register("pac_mvl", "oscillatory", directed=True, requires=("low_band", "high_band"))
def _pac_mvl(x, y, fs, low_band=None, high_band=None):
    """Normalised mean vector length: phase of x in ``low_band``, amplitude of y in ``high_band``."""
    r = canolty_mvl(x, y, fs, low_band=low_band, high_band=high_band)
    return r.mvl_norm, {"mvl": float(r.mvl), "preferred_phase_rad": float(r.preferred_phase_rad)}


# ---------------------------------------------------------------------------
# Information
# ---------------------------------------------------------------------------
@register("mi", "information", needs_fs=False)
def _mi(x, y, fs=None, n_neighbors: int = 3, rng_seed: Optional[int] = 42):
    """Mutual information, k-nearest-neighbour estimate (nats)."""
    n = len(x)
    r = windowed_mi(x, y, 1.0, win_sec=n, step_sec=n, n_neighbors=n_neighbors, rng_seed=rng_seed)
    return r["mi"][0]


@register("effective_mi", "information", needs_fs=False)
def _effective_mi(x, y, fs=None, n_surrogates: int = 100, n_neighbors: int = 3,
                  method: str = "phase_shuffle", rng_seed: Optional[int] = 0):
    """Mutual information minus the mean of its surrogate distribution."""
    r = effective_mi(x, y, fs=fs, n_surrogates=n_surrogates, n_neighbors=n_neighbors,
                     method=method, rng_seed=rng_seed)
    return r["mi_effective"], {"mi_observed": float(r["mi_observed"]), "mi_p": float(r["p"]),
                               "mi_z": float(r["z"])}


@register("granger", "information", needs_fs=False, directed=True)
def _granger(x, y, fs=None, max_lag: int = 10, ic: str = "aic"):
    """Granger F statistic of x on y (the reverse direction is in ``extras``)."""
    r = granger_bivariate(x, y, max_lag=max_lag, ic=ic)
    return r.x_to_y_F, {"x_to_y_p": float(r.x_to_y_p), "y_to_x_F": float(r.y_to_x_F),
                        "y_to_x_p": float(r.y_to_x_p), "lag": int(r.lag)}


@register("transfer_entropy", "information", needs_fs=False, directed=True)
def _te(x, y, fs=None, lag: int = 1, k: int = 4):
    """Transfer entropy from x to y (the reverse direction is in ``extras``)."""
    r = transfer_entropy(x, y, lag=lag, k=k)
    return r["te_x_to_y"], {"te_y_to_x": float(r["te_y_to_x"])}


# ---------------------------------------------------------------------------
# Complexity
# ---------------------------------------------------------------------------
@register("exponent_matching", "complexity", needs_fs=False)
def _exponent_matching(x, y, fs=None, alpha_max: float = 2.0):
    """1 - |alpha_x - alpha_y| / alpha_max, with DFA exponents."""
    r = exponent_matching(x, y, alpha_max=alpha_max)
    return r["matching"], {"alpha_x": float(r["alpha_x"]), "alpha_y": float(r["alpha_y"])}


@register("fluctuation_matching", "complexity", needs_fs=False)
def _fluctuation_matching(x, y, fs=None, scales=None):
    """Correlation of the two DFA fluctuation curves across scales."""
    r = fluctuation_matching(x, y, scales=scales)
    return r["r"], {"alpha_x": float(r["alpha_x"]), "alpha_y": float(r["alpha_y"])}


@register("mse_matching", "complexity", needs_fs=False)
def _mse_matching(x, y, fs=None, m: int = 2, r_factor: float = 0.15):
    """Correlation of the two multiscale-entropy curves."""
    r = mse_matching(x, y, m=m, r_factor=r_factor)
    return r["r"], {}


@register("dcca", "complexity", needs_fs=False)
def _dcca(x, y, fs=None, scales=None, order: int = 1):
    """Detrended cross-correlation coefficient, mean over scales."""
    r = dcca_rho(x, y, scales=scales, order=order)
    rho = np.asarray(r["rho"], float)
    return float(np.nanmean(rho)), {"rho_small_scale": float(rho[0]), "rho_large_scale": float(rho[-1])}


@register("cross_sample_entropy", "complexity", needs_fs=False, higher_is_stronger=False)
def _cross_sampen(x, y, fs=None, m: int = 2, r_factor: float = 0.15):
    """Cross-sample entropy of the z-scored signals (lower means more shared pattern)."""
    return cross_sample_entropy(x, y, m=m, r_factor=r_factor)
