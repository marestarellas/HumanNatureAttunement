"""Rhythm summary of a slow signal, by the body rhythm each range can reach.

These measures apply to any 1-D time course (a luminance trace, a sound
envelope, a wind speed, a respiration belt). ``HNA.signals.profile`` and the
video fingerprint both call them.

- ``BANDS``: physiological ranges, from heart-rate variability to EEG beta.
- ``band_profile``: relative power per band.
- ``band_peak``: frequency, width and height of the peak inside one band.
- ``peak_stability``: how much that peak moves across windows.

Retrieval answers which frequencies and which 1/f slope a time course holds.
It is built from parts that can be swapped.

- ``spectrum(x, fs, method)``: ``periodogram`` (finest resolution),
  ``welch`` (averaged windows), ``multitaper`` (steady values on one short
  signal). ``register_spectrum`` adds a method.
- ``aperiodic(spec, band, method)``: the 1/f part, by a ``linear`` fit, a
  ``robust`` fit that leaves peaks out, or ``fooof``. ``register_aperiodic``
  adds a method.
- ``spectral_peaks(spec, fit)``: peaks that stand above the 1/f part by more
  than chance.
- ``sine_fit(x, fs, freqs)``: amplitude and phase at exact frequencies.
- ``retrieve(x, fs, asked)``: the four together, and ``rhythm_keys`` to
  flatten the result into a table row.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import detrend, periodogram, welch
from scipy.special import digamma

__all__ = ["BANDS", "welch_spectrum", "band_profile", "band_peak", "peak_stability",
           "Spectrum", "spectrum", "register_spectrum", "list_spectra", "aperiodic", "register_aperiodic",
           "list_aperiodic", "floor", "spectral_peaks", "sine_fit", "relation", "retrieve", "rhythm_keys"]

BANDS: Dict[str, Tuple[float, float]] = {
    "hrv_lf": (0.04, 0.15),
    "breathing": (0.10, 0.50),
    "hrv_hf": (0.15, 0.40),
    "cardiac": (0.80, 2.00),
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}
_TOTAL_LO = 0.02


def welch_spectrum(x, fs: float, window_s: float = 30.0):
    """Welch spectrum of the detrended signal, with windows of ``window_s``."""
    x = detrend(np.asarray(x, float))
    nper = int(min(x.size, round(window_s * fs)))
    return welch(x, fs=fs, nperseg=nper)


def band_profile(x, fs: float, window_s: float = 30.0, bands=None) -> Dict[str, float]:
    """Relative power of ``x`` in each band, as a fraction of the power above
    0.02 Hz (NaN for a band above Nyquist or narrower than one frequency bin)."""
    bands = BANDS if bands is None else bands
    f, P = welch_spectrum(x, fs, window_s)
    df = f[1] - f[0] if f.size > 1 else 1.0
    total = P[(f >= _TOTAL_LO)].sum()
    out = {}
    for name, (lo, hi) in bands.items():
        if hi > fs / 2 or (hi - lo) < df:
            out[name] = float("nan")
            continue
        out[name] = float(P[(f >= lo) & (f < hi)].sum() / total) if total > 0 else float("nan")
    return out


def band_peak(f, P, lo: float, hi: float):
    """``(frequency, full width at half maximum, height over the band median)``
    of the largest value of the spectrum in ``[lo, hi]``. All NaN when the
    maximum sits on a band edge, where the spectrum rises or falls through
    the band."""
    sel = (f >= lo) & (f <= hi)
    if sel.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    fi, Pi = f[sel], P[sel]
    k = int(np.argmax(Pi))
    if k == 0 or k == len(Pi) - 1:
        return float("nan"), float("nan"), float("nan")
    half = Pi[k] / 2
    left = fi[0]
    for j in range(k, 0, -1):
        if Pi[j - 1] < half:
            left = fi[j - 1] + (half - Pi[j - 1]) / (Pi[j] - Pi[j - 1] + 1e-30) * (fi[j] - fi[j - 1])
            break
    right = fi[-1]
    for j in range(k, len(Pi) - 1):
        if Pi[j + 1] < half:
            right = fi[j] + (Pi[j] - half) / (Pi[j] - Pi[j + 1] + 1e-30) * (fi[j + 1] - fi[j])
            break
    height = float(Pi[k] / np.median(Pi)) if np.median(Pi) > 0 else float("nan")
    return float(fi[k]), float(right - left), height


def peak_stability(x, fs: float, window_s: float, lo: float, hi: float) -> float:
    """SD of the band peak frequency across half-overlapping windows (NaN for
    a signal shorter than two windows)."""
    x = np.asarray(x, float)
    n = int(round(window_s * fs))
    if x.size < 2 * n:
        return float("nan")
    peaks = []
    for s in range(0, x.size - n + 1, n // 2):
        seg = detrend(x[s:s + n]) * np.hanning(n)
        P = np.abs(np.fft.rfft(seg)) ** 2
        f = np.fft.rfftfreq(n, 1 / fs)
        sel = (f >= lo) & (f <= hi)
        peaks.append(f[sel][np.argmax(P[sel])])
    return float(np.std(peaks))


# --------------------------------------------------------------------------------------
# Retrieval: which frequencies and which 1/f slope a time course holds
# --------------------------------------------------------------------------------------
@dataclass
class Spectrum:
    """A power spectrum with what a test on it needs.

    ``dof`` is the number of chi-square degrees of freedom of each value (2 for
    one periodogram, more after averaging). ``resolution_hz`` is the distance
    below which two frequencies merge into one peak.
    """
    f: np.ndarray
    P: np.ndarray
    dof: float
    resolution_hz: float
    method: str = ""

    def __iter__(self):                       # f, P = spectrum(...)
        return iter((self.f, self.P))


_SPECTRA: Dict[str, Callable] = {}
_APERIODIC: Dict[str, Callable] = {}


def register_spectrum(name: str):
    """Register ``fn(x, fs, **params) -> Spectrum`` under ``name``."""
    def deco(fn):
        _SPECTRA[name] = fn
        return fn
    return deco


def register_aperiodic(name: str):
    """Register ``fn(f, P, dof) -> (beta, offset_log10, r2)`` under ``name``.
    ``f`` and ``P`` are the frequencies and powers inside the fitting band."""
    def deco(fn):
        _APERIODIC[name] = fn
        return fn
    return deco


def list_spectra() -> List[str]:
    return sorted(_SPECTRA)


def list_aperiodic() -> List[str]:
    return sorted(_APERIODIC)


@register_spectrum("periodogram")
def _periodogram(x, fs, pad: int = 4):
    """One Hann periodogram, zero-padded. Finest frequency resolution, noisiest values."""
    x = detrend(np.asarray(x, float))
    f, P = periodogram(x, fs=fs, window="hann", nfft=int(pad) * x.size)
    return Spectrum(f, P, dof=2.0, resolution_hz=1.5 * fs / x.size, method="periodogram")


@register_spectrum("welch")
def _welch(x, fs, window_s: Optional[float] = None):
    """Average of half-overlapping Hann windows of ``window_s`` (a quarter of
    the signal by default). Steadier values, coarser resolution."""
    x = detrend(np.asarray(x, float))
    T = x.size / fs
    nper = int(min(x.size, round((window_s or T / 4.0) * fs)))
    f, P = welch(x, fs=fs, nperseg=nper)
    k = max(1, (x.size - nper // 2) // max(1, nper - nper // 2))
    return Spectrum(f, P, dof=2.0 * (1.0 + 0.89 * (k - 1)), resolution_hz=1.5 * fs / nper, method="welch")


@register_spectrum("multitaper")
def _multitaper(x, fs, nw: float = 2.5, pad: int = 2):
    """Average over orthogonal tapers of the whole signal. Steady values at the
    cost of a resolution of ``2 * nw / duration``."""
    from scipy.signal.windows import dpss
    x = detrend(np.asarray(x, float))
    n = x.size
    k = max(1, int(2 * nw) - 1)
    tapers = dpss(n, nw, Kmax=k)
    X = np.fft.rfft(tapers * x[None, :], n=int(pad) * n, axis=1)
    P = (np.abs(X) ** 2).mean(axis=0) * 2.0 / fs
    return Spectrum(np.fft.rfftfreq(int(pad) * n, 1.0 / fs), P, dof=2.0 * k,
                    resolution_hz=2.0 * nw * fs / n, method="multitaper")


def spectrum(x, fs: float, method: str = "periodogram", **params) -> Spectrum:
    """Power spectrum of ``x`` by a registered method (``list_spectra()``)."""
    if method not in _SPECTRA:
        raise ValueError(f"unknown spectrum method {method!r}; choose from {list_spectra()}")
    x = np.asarray(x, float)
    x = np.where(np.isfinite(x), x, np.nanmean(x))
    return _SPECTRA[method](x, float(fs), **params)


def _log_bins(f, P, per_octave: float = 8.0):
    """Mean log power in bins of equal width on the log-frequency axis, so each
    octave weighs the same in a fit."""
    lf, lp = np.log10(f), np.log10(P)
    n = max(4, int(np.ceil((lf[-1] - lf[0]) / np.log10(2.0) * per_octave)))
    idx = np.minimum(((lf - lf[0]) / (lf[-1] - lf[0] + 1e-12) * n).astype(int), n - 1)
    cnt = np.bincount(idx, minlength=n)
    keep = cnt > 0
    return (np.bincount(idx, lf, minlength=n)[keep] / cnt[keep],
            np.bincount(idx, lp, minlength=n)[keep] / cnt[keep])


def _line(lf, lp):
    slope, off = np.polyfit(lf, lp, 1)
    res = lp - (slope * lf + off)
    ss = float(((lp - lp.mean()) ** 2).sum())
    return slope, off, res, (1.0 - float((res ** 2).sum()) / ss if ss > 0 else float("nan"))


@register_aperiodic("linear")
def _ap_linear(f, P, dof):
    """Straight line through every frequency bin of the log-log spectrum."""
    slope, off, _, r2 = _line(np.log10(f), np.log10(P))
    return -slope, off, r2


@register_aperiodic("robust")
def _ap_robust(f, P, dof, n_iter: int = 4, k_sd: float = 2.0):
    """Straight line through log-spaced bins, refitted after leaving out the
    bins that rise above it. Peaks then stay out of the slope."""
    lf, lp = _log_bins(f, P)
    keep = np.ones(lf.size, bool)
    slope, off, res, r2 = _line(lf, lp)
    for _ in range(n_iter):
        r = lp - (slope * lf + off)
        sd = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-12
        new = r < k_sd * sd
        if new.sum() < 4 or (new == keep).all():
            break
        keep = new
        slope, off, _, r2 = _line(lf[keep], lp[keep])
    return -slope, off, r2


@register_aperiodic("fooof")
def _ap_fooof(f, P, dof):
    """Spectral parameterisation (the ``fooof`` package), for spectra sampled
    finely enough to resolve its Gaussian peaks."""
    from ..features.aperiodic import fit_aperiodic_psd
    r = fit_aperiodic_psd(f, P, freq_range=(float(f[0]), float(f[-1])))
    return r["aperiodic_exponent"], r["aperiodic_offset"], r["r_squared"]


def aperiodic(spec, band: Tuple[float, float], method: str = "robust", exclude_hz: Sequence[float] = (),
              exclude_width_hz: Optional[float] = None) -> dict:
    """1/f part of a spectrum over ``band``: ``beta`` of a 1/f^beta fit,
    ``offset`` (log10 of the mean power of the fit at 1 Hz), ``r2``.

    Bins within ``exclude_width_hz`` (the resolution of the spectrum by
    default) of a frequency in ``exclude_hz`` stay out of the fit. Known
    rhythms go there.

    The fit runs on log power, whose mean sits below the log of the mean
    power by an amount that depends on ``spec.dof``. ``offset`` is corrected
    for it, so ``floor(result, f)`` is the expected power of the 1/f part.
    """
    if method not in _APERIODIC:
        raise ValueError(f"unknown aperiodic method {method!r}; choose from {list_aperiodic()}")
    f, P = np.asarray(spec.f, float), np.asarray(spec.P, float)
    sel = (f >= band[0]) & (f <= band[1]) & (P > 0) & (f > 0)
    width = spec.resolution_hz if exclude_width_hz is None else exclude_width_hz
    for q in exclude_hz:
        sel &= np.abs(f - q) > width
    out = dict(beta=float("nan"), offset=float("nan"), r2=float("nan"), misfit_db=float("nan"),
               band=(float(band[0]), float(band[1])), method=method)
    if sel.sum() < 6:
        return out
    beta, off, r2 = _APERIODIC[method](f[sel], P[sel], spec.dof)
    bias = (digamma(spec.dof / 2.0) - np.log(spec.dof / 2.0)) / np.log(10.0) if method != "fooof" else 0.0
    lf, lp = _log_bins(f[sel], P[sel])
    res = 10.0 * (lp - (off - beta * lf))
    # spread of the binned spectrum around the line, in dB (median absolute deviation, so peaks weigh little)
    misfit = float(1.4826 * np.median(np.abs(res - np.median(res))))
    out.update(beta=float(beta), offset=float(off - bias), r2=float(r2), misfit_db=misfit)
    return out


def floor(fit: dict, f) -> np.ndarray:
    """Expected power of the 1/f part of ``fit`` at frequencies ``f``."""
    f = np.asarray(f, float)
    return 10.0 ** (fit["offset"] - fit["beta"] * np.log10(np.maximum(f, 1e-12)))


def spectral_peaks(spec, fit: dict, band: Optional[Tuple[float, float]] = None, alpha: float = 0.01,
                   max_n: int = 6, floor_kind: str = "local", local_decades: float = 1.0) -> List[dict]:
    """Peaks of a spectrum that stand above its 1/f part.

    With ``floor_kind="local"`` the floor at each frequency is the fitted 1/f
    line, raised where the median of the spectrum over ``local_decades``
    around it lies above the line. A spectrum that bends above a straight
    line then keeps a fitting floor. ``"fit"`` uses the line alone.

    A peak counts when its power over the floor exceeds what chi-square noise
    with ``spec.dof`` degrees of freedom reaches with probability ``alpha``
    anywhere in the band (Bonferroni over the independent frequencies of the
    band). Each peak is ``dict(hz, db, threshold_db)``, strongest first, with
    ``hz`` interpolated between bins and ``db`` the height over the floor.
    """
    from scipy.signal import find_peaks
    from scipy.stats import chi2
    band = band or fit["band"]
    f, P = np.asarray(spec.f, float), np.asarray(spec.P, float)
    sel = (f >= band[0]) & (f <= band[1]) & (f > 0)
    if sel.sum() < 3 or not np.isfinite(fit["beta"]):
        return []
    fi = f[sel]
    ratio = np.maximum(P[sel], 1e-300) / floor(fit, fi)
    if floor_kind == "local":
        lf = np.log10(fi)
        step = max(1, fi.size // 400)                       # floor on a thinned grid, then interpolated
        centres = np.arange(0, fi.size, step)
        med = np.empty(centres.size)
        for j, c in enumerate(centres):
            w = (np.abs(lf - lf[c]) <= local_decades / 2.0) & (np.abs(fi - fi[c]) > 1.5 * spec.resolution_hz)
            med[j] = np.median(ratio[w]) if w.sum() >= 8 else np.nan
        ok = np.isfinite(med)
        if ok.sum() >= 2:
            local = np.interp(lf, lf[centres][ok], med[ok]) / (chi2.ppf(0.5, spec.dof) / spec.dof)
            ratio = ratio / np.maximum(local, 1.0)          # the local floor only raises the line
    elif floor_kind != "fit":
        raise ValueError("floor_kind is 'local' or 'fit'")
    db = 10.0 * np.log10(ratio)
    n_ind = max(1.0, (band[1] - band[0]) / spec.resolution_hz)
    thr = 10.0 * np.log10(chi2.ppf(1.0 - alpha / n_ind, spec.dof) / spec.dof)
    df = fi[1] - fi[0]
    idx, _ = find_peaks(db, height=thr, distance=max(1, int(round(spec.resolution_hz / df))))
    out = []
    for i in idx:
        hz = fi[i]
        if 0 < i < db.size - 1:
            a, b, c = db[i - 1], db[i], db[i + 1]
            den = a - 2 * b + c
            if den < 0:
                hz = fi[i] + 0.5 * (a - c) / den * df
        out.append(dict(hz=float(hz), db=float(db[i]), threshold_db=float(thr)))
    return sorted(out, key=lambda p: -p["db"])[:max_n]


def sine_fit(x, fs: float, freqs: Sequence[float]) -> List[dict]:
    """Least-squares sines at exactly ``freqs``, fitted together with a line.

    Works on clips that hold a few cycles, where a spectrum places the peak
    between bins. Each entry is ``dict(hz, amplitude, phase_rad, share)``.
    ``amplitude`` is in the units of ``x``, the phase is that of a cosine at
    the first sample, and ``share`` is the part of the variance of the
    detrended signal that this sine carries.
    """
    x = np.asarray(x, float)
    x = np.where(np.isfinite(x), x, np.nanmean(x))
    freqs = [float(q) for q in freqs]
    if not freqs:
        return []
    t = np.arange(x.size) / float(fs)
    cols = [np.ones_like(t), t - t.mean()]
    for q in freqs:
        cols += [np.cos(2 * np.pi * q * t), np.sin(2 * np.pi * q * t)]
    coef, *_ = np.linalg.lstsq(np.stack(cols, 1), x, rcond=None)
    var = float(np.var(detrend(x))) + 1e-300
    out = []
    for j, q in enumerate(freqs):
        a, b = coef[2 + 2 * j], coef[3 + 2 * j]
        amp = float(np.hypot(a, b))
        out.append(dict(hz=q, amplitude=amp, phase_rad=float(np.arctan2(-b, a)),
                        share=float(min(1.0, amp ** 2 / 2.0 / var))))
    return out


def relation(hz: float, asked: Sequence[float], tol_hz: float, max_harmonic: int = 4) -> str:
    """Name a frequency by the asked ones it derives from: a harmonic
    (``"2 x 0.3"``), a sum or a difference (``"0.3 + 0.5"``), or ``""``."""
    asked = [float(a) for a in asked]
    for a in asked:
        for h in range(2, max_harmonic + 1):
            if abs(hz - h * a) <= tol_hz:
                return f"{h} x {a:g}"
    for i, a in enumerate(asked):
        for b in asked[i + 1:]:
            if abs(hz - (a + b)) <= tol_hz:
                return f"{a:g} + {b:g}"
            if abs(hz - abs(a - b)) <= tol_hz:
                return f"{max(a, b):g} - {min(a, b):g}"
    return ""


def retrieve(x, fs: float, asked: Sequence[float] = (), band: Tuple[float, float] = (0.05, 5.0),
             peak_spectrum: str = "periodogram", slope_spectrum: str = "multitaper",
             aperiodic_method: str = "robust", alpha: float = 0.01, max_peaks: int = 6,
             tol_hz: Optional[float] = None, return_spectra: bool = False) -> dict:
    """Frequencies and 1/f slope of one time course.

    The slope comes from ``slope_spectrum`` (steady values) with
    ``aperiodic_method``, over ``band`` narrowed to what the duration and the
    sampling rate carry, with the ``asked`` frequencies left out of the fit.
    Peaks come from ``peak_spectrum`` (fine resolution), tested against that
    1/f part. For each frequency in ``asked`` the result tells whether a peak
    stands there and gives a sine fit at that exact frequency.

    Returns ``dict(duration_s, resolution_hz, band, beta, offset, r2, peaks,
    asked, extra)``. ``peaks`` is every peak found. ``asked`` holds one entry
    per asked frequency (``hz, present, found_hz, db, amplitude, phase_rad,
    share``). ``extra`` holds the peaks away from the asked frequencies, each
    with its ``relation`` to them. With ``return_spectra`` the two ``Spectrum``
    objects and their fits come under ``"_spectra"``.
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    fs = float(fs)
    T = x.size / fs
    lo, hi = max(band[0], 3.0 / T), min(band[1], 0.4 * fs)
    out = dict(duration_s=T, resolution_hz=1.0 / T, band=(lo, hi), beta=float("nan"), offset=float("nan"),
               r2=float("nan"), peaks=[], asked=[], extra=[])
    if hi <= lo or x.size < 16 or np.ptp(x) == 0:
        return out
    s_slope = spectrum(x, fs, slope_spectrum)
    fit = aperiodic(s_slope, (lo, hi), aperiodic_method, exclude_hz=asked)
    out.update(beta=fit["beta"], offset=fit["offset"], r2=fit["r2"])
    s_peak = s_slope if peak_spectrum == slope_spectrum else spectrum(x, fs, peak_spectrum)
    fit_p = fit
    p_lo = max(band[0], 1.5 / T)
    pk = spectral_peaks(s_peak, fit_p, band=(p_lo, hi), alpha=alpha, max_n=max_peaks)
    out["peaks"] = pk
    used = set()
    fits = sine_fit(x, fs, asked)
    for a, sf in zip(asked, fits):
        tol = tol_hz if tol_hz is not None else max(1.0 / T, 0.05 * a)
        near = [(abs(p["hz"] - a), i) for i, p in enumerate(pk) if abs(p["hz"] - a) <= tol]
        row = dict(hz=float(a), present=bool(near), found_hz=float("nan"), db=float("nan"), **{
            k: sf[k] for k in ("amplitude", "phase_rad", "share")})
        if near:
            i = min(near)[1]
            used.add(i)
            row.update(found_hz=pk[i]["hz"], db=pk[i]["db"])
        out["asked"].append(row)
    for i, p in enumerate(pk):
        if i not in used:
            tol = tol_hz if tol_hz is not None else max(1.0 / T, 0.05 * p["hz"])
            out["extra"].append(dict(p, relation=relation(p["hz"], asked, tol)))
    if return_spectra:
        out["_spectra"] = dict(slope=s_slope, peak=s_peak, slope_fit=fit, peak_fit=fit_p)
    return out


def rhythm_keys(r: dict, n_peaks: int = 3) -> Dict[str, float]:
    """Flat numeric keys of a ``retrieve`` result, for a table row:
    ``beta_floor``, ``floor_r2``, ``n_peaks``, ``peak1_hz``, ``peak1_db``, ...
    and for each asked frequency ``at_<hz>.present``, ``.found_hz``, ``.db``,
    ``.amplitude`` and ``.share``."""
    out: Dict[str, float] = dict(beta_floor=r["beta"], floor_r2=r["r2"], n_peaks=float(len(r["peaks"])))
    for i in range(n_peaks):
        p = r["peaks"][i] if i < len(r["peaks"]) else None
        out[f"peak{i + 1}_hz"] = p["hz"] if p else float("nan")
        out[f"peak{i + 1}_db"] = p["db"] if p else float("nan")
    for a in r["asked"]:
        k = f"at_{a['hz']:g}"
        out[f"{k}.present"] = float(a["present"])
        for q in ("found_hz", "db", "amplitude", "share"):
            out[f"{k}.{q}"] = a[q]
    return out
