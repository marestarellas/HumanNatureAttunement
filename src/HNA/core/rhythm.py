"""Rhythm summary of a slow signal, by the body rhythm each range can reach.

These measures apply to any 1-D time course (a luminance trace, a sound
envelope, a wind speed, a respiration belt). ``HNA.signals.profile`` and the
video fingerprint both call them.

- ``BANDS``: physiological ranges, from heart-rate variability to EEG beta.
- ``band_profile``: relative power per band.
- ``band_peak``: frequency, width and height of the peak inside one band.
- ``peak_stability``: how much that peak moves across windows.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.signal import detrend, welch

__all__ = ["BANDS", "welch_spectrum", "band_profile", "band_peak", "peak_stability"]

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
