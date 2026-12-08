"""Spectral measures shared by stimulus read-back, fingerprints and recordings.

- ``psd``: Welch spectrum.
- ``band_power``: mean spectral density in a band.
- ``spectral_exponent``: beta of a 1/f^beta line fitted to the Welch spectrum.
- ``peak_snr``: highest peak near a target frequency against its flanks, for
  signals whose peak may sit slightly off the target (stimulus read-back).
- ``tag_snr``: amplitude at an exactly known frequency against the
  neighbouring bins, for tagged responses (Gordon et al. 2017).
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.signal import detrend, periodogram, welch

__all__ = ["psd", "band_power", "spectral_exponent", "peak_snr", "tag_snr"]


def psd(x, fs: float, win_s: Optional[float] = None, nperseg: Optional[int] = None,
        remove_trend: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Welch spectrum. The segment is ``win_s`` seconds, or ``nperseg``
    samples, or by default the largest power of two that fits in half the
    signal (at least 64 samples)."""
    x = np.asarray(x, float)
    if remove_trend:
        x = detrend(x)
    if nperseg is None:
        if win_s is not None:
            nperseg = int(round(win_s * fs))
        else:
            nperseg = int(max(64, 2 ** int(np.log2(max(x.size // 2, 64)))))
    return welch(x, fs=fs, nperseg=int(min(nperseg, x.size)))


def band_power(x, fs: float, f_lo: float, f_hi: float, win_s: Optional[float] = None) -> float:
    """Mean spectral density between ``f_lo`` and ``f_hi``."""
    f, P = psd(x, fs, win_s=win_s)
    m = (f >= f_lo) & (f <= f_hi)
    return float(P[m].mean()) if m.any() else float("nan")


def spectral_exponent(x, fs: float, f_lo: float, f_hi: float, nperseg: Optional[int] = None,
                      win_s: Optional[float] = None, exclude_hz: Sequence[float] = (),
                      exclude_width_hz: float = 0.75) -> float:
    """Exponent beta of a 1/f^beta fit to the Welch spectrum over [f_lo, f_hi].

    Bins within ``exclude_width_hz`` of a frequency in ``exclude_hz`` (tagged
    frequencies, line noise) are left out of the fit.
    """
    f, P = psd(x, fs, win_s=win_s, nperseg=nperseg)
    sel = (f >= f_lo) & (f <= f_hi) & (P > 0)
    for s in exclude_hz:
        sel &= np.abs(f - s) > exclude_width_hz
    if sel.sum() < 4:
        return float("nan")
    return float(-np.polyfit(np.log10(f[sel]), np.log10(P[sel]), 1)[0])


def peak_snr(y, fs: float, f_target: float, tol_hz: Optional[float] = None,
             min_snr_db: float = 6.0) -> dict:
    """Spectral peak near ``f_target`` and its height over the flanking bins."""
    y = detrend(np.asarray(y, float))
    T = y.size / fs
    f, P = periodogram(y, fs=fs, window="hann")
    df = 1.0 / T
    tol = tol_hz if tol_hz is not None else max(2 * df, 0.02 * f_target)
    win = (f >= f_target - tol) & (f <= f_target + tol)
    if not win.any():
        return dict(target_hz=f_target, peak_hz=float("nan"), snr_db=float("nan"), passed=False)
    i = np.flatnonzero(win)[np.argmax(P[win])]
    gap = max(tol, 3 * df)
    width = max(0.1 * f_target, 10 * df)
    flank = ((np.abs(f - f_target) > gap) & (np.abs(f - f_target) <= gap + width) & (f > 0))
    noise = float(np.mean(P[flank])) if flank.any() else float("nan")
    snr = 10 * np.log10(P[i] / noise) if noise > 0 else float("nan")
    ok = bool(np.isfinite(snr) and snr >= min_snr_db and abs(f[i] - f_target) <= tol)
    return dict(target_hz=float(f_target), peak_hz=float(f[i]), snr_db=float(snr), passed=ok)


def tag_snr(x, srate: float, freq_hz: float, n_neighbours: int = 10, skip: int = 1) -> dict:
    """Amplitude at ``freq_hz`` over the mean amplitude of the neighbouring bins, in dB.

    The signal is cut to a whole number of tag cycles so the tag falls on one bin.
    """
    x = np.asarray(x, float)
    x = np.where(np.isfinite(x), x, np.nanmean(x))
    n_cyc = int(np.floor(x.size / srate * freq_hz))
    n = int(round(n_cyc * srate / freq_hz))
    x = x[:n] - x[:n].mean()
    w = np.hanning(n)
    amp = 2.0 * np.abs(np.fft.rfft(x * w)) / w.sum()
    k = int(round(freq_hz * n / srate))
    lo = np.r_[k - skip - n_neighbours:k - skip, k + skip + 1:k + skip + 1 + n_neighbours]
    lo = lo[(lo > 0) & (lo < amp.size)]
    noise = float(amp[lo].mean())
    return dict(amplitude=float(amp[k]), noise=noise, snr_db=float(20 * np.log10(amp[k] / noise)),
                resolution_hz=float(srate / n))
