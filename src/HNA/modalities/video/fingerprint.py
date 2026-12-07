"""
Fingerprint of a video: the properties a physiological rhythm could couple to.

``fingerprint(path)`` runs ``quantify_video`` and summarises its 1-D
signals by the body rhythm each frequency range can reach.

Per temporal signal (default: ``luminance`` for light, ``frame_diff`` for
motion energy, ``flow_mag_mean`` for motion speed):

- relative power in physiological bands (``hrv_lf`` 0.04-0.15 Hz,
  ``breathing`` 0.10-0.50 Hz, ``hrv_hf`` 0.15-0.40 Hz, ``cardiac``
  0.8-2.0 Hz, then EEG ``delta``, ``theta``, ``alpha``, ``beta`` up to the
  Nyquist frequency of the clip), as fractions of the power above 0.02 Hz;
- the breathing-band peak (frequency, full width at half maximum, height
  over the band median; NaN when the maximum sits on a band edge) and its
  stability (SD of the peak across half-overlapping windows, for clips of
  at least two windows);
- the spectral exponent beta of a 1/f^beta fit, DFA alpha, multiscale
  entropy area and permutation entropy.

Per clip: the breathing-band peak of the mean pixel spectrum, the pixel
coherence index, the breathing-band peak of the timestack (one image column
over time, at the fingerprint's resolution), time means of the spatial descriptors
(spatial 1/f slope, fractal dimension, lacunarity, entropy, GLCM contrast,
edge density) and of the motion descriptors (flow magnitude, direction
entropy, curl).

Codec check: inter-frame compression (H.264 group-of-pictures patterns
such as IBBPBBP) makes frame-difference energy pulse at the frame rate
divided by the P-frame spacing, for example 10 Hz in a 30 fps clip. Such
peaks would read as EEG-range content. ``codec_peaks_hz`` lists narrow
frame-difference peaks at fps/n (n = 2 to 8) that stand at least 10 times
above their neighbouring frequencies. Flicker built into a stimulus at such
a frequency is listed too.

Keys are flat (``"luminance.breathing_peak_hz"``), so fingerprints of many
clips stack into one table.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import welch, detrend

__all__ = ["BANDS", "fingerprint", "band_profile", "spectral_exponent", "codec_peaks"]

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
_SPATIAL = ("spatial_psd_slope", "fractal_dim", "lacunarity_edges", "spatial_entropy",
            "glcm_contrast", "edge_density")
_MOTION = ("flow_mag_mean", "flow_dir_entropy", "flow_curl_abs_mean")


def spectral_exponent(x, fs: float, f_lo: float, f_hi: float,
                      nperseg: Optional[int] = None) -> float:
    """Exponent beta of a 1/f^beta fit to the Welch spectrum over [f_lo, f_hi]."""
    x = detrend(np.asarray(x, float))
    nper = nperseg or int(min(x.size, max(64, 2 ** int(np.log2(max(x.size // 2, 64))))))
    f, P = welch(x, fs=fs, nperseg=min(nper, x.size))
    sel = (f >= f_lo) & (f <= f_hi) & (P > 0)
    if sel.sum() < 4:
        return float("nan")
    return float(-np.polyfit(np.log10(f[sel]), np.log10(P[sel]), 1)[0])


def _spectrum(x, fs, window_s):
    x = detrend(np.asarray(x, float))
    nper = int(min(x.size, round(window_s * fs)))
    return welch(x, fs=fs, nperseg=nper)


def band_profile(x, fs: float, window_s: float = 30.0) -> Dict[str, float]:
    """Relative power of ``x`` in each band of ``BANDS`` (NaN above Nyquist)."""
    f, P = _spectrum(x, fs, window_s)
    df = f[1] - f[0] if f.size > 1 else 1.0
    total = P[(f >= _TOTAL_LO)].sum()
    out = {}
    for name, (lo, hi) in BANDS.items():
        if hi > fs / 2 or (hi - lo) < df:
            out[name] = float("nan")
            continue
        out[name] = float(P[(f >= lo) & (f < hi)].sum() / total) if total > 0 else float("nan")
    return out


def _peak(f, P, lo, hi):
    sel = (f >= lo) & (f <= hi)
    if sel.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    fi, Pi = f[sel], P[sel]
    k = int(np.argmax(Pi))
    if k == 0 or k == len(Pi) - 1:
        # maximum on a band edge: the spectrum falls or rises through the band
        return float("nan"), float("nan"), float("nan")
    half = Pi[k] / 2
    # FWHM by linear interpolation on each side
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


def _peak_stability(x, fs, window_s, lo, hi):
    n = int(round(window_s * fs))
    if x.size < 2 * n:
        return float("nan")
    peaks = []
    for s in range(0, x.size - n + 1, n // 2):
        seg = detrend(np.asarray(x[s:s + n], float)) * np.hanning(n)
        P = np.abs(np.fft.rfft(seg)) ** 2
        f = np.fft.rfftfreq(n, 1 / fs)
        sel = (f >= lo) & (f <= hi)
        peaks.append(f[sel][np.argmax(P[sel])])
    return float(np.std(peaks))


def codec_peaks(x, fs: float, ratio: float = 10.0, max_n: int = 8):
    """Frequencies fps/n where ``x`` (frame-difference energy) has a narrow peak.

    A peak counts when the spectrum at fps/n stands ``ratio`` times above
    the median of its neighbourhood (3 to 10 frequency bins away on each
    side), so smooth 1/f slopes and broad humps do not count.
    """
    x = detrend(np.asarray(x, float))
    nper = int(min(x.size, 512))
    f, P = welch(x, fs=fs, nperseg=nper)
    df = f[1] - f[0]
    hits = []
    for n in range(2, max_n + 1):
        fn = fs / n
        if fn < 2.0:
            break
        d = np.abs(f - fn)
        core = d <= 1.5 * df
        ring = (d >= 3 * df) & (d <= 10 * df)
        if core.any() and ring.sum() >= 4:
            ref = float(np.median(P[ring]))
            if ref > 0 and P[core].max() >= ratio * ref:
                hits.append(round(float(fn), 3))
    return hits


def fingerprint(path: str,
                signals: Sequence[str] = ("luminance", "frame_diff", "flow_mag_mean"),
                window_s: float = 30.0, beta_band: Tuple[float, float] = (0.05, 5.0),
                target_long: int = 192, return_spectra: bool = False,
                features=None) -> dict:
    """Fingerprint one clip (see the module docstring). ``features`` reuses a
    ``quantify_video`` result computed with flow, spatial descriptors and the
    pixel spectrum."""
    from .pipeline import quantify_video
    feats = features or quantify_video(
        path, target_long=target_long, include_flow=True, include_spatial=True,
        include_spatial_fft=True, include_pixel_spectrum=True, include_modal=False,
        include_timestack=True, include_complexity=True)
    fs = float(feats.fs)
    n = len(next(iter(feats.signals.values())))
    T = n / fs
    out: dict = dict(path=str(path), duration_s=T, fps=fs,
                     width=feats.meta.width, height=feats.meta.height,
                     freq_resolution_hz=1.0 / min(window_s, T))
    spectra = {}
    br_lo, br_hi = BANDS["breathing"]
    for s in signals:
        if s not in feats.signals:
            continue
        x = np.asarray(feats.signals[s], float)
        f, P = _spectrum(x, fs, window_s)
        spectra[s] = (f, P)
        for b, v in band_profile(x, fs, window_s).items():
            out[f"{s}.power_{b}"] = v
        pk, width, height = _peak(f, P, br_lo, br_hi)
        out[f"{s}.breathing_peak_hz"] = pk
        out[f"{s}.breathing_peak_fwhm_hz"] = width
        out[f"{s}.breathing_peak_height"] = height
        out[f"{s}.breathing_peak_sd_hz"] = _peak_stability(x, fs, window_s, br_lo, br_hi)
        lo, hi = max(beta_band[0], 3.0 / T), min(beta_band[1], 0.4 * fs)
        out[f"{s}.beta"] = spectral_exponent(x, fs, lo, hi)
        cx = feats.complexity.get(s, {})
        for k in ("dfa_alpha", "mse_area", "perm_entropy"):
            out[f"{s}.{k}"] = float(cx.get(k, np.nan))
    if "frame_diff" in feats.signals:
        hits = codec_peaks(feats.signals["frame_diff"], fs)
        out["codec_peaks_hz"] = "; ".join(f"{h:g}" for h in hits)
    ps = feats.pixel_spectrum
    if ps is not None:
        pf, pP = np.asarray(ps.freqs, float), np.asarray(ps.mean_spectrum, float)
        pk, width, height = _peak(pf, pP, br_lo, br_hi)
        out.update({"pixel.breathing_peak_hz": pk, "pixel.breathing_peak_fwhm_hz": width,
                    "pixel.breathing_peak_height": height,
                    "pixel.coherence_index": float(ps.coherence_index)})
        spectra["pixel"] = (pf, pP)
    if feats.timestack is not None:
        # recompute at the fingerprint's resolution (the timestack default is 8 s)
        ts_sig = np.asarray(feats.timestack.timestack_image, float).mean(axis=1)
        tf, tP = _spectrum(ts_sig, fs, window_s)
        out["timestack.peak_hz"] = _peak(tf, tP, br_lo, br_hi)[0]
    for k in _SPATIAL + _MOTION:
        if k in feats.signals:
            out[f"mean.{k}"] = float(np.nanmean(feats.signals[k]))
    if return_spectra:
        out["_spectra"] = spectra
    return out
