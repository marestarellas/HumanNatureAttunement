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
  entropy area and permutation entropy;
- the peaks that stand above the 1/f part (``n_peaks``, ``peak1_hz``,
  ``peak1_db``, ...), the exponent with those peaks left out
  (``beta_floor``), and with ``asked`` frequencies whether each is present
  and how much of the variance it carries (``at_0.3.present``,
  ``at_0.3.share``), from ``HNA.core.rhythm.retrieve``.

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
from ...core.spectral import spectral_exponent  # noqa: F401  (one copy, in HNA.core)
from ...core.rhythm import (BANDS, band_profile, welch_spectrum as _spectrum,  # noqa: F401
                            band_peak as _peak, peak_stability as _peak_stability,
                            retrieve, rhythm_keys)

__all__ = ["BANDS", "fingerprint", "band_profile", "spectral_exponent", "codec_peaks"]

_SPATIAL = ("spatial_psd_slope", "fractal_dim", "lacunarity_edges", "spatial_entropy",
            "glcm_contrast", "edge_density")
_MOTION = ("flow_mag_mean", "flow_dir_entropy", "flow_curl_abs_mean")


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
                features=None, asked: Sequence[float] = ()) -> dict:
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
        for k, v in rhythm_keys(retrieve(x, fs, asked=asked, band=beta_band)).items():
            out[f"{s}.{k}"] = v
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
