"""
Check that a rendered clip delivers what its score asked for.

``validate_track(video, score, target)`` reads the clip back, measures the
image property the track acts on (luminance, motion, contrast or warmth,
in the whole frame or one region) and runs three checks.

- **Follow.** The measured series correlates with the track's values at the
  frame times (Pearson r at the best lag within +/- ``max_lag_s``), with the
  expected sign (``sign=+1``: the property rises with the track value).
- **Rhythm.** For periodic drivers, each driver frequency appears as a
  spectral peak within ``tol_hz`` of its target, at least ``min_snr_db``
  above the neighbouring frequencies.
- **Exponent.** For 1/f^beta drivers, the spectral exponent of the measured
  series matches that of the driver sampled at the same frame times, within
  ``beta_tol``, fitted over the same band.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.signal import welch, periodogram, detrend, coherence, csd

from .drivers import (Driver, Sine, Square, Tones, Pacer, PowerLawNoise,
                      WindTurbulence, Affine, Clip, Delay, Sum, Product)
from .score import Score
from ..core.spectral import spectral_exponent, peak_snr  # noqa: F401  (one copy, in HNA.core)

__all__ = ["measure_video", "spectral_exponent", "peak_snr", "follow",
           "validate_track", "default_measure", "tag_snr", "drive_transfer", "frame_measures"]

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def measure_video(path, mask: Optional[np.ndarray] = None,
                  target_long: int = 160) -> Dict[str, np.ndarray]:
    """Per-frame luminance, motion, contrast and warmth of a video (region-weighted)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    lum, mot, con, warm = [], [], [], []
    prev = None
    m = None
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        s = target_long / max(h, w)
        if s < 1:
            bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))),
                             interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        y = rgb @ _LUMA
        if m is None:
            m = (np.ones(y.shape, np.float32) if mask is None else
                 np.clip(cv2.resize(np.asarray(mask, np.float32), (y.shape[1], y.shape[0])), 0, 1))
            wsum = max(float(m.sum()), 1e-6)
        mean = float((y * m).sum() / wsum)
        lum.append(mean)
        con.append(float(np.sqrt(((y - mean) ** 2 * m).sum() / wsum)))
        warm.append(float(((rgb[..., 0] - rgb[..., 2]) * m).sum() / wsum))
        mot.append(float((np.abs(y - prev) * m).sum() / wsum) if prev is not None else np.nan)
        prev = y
    cap.release()
    mot = np.asarray(mot)
    if mot.size > 1:
        mot[0] = mot[1]
    n = len(lum)
    return dict(fs=np.float64(fps), t=np.arange(n) / fps, luminance=np.asarray(lum),
                motion=mot, contrast=np.asarray(con), warmth=np.asarray(warm))


def follow(y, d, fs: float, max_lag_s: float = 2.0) -> dict:
    """Highest Pearson r between measured ``y`` and driver values ``d`` over lags.

    A positive lag means the measured series trails the driver. For an
    inverse relation, pass ``-d``.
    """
    y = detrend(np.asarray(y, float))
    d = detrend(np.asarray(d, float))
    if np.std(y) < 1e-12 or np.std(d) < 1e-12:
        return dict(r=float("nan"), lag_s=float("nan"), r0=float("nan"))
    max_lag = int(round(max_lag_s * fs))
    best_r, best_l = -np.inf, 0
    r0 = float(np.corrcoef(y, d)[0, 1])
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = y[lag:], d[:y.size - lag]
        else:
            a, b = y[:lag], d[-lag:]
        if a.size < 16:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if r > best_r:
            best_r, best_l = r, lag
    return dict(r=best_r, lag_s=best_l / fs, r0=r0)


def _find(driver: Driver, types) -> list:
    out = []
    if isinstance(driver, types):
        out.append(driver)
    if isinstance(driver, (Affine, Clip, Delay)):
        out += _find(driver.driver, types)
    if isinstance(driver, (Sum, Product)):
        for d in driver.drivers:
            out += _find(d, types)
    return out


def default_measure(target: str) -> str:
    leaf = target.split(".")[-1]
    if leaf in ("contrast",):
        return "contrast"
    if leaf in ("warmth",):
        return "warmth"
    if leaf in ("gain", "intensity", "elevation_deg"):
        return "luminance"
    return "motion"


def validate_track(video, score: Score, target: str, measure: Optional[str] = None,
                   region: Optional[str] = None,
                   regions: Optional[Dict[str, np.ndarray]] = None,
                   tol_hz: Optional[float] = None, min_snr_db: float = 6.0,
                   beta_tol: float = 0.3, min_r: float = 0.5,
                   max_lag_s: float = 2.0, fit_band: Optional[tuple] = None,
                   sign: int = 1, target_long: int = 160) -> dict:
    """Measure ``video`` and check it against the track ``target`` of ``score``."""
    tr = score[target]
    if region is None and target.startswith("image.") and target.count(".") == 2:
        region = target.split(".")[1]
    mask = None
    if region is not None:
        if not regions or region not in regions:
            raise ValueError(f"region {region!r} needs a mask in regions=")
        mask = regions[region]
    measure = measure or default_measure(target)
    m = measure_video(video, mask=mask, target_long=target_long)
    fs = float(m["fs"])
    y = m[measure]
    d = np.asarray(tr(m["t"]), float)
    if sign == 0:
        fa, fb = follow(y, d, fs, max_lag_s), follow(y, -d, fs, max_lag_s)
        fl = fa if fa["r"] >= fb["r"] else dict(fb, r=-fb["r"])
    else:
        fl = follow(y, sign * d, fs, max_lag_s)
        fl["r"] = sign * fl["r"]
    out = dict(target=target, measure=measure, region=region, n_frames=int(y.size),
               fps=fs, r=fl["r"], lag_s=fl["lag_s"])
    r_ok = abs(fl["r"]) >= min_r if sign == 0 else sign * fl["r"] >= min_r
    checks = [bool(np.isfinite(fl["r"]) and r_ok)]

    freqs = []
    for p in _find(tr.driver, (Sine, Square, Pacer)):
        freqs.append(p.freq_hz)
    for p in _find(tr.driver, (Tones,)):
        freqs += list(p.freqs_hz)
    peaks = [peak_snr(y, fs, f, tol_hz=tol_hz, min_snr_db=min_snr_db)
             for f in sorted(set(freqs)) if f < fs / 2]
    out["peaks"] = peaks
    checks += [p["passed"] for p in peaks]

    noises = _find(tr.driver, (PowerLawNoise, WindTurbulence))
    if noises:
        T = y.size / fs
        lo = max([3.0 / T] + [n.f_lo_hz or 0.0 for n in noises])
        hi = min([0.4 * fs] + [n.max_freq_hz() for n in noises])
        if fit_band is not None:
            lo, hi = fit_band
        b_meas = spectral_exponent(y, fs, lo, hi)
        b_drv = spectral_exponent(d, fs, lo, hi)
        b_req = [n.beta for n in noises if isinstance(n, PowerLawNoise)]
        out.update(beta_requested=b_req[0] if len(b_req) == 1 else b_req,
                   beta_driver=b_drv, beta_measured=b_meas, fit_band_hz=(lo, hi))
        checks.append(bool(np.isfinite(b_meas) and abs(b_meas - b_drv) <= beta_tol))
    out["passed"] = bool(all(checks))
    return out


# --------------------------------------------------------------------------- tagged clips (HNA.generation.naturalistic)
def tag_snr(x, fs: float, f: float, window_s: Optional[tuple] = None, n_side: int = 10) -> float:
    """Amplitude at ``f`` over the mean of ``n_side`` bins on each side, skipping the adjacent bin.

    ``window_s`` = (start, end) in seconds crops the series first. Choose it so the
    window holds whole tag cycles (1-41 s for a 41 s trial at 7.5 or 17.5 Hz),
    otherwise the tag spreads over two bins.
    """
    x = np.asarray(x, float)
    if window_s is not None:
        x = x[int(window_s[0] * fs):int(window_s[1] * fs)]
    x = x - x.mean()
    A = np.abs(np.fft.rfft(x))
    q = np.fft.rfftfreq(len(x), 1 / fs)
    i = int(np.argmin(np.abs(q - f)))
    return float(A[i] / np.r_[A[i - n_side - 1:i - 1], A[i + 2:i + n_side + 2]].mean())


def drive_transfer(x, m, fs: float, band=(0.25, 3.0), window_s: float = 4.0) -> tuple:
    """How a measured series ``x`` follows a drive ``m``.

    Returns the mean magnitude-squared coherence over ``band`` and the spectral
    exponent of the drive-locked part of ``x`` (|Pxm|^2 / Pmm) over the same band.
    """
    x = np.asarray(x, float) - np.mean(x)
    nper = int(window_s * fs)
    f, C = coherence(m, x, fs, nperseg=nper)
    _, Pxy = csd(m, x, fs, nperseg=nper)
    _, Pmm = welch(m, fs, nperseg=nper)
    D = np.abs(Pxy) ** 2 / (Pmm + 1e-30)
    k = (f >= band[0]) & (f <= band[1])
    return float(C[k].mean()), float(-np.polyfit(np.log10(f[k]), np.log10(D[k] + 1e-30), 1)[0])


def frame_measures(path, size, blur_px: float = 1.6) -> Dict[str, np.ndarray]:
    """Per-frame grey measures of a clip, streamed: ``luminance`` (mean), ``detail`` (mean absolute
    difference from a ``blur_px`` Gaussian blur) and ``frame_change`` (mean absolute difference from the
    previous frame, each frame divided by its mean, so brightness drives do not count as motion)."""
    import subprocess
    import cv2
    W, H = size
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         stdout=subprocess.PIPE)
    L, D, C, prev = [], [], [], None
    while True:
        b = p.stdout.read(W * H)
        if len(b) < W * H:
            break
        g = np.frombuffer(b, np.uint8).reshape(H, W).astype(np.float32) / 255
        L.append(g.mean())
        D.append(np.abs(g - cv2.GaussianBlur(g, (0, 0), blur_px)).mean())
        g = g / max(g.mean(), 1e-3)
        C.append(np.nan if prev is None else np.abs(g - prev).mean())
        prev = g
    p.wait()
    if len(C) > 1:
        C[0] = C[1]
    return dict(luminance=np.array(L), detail=np.array(D), frame_change=np.array(C))
