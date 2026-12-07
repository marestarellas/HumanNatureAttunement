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
from scipy.signal import welch, periodogram, detrend

from .drivers import (Driver, Sine, Square, Tones, Pacer, PowerLawNoise,
                      WindTurbulence, Affine, Clip, Delay, Sum, Product)
from .score import Score

__all__ = ["measure_video", "spectral_exponent", "peak_snr", "follow",
           "validate_track", "default_measure"]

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


def spectral_exponent(y, fs: float, f_lo: float, f_hi: float) -> float:
    """Exponent beta of a 1/f^beta fit to the Welch spectrum over [f_lo, f_hi]."""
    y = detrend(np.asarray(y, float))
    nper = int(min(y.size, max(64, 2 ** int(np.log2(max(y.size // 2, 64))))))
    f, P = welch(y, fs=fs, nperseg=nper)
    sel = (f >= f_lo) & (f <= f_hi) & (P > 0)
    if sel.sum() < 4:
        return float("nan")
    slope = np.polyfit(np.log10(f[sel]), np.log10(P[sel]), 1)[0]
    return float(-slope)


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
