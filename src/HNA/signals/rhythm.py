"""Which rhythms a stimulus holds, for any Signal and for many at once.

Reading a rhythm out of a file takes two independent choices.

1. **The measure.** One number per frame (or per sound frame): mean
   brightness, contrast, frame-to-frame change, optical-flow speed, loudness.
   ``HNA.signals.describe`` computes them, and ``VIDEO_FAMILIES`` groups the
   video ones by what they respond to (light, colour, texture, motion energy,
   flow, pattern).
2. **The analysis of that time course.** A spectrum, its 1/f part, its peaks,
   a sine fit at known frequencies (``HNA.core.rhythm.retrieve``).

Optical flow belongs to the first choice and a spectrum to the second, so
they combine: the spectrum of the flow speed tells how the motion pulses.

    from HNA.signals import describe, rhythm_table, region_agreement

    clip = describe("stream.mp4")
    rhythm_table(clip, asked=(0.3,))                 # one row per measure
    region_agreement("stream.mp4", asked=(0.3,))     # whole frame against its parts

``rhythm_table`` shows which measures carry a rhythm, which is how to see
whether a rhythm sits in the light, in the texture or in the motion.
``region_agreement`` tells whether the whole-frame reading also holds in each
part of the frame, wherever a viewer looks.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ..core.rhythm import retrieve, rhythm_keys
from ..core.signal import Signal

__all__ = ["VIDEO_FAMILIES", "family_of", "rhythms", "rhythm_table", "region_agreement", "lagged_r"]

#: what each whole-frame video measure responds to
VIDEO_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "light": ("luminance",),
    "colour": ("red_mean", "green_mean", "blue_mean", "saturation"),
    "texture": ("spatial_std", "contrast", "spatial_entropy", "edge_density", "spatial_psd_slope",
                "glcm_contrast", "glcm_homogeneity", "patch_entropy", "fractal_dim"),
    "motion energy": ("frame_diff",),
    "flow": ("flow_mag_mean", "flow_mag_p95", "flow_mag", "flow_u_mean", "flow_v_mean", "flow_dir_entropy",
             "flow_curl_abs_mean", "flow_div_mean"),
    "pattern": ("spatial_fft_peak_k", "spatial_fft_anisotropy", "spatial_fft_orientation"),
}


def family_of(name: str) -> str:
    """Family of a video measure (``""`` for a name outside ``VIDEO_FAMILIES``)."""
    base = name.split(".")[-1].split(":")[0]
    for fam, names in VIDEO_FAMILIES.items():
        if base in names:
            return fam
    return ""


def rhythms(sig, fs: Optional[float] = None, asked: Sequence[float] = (), **params) -> dict:
    """``HNA.core.rhythm.retrieve`` on a Signal (channels averaged) or on an array with ``fs``."""
    if isinstance(sig, Signal):
        x, fs = np.asarray(sig.mean().data if sig.data.ndim > 1 else sig.data, float), float(sig.fs)
    elif not fs:
        raise TypeError("rhythms needs fs with an array")
    return retrieve(np.asarray(x if isinstance(sig, Signal) else sig, float), float(fs), asked=asked, **params)


def lagged_r(x, y, fs: float, max_lag_s: float = 2.0) -> Tuple[float, float]:
    """Largest absolute Pearson correlation of ``x`` with ``y`` over lags up to
    ``max_lag_s``, and the lag in seconds (positive when ``x`` follows ``y``)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    best, lag = 0.0, 0.0
    for k in range(-int(max_lag_s * fs), int(max_lag_s * fs) + 1):
        a, b = (x[k:], y[:n - k]) if k >= 0 else (x[:n + k], y[-k:])
        if a.size < 8 or a.std() == 0 or b.std() == 0:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if abs(r) > abs(best):
            best, lag = r, k / fs
    return best, lag


def rhythm_table(signals, asked: Sequence[float] = (), driver=None, names: Optional[Sequence[str]] = None,
                 families: Optional[Sequence[str]] = None, n_peaks: int = 3, **params):
    """One row per signal (and per channel), as a DataFrame.

    ``signals`` is a ``{name: Signal}`` dict such as ``describe(path)`` returns.
    ``names`` keeps some signals, ``families`` keeps the video measures of
    those families. Columns: ``signal``, ``channel``, ``family``,
    ``duration_s``, then the keys of ``HNA.core.rhythm.rhythm_keys``
    (``beta_floor``, ``n_peaks``, ``peak1_hz``, ``peak1_db``, and for each
    asked frequency ``at_<hz>.present``, ``.found_hz``, ``.db``,
    ``.amplitude``, ``.share``) and ``extra`` (the peaks away from the asked
    frequencies, as text). With ``driver`` (a Signal or an array at the
    signal's rate) ``driver_r`` and ``driver_lag_s`` tell how closely each
    time course follows it. ``params`` go to ``retrieve``.
    """
    import pandas as pd
    rows = []
    for name, sig in signals.items():
        if names is not None and name not in names:
            continue
        fam = family_of(name)
        if families is not None and fam not in families:
            continue
        data = np.asarray(sig.data, float)
        cols = [(None, data)] if data.ndim == 1 else [(c, data[:, j]) for j, c in enumerate(sig.channels)]
        for ch, x in cols:
            r = retrieve(x, sig.fs, asked=asked, **params)
            row = dict(signal=name, channel=ch, family=fam, duration_s=r["duration_s"])
            row.update(rhythm_keys(r, n_peaks))
            row["extra"] = "; ".join(f"{p['hz']:.3g} Hz ({p['relation'] or 'unrelated'})" for p in r["extra"])
            if driver is not None:
                d = driver.resample_to(sig.fs).data if isinstance(driver, Signal) else np.asarray(driver, float)
                row["driver_r"], row["driver_lag_s"] = lagged_r(x, d, sig.fs)
            rows.append(row)
    return pd.DataFrame(rows)


def region_agreement(path, asked: Sequence[float] = (), grid: Optional[Tuple[int, int]] = (3, 3),
                     regions=None, patch_frac=None, patch_px=None,
                     measures: Sequence[str] = ("luminance", "contrast", "frame_diff", "flow_mag"),
                     region_params: Optional[dict] = None, return_regions: bool = False, **params):
    """How well the whole-frame reading of a video holds in its parts.

    One row per measure. ``beta_frame`` is the 1/f slope of the whole frame,
    ``beta_regions_median`` and ``beta_regions_sd`` those of the regions.
    ``r_frame`` is the median correlation of a region's time course with the
    whole frame's. For each asked frequency, ``at_<hz>.frame`` tells whether
    the whole frame holds a peak there, ``.regions`` gives the share of
    regions that do, ``.share_frame`` and ``.share_regions`` give the part of
    the variance that the sine carries (median over regions),
    ``.amplitude_frame`` and ``.amplitude_regions`` give its size, and ``.sync``
    is the agreement of its phase across regions (1 when all regions move
    together, near 0 when their phases are spread, as for a travelling wave).

    Regions are a ``grid`` by default (or ``regions``, ``patch_frac``,
    ``patch_px`` as in ``HNA.modalities.video.regions.region_signals``).
    ``params`` go to ``retrieve``. With ``return_regions`` the per-region
    table comes second.
    """
    import pandas as pd
    from ..modalities.video.regions import region_signals
    if any(a is not None for a in (regions, patch_frac, patch_px)):
        grid = None
    rr = region_signals(str(path), regions=regions, grid=grid, patch_frac=patch_frac, patch_px=patch_px,
                        include_frame=True, measures=tuple(measures), **(region_params or {}))
    j_frame = rr.names.index("frame")
    parts = [j for j in range(len(rr.names)) if j != j_frame]
    rows, detail = [], []
    for m, v in rr.signals.items():
        whole = retrieve(v[:, j_frame], rr.fs, asked=asked, **params)
        each = [retrieve(v[:, j], rr.fs, asked=asked, **params) for j in parts]
        betas = np.array([e["beta"] for e in each], float)
        rs = [np.corrcoef(v[:, j], v[:, j_frame])[0, 1] if v[:, j].std() > 0 else np.nan for j in parts]
        row = dict(measure=m, family=family_of(m), n_regions=len(parts), beta_frame=whole["beta"],
                   beta_regions_median=float(np.nanmedian(betas)), beta_regions_sd=float(np.nanstd(betas)),
                   r_frame=float(np.nanmedian(rs)))
        for i, a in enumerate(whole["asked"]):
            k = f"at_{a['hz']:g}"
            ph = np.array([e["asked"][i]["phase_rad"] for e in each])
            row[f"{k}.frame"] = bool(a["present"])
            row[f"{k}.regions"] = float(np.mean([e["asked"][i]["present"] for e in each]))
            row[f"{k}.share_frame"] = a["share"]
            row[f"{k}.share_regions"] = float(np.median([e["asked"][i]["share"] for e in each]))
            row[f"{k}.amplitude_frame"] = a["amplitude"]
            row[f"{k}.amplitude_regions"] = float(np.median([e["asked"][i]["amplitude"] for e in each]))
            row[f"{k}.sync"] = float(np.abs(np.exp(1j * ph).mean()))
        rows.append(row)
        for j, e in zip(parts, each):
            detail.append(dict(measure=m, region=rr.names[j], **rhythm_keys(e)))
    out = pd.DataFrame(rows)
    return (out, pd.DataFrame(detail)) if return_regions else out
