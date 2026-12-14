"""Analysis of the frequency ladder (``HNA.experiment.ladder``).

``fast_table``    one row per fast trial and expected line (tag, second
                  harmonic): amplitude and signal-to-noise ratio at PO7, Oz and
                  PO8, as ``analysis.tag_table`` gives them
``fast_summary``  mean SNR per form (light or motion, controlled or scene) and
                  frequency, and the scene against its controlled form
``slow_table``    one row per slow trial and region: the EEG at the drive
                  frequency, and how much the theta, alpha and beta power
                  rises and falls with the drive (envelope modulation and
                  its phase relative to the stimulus)

The SNR is the amplitude at the frequency over the mean of 10 neighbouring
bins per side (Gordon et al. 2017). A fast trial of 12 s without its first
second resolves 0.09 Hz, a slow trial of 60 s 0.017 Hz.
"""
from __future__ import annotations

import json
from typing import Dict, Sequence

import numpy as np

from ..core.spectral import tag_snr
from .analysis import AUDITORY, VISUAL, tag_table
from .trials import Session

__all__ = ["BANDS", "fast_table", "fast_summary", "slow_table", "slow_summary"]

BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 12.0), "beta": (13.0, 30.0)}


def _cond(tr_or_row):
    c = tr_or_row.cond if hasattr(tr_or_row, "cond") else tr_or_row["cond"]
    return json.loads(c) if isinstance(c, str) else (c or {})


def fast_table(sess: Session, skip_s: float = 1.0):
    """Rows of ``tag_table`` for the fast trials, with the form of each trial as columns."""
    import pandas as pd
    rows = []
    for r in tag_table(sess, skip_s=skip_s):
        c = _cond(r)
        if c.get("tier") != "fast" or r["roi"] != "visual":
            continue
        rows.append(dict(trial=r["trial"], prop=c["prop"], source=c["source"], scene=c.get("scene"),
                         freq_hz=c["freq_hz"], line=r["kind"], line_hz=r["freq_hz"],
                         amplitude_uv=r["amplitude_uv"], snr_db=r["snr_db"]))
    return pd.DataFrame(rows)


def fast_summary(df):
    """Mean SNR in dB per form and frequency, at the tag and at its second harmonic.

    ``scene_minus_control`` is the scene SNR minus the controlled SNR of the
    same property and frequency.
    """
    import pandas as pd
    if df.empty:
        return df
    g = df.groupby(["prop", "source", "freq_hz", "line"])["snr_db"].agg(["mean", "std", "count"]).reset_index()
    tag = g[g["line"] == "tag"].pivot_table(index=["prop", "freq_hz"], columns="source", values="mean")
    out = tag.reset_index()
    for prop, ctrl in (("light", "disk"), ("motion", "texture")):
        sel = out["prop"] == prop
        if ctrl in out and "scene" in out:
            out.loc[sel, "scene_minus_control"] = out.loc[sel, "scene"] - out.loc[sel, ctrl]
    harm = g[g["line"] == "harmonic"].pivot_table(index=["prop", "freq_hz"], columns="source", values="mean")
    harm.columns = [f"{c}_2f" for c in harm.columns]
    return out.merge(harm.reset_index(), on=["prop", "freq_hz"], how="left")


def _envelope(x, fs, band):
    from scipy.signal import butter, hilbert, sosfiltfilt
    sos = butter(4, band, "bandpass", fs=fs, output="sos")
    return np.abs(hilbert(sosfiltfilt(sos, x)))


def _at(x, fs, f):
    """Complex amplitude of ``x`` at ``f`` over a whole number of cycles, relative to a cosine at t = 0."""
    n = int(round(int(np.floor(x.size / fs * f)) * fs / f))
    t = np.arange(n) / fs
    return 2.0 * np.mean((x[:n] - x[:n].mean()) * np.exp(-2j * np.pi * f * t))


def slow_table(sess: Session, skip_s: float = 2.0, regions: Dict[str, Sequence[str]] = None):
    """One row per slow trial and region.

    ``eeg_snr_db`` is the SNR of the EEG itself at the drive frequency. For each
    band, ``<band>_snr_db`` is the SNR of the band's power envelope at the drive
    frequency, ``<band>_mod`` the amplitude of that rhythm over the mean
    envelope, and ``<band>_lag_deg`` its phase behind the stimulus (0 when the
    band power is highest at the brightest or fastest moment).
    """
    import pandas as pd
    regions = regions or {"occipital": VISUAL, "central": AUDITORY}
    fs = sess.eeg.fs
    rows = []
    for tr in sess.trials:
        c = tr.cond or {}
        if c.get("tier") != "slow":
            continue
        f = float(c["freq_hz"])
        for name, chans in regions.items():
            have = [ch for ch in chans if ch in sess.eeg.channels]
            if not have:
                continue
            sig = tr.epoch(sess.eeg.mean(have), 0.0).data
            sig = np.where(np.isfinite(sig), sig, np.nanmean(sig))
            i0 = int(round(skip_s * fs))
            row = dict(trial=tr.index, region=name, prop=c["prop"], source=c["source"], scene=c.get("scene"),
                       freq_hz=f, paced=c.get("paced", False), seconds=sig.size / fs - skip_s)
            from scipy.signal import detrend
            row["eeg_snr_db"] = tag_snr(detrend(sig[i0:]), fs, f)["snr_db"]   # electrode drift is a ramp, not a mean
            for band, lim in BANDS.items():
                env = _envelope(sig, fs, lim)[i0:]
                z = _at(env, fs, f) * np.exp(-2j * np.pi * f * skip_s)      # phase relative to trial onset
                row[f"{band}_snr_db"] = tag_snr(env, fs, f)["snr_db"]
                row[f"{band}_mod"] = float(np.abs(z) / env.mean())
                row[f"{band}_lag_deg"] = float(-np.degrees(np.angle(z)) % 360)
            rows.append(row)
    return pd.DataFrame(rows)


def slow_summary(df):
    """Mean of the slow measures per form and frequency (occipital region)."""
    if df.empty:
        return df
    cols = ["eeg_snr_db"] + [f"{b}_snr_db" for b in BANDS] + [f"{b}_mod" for b in BANDS]
    occ = df[df["region"] == "occipital"]
    return occ.groupby(["prop", "source", "freq_hz"])[cols].mean().reset_index()
