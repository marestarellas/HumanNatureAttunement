"""Each trial measured against what its stimulus contained.

``tag_table`` gives one row per trial and expected frequency (tag, second
harmonic, sound tag, intermodulation term) with amplitude and signal-to-noise
ratio, as in Gordon et al. (2017): amplitude at the frequency over the mean of
10 neighbouring bins per side. ``trial_table`` gives one row per trial with
the spectral exponent of the EEG and the 8-12 Hz power.

Visual measures use PO7, Oz and PO8, auditory measures Fz and Cz. Both are
arguments.
"""
from __future__ import annotations

import json
from typing import List, Sequence

import numpy as np

from ..core.spectral import band_power, spectral_exponent, tag_snr
from .trials import Session

__all__ = ["VISUAL", "AUDITORY", "expected_lines", "tag_table", "trial_table"]

VISUAL, AUDITORY = ("PO7", "Oz", "PO8"), ("Fz", "Cz")


def _roi(sess: Session, chans: Sequence[str]):
    have = [c for c in chans if c in sess.eeg.channels]
    return sess.eeg.mean(have) if have else None


def expected_lines(trial) -> List[tuple]:
    """``(kind, nominal frequency, region)`` for every line the trial should show."""
    out = []
    for f in trial.freqs_hz:
        out += [("tag", f, "visual"), ("harmonic", 2 * f, "visual")]
    out += [("audio", f, "auditory") for f in trial.audio_hz]
    where = "auditory" if trial.audio_hz else "visual"
    out += [("im", f, where) for f in trial.im_hz]
    return out


def tag_table(sess: Session, skip_s: float = 1.0, visual: Sequence[str] = VISUAL,
              auditory: Sequence[str] = AUDITORY, per_channel: Sequence[str] = ("PO7", "PO8")) -> List[dict]:
    """One row per trial and expected frequency."""
    roi = {"visual": _roi(sess, visual), "auditory": _roi(sess, auditory)}
    chans = [c for c in per_channel if c in sess.eeg.channels]
    fs = sess.eeg.fs
    rows = []
    for tr in sess.trials:
        if (tr.duration_s - skip_s) < 1.0:
            continue
        for kind, f, where in expected_lines(tr):
            f_shown = tr.shown(f)
            if roi[where] is None or f_shown >= fs / 2 - 1:
                continue
            s = tag_snr(tr.epoch(roi[where], skip_s).data, fs, f_shown)
            row = dict(trial=tr.index, label=tr.label, kind=kind, freq_hz=f, roi=where,
                       amplitude_uv=round(s["amplitude"], 3), snr_db=round(s["snr_db"], 1))
            for c in chans:
                row[f"amp_{c}"] = round(tag_snr(tr.epoch(sess.eeg.channel(c), skip_s).data, fs, f_shown)["amplitude"], 3)
            row["cond"] = json.dumps(tr.cond)
            rows.append(row)
    return rows


def trial_table(sess: Session, skip_s: float = 1.0, f_lo: float = 3.0, f_hi: float = 45.0,
                visual: Sequence[str] = VISUAL, auditory: Sequence[str] = AUDITORY) -> List[dict]:
    """One row per trial: spectral exponent at the visual and auditory
    channels (expected lines left out of the fit) and 8-12 Hz power."""
    roi = {"visual": _roi(sess, visual), "auditory": _roi(sess, auditory)}
    fs = sess.eeg.fs
    rows = []
    for tr in sess.trials:
        if (tr.duration_s - skip_s) < 1.0:
            continue
        skip = [tr.shown(f) for _, f, _ in expected_lines(tr)]
        row = dict(trial=tr.index, label=tr.label, part=tr.part, cond=tr.cond,
                   seconds=tr.duration_s - skip_s, answer=tr.answer,
                   n_targets=tr.response.get("n_" + str(tr.cond.get("attend")), tr.response.get("n_targets")))
        for name, sig in roi.items():
            if sig is None:
                row[f"exp_{name}"] = float("nan")
                continue
            x = tr.epoch(sig, skip_s).data
            if x.size < 2.0 * fs:              # shorter than one 2 s spectrum segment
                row[f"exp_{name}"] = float("nan")
                if name == "visual":
                    row["alpha_visual"] = float("nan")
                continue
            x = np.where(np.isfinite(x), x, np.nanmean(x))
            row[f"exp_{name}"] = spectral_exponent(x, fs, f_lo, f_hi, win_s=2.0, exclude_hz=skip)
            if name == "visual":
                row["alpha_visual"] = band_power(x, fs, 8.0, 12.0, win_s=2.0)
        rows.append(row)
    return rows
