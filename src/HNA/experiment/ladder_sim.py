"""A simulated recording of a protocol for ``HNA.experiment.runner``.

``simulate_recording`` writes what ``record_lsl.py`` would write for one
session of a protocol: the EEG and packet-counter streams of the Core-8, the
markers and the frame stream, with the trial order the runner would use. The
EEG is 1/f background with alpha activity, plus

- a sine at every tagged frequency of a trial, of ``amplitude(cond)``
  microvolts at PO7, Oz and PO8 and a fifth of that elsewhere,
- in slow trials, alpha power that rises and falls with the drive by
  ``alpha_mod(cond)``.

It serves to check the ladder analysis against known amplitudes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np

__all__ = ["simulate_recording", "LABELS"]

FS = 250.0
LABELS = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]
VISUAL_GAIN = np.array([0.2, 0.2, 0.2, 0.2, 0.5, 1.0, 1.0, 1.0])


def _pink(n, rng, beta=1.5):
    f = np.fft.rfftfreq(n, 1.0 / FS)
    amp = np.zeros(f.size)
    amp[1:] = np.maximum(f[1:], 0.5) ** (-beta / 2)
    x = np.fft.irfft(amp * np.exp(2j * np.pi * rng.random(f.size)), n)
    return x / x.std()


def simulate_recording(proto: dict, out, amplitude: Callable[[dict], float] = lambda c: 1.0,
                       alpha_mod: Callable[[dict], float] = lambda c: 0.0, noise_uv: float = 8.0,
                       seed: int = 0, max_s: Optional[float] = None) -> dict:
    rng = np.random.default_rng(seed)
    R = float(proto["refresh_hz"])
    trials = [(bi, r) for bi, b in enumerate(proto["blocks"]) for r in range(int(b.get("repeats", 1)))]
    if proto.get("shuffle"):
        order = np.random.default_rng(proto.get("seed", 0)).permutation(len(trials))
        trials = [trials[i] for i in order]
    markers, frames, spans = [], [], []
    t = 4.0
    send = lambda tt, ev, **kw: markers.append((tt, json.dumps(dict(ev=ev, **kw))))
    send(t, "session_start", protocol=proto.get("name"), refresh_hz=R, measured_refresh_hz=R, simulated=True)
    for ti, (bi, rep) in enumerate(trials):
        b = proto["blocks"][bi]
        t += proto.get("iti_s", 2.5)
        dur = min(b["duration_s"], max_s) if max_s else b["duration_s"]
        n = int(round(dur * R))
        cond = b.get("cond", {})
        cond = cond[rep % len(cond)] if isinstance(cond, list) else cond
        tags = b.get("tags", {})
        send(t, "trial_start", trial=ti, block=bi, rep=rep, label=b["label"], kind=b["paradigm"]["kind"],
             freqs_hz=tags.get("freqs_hz", []), phases_rad=tags.get("phases_rad", []), refresh_hz=R, n_frames=n,
             im_hz=[], audio_hz=[], audio=False, cond=cond)
        ft = t + np.arange(n) / R
        frames += [(ft[k], ti, k, 0.0) for k in range(n)]
        send(ft[-1], "trial_end", trial=ti, frames_shown=n)
        spans.append((t, dur, tags.get("freqs_hz", []), tags.get("phases_rad", []), cond))
        t = ft[-1] + 1.0 / R
    send(t + 0.5, "session_end", aborted=False)
    T = t + 2.0
    N = int(T * FS) // 4 * 4
    te = np.arange(N) / FS
    from scipy.signal import butter, sosfiltfilt
    alpha_sos = butter(2, [8.5, 11.5], "bandpass", fs=FS, output="sos")
    x = np.empty((N, 8))
    gain_alpha = np.ones(N)
    for t0, dur, freqs, phases, cond in spans:
        m = alpha_mod(cond)
        if m:
            sel = (te >= t0) & (te < t0 + dur)
            gain_alpha[sel] = 1.0 + m * np.cos(2 * np.pi * cond["freq_hz"] * (te[sel] - t0))
    for c in range(8):
        al = sosfiltfilt(alpha_sos, rng.normal(size=N))
        x[:, c] = noise_uv * _pink(N, rng) + (1.0 + 3.0 * VISUAL_GAIN[c]) * gain_alpha * al / al.std()
    for t0, dur, freqs, phases, cond in spans:
        sel = (te >= t0 + 0.03) & (te < t0 + 0.03 + dur)
        tt = te[sel] - t0 - 0.03
        a = amplitude(cond)
        for f, ph in zip(freqs, phases or [0.0] * len(freqs)):
            x[sel] += np.outer(a * np.sin(2 * np.pi * f * tt + ph), VISUAL_GAIN)
    n_p = N // 4
    arrive = (np.arange(n_p) * 4 + 3) / FS + 0.009 + rng.exponential(0.003, n_p)
    eeg_t = np.repeat(arrive, 4) - np.tile((3 - np.arange(4)) / FS, n_p)
    counter = (int(rng.integers(0, 1 << 20)) + np.arange(n_p)) & 0xFFFFFF
    meta = {
        "Unicorn_SIM": dict(key="Unicorn_SIM", type="EEG", srate=FS, labels=LABELS, time_correction=0.0),
        "Unicorn_SIM_AUX": dict(key="Unicorn_SIM_AUX", type="Misc", srate=FS / 4,
                                labels=["packet_counter", "status"], time_correction=0.0),
        "HNA_markers": dict(key="HNA_markers", type="Markers", srate=0.0, labels=[], time_correction=0.0),
        "HNA_frames": dict(key="HNA_frames", type="Frames", srate=0.0, labels=["trial", "frame", "patch"],
                           time_correction=0.0),
    }
    markers.sort(key=lambda m: m[0])
    F = np.array(frames, float)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, __streams__=json.dumps(meta), __saved_lsl__=T,
                        Unicorn_SIM__data=x.astype(np.float32), Unicorn_SIM__t=eeg_t,
                        Unicorn_SIM_AUX__data=np.c_[counter, np.full(n_p, 255.0)], Unicorn_SIM_AUX__t=arrive,
                        HNA_markers__data=np.array([m[1] for m in markers], dtype=object),
                        HNA_markers__t=np.array([m[0] for m in markers]),
                        HNA_frames__data=F[:, 1:4], HNA_frames__t=F[:, 0])
    return dict(path=str(out), n_trials=len(trials), minutes=T / 60)
