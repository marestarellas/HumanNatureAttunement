"""A simulated recording of the spectral-exponent tracking task.

``simulate_recording`` writes the ``.npz`` file that
``scripts/acquisition/record_lsl.py`` would write for one session: the EEG
and packet-counter streams of the Core-8, the markers and the frame stream.
The simulated participant answers through ``onef.SimObserver`` and the same
staircase as the runner. The simulated EEG holds a 1/f background per
channel, flatter over the region of the attended modality by ``attention``,
alpha activity that is strongest at the back, and a link to the stimulus at
PO7, Oz and PO8 for light and at Fz and Cz for sound. ``model`` sets that link.

``exponent``  the exponent of the background follows the stimulus exponent
              with ``slope`` (EEG exponent per unit of stimulus exponent, at
              the channel with weight 1). The claim of Waschke et al. (2021)
              with a known size, for checking what the analysis recovers.
``broad``     the stimulus series passes a response function of about 20 ms
              and adds to the background (``tracking_uv``). Flat stimuli add
              power up to 20 Hz, so the EEG exponent rises with the stimulus
              exponent.
``band``      the same with a response function like those measured for
              light and sound, which passes mainly 4 to 12 Hz. Flat stimuli
              add more power there, so the EEG exponent falls as the stimulus
              exponent rises.
``none``      no link.

The file serves to check the analysis against a known answer and to rehearse
the reporting scripts before a headset is on a head.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import onef
from .onef_runner import score_trial

__all__ = ["simulate_recording", "LABELS"]

FS = 250.0
LABELS = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]
GAIN_V = np.array([0.05, 0.1, 0.1, 0.1, 0.5, 1.0, 1.2, 1.0])       # response to light per channel
GAIN_A = np.array([1.0, 0.6, 1.2, 0.6, 0.4, 0.05, 0.05, 0.05])     # response to sound per channel
ALPHA = np.array([1.0, 1.2, 1.2, 1.2, 2.5, 4.0, 4.5, 4.0])         # microvolts


def _noise(n, beta, rng):
    f = np.fft.rfftfreq(n, 1.0 / FS)
    amp = np.zeros(f.size)
    amp[1:] = np.maximum(f[1:], 0.5) ** (-beta / 2.0)
    x = np.fft.irfft(amp * np.exp(2j * np.pi * rng.random(f.size)), n)
    return x / x.std()


def _kernel(kind: str = "broad", peak_s: float = 0.10):
    """Response function with unit energy.

    ``broad`` is one lobe of about 20 ms, which passes the stimulus spectrum
    up to about 20 Hz. ``band`` has a positive lobe at ``peak_s`` and a
    negative one 70 ms later, as measured response functions to light and
    sound, and passes mainly 4 to 12 Hz.
    """
    t = np.arange(0, 0.45, 1.0 / FS)

    def lobe(p):
        return (t / p) ** 3 * np.exp(3 * (1 - t / p))
    h = lobe(0.008) if kind == "broad" else lobe(peak_s) - 0.7 * lobe(peak_s + 0.07)
    return h / np.sqrt(np.sum(h ** 2))


def simulate_recording(proto: dict, bank: dict, out, model: str = "exponent", slope: float = 0.05,
                       tracking_uv: float = 4.0, attention: float = 0.15, noise_uv: float = 8.0, seed: int = 0,
                       delay_s: float = 0.03, max_trials: int = None, blocks=None) -> dict:
    """Write a simulated recording of ``proto`` to ``out`` and return what it holds.

    ``model``, ``slope`` and ``tracking_uv`` set the link between stimulus and
    EEG (see the module text). ``tracking_uv`` is the size of the response in
    microvolts for a white stimulus of unit variance. ``attention`` is the
    drop of the background exponent over the region of the attended modality,
    and ``delay_s`` the delay from flip to the start of the response.
    """
    if model not in ("exponent", "broad", "band", "none"):
        raise ValueError(f"unknown model {model!r}")
    rng = np.random.default_rng(seed)
    R = float(proto["refresh_hz"])
    tm, sc = proto["timing"], proto["staircase"]
    hold = int(round(R / onef.FPS_V))
    obs = onef.SimObserver(seed=seed + 1)
    stairs = {}
    markers, frames, resp = [], [], []            # (t, json), (t, trial, k, patch), per-trial response pieces
    t = 5.0
    send = lambda tt, ev, **kw: markers.append((tt, json.dumps(dict(ev=ev, **kw))))
    send(t, "session_start", protocol="onef", participant=proto.get("participant"), refresh_hz=R,
         measured_refresh_hz=R, simulated=True)
    ti = 0
    chosen = [b for b in proto["blocks"] if blocks is None or b["index"] in blocks]
    spans = []                                    # (t0, t1, attend) of every block, for the background
    for b in chosen:
        t += 3.0
        send(t, "block_start", block=b["index"], kind=b["kind"], attend=b["attend"])
        t_block = t
        got = []
        for tr in b["trials"][:max_trials]:
            mod = tr["target"]["modality"]
            key = (mod, "scene" if tr["cond_v"] != "disk" else "noise")
            st = stairs.setdefault(key, onef.Staircase(sc["start"], sc["step_db"], sc["target"], sc["lo"], sc["hi"]))
            depth = st.depth
            t0 = t + tr["iti_s"] + tm["cue_to_onset_s"]
            send(t0 - tm["cue_to_onset_s"] - tm["rest_s"], "rest", trial=ti, duration_s=tm["rest_s"])
            send(t0 - tm["cue_to_onset_s"], "cue", trial=ti)
            n = onef.trial_frames(tr) * hold
            send(t0, "trial_start", trial=ti, block=tr["block"], label=f"onef_{tr['cond_v']}", part="onef",
                 kind="onef", freqs_hz=[], phases_rad=[], refresh_hz=R, n_frames=n, audio=True,
                 cond=dict(tr, depth=round(depth, 4), practice=False))
            ft = t0 + np.arange(n) / R
            frames += [(ft[k], ti, k, 0.0) for k in range(n)]
            send(t0 + tr["target"]["onset_s"], "target", trial=ti, modality=mod, depth=round(depth, 4),
                 freq_hz=tr["target"]["freq_hz"])
            send(ft[-1], "trial_end", trial=ti, frames_shown=n)
            press = obs.respond(mod, depth, tr["target"]["onset_s"])
            presses = [press] if press is not None else []
            for p in presses:
                send(t0 + p, "key", trial=ti, key="space", simulated=True)
            r = score_trial(presses, tr["target"]["onset_s"], tm["response_window_s"])
            st.update(r["correct"])
            got.append(r["correct"])
            t_resp = t0 + max(tr["dur_s"], tr["target"]["onset_s"] + tm["response_window_s"][1])
            send(t_resp, "response", trial=ti, answer="1" if r["hit"] else "0", depth=round(depth, 4), **r)
            resp.append((t0, tr, depth))
            t = t_resp
            ti += 1
        send(t, "block_end", block=b["index"], percent_correct=round(100.0 * float(np.mean(got)), 1), n=len(got))
        spans.append((t_block, t, b["attend"]))
        t += 5.0
    send(t, "session_end", aborted=False)
    T_end = t + 2.0

    # EEG on the device timeline
    from scipy.signal import butter, sosfiltfilt
    N = int(T_end * FS) // 4 * 4
    te = np.arange(N) / FS
    x = np.empty((N, 8))
    att = np.zeros(N)                             # +1 attend light, -1 attend sound, 0 between blocks
    for a, b_, mod in spans:
        att[(te >= a) & (te < b_)] = 1.0 if mod == "visual" else -1.0
    for c in range(8):
        steep, flat = _noise(N, 1.9, rng), _noise(N, 1.1, rng)
        region = GAIN_V[c] - GAIN_A[c]            # above 0 at the back, below 0 at the front
        w = 0.5 + attention * att * np.sign(region) * min(abs(region), 1.0)
        x[:, c] = noise_uv * (np.sqrt(1 - w) * steep + np.sqrt(w) * flat)
    bg = x.copy()
    for c in range(8):
        region = GAIN_V[c] - GAIN_A[c]
        al = sosfiltfilt(butter(2, [8.5, 11.5], "bandpass", fs=FS, output="sos"), rng.normal(size=N))
        x[:, c] += ALPHA[c] * al / al.std() * (1.0 - 0.25 * att * np.sign(region))
    if model in ("broad", "band"):
        h_v, h_a = _kernel(model, 0.10), _kernel(model, 0.09)
    for t0, tr, depth in resp:
        i0 = int(round((t0 + delay_s) * FS))
        n = min(int(round(tr["dur_s"] * FS)), N - i0)
        if model == "exponent":                   # background of the trial redrawn with a shifted exponent
            ramp = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.1 * FS))
            for c in range(8):
                d = slope * (GAIN_V[c] * (tr["exp_v"] - 1.5) + GAIN_A[c] * (tr["exp_a"] - 1.5))
                region = GAIN_V[c] - GAIN_A[c]
                a_ = 1.0 if tr["attend"] == "visual" else -1.0
                base = 1.5 - 0.8 * attention * a_ * np.sign(region) * min(abs(region), 1.0)
                new = noise_uv * _noise(n, base + d, rng)
                x[i0:i0 + n, c] += ramp * (new - bg[i0:i0 + n, c])
            continue
        if model == "none":
            continue
        mod = tr["target"]["modality"]
        v = onef.trial_measure(bank, tr, depth if mod == "visual" else None)
        if tr["cond_v"] == "disk":
            sv = (v - 0.75) / 0.25
        elif tr["cond_v"] == "scene_light":
            sv = (v / onef.clip_reference(bank, onef.clip_name(tr)) - 0.75) / 0.25
        else:
            ref = float(np.mean(bank[f"clip_{onef.clip_name(tr)}_frame_change"]))
            sv = (v / ref - 1.0) / 0.1
        m = onef.trial_modulator_a(bank, tr, depth if mod == "auditory" else None)
        sa = (m - 0.55) / 0.45
        tt = np.arange(n) / FS
        dv = sv[np.minimum((tt * onef.FPS_V).astype(int), sv.size - 1)]          # the display holds each value
        da = np.interp(tt, np.arange(sa.size) / onef.FS_MOD_A, sa)
        for drive, h, gain, own in ((dv, h_v, GAIN_V, "visual"), (da, h_a, GAIN_A, "auditory")):
            y = np.convolve(drive, h)[:n + h.size - 1]
            k = 1.25 if tr["attend"] == own else 1.0
            seg = slice(i0, min(i0 + y.size, N))
            x[seg] += tracking_uv * k * np.outer(y[:seg.stop - seg.start], gain)

    # packets of four samples, stamped on arrival, with the counter stream
    n_p = N // 4
    arrive = (np.arange(n_p) * 4 + 3) / FS + 0.009 + rng.exponential(0.004, n_p) * (rng.random(n_p) > 0.3)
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
    np.savez_compressed(
        out, __streams__=json.dumps(meta), __saved_lsl__=T_end,
        Unicorn_SIM__data=x.astype(np.float32), Unicorn_SIM__t=eeg_t,
        Unicorn_SIM_AUX__data=np.c_[counter, np.full(n_p, 255.0)], Unicorn_SIM_AUX__t=arrive,
        HNA_markers__data=np.array([m[1] for m in markers], dtype=object),
        HNA_markers__t=np.array([m[0] for m in markers]),
        HNA_frames__data=F[:, 1:4], HNA_frames__t=F[:, 0])
    return dict(path=str(out), n_trials=ti, minutes=T_end / 60.0, model=model, slope=slope,
                tracking_uv=tracking_uv, attention=attention,
                depths={f"{m}_{k}": s.depth for (m, k), s in stairs.items()})
