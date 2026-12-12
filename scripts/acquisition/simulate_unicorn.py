#!/usr/bin/env python3
"""Simulated Unicorn BCI Core-8 on LSL, with a steady-state response to the session markers.

It publishes the two streams of ``gteclsl stream --aux`` in the same form:
an ``EEG`` stream (8 channels, 250 Hz, float32, packets of 4 samples stamped
on arrival) and a ``Misc`` stream with the packet counter. Packets leave in
bursts, as over Bluetooth Low Energy, and the device clock runs off the
nominal rate by ``--ppm``.

The simulated brain answers every trial with a sine at each tagged frequency.
It follows the stimulus frames on ``HNA_frames``, ``--latency-ms`` after the
light, and the light follows the flip by ``--display-ms``. One channel can carry a photodiode that
follows the patch state on ``HNA_frames``. The true delays are printed, so
``check_sync.py`` can be scored against them.

    "C:\\Program Files\\PsychoPy\\python.exe" simulate_unicorn.py --photodiode-channel 0

With ``--onef-bank <stimuli/bank.npz>`` it also answers the trials of the
spectral-exponent tracking task (``HNA.experiment.onef``): the light series of
each trial reaches PO7, Oz and PO8 and the sound series Fz and Cz through the
``band`` response function of ``HNA.experiment.onef_sim``. With that response
the EEG exponent falls as the stimulus exponent rises, so a rehearsal has a
known result to find.

Needs numpy and pylsl.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from pylsl import StreamInfo, StreamInlet, StreamOutlet, local_clock, resolve_byprop

FS = 250.0
N_PER = 4
LABELS = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]
GAIN = np.array([0.2, 0.3, 0.4, 0.3, 0.8, 1.5, 2.0, 1.5])     # response amplitude per channel, microvolts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="Unicorn_SIM")
    ap.add_argument("--latency-ms", type=float, default=120.0, help="response delay after the light")
    ap.add_argument("--display-ms", type=float, default=14.0, help="delay from flip to light")
    ap.add_argument("--radio-min-ms", type=float, default=9.0, help="fastest packet transfer")
    ap.add_argument("--interval-ms", type=float, default=30.0, help="connection interval (burst spacing)")
    ap.add_argument("--ppm", type=float, default=80.0, help="device clock error, parts per million")
    ap.add_argument("--noise-uv", type=float, default=8.0)
    ap.add_argument("--drop-prob", type=float, default=0.0, help="probability that a packet is lost")
    ap.add_argument("--photodiode-channel", type=int, default=None, help="channel index that carries the patch")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0: run on)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--onef-bank", default=None, help="stimulus bank of the spectral-exponent task")
    ap.add_argument("--onef-uv", type=float, default=4.0, help="size of the response to the task stimuli")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    onef_resp = []                 # (start time, samples x 8) of the responses to task trials
    if args.onef_bank:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from HNA.experiment import onef, onef_sim
        bank = onef.load_bank(args.onef_bank)
        h_v, h_a = onef_sim._kernel("band", 0.10), onef_sim._kernel("band", 0.09)

        def onef_response(ev, t_flip):
            tr = ev["cond"]
            depth, mod = tr.get("depth"), tr["target"]["modality"]
            v = onef.trial_measure(bank, tr, depth if mod == "visual" else None)
            if tr["cond_v"] == "disk":
                sv = (v - 0.75) / 0.25
            elif tr["cond_v"] == "scene_light":
                sv = (v / onef.clip_reference(bank, onef.clip_name(tr)) - 0.75) / 0.25
            else:
                sv = (v / float(np.mean(bank[f"clip_{onef.clip_name(tr)}_frame_change"])) - 1.0) / 0.1
            m = onef.trial_modulator_a(bank, tr, depth if mod == "auditory" else None)
            n = int(round(tr["dur_s"] * FS))
            tt = np.arange(n) / FS
            dv = sv[np.minimum((tt * onef.FPS_V).astype(int), sv.size - 1)]
            da = np.interp(tt, np.arange(m.size) / onef.FS_MOD_A, (m - 0.55) / 0.45)
            y = (np.outer(np.convolve(dv, h_v), onef_sim.GAIN_V) + np.outer(np.convolve(da, h_a), onef_sim.GAIN_A))
            onef_resp.append((t_flip + D + 0.03, args.onef_uv * y))
            del onef_resp[:-4]

    info = StreamInfo(args.name, "EEG", 8, FS, "float32", "sim_unicorn")
    chans = info.desc().append_child("channels")
    for lab in LABELS:
        ch = chans.append_child("channel")
        ch.append_child_value("label", lab)
        ch.append_child_value("unit", "microvolts")
        ch.append_child_value("type", "EEG")
    eeg = StreamOutlet(info, chunk_size=N_PER, max_buffered=360)
    ainfo = StreamInfo(args.name + "_AUX", "Misc", 2, FS / N_PER, "float32", "sim_unicorn_aux")
    ac = ainfo.desc().append_child("channels")
    for lab in ("packet_counter", "status"):
        ac.append_child("channel").append_child_value("label", lab)
    aux = StreamOutlet(ainfo)

    D, L = args.display_ms / 1e3, args.latency_ms / 1e3
    dt = (1.0 / FS) / (1.0 + args.ppm * 1e-6)                 # true sample period
    print(json.dumps(dict(truth=dict(latency_ms=args.latency_ms, display_ms=args.display_ms,
                                     radio_min_ms=args.radio_min_ms, ppm=args.ppm,
                                     true_srate_hz=1.0 / dt))), flush=True)

    inlets = {}
    trials = {}                    # trial -> dict(freqs, phases, refresh, ft, fk)
    flips_t, flips_s = [0.0], [0.0]
    last_resolve = 0.0
    T0 = local_clock()
    n_made = 0                     # samples generated
    counter = int(rng.integers(0, 1 << 20))
    pink = np.zeros(8)
    t_stop = time.time() + args.duration if args.duration else None

    def poll():
        nonlocal last_resolve
        now = time.time()
        if len(inlets) < 2 and now - last_resolve > 1.0:
            last_resolve = now
            for nm in ("HNA_markers", "HNA_frames"):
                if nm not in inlets:
                    found = resolve_byprop("name", nm, 1, 0.1)
                    if found:
                        inlets[nm] = StreamInlet(found[0], max_buflen=60)
                        inlets[nm].open_stream(timeout=2.0)
        if "HNA_markers" in inlets:
            s, ts = inlets["HNA_markers"].pull_chunk(timeout=0.0)
            for (m,), t in zip(s, ts):
                try:
                    ev = json.loads(m)
                except ValueError:
                    continue
                if ev.get("ev") == "trial_start" and ev.get("part") == "onef" and args.onef_bank:
                    onef_response(ev, t)
                if ev.get("ev") == "trial_start":
                    extra = list(ev.get("audio_hz", [])) + list(ev.get("im_hz", []))
                    trials.setdefault(ev["trial"], dict(ft=[], fk=[])).update(
                        freqs=list(ev["freqs_hz"]) + extra, refresh=ev["refresh_hz"],
                        phases=list(ev["phases_rad"]) + [0.0] * len(extra),
                        gains=[1.0] * len(ev["freqs_hz"]) + [0.6] * len(ev.get("audio_hz", []))
                        + [0.35] * len(ev.get("im_hz", [])))
                elif ev.get("ev") == "trial_end":
                    flips_t.append(t)
                    flips_s.append(0.0)
                elif ev.get("ev") == "session_end":
                    for k in list(inlets):
                        inlets.pop(k)
        if "HNA_frames" in inlets:
            s, ts = inlets["HNA_frames"].pull_chunk(timeout=0.0)
            for row, t in zip(s, ts):
                flips_t.append(t)
                flips_s.append(row[2])
                tr = trials.setdefault(int(row[0]), dict(ft=[], fk=[]))
                tr["ft"].append(t)
                tr["fk"].append(row[1])

    def make(n0, n1):
        """Samples n0..n1-1, acquired at T0 + n * dt."""
        nonlocal pink
        t = T0 + np.arange(n0, n1) * dt
        x = np.empty((n1 - n0, 8))
        for i in range(n1 - n0):
            pink = 0.97 * pink + rng.normal(0, args.noise_uv * 0.25, 8)
            x[i] = pink + rng.normal(0, args.noise_uv * 0.3, 8)
        for key in sorted(trials)[-3:]:
            tr = trials[key]
            if len(tr["ft"]) < 3 or "freqs" not in tr:
                continue
            ft, fk = np.asarray(tr["ft"]), np.asarray(tr["fk"])
            period = np.median(np.diff(ft))
            tau = t - D - L
            i = np.searchsorted(ft, tau, side="right") - 1
            on = (i >= 0) & (tau < ft[-1] + period)
            if on.any():
                ii = i[on]
                nxt = np.where(ii + 1 < ft.size, ft[np.minimum(ii + 1, ft.size - 1)], ft[ii] + period)
                frac = np.clip((tau[on] - ft[ii]) / np.minimum(nxt - ft[ii], 1.5 * period), 0.0, 1.0)
                ts = (fk[ii] + frac) / tr["refresh"]
                for f, ph, g in zip(tr["freqs"], tr["phases"], tr["gains"]):
                    x[on] += np.outer(g * np.sin(2 * np.pi * f * ts + ph), GAIN)
        for t_r, y in onef_resp:
            i = np.round((t - t_r) * FS).astype(int)
            ok = (i >= 0) & (i < y.shape[0])
            if ok.any():
                x[ok] += y[i[ok]]
        if args.photodiode_channel is not None:
            order = np.argsort(flips_t, kind="stable")
            ft, fs_ = np.asarray(flips_t)[order], np.asarray(flips_s)[order]
            i = np.clip(np.searchsorted(ft, t - D, side="right") - 1, 0, ft.size - 1)
            x[:, args.photodiode_channel] = 20000.0 * fs_[i] + rng.normal(0, 30.0, t.size)
        return x

    print(f"Streaming {args.name} and {args.name}_AUX. Ctrl-C to stop.", flush=True)
    try:
        while t_stop is None or time.time() < t_stop:
            time.sleep(max(0.002, args.interval_ms / 1e3 * (0.7 + 0.6 * rng.random())))
            poll()
            ready = int(np.floor((local_clock() - args.radio_min_ms / 1e3 - T0) / dt)) + 1
            ready -= ready % N_PER
            if ready <= n_made:
                continue
            x = make(n_made, ready)
            for p in range(0, ready - n_made, N_PER):
                counter = (counter + 1) & 0xFFFFFF
                if rng.random() < args.drop_prob:
                    continue
                eeg.push_chunk(x[p:p + N_PER].astype(np.float32).tolist(), local_clock())
                aux.push_sample([float(counter), 255.0])
            n_made = ready
    except KeyboardInterrupt:
        pass
    print("stopped", flush=True)


if __name__ == "__main__":
    main()
