#!/usr/bin/env python3
"""Timing report and tagged responses of one recorded tagging session.

    python check_sync.py recording.npz                      # or recording.xdf from LabRecorder
    python check_sync.py recording.npz --photodiode-channel Fz

It rebuilds the EEG times from the packet counter, reads the flip log from the
``HNA_frames`` stream, and reports for every trial the dropped frames, the
amplitude, signal-to-noise ratio and phase lag at each tagged frequency. With
a photodiode channel it reports the delay from flip to recorded light. It
writes ``<recording>.sync.json``, ``<recording>.trials.csv`` and
``<recording>.sync.png`` next to the recording.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from HNA.acquisition import sync


def circ_sd_ms(lags_s, f):
    z = np.exp(2j * np.pi * f * np.asarray(lags_s))
    R = min(abs(z.mean()), 1.0)
    return float(1e3 * np.sqrt(-2 * np.log(max(R, 1e-12))) / (2 * np.pi * f)), float(np.angle(z.mean()) % (2 * np.pi) / (2 * np.pi * f))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--channels", default="PO7,Oz,PO8", help="channels averaged for the tagged response")
    ap.add_argument("--photodiode-channel", default=None, help="label or index of the photodiode channel")
    ap.add_argument("--skip-s", type=float, default=1.0, help="seconds dropped at trial start (onset response)")
    ap.add_argument("--min-snr", type=float, default=6.0, help="SNR a trial needs to enter the phase summary")
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()

    rec = sync.load_recording(a.recording)
    eeg_name = sync.find_stream(rec, "EEG")
    if eeg_name is None:
        raise SystemExit("no EEG stream in the recording")
    aux_name = sync.find_stream(rec, "Misc", "_AUX")
    eeg = sync.rebuild_eeg(rec[eeg_name], rec.get(aux_name) if aux_name else None)
    ck = eeg["clock"]
    labels = eeg["labels"] or [f"EEG {i + 1}" for i in range(eeg["data"].shape[1])]
    dur = eeg["t"][-1] - eeg["t"][0]
    print(f"EEG  {eeg_name}: {eeg['data'].shape[0]} samples, {dur:.1f} s, counter stream "
          f"{'present' if aux_name else 'absent'}")
    print(f"  device rate {ck['srate_hz']:.4f} Hz ({ck['ppm']:+.0f} ppm), lost samples {eeg['lost_samples']}")
    print(f"  packet delay above the fastest path: median {ck['delay_median_ms']:.1f} ms, "
          f"95% {ck['delay_p95_ms']:.1f} ms, max {ck['delay_max_ms']:.1f} ms")
    print(f"  spread of the fastest packets around the clock line: {ck['floor_sd_ms']:.2f} ms SD "
          f"({ck['n_blocks']} blocks)")

    mk = rec.get("HNA_markers")
    fr = rec.get("HNA_frames")
    if mk is None or fr is None:
        raise SystemExit("the recording has no HNA_markers / HNA_frames streams")
    events = []
    for m, t in zip(mk["data"], mk["t"]):
        try:
            events.append((json.loads(m), t))
        except (ValueError, TypeError):
            pass
    starts = {e["trial"]: (e, t) for e, t in events if e.get("ev") == "trial_start"}
    F = np.asarray(fr["data"], float)
    Ft = np.asarray(fr["t"], float)

    pick = [labels.index(c) for c in a.channels.split(",") if c in labels]
    pd_idx = None
    if a.photodiode_channel is not None:
        pd_idx = int(a.photodiode_channel) if a.photodiode_channel.isdigit() else labels.index(a.photodiode_channel)
        pick = [i for i in pick if i != pd_idx]
    if not pick:
        pick = [i for i in range(len(labels)) if i != pd_idx]
    x_all = eeg["data"][:, pick].mean(axis=1)
    t = eeg["t"]
    fs = eeg["srate"]

    rows, pd_lags = [], []
    for ti, (ev, t0) in sorted(starts.items()):
        sel = F[:, 0] == ti
        ft, fk, fp = Ft[sel], F[sel, 1], F[sel, 2]
        if ft.size < 20:
            continue
        R = ev["refresh_hz"]
        rep = sync.frame_report(ft, R)
        w = (t >= ft[0] + a.skip_s) & (t <= ft[-1])
        ts = sync.stimulus_time(ft, fk, R, t[w])
        # frames per second actually shown, over the frames the protocol assumed
        rate = (fk[-1] - fk[0]) / (ft[-1] - ft[0]) / R
        base = dict(trial=ti, label=ev["label"], kind=ev["kind"], frames=rep["n_frames"], dropped=rep["dropped"],
                    refresh_hz=round(rep["refresh_hz"], 4), flip_sd_ms=round(rep["interval_sd_ms"], 3),
                    marker_minus_frame_ms=round(1e3 * (t0 - ft[0]), 3))
        if pd_idx is not None:
            period = np.median(np.diff(ft))
            lag = sync.photodiode_lag(eeg["data"][:, pd_idx], t, np.r_[ft, ft[-1] + period], np.r_[fp, 0.0])
            pd_lags.append(lag["lag_s"])
            base.update(photodiode_lag_ms=round(1e3 * lag["lag_s"], 2), photodiode_r=round(lag["r"], 3))
        if not ev["freqs_hz"]:
            rows.append(dict(base, freq_hz="", amplitude_uv="", snr_db="", lag_ms=""))
        for f, ph in zip(ev["freqs_hz"], ev["phases_rad"]):
            resp = sync.tag_response(x_all[w], ts, f, ph)
            snr = sync.tag_snr(x_all[w], fs, f * rate)
            rows.append(dict(base, freq_hz=f, shown_hz=round(f * rate, 4), amplitude_uv=round(resp["amplitude"], 3),
                             snr_db=round(snr["snr_db"], 1), lag_ms=round(1e3 * resp["lag_s"] / rate, 2)))

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    out_csv = a.recording.with_suffix(".trials.csv")
    with open(out_csv, "w", newline="") as fh:
        wri = csv.DictWriter(fh, fieldnames=keys)
        wri.writeheader()
        wri.writerows(rows)
    print(f"\n{'trial':>5} {'label':24} {'drop':>4} {'f Hz':>6} {'shown':>7} {'amp uV':>7} {'SNR dB':>7} {'lag ms':>7}"
          + ("  pd ms" if pd_idx is not None else ""))
    for r in rows:
        print(f"{r['trial']:>5} {r['label'][:24]:24} {r['dropped']:>4} {str(r['freq_hz'])[:6]:>6} {str(r.get('shown_hz', ''))[:7]:>7} "
              f"{str(r['amplitude_uv']):>7} {str(r['snr_db']):>7} {str(r['lag_ms']):>7}"
              + (f" {r['photodiode_lag_ms']:>6}" if pd_idx is not None else ""))

    # repeat-to-repeat spread of the phase lag per condition and frequency
    cond = {}
    for r in rows:
        if r["freq_hz"] != "" and r["snr_db"] >= a.min_snr:
            cond.setdefault((r["label"], r["shown_hz"]), []).append(r["lag_ms"] / 1e3)
    spread = []
    print("\nPhase lag over repeats (trials with SNR of " + f"{a.min_snr:g} dB or more)")
    for (lab, f), v in cond.items():
        sd, mean = circ_sd_ms(v, f)
        spread.append(dict(label=lab, freq_hz=f, n=len(v), lag_ms=round(1e3 * mean, 2), sd_ms=round(sd, 2)))
        print(f"  {lab[:28]:28} {f:6.2f} Hz  n={len(v)}  lag {1e3 * mean:6.1f} ms  SD {sd:5.2f} ms")

    # one latency for all flicker frequencies: lag_f = L modulo 1/f
    apparent = None
    fl = [(s["freq_hz"], s["lag_ms"] / 1e3) for s in spread if s["label"].startswith("flicker")]
    if len({f for f, _ in fl}) >= 3:
        grid = np.arange(0.0, 0.5, 0.0005)
        score = sum(np.cos(2 * np.pi * f * (grid - lag)) for f, lag in fl)
        apparent = float(grid[np.argmax(score)])
        print(f"\nApparent latency across {len(fl)} flicker frequencies: {1e3 * apparent:.1f} ms")
    summary = dict(recording=str(a.recording), eeg_stream=eeg_name, counter_stream=bool(aux_name), clock=ck,
                   lost_samples=eeg["lost_samples"], channels=[labels[i] for i in pick],
                   dropped_frames=int(sum({r["trial"]: r["dropped"] for r in rows}.values())),
                   n_trials=len({r["trial"] for r in rows}), phase_spread=spread,
                   apparent_latency_ms=None if apparent is None else 1e3 * apparent)
    if pd_lags:
        summary["photodiode_lag_ms"] = dict(median=float(1e3 * np.median(pd_lags)), sd=float(1e3 * np.std(pd_lags)),
                                            n=len(pd_lags))
        print(f"\nPhotodiode: flip to recorded light {1e3 * np.median(pd_lags):.1f} ms "
              f"(SD {1e3 * np.std(pd_lags):.2f} ms over {len(pd_lags)} trials). "
              f"Subtract it from the phase lags to get delays from the light.")
    a.recording.with_suffix(".sync.json").write_text(json.dumps(summary, indent=1))

    if not a.no_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        raw = rec[eeg_name]
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        ph = sync.chunk_phase(raw["t"], raw["srate"])
        ends = raw["t"][ph::4]
        d = 1e3 * (ends - (ends[0] + np.arange(ends.size) * 4 * ck["slope"]))
        d -= np.percentile(d, 0.5)
        ax[0].hist(np.clip(d, 0, np.percentile(d, 99.5)), bins=60, color="#3b6ea5")
        ax[0].set(xlabel="packet delay above the fastest path (ms)", ylabel="packets")
        tr = next((r for r in rows if r["freq_hz"] != ""), None)
        if tr is not None:
            sel = F[:, 0] == tr["trial"]
            w = (t >= Ft[sel][0] + a.skip_s) & (t <= Ft[sel][-1])
            seg = x_all[w]
            seg = np.where(np.isfinite(seg), seg, np.nanmean(seg))
            n_cyc = int(np.floor(seg.size / fs * tr["shown_hz"]))
            n = int(round(n_cyc * fs / tr["shown_hz"]))
            win = np.hanning(n)
            amp = 2 * np.abs(np.fft.rfft((seg[:n] - seg[:n].mean()) * win)) / win.sum()
            fq = np.fft.rfftfreq(n, 1 / fs)
            m = (fq >= 2) & (fq <= 45)
            ax[1].plot(fq[m], amp[m], lw=1.2, color="#3b6ea5")
            ax[1].axvline(tr["shown_hz"], color="#c0504d", lw=0.8, ls="--")
            ax[1].set(xlabel=f"frequency (Hz), trial {tr['trial']} ({tr['label']})", ylabel="amplitude (µV)")
        for s in spread:
            v = [1e3 * x for x in cond[(s["label"], s["freq_hz"])]]
            ax[2].plot([f"{s['label'][:14]}\n{s['freq_hz']:g} Hz"] * len(v), v, "o", color="#3b6ea5", ms=5)
        ax[2].set(ylabel="phase lag per trial (ms)")
        ax[2].tick_params(axis="x", labelsize=7)
        for x_ in ax:
            x_.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(a.recording.with_suffix(".sync.png"), dpi=130)
    print(f"\nwrote {out_csv.name}, {a.recording.with_suffix('.sync.json').name}")


if __name__ == "__main__":
    main()
