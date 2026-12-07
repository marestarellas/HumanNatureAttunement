#!/usr/bin/env python3
"""First-pass results of one battery recording (``make_battery.py`` protocol).

    python battery_report.py recording.npz

For every trial it measures the signal-to-noise ratio at each tagged
frequency, its second harmonic and each intermodulation term (amplitude over
the mean of 10 neighbouring bins per side, as in Gordon et al. 2017), and the
spectral exponent of the EEG (straight-line fit of log power on log frequency,
3-45 Hz, tagged bins left out). It then prints one summary per part of the
battery and writes ``<recording>.battery.csv``.

Visual measures use PO7, Oz and PO8, auditory measures Fz and Cz. The
exponent here is a plain log-log fit. ``specparam`` gives the published
estimate when peaks sit on the spectrum.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from HNA.acquisition import sync

VIS, AUD = ("PO7", "Oz", "PO8"), ("Fz", "Cz")


def welch(x, fs, win_s=2.0):
    n = int(win_s * fs)
    x = np.where(np.isfinite(x), x, np.nanmean(x))
    segs = [x[i:i + n] for i in range(0, x.size - n + 1, n // 2)]
    if not segs:
        return None, None
    w = np.hanning(n)
    P = np.mean([np.abs(np.fft.rfft((s - s.mean()) * w)) ** 2 for s in segs], axis=0)
    return np.fft.rfftfreq(n, 1 / fs), P


def exponent(x, fs, skip=(), lo=3.0, hi=45.0):
    f, P = welch(x, fs)
    if f is None:
        return float("nan"), float("nan")
    m = (f >= lo) & (f <= hi)
    for s in skip:
        m &= np.abs(f - s) > 0.75
    if m.sum() < 8:
        return float("nan"), float("nan")
    slope = np.polyfit(np.log10(f[m]), np.log10(P[m]), 1)[0]
    a = (f >= 8) & (f <= 12)
    return float(-slope), float(P[a].mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--skip-s", type=float, default=1.0, help="seconds dropped at trial start")
    a = ap.parse_args()

    rec = sync.load_recording(a.recording)
    eeg_name = sync.find_stream(rec, "EEG")
    aux_name = sync.find_stream(rec, "Misc", "_AUX")
    eeg = sync.rebuild_eeg(rec[eeg_name], rec.get(aux_name) if aux_name else None)
    labels = eeg["labels"]
    t, fs, X = eeg["t"], eeg["srate"], eeg["data"]
    roi = {name: X[:, [labels.index(c) for c in chs if c in labels]].mean(axis=1)
           for name, chs in (("visual", VIS), ("auditory", AUD))}
    chan = {c: X[:, labels.index(c)] for c in ("PO7", "PO8") if c in labels}

    events = []
    for m, tm in zip(rec["HNA_markers"]["data"], rec["HNA_markers"]["t"]):
        try:
            events.append((json.loads(m), tm))
        except (ValueError, TypeError):
            pass
    F, Ft = np.asarray(rec["HNA_frames"]["data"], float), np.asarray(rec["HNA_frames"]["t"], float)
    answers = {e["trial"]: e for e, _ in events if e.get("ev") == "response"}

    rows, trials = [], []
    for ev, _ in events:
        if ev.get("ev") != "trial_start":
            continue
        ti = ev["trial"]
        sel = F[:, 0] == ti
        ft, fk = Ft[sel], F[sel, 1]
        if ft.size < 20:
            continue
        R = ev["refresh_hz"]
        rate = (fk[-1] - fk[0]) / (ft[-1] - ft[0]) / R       # shown frame rate over the nominal one
        w = (t >= ft[0] + a.skip_s) & (t <= ft[-1])
        if w.sum() < fs:
            continue
        cond = ev.get("cond") or {}
        tagged = []
        for f in ev["freqs_hz"]:
            tagged += [("tag", f, "visual"), ("harmonic", 2 * f, "visual")]
        tagged += [("audio", f, "auditory") for f in ev.get("audio_hz", [])]
        im_roi = "auditory" if ev.get("audio_hz") else "visual"
        tagged += [("im", f, im_roi) for f in ev.get("im_hz", [])]
        skip = [f * rate for _, f, _ in tagged]
        ex = {name: exponent(sig[w], fs, skip) for name, sig in roi.items()}
        tr = dict(trial=ti, label=ev["label"], part=ev["label"].split("_")[0], cond=cond, seconds=w.sum() / fs,
                  exp_visual=ex["visual"][0], exp_auditory=ex["auditory"][0], alpha_visual=ex["visual"][1],
                  answer=answers.get(ti, {}).get("answer"),
                  n_targets=answers.get(ti, {}).get("n_" + str(cond.get("attend")), answers.get(ti, {}).get("n_targets")))
        trials.append(tr)
        for kind, f, where in tagged:
            if f * rate >= fs / 2 - 1:
                continue
            s = sync.tag_snr(roi[where][w], fs, f * rate)
            row = dict(trial=ti, label=ev["label"], kind=kind, freq_hz=f, roi=where,
                       amplitude_uv=round(s["amplitude"], 3), snr_db=round(s["snr_db"], 1))
            for c, sig in chan.items():
                row[f"amp_{c}"] = round(sync.tag_snr(sig[w], fs, f * rate)["amplitude"], 3)
            row["cond"] = json.dumps(cond)
            rows.append(row)

    out = a.recording.with_suffix(".battery.csv")
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out, "w", newline="") as fh:
        wri = csv.DictWriter(fh, fieldnames=keys)
        wri.writeheader()
        wri.writerows(rows)

    def mean_snr(pred):
        g = defaultdict(list)
        for r in rows:
            if pred(r):
                g[(r["label"], r["kind"], r["freq_hz"])].append(r["snr_db"])
        return g

    def show(title, pred):
        g = mean_snr(pred)
        if g:
            print(f"\n{title}")
            for (lab, kind, f), v in g.items():
                print(f"  {lab[:34]:34} {kind:9} {f:6.2f} Hz  SNR {np.mean(v):5.1f} dB  (n={len(v)})")

    ck = eeg["clock"]
    print(f"{eeg_name}: {len(trials)} trials, device rate {ck['srate_hz']:.3f} Hz, lost samples {eeg['lost_samples']}")
    rest = {tr["cond"].get("eyes"): tr for tr in trials if tr["label"].startswith("rest")}
    if {"open", "closed"} <= set(rest):
        ratio = rest["closed"]["alpha_visual"] / rest["open"]["alpha_visual"]
        print(f"\nRest: 8-12 Hz power at PO7, Oz, PO8 is {ratio:.2f} times higher with eyes closed. "
              f"Exponent {rest['closed']['exp_visual']:.2f} closed, {rest['open']['exp_visual']:.2f} open.")
    show("SSVEP", lambda r: r["label"].startswith("ssvep"))
    show("Auditory steady-state response (Fz, Cz)", lambda r: r["label"].startswith("assr"))

    att = [r for r in rows if r["label"].startswith("attention") and r["kind"] == "tag"]
    if att:
        print("\nAttention (amplitude in microvolts at PO7, Oz, PO8)")
        for f, side in ((7.5, "left"), (12.0, "right")):
            on = [r["amplitude_uv"] for r in att if r["freq_hz"] == f and r["label"].endswith(side)]
            off = [r["amplitude_uv"] for r in att if r["freq_hz"] == f and not r["label"].endswith(side)]
            if on and off:
                idx = (np.mean(on) - np.mean(off)) / (np.mean(on) + np.mean(off))
                print(f"  {side:5} patch, {f:g} Hz: attended {np.mean(on):.2f}, ignored {np.mean(off):.2f}, "
                      f"index {idx:+.2f}")
        cnt = [(tr["answer"], tr["n_targets"]) for tr in trials if tr["label"].startswith("attention")
               and tr["answer"] is not None]
        if cnt:
            print(f"  count given and dimmings of the attended patch, per trial: {cnt}")
    show("Intermodulation, two halves", lambda r: r["label"].startswith("intermodulation"))

    hft = [r for r in rows if r["label"] == "hft"]
    if hft:
        print("\nHierarchical frequency tagging, SNR in dB by certainty")
        g = defaultdict(list)
        for r in hft:
            g[(json.loads(r["cond"]).get("certainty"), r["kind"], r["freq_hz"])].append(r["snr_db"])
        for (cert, kind, f), v in sorted(g.items(), key=lambda kv: (kv[0][2], kv[0][0])):
            print(f"  {kind:9} {f:6.2f} Hz  certainty {cert}:  {np.mean(v):5.1f}  (n={len(v)})")
    sc = [r for r in rows if r["label"].startswith("scene")]
    if sc:
        print("\nScenes, SNR in dB")
        for r in sc:
            c = json.loads(r["cond"])
            what = "light" if r["freq_hz"] in (c["light_hz"], 2 * c["light_hz"]) else "motion"
            if r["freq_hz"] in (2 * c["light_hz"], 2 * c["motion_hz"]):
                what += " x2"
            print(f"  {c['clip']:5} {what:9} {r['freq_hz']:5.1f} Hz  {r['snr_db']:5.1f}")

    onef = [tr for tr in trials if tr["label"].startswith("onef_attend")]
    if len(onef) >= 6:
        print("\n1/f light and sound: slope of the EEG exponent on the stimulus exponent")
        for name, key, col in (("light, PO7 Oz PO8", "beta_visual", "exp_visual"),
                               ("sound, Fz Cz", "beta_auditory", "exp_auditory")):
            for att_ in ("all", "visual", "auditory"):
                sub = [tr for tr in onef if att_ == "all" or tr["cond"].get("attend") == att_]
                x = np.array([tr["cond"][key] for tr in sub], float)
                y = np.array([tr[col] for tr in sub], float)
                ok = np.isfinite(y)
                if ok.sum() >= 4:
                    slope = np.polyfit(x[ok], y[ok], 1)[0]
                    r = np.corrcoef(x[ok], y[ok])[0, 1]
                    print(f"  {name:18} attend {att_:8}  slope {slope:+.3f}  r {r:+.2f}  (n={ok.sum()})")
        for att_ in ("visual", "auditory"):
            sub = [tr for tr in onef if tr["cond"].get("attend") == att_]
            if sub:
                hit = [int(tr["answer"] == ("1" if tr["cond"]["flutter"] else "0")) for tr in sub
                       if tr["answer"] is not None]
                print(f"  attend {att_:8} exponent PO {np.nanmean([tr['exp_visual'] for tr in sub]):.2f}, "
                      f"Fz Cz {np.nanmean([tr['exp_auditory'] for tr in sub]):.2f}"
                      + (f", flutter answers correct {sum(hit)} of {len(hit)}" if hit else ""))
    nat = [tr for tr in trials if tr["label"].startswith("sea_chop")]
    if nat:
        print("\nSea with 1/f chop: EEG exponent at PO7, Oz, PO8")
        for tr in nat:
            print(f"  motion exponent {tr['cond'].get('beta_motion')}:  {tr['exp_visual']:.2f}")
    print(f"\nwrote {out.name}")


if __name__ == "__main__":
    main()
