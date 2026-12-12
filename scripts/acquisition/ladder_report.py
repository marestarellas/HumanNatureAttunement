#!/usr/bin/env python3
"""Results of a frequency-ladder recording (fast tier, slow tier, or both).

    python ladder_report.py data/sub-01_ladder_fast.npz data/sub-01_ladder_slow.npz

Fast tier: the SNR at each frequency in its four forms (light on the disk and
on a scene, motion of a texture and of a scene) at PO7, Oz and PO8, the
difference between each scene and its controlled form, and the SNR at the
second harmonic. Slow tier: the EEG at the drive frequency and the rise and
fall of theta, alpha and beta power with the drive.

It writes ``<recording>.ladder.csv`` and ``<recording>.ladder.png``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from HNA.experiment import load_session
from HNA.experiment import ladder_analysis as A

COL = {("light", "disk"): ("#c8553d", "-"), ("light", "scene"): ("#c8553d", "--"),
       ("motion", "texture"): ("#2f6fb0", "-"), ("motion", "scene"): ("#2f6fb0", "--")}


def figure_fast(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for a, line in zip(ax, ("tag", "harmonic")):
        sub = df[df["line"] == line]
        for (prop, src), g in sub.groupby(["prop", "source"]):
            m = g.groupby("freq_hz")["snr_db"].agg(["mean", "std", "count"])
            c, ls = COL[(prop, src)]
            a.errorbar(m.index, m["mean"], m["std"] / np.sqrt(m["count"]), color=c, ls=ls, marker="o", lw=2,
                       capsize=3, label=f"{prop}, {src}")
        a.axhline(0, color="#8a8a8a", lw=0.8)
        a.set_xscale("log")
        a.set_xticks([3, 5, 7.5, 10, 15, 20, 30, 40])
        a.set_xticklabels(["3", "5", "7.5", "10", "15", "20", "30", "40"])
        a.set_xlabel("tag frequency (Hz)")
        a.set_title("at the tag" if line == "tag" else "at twice the tag", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("SNR at PO7, Oz, PO8 (dB)")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", type=Path, nargs="+")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    for rec in a.recordings:
        sess = load_session(rec)
        print(f"\n=== {rec.name}: {len(sess.trials)} trials, device rate {sess.clock['srate_hz']:.3f} Hz, "
              f"lost samples {sess.lost_samples}")
        fast = A.fast_table(sess)
        if not fast.empty:
            fast.to_csv(rec.with_suffix(".ladder.csv"), index=False)
            print("\nFast tier: SNR in dB at the tag (mean over trials), scene minus its controlled form, "
                  "and at twice the tag")
            print(A.fast_summary(fast).round(2).to_string(index=False))
            sc = fast[(fast["line"] == "tag") & (fast["source"] == "scene")]
            if not sc.empty:
                print("\nScenes: mean SNR at the tag over all frequencies")
                print(sc.groupby(["prop", "scene"])["snr_db"].agg(["mean", "count"]).round(2).to_string())
            figure_fast(fast, rec.with_suffix(".ladder.png"))
        slow = A.slow_table(sess)
        if not slow.empty:
            slow.to_csv(rec.with_suffix(".ladder_slow.csv"), index=False)
            print("\nSlow tier (occipital): SNR of the EEG and of each band's power envelope at the drive, "
                  "and the envelope modulation (amplitude over mean)")
            print(A.slow_summary(slow).round(2).to_string(index=False))
            if slow["paced"].any():
                print("\nPaced trials:", ", ".join(f"{r.prop} {r.source} {r.freq_hz:g} Hz"
                                                  for r in slow[slow["paced"] & (slow["region"] == "occipital")]
                                                  .itertuples()))
        print(f"\nwrote {rec.with_suffix('.ladder.csv').name if not fast.empty else ''} "
              f"{rec.with_suffix('.ladder_slow.csv').name if not slow.empty else ''}")


if __name__ == "__main__":
    main()
