#!/usr/bin/env python3
"""Results of the spectral-exponent tracking task from one or several recordings.

    python onef_report.py data/sub-01_onef.npz
    python onef_report.py data/sub-01_onef.npz data/sub-02_onef.npz data/sub-03_onef.npz

For each recording it prints the behaviour, the slope of the EEG spectral
exponent on the exponents of light and sound (per region and channel, for all
trials and per visual condition), the effect of attention, and which EEG
measure tells the stimulus exponent best. It writes ``<recording>.onef.csv``
(one row per trial and channel) and ``<recording>.onef.png``. With several
recordings it adds the mixed model over participants.

The steps are those of Waschke et al. (2021), described in
``HNA.experiment.onef_analysis``. ``--method fooof`` asks for the spectral
parameterisation of the paper and needs the ``fooof`` package. The default
takes it when installed and a peak-resistant line fit otherwise.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from HNA.experiment import load_session
from HNA.experiment import onef_analysis as A

BLUE, RED, GREY = "#2f6fb0", "#c8553d", "#8a8a8a"


def figure(df, track, att, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = A.roi_table(df)
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for a_, (roi, col, colour, name) in zip(ax[:2], (("occipital", "beta_v", RED, "light"),
                                                     ("central", "beta_a", BLUE, "sound"))):
        sub = r[r["channel"] == roi]
        for kind, ls in (("noise", "-"), ("scene", "--")):
            g = sub[sub["kind"] == kind].groupby(col)["eeg_exp"]
            if g.ngroups:
                m, se = g.mean(), g.std() / np.sqrt(g.count())
                a_.errorbar(m.index, m.values, se.values, color=colour, ls=ls, marker="o", lw=2, capsize=3,
                            label=f"{kind} blocks")
        a_.set_xlabel(f"exponent of the {name} (nominal)")
        a_.set_ylabel(f"EEG exponent, {roi}")
        a_.set_xticks([0, 1, 2, 3])
        a_.legend(frameon=False)
    ch = track[~track["channel"].isin(list(A.ROI))]
    names = list(dict.fromkeys(ch["channel"]))
    xs = np.arange(len(names))
    for off, term, colour, name in ((-0.2, "exp_v", RED, "light"), (0.2, "exp_a", BLUE, "sound")):
        t = ch[ch["term"] == term].set_index("channel").reindex(names)
        ax[2].bar(xs + off, t["beta"], 0.38, color=colour, label=name)
        for x, (_, row) in zip(xs + off, t.iterrows()):
            if row.get("p_holm", 1.0) < 0.05:
                ax[2].text(x, row["beta"], "*", ha="center", va="bottom" if row["beta"] > 0 else "top")
    ax[2].axhline(0, color=GREY, lw=0.8)
    ax[2].set_xticks(xs)
    ax[2].set_xticklabels(names)
    ax[2].set_ylabel("slope on stimulus exponent (z)")
    ax[2].legend(frameon=False)
    a3 = att[att["region"].isin(["central", "occipital"])]
    xs = np.arange(len(a3))
    ax[3].bar(xs - 0.2, a3["attend_visual"], 0.38, color=RED, label="attend light")
    ax[3].bar(xs + 0.2, a3["attend_auditory"], 0.38, color=BLUE, label="attend sound")
    ax[3].axhline(0, color=GREY, lw=0.8)
    ax[3].set_xticks(xs)
    ax[3].set_xticklabels(a3["region"])
    ax[3].set_ylabel("EEG exponent, covariates removed")
    ax[3].legend(frameon=False)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", type=Path, nargs="+")
    ap.add_argument("--method", default="auto", choices=("auto", "fooof", "robust", "linear"))
    ap.add_argument("--band", type=float, nargs=2, default=[3.0, 45.0], help="fit range of the EEG exponent in Hz")
    ap.add_argument("--perm", type=int, default=0, help="permutations for the tracking slopes")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    tables = {}
    for rec in a.recordings:
        sess = load_session(rec)
        df = A.trial_table(sess, band=tuple(a.band), method=a.method)
        if df.empty:
            print(f"{rec}: no trials of the task")
            continue
        tables[rec.stem] = df
        df.to_csv(rec.with_suffix(".onef.csv"), index=False)
        n_tr = df["trial"].nunique()
        print(f"\n=== {rec.name}: {n_tr} trials, device rate {sess.clock['srate_hz']:.3f} Hz, "
              f"lost samples {sess.lost_samples}, fits kept {100 * df['keep'].mean():.1f}%, "
              f"median R2 {df['r2'].median():.2f}, mean span {df['window_s'].mean():.2f} s")
        print("\nBehaviour")
        print(A.behaviour(sess).round(3).to_string(index=False))
        track = A.tracking(df, n_perm=a.perm)
        if track.empty:
            print("\nFewer than 12 trials per channel, so no slopes. The recording loads and the trials are in "
                  f"{rec.with_suffix('.onef.csv').name}.")
            tables.pop(rec.stem)
            continue
        print("\nSlope of the EEG exponent on the stimulus exponents (z units). exp_v light, exp_a sound")
        print(track.round(4).to_string(index=False))
        if df["cond_v"].nunique() > 1:
            by = A.tracking(df, by="cond_v")
            print("\nPer visual condition, regions only")
            print(by[by["channel"].isin(list(A.ROI))].round(4).to_string(index=False))
        inter = A.tracking(df, interaction=True)
        print("\nWith attention: slope of each modality when it is attended, relative to unattended")
        print(inter[inter["channel"].isin(list(A.ROI)) & inter["term"].str.contains("_x_")].round(4)
              .to_string(index=False))
        att = A.attention(df)
        print("\nAttention (attend light minus attend sound), blocks as the unit")
        print(att.round(4).to_string(index=False))
        print("\nWhich EEG measure tells the stimulus exponent (lower AIC is better)")
        print(A.compare_predictors(df).round(3).to_string(index=False))
        figure(df, track, att, rec.with_suffix(".onef.png"))
        print(f"\nwrote {rec.with_suffix('.onef.csv').name} and {rec.with_suffix('.onef.png').name}")
    if len(tables) > 1:
        print(f"\n=== {len(tables)} participants: mixed model per channel")
        print(A.group_tracking(tables).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
