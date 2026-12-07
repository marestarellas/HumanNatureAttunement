#!/usr/bin/env python3
"""Fingerprint a set of videos and compare them by category.

The manifest is a CSV with one row per clip and the columns

    clip, path, category, source, licence

(``source`` and ``licence`` are carried into the table). The script writes,
in ``--out``:

- ``fingerprints.csv``, one row per clip (``HNA.modalities.video.fingerprint``),
- ``band_profile.png``, relative power per physiological band for light
  (luminance) and motion energy (frame difference), one row per clip,
- ``peak_vs_beta.png``, the breathing-band peak of the pixel spectrum against
  the 1/f exponent of motion energy, coloured by category,
- ``spectra.png``, motion-energy spectra, one panel per category.

    python scripts/corpus/fingerprint_corpus.py --manifest clips.csv --out <folder>
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BAND_ORDER = ["hrv_lf", "breathing", "hrv_hf", "cardiac", "delta", "theta", "alpha", "beta"]


def _one(row: dict, target_long: int) -> tuple:
    from HNA.modalities.video import fingerprint
    fp = fingerprint(row["path"], target_long=target_long, return_spectra=True)
    spectra = fp.pop("_spectra")
    fp.update({k: row[k] for k in ("clip", "category", "source", "licence") if k in row})
    return fp, {k: (v[0].tolist(), v[1].tolist()) for k, v in spectra.items()}


def figures(df: pd.DataFrame, spectra: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats = list(dict.fromkeys(df["category"]))
    palette = plt.get_cmap("tab10")
    colour = {c: palette(i % 10) for i, c in enumerate(cats)}
    df = df.sort_values(["category", "clip"]).reset_index(drop=True)

    # band profile
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * len(df) + 1.6), sharey=True)
    for ax, sig, title in zip(axes, ("luminance", "frame_diff"), ("light (luminance)", "motion energy (frame difference)")):
        M = np.array([[df.loc[i, f"{sig}.power_{b}"] for b in BAND_ORDER] for i in range(len(df))], float)
        im = ax.imshow(np.log10(np.clip(M, 1e-4, 1)), aspect="auto", cmap="viridis", vmin=-4, vmax=0)
        ax.set_xticks(range(len(BAND_ORDER)), BAND_ORDER, rotation=45, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
        for i in range(len(df)):
            for j in range(len(BAND_ORDER)):
                if not np.isfinite(M[i, j]):
                    ax.text(j, i, "-", ha="center", va="center", color="0.6", fontsize=7)
    axes[0].set_yticks(range(len(df)), [f"{c}  [{k}]" for c, k in zip(df["clip"], df["category"])], fontsize=7)
    cb = fig.colorbar(im, ax=axes, shrink=0.6)
    cb.set_label("log10 relative power", fontsize=8)
    fig.savefig(out / "band_profile.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # breathing peak vs 1/f exponent
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for c in cats:
        sub = df[df["category"] == c]
        ax.scatter(sub["pixel.breathing_peak_hz"], sub["frame_diff.beta"], color=colour[c], label=c, s=28)
    ax.set_xlabel("breathing-band peak of the pixel spectrum (Hz)")
    ax.set_ylabel("1/f exponent of motion energy (beta)")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(out / "peak_vs_beta.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # spectra per category
    fig, axes = plt.subplots(1, len(cats), figsize=(3.4 * len(cats), 3.0), squeeze=False)
    for ax, c in zip(axes[0], cats):
        for clip in df[df["category"] == c]["clip"]:
            f, P = spectra[clip].get("frame_diff", ([], []))
            f, P = np.asarray(f), np.asarray(P)
            if f.size:
                sel = f > 0
                ax.loglog(f[sel], P[sel] / P[sel].sum(), lw=0.9)
        ax.axvspan(0.1, 0.5, color="0.9", zorder=0)
        ax.set_title(c, fontsize=9)
        ax.set_xlabel("frequency (Hz)", fontsize=8)
    axes[0][0].set_ylabel("motion-energy power (normalised)", fontsize=8)
    fig.savefig(out / "spectra.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target-long", type=int, default=160)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(args.manifest).fillna("")
    rows = man.to_dict("records")
    with ProcessPoolExecutor(args.workers) as pool:
        res = list(pool.map(_one, rows, [args.target_long] * len(rows)))
    df = pd.DataFrame([r[0] for r in res])
    front = ["clip", "category", "source", "licence", "duration_s", "fps"]
    df = df[front + [c for c in df.columns if c not in front]]
    df.to_csv(args.out / "fingerprints.csv", index=False)
    spectra = {r[0]["clip"]: r[1] for r in res}
    figures(df, spectra, args.out)
    cols = ["clip", "category", "duration_s", "pixel.breathing_peak_hz", "timestack.peak_hz",
            "frame_diff.beta", "luminance.beta", "frame_diff.power_breathing", "frame_diff.power_cardiac",
            "codec_peaks_hz"]
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.precision", 3):
        print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
