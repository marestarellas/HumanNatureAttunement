"""Summaries and figures for the filmed-versus-rendered comparison (reads corpus3/).

python -I footage_summary.py

Per clip, every measure is the median over its 60 s segments (rendered clips
and the local sea examples are one segment each). Category values are medians
over clips. Writes corpus3/summary.json (for the status page) and
corpus3/spectra_filmed_rendered.png.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

S = (Path(__file__).resolve().parents[2] / "sources/media")
C = S / "corpus3"
BANDS = [("breathing", "Breathing 0.1–0.5 Hz"), ("cardiac", "Cardiac 0.8–2 Hz"), ("delta", "Delta 1–4 Hz"),
         ("theta", "Theta 4–8 Hz"), ("alpha", "Alpha 8–13 Hz")]
ORDER = ["sea filmed", "sea rendered", "fire filmed", "fire rendered", "foliage filmed", "trees rendered",
         "flowing water filmed", "rain and snow filmed"]
FAMILY = {"sea filmed": "Sea", "sea rendered": "Sea", "fire filmed": "Fire", "fire rendered": "Fire",
          "foliage filmed": "Foliage and trees", "trees rendered": "Foliage and trees",
          "flowing water filmed": "Flowing water", "rain and snow filmed": "Rain and snow"}
MEAS = [f"frame_diff.power_{b}" for b, _ in BANDS] + [f"luminance.power_{b}" for b, _ in BANDS] + [
    "frame_diff.beta", "luminance.beta", "frame_diff.dfa_alpha", "luminance.dfa_alpha"]


def per_clip():
    full = pd.read_csv(C / "fingerprints.csv")
    seg = pd.read_csv(C / "segments.csv") if (C / "segments.csv").exists() else pd.DataFrame()
    filmed_new = set(seg["parent"]) if len(seg) else set()
    rows = []
    for _, r in full.iterrows():
        parent = r.get("parent", r["clip"])
        if parent in filmed_new:
            sub = seg[seg["parent"] == parent]
            vals = {m: float(np.nanmedian(sub[m])) for m in MEAS}
            n_seg = len(sub)
        else:
            vals = {m: float(r[m]) for m in MEAS}
            n_seg = 1
        rows.append(dict(clip=r["clip"], category=r["category"], kind=r.get("kind", ""),
                         source=r.get("source", ""), licence=r.get("licence", ""),
                         duration_s=float(r["duration_s"]), fps=float(r["fps"]), n_seg=n_seg,
                         codec_peaks_hz=str(r.get("codec_peaks_hz", "")) if pd.notna(r.get("codec_peaks_hz")) else "",
                         full_motion_beta=float(r["frame_diff.beta"]), **vals))
    return pd.DataFrame(rows)


def spectra_figure(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(C / "spectra.npz")
    fams = ["Sea", "Fire", "Foliage and trees", "Flowing water", "Rain and snow"]
    col = {"filmed": "#257de0", "rendered": "#00a888"}
    fig, axes = plt.subplots(2, len(fams), figsize=(3.1 * len(fams), 5.6), sharex=True, squeeze=False)
    for j, fam in enumerate(fams):
        for i, sig in enumerate(("frame_diff", "luminance")):
            ax = axes[i][j]
            for _, r in df[df["category"].map(FAMILY) == fam].iterrows():
                kf, kp = f"{r['clip']}|{sig}|f", f"{r['clip']}|{sig}|P"
                if kf not in z:
                    continue
                f, P = z[kf], z[kp]
                sel = (f > 0.02) & (f <= 30)
                kind = "rendered" if r["category"].endswith("rendered") else "filmed"
                ax.loglog(f[sel], P[sel] / P[sel].sum(), lw=0.8, alpha=0.75, color=col[kind])
            ax.axvspan(0.1, 0.5, color="0.92", zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(fam, fontsize=9)
            if i == 1:
                ax.set_xlabel("frequency (Hz)", fontsize=8)
        axes[0][0].set_ylabel("motion energy, normalised power", fontsize=8)
        axes[1][0].set_ylabel("luminance, normalised power", fontsize=8)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=col["filmed"]), Line2D([], [], color=col["rendered"])],
               ["filmed", "rendered"], loc="upper right", fontsize=8, frameon=False, ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(C / "spectra_filmed_rendered.png", dpi=150)
    plt.close(fig)


def flicker(df):
    """Strongest luminance peaks above the 1/f trend (log-log line fit, 0.3 Hz to 0.47 fps) between
    1 and 14 Hz, per fire. For sources with an inter-frame codec, peaks within 0.06 Hz of fps/n
    (n = 2..15) or of a multiple of the keyframe rate are compression rhythms and are skipped."""
    import sys
    from scipy.signal import find_peaks
    sys.path.insert(0, str(Path(__file__).parent))
    from footage_analysis import NEW
    slug_of = {lab: slug for slug, _, lab, _, _ in NEW}
    probe = pd.read_csv(S / "footage_prep" / "probe.csv").set_index("slug")
    z = np.load(C / "spectra.npz")
    out = []
    for _, r in df[df["category"].str.startswith("fire")].iterrows():
        c, fps = r["clip"], r["fps"]
        slug = slug_of.get(c)
        inter = slug is not None and probe.loc[slug, "gop_s"] > 1.5 / fps
        f, P = z[f"{c}|luminance|f"], z[f"{c}|luminance|P"]
        sel = (f >= 0.3) & (f <= 0.47 * fps)
        ff, lp = f[sel], np.log10(P[sel] + 1e-30)
        A = np.vstack([np.log10(ff), np.ones_like(ff)]).T
        res = lp - A @ np.linalg.lstsq(A, lp, rcond=None)[0]
        pk, pr = find_peaks(res, prominence=0.3, distance=3)
        cands = []
        for i, prom in zip(pk, pr["prominences"]):
            fq = ff[i]
            if not (1.0 <= fq <= 14.0):
                continue
            gop_hz = 1.0 / probe.loc[slug, "gop_s"] if inter else 0.0
            codec = inter and (any(abs(fq - fps / n) < 0.06 for n in range(2, 16))
                               or (gop_hz >= 0.5 and any(abs(fq - k * gop_hz) < 0.06 for k in range(1, 11))))
            cands.append((10 * res[i], fq, codec))
        cands.sort(reverse=True)
        real = [x for x in cands if not x[2]]
        top = real[0] if real and real[0][0] >= 6 else None
        out.append(dict(clip=c, kind="rendered" if r["category"].endswith("rendered") else "filmed", fps=float(fps),
                        codec=str(probe.loc[slug, "codec"]) if slug else "h264 all-intra",
                        inter_frame=bool(inter), peak_hz=float(top[1]) if top else None,
                        above_trend_db=float(top[0]) if top else None,
                        skipped_codec_hz=[round(float(x[1]), 2) for x in cands if x[2]][:4],
                        lum_alpha_share=float(r["luminance.power_alpha"]) if pd.notna(r["luminance.power_alpha"]) else None))
    return out


def main():
    df = per_clip()
    df.to_csv(C / "per_clip.csv", index=False)
    cats = []
    for c in ORDER:
        sub = df[df["category"] == c]
        if sub.empty:
            continue
        d = dict(category=c, family=FAMILY[c], kind="rendered" if c.endswith("rendered") else "filmed", n=len(sub))
        for m in MEAS:
            d[m] = float(np.nanmedian(sub[m]))
            d[m + "_q1"] = float(np.nanpercentile(sub[m], 25))
            d[m + "_q3"] = float(np.nanpercentile(sub[m], 75))
        cats.append(d)
    clips = [dict(clip=r["clip"], category=r["category"], family=FAMILY.get(r["category"], ""),
                  kind="rendered" if r["category"].endswith("rendered") else "filmed",
                  beta=round(r["frame_diff.beta"], 3), lbeta=round(r["luminance.beta"], 3),
                  dfa=round(r["frame_diff.dfa_alpha"], 3), dur=round(r["duration_s"], 1), fps=round(r["fps"], 2),
                  nseg=int(r["n_seg"]), src=r["source"], lic=r["licence"], codec=r["codec_peaks_hz"],
                  bands={b: round(r[f"frame_diff.power_{b}"], 4) for b, _ in BANDS})
             for _, r in df.iterrows() if r["category"] in FAMILY]
    puff = pd.read_csv(C / "puffing.csv").to_dict("records") if (C / "puffing.csv").exists() else []
    json.dump(dict(bands=BANDS, categories=cats, clips=clips, puffing=puff, flicker=flicker(df)), open(C / "summary.json", "w"), indent=1)
    spectra_figure(df)
    show = ["category", "n", "frame_diff.power_breathing", "frame_diff.power_cardiac", "frame_diff.power_delta",
            "frame_diff.power_theta", "frame_diff.power_alpha", "frame_diff.beta",
            "luminance.beta", "frame_diff.dfa_alpha"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        print(pd.DataFrame(cats)[show].to_string(index=False))
        print(pd.DataFrame(puff).to_string(index=False) if puff else "no puffing table")


if __name__ == "__main__":
    main()
