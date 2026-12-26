"""Figure: which measure of the stimulus carries each property's tag and slope (vision and sound)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(sys.argv[1]); OUTF = Path(sys.argv[2])
vis = json.load(open(P / "vis" / "summary.json"))
aud = json.load(open(P / "aud" / "summary.json"))

VP = ["pulse", "speed", "shift", "curl", "div", "sslope", "wave", "mode"]
VPL = ["brightness", "playback speed", "image shift", "rotational warp", "compressive warp", "spatial slope",
       "travelling band", "main motion mode"]
VM = ["luminance", "motion", "flow_speed", "curl", "divergence", "flow_x", "spatial_slope", "detail"]
VML = ["luminance", "frame change", "flow speed", "|curl|", "|divergence|", "global flow", "spatial slope", "fine detail"]
AP = [("texture", "loudness"), ("surf", "loudness"), ("texture", "timbre"), ("surf", "timbre"), ("texture", "density"),
      ("texture", "position"), ("surf", "position")]
APL = ["loudness, brook", "loudness, surf", "timbre, brook", "timbre, surf", "event density, brook", "position, brook",
       "position, surf"]
AM = ["loudness", "centroid", "onset_rate", "ild"]
AML = ["loudness", "spectral centroid", "onset rate", "level difference L/R"]


def grid(rows, key, measures, getter):
    G = np.full((len(rows), len(measures)), np.nan)
    for i, rk in enumerate(rows):
        r = getter(rk)
        if r is None: continue
        for j, m in enumerate(measures):
            v = r[key].get(m) if key in r else None
            if isinstance(v, dict): v = v["0.25-3.0"]["coh"]
            G[i, j] = np.nan if v is None else v
    return G


def vget(sig):
    return lambda p: next((r for r in vis if r["prop"] == p and r["sig"] == sig), None)


def aget(sig):
    return lambda bp: next((r for r in aud if r["base"] == bp[0] and r["prop"] == bp[1] and r["sig"] == sig), None)


panels = [
    ("a", np.fmax(grid(VP, "snr10", VM, vget("tag")), grid(VP, "snr20", VM, vget("tag"))), VPL, VML, "tag", "10 Hz tag, SNR at 10 or 20 Hz"),
    ("b", grid(VP, "transfer", VM, vget("slope1")), VPL, VML, "coh", "1/f, x = 1"),
    ("c", grid(AP, "snr", AM, aget("tag7.5")), APL, AML, "tag", "7.5 Hz tag"),
    ("d", grid(AP, "transfer", AM, aget("slope1")), APL, AML, "coh", "1/f, x = 1"),
]
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(2, 2, figsize=(7.6, 7.4), gridspec_kw=dict(width_ratios=[2, 1.45], height_ratios=[1.15, 1]))
for ax, (lab, G, rl, ml, kind, sub) in zip([axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]], panels):
    if kind == "tag":
        V = np.log10(np.clip(G, 1, None)); im = ax.imshow(V, cmap="Blues", vmin=0, vmax=2, aspect="auto")
        txt = lambda v: "" if np.isnan(v) else (f"{v:.0f}" if v >= 10 else f"{v:.1f}")
        cl = "tag SNR (amplitude ratio)"
        ticks, tl = [0, 1, 2], ["1", "10", "100"]
    else:
        V = G; im = ax.imshow(V, cmap="Greens", vmin=0, vmax=1, aspect="auto")
        txt = lambda v: "" if np.isnan(v) else ("1" if v >= 0.995 else f"{v:.2f}"[1:])
        cl = "coherence with 1/f driver, 0.25–3 Hz"
        ticks, tl = [0, 0.5, 1], ["0", "0.5", "1"]
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            if not np.isnan(G[i, j]):
                dark = (V[i, j] > (1.2 if kind == "tag" else 0.6))
                ax.text(j, i, txt(G[i, j]), ha="center", va="center", fontsize=6.5, color="white" if dark else "#222")
    ax.set_xticks(range(len(ml))); ax.set_xticklabels(ml, rotation=40, ha="right")
    ax.set_yticks(range(len(rl)))
    ax.set_yticklabels(rl if lab in "ac" else [""] * len(rl))
    ax.text(-0.02 if lab in "ac" else -0.04, 1.02, lab, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right")
    ax.text(0.5, 1.02, sub, transform=ax.transAxes, ha="center", fontsize=8, color="#444")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, ticks=ticks); cb.ax.set_yticklabels(tl); cb.set_label(cl, fontsize=7)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
fig.text(0.01, 0.975, "Vision, property driven", fontsize=8, color="#444")
fig.text(0.01, 0.47, "Sound, property driven", fontsize=8, color="#444")
fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.5)
fig.savefig(OUTF.with_suffix(".png"), dpi=200); fig.savefig(OUTF.with_suffix(".pdf"))
print("ok")
