"""Do the baked natural-scene clips carry the injected frequency, and can it be found blind?

For every clip: decode it, take two time series at the display rate (120 Hz)
  - luminance: mean luminance of the frame (light, glints, pulse)
  - detail: mean absolute fine detail (luminance minus a 1.6 px blur), which carries the shimmer
and their amplitude spectra over whole seconds. For each series: SNR at the injected frequency (amplitude
over the mean of 10 bins each side, adjacent bin skipped), and a blind pick of the strongest of the four
candidate frequencies. The untagged source of each scene gives the scene's own spectrum.
Usage: stim_check.py <clip folder> <out folder> [seconds]
"""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np
import cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
SECS = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
SRC = (Path(__file__).resolve().parents[2] / "sources/media/src32")
SRCMAP = {"granite_shimmer": "water__granite_ripples", "slate_glints": "water__slate_film",
          "woodfire_pulse": "fire__woodfire", "leaf_light": "trees__leaf_closeup"}
TITLE = {"granite_shimmer": "5c granite ripples, shimmer", "slate_glints": "9b slate film, glints",
         "woodfire_pulse": "33c woodfire, faint pulse", "leaf_light": "49a leaf close-up, light"}
FREQS = (7.5, 10.0, 12.0, 15.0)
COL = {7.5: "#257de0", 10.0: "#f47230", 12.0: "#00b894", 15.0: "#9b59b6"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def series(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True).stdout
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    w, h, r = p.strip().split(",")
    fps = eval(r)
    v = np.frombuffer(raw, np.uint8).reshape(-1, int(h), int(w)).astype(np.float32) / 255
    n = int(round(SECS * fps)); v = v[:n]
    lum = v.mean((1, 2))
    det = np.array([np.abs(f - cv2.GaussianBlur(f, (0, 0), 1.6)).mean() for f in v])
    return fps, lum, det


def spectrum(x, fps):
    x = x - x.mean()
    A = 2 * np.abs(np.fft.rfft(x)) / len(x)
    return np.fft.rfftfreq(len(x), 1 / fps), A


def snr_at(fq, A, f):
    i = int(np.argmin(np.abs(fq - f)))
    nb = np.r_[A[max(i - 11, 1):i - 1], A[i + 2:i + 12]]
    return float(A[i] / nb.mean())


clips = sorted(folder.glob("*_r0.mp4"))
res, rows = {}, {}
for c in clips:
    m = re.match(r"(.+)_([\d.]+)Hz_r0", c.stem)
    pair, f = m.group(1), float(m.group(2))
    fps, lum, det = series(c)
    out_row = {}
    for name, x in (("luminance", lum), ("detail", det)):
        fq, A = spectrum(x, fps)
        cand = {g: snr_at(fq, A, g) for g in FREQS}
        out_row[name] = dict(snr=round(cand[f], 1), blind_pick=max(cand, key=cand.get), fq=fq, A=A)
    res[f"{pair}_{f:g}"] = out_row
    rows.setdefault(pair, {})[f] = out_row
    print(pair, f, {k: (v["snr"], v["blind_pick"]) for k, v in out_row.items()}, flush=True)

base = {}
for pair, s in SRCMAP.items():
    fps, lum, det = series(SRC / f"{s}.mp4")
    base[pair] = {"luminance": spectrum(lum, fps), "detail": spectrum(det, fps)}

# figure: one row per pair; the series that carries the method (detail for shimmer, luminance otherwise)
pairs = [p for p in SRCMAP if p in rows]
fig, axs = plt.subplots(len(pairs), 1, figsize=(8.4, 2.0 * len(pairs) + 0.4), sharex=True)
for ax, p in zip(np.atleast_1d(axs), pairs):
    key = "detail" if p == "granite_shimmer" else "luminance"
    fq0, A0 = base[p][key]
    ax.plot(fq0, A0, color="#b8c2cc", lw=1.0, label="scene without tag")
    for f in FREQS:
        r = rows[p][f][key]
        ax.plot(r["fq"], r["A"], color=COL[f], lw=0.9, alpha=0.9, label=f"tag {f:g} Hz")
        i = int(np.argmin(np.abs(r["fq"] - f)))
        ax.plot([f], [r["A"][i]], "o", ms=4, color=COL[f])
    ax.set_xlim(2, 20); ax.set_yscale("log"); ax.set_ylim(1e-6, 5e-2)
    ax.text(0.01, 0.95, TITLE[p] + ("  (fine-detail series)" if key == "detail" else "  (mean luminance)"),
            transform=ax.transAxes, va="top", color=INK, fontsize=8.5)
    ax.set_ylabel("amplitude")
np.atleast_1d(axs)[-1].set_xlabel("frequency (Hz)")
np.atleast_1d(axs)[0].legend(frameon=False, fontsize=7, ncol=5, loc="upper right", bbox_to_anchor=(1, 1.32))
fig.tight_layout(); fig.savefig(out / "stim_spectra.png", dpi=150); plt.close(fig)

summary = {k: {n: {kk: vv for kk, vv in v.items() if kk in ("snr", "blind_pick")} for n, v in r.items()} for k, r in res.items()}
(out / "stim_check.json").write_text(json.dumps(summary, indent=1))
for p in pairs:
    key = "detail" if p == "granite_shimmer" else "luminance"
    hits = sum(rows[p][f][key]["blind_pick"] == f for f in FREQS)
    print(f"{p}: {key} SNR at the injected frequency", [rows[p][f][key]["snr"] for f in FREQS], f"blind picks correct {hits}/4")
