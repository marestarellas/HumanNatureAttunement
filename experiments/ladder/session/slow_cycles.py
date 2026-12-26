"""Cycle-locked analysis of slow drives.

Each trial is cut into whole stimulus cycles (from 2 s after onset). A cycle is rejected when the
occipital or the frontal signal spans more than THR µV after a linear detrend. For each frequency:
- the cycle-averaged occipital waveform, against the luminance of the disk over one cycle;
- inter-cycle phase coherence (ITC) at the drive frequency and at 2f, from one Fourier coefficient
  per cycle, with a null from cycles of the same length cut from the trials driven at other
  frequencies (unrelated by harmonics), drawn 2000 times with the same number of cycles.
"""
import json, sys
from pathlib import Path
import numpy as np
pass  # HNA comes from the installed toolbox
from HNA.acquisition import sync
from scipy.signal import butter, sosfiltfilt, detrend
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
THR = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b8c2cc"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
LABS = "Fz C3 Cz C4 Pz PO7 Oz PO8".split()
OCC = [LABS.index(c) for c in ("PO7", "Oz", "PO8")]
FZ = LABS.index("Fz")
SKIP = 2.0

rec = sync.load_recording(path)
e = sync.find_stream(rec, "EEG"); a = [k for k in rec if k.endswith("_AUX")][0]
r = sync.rebuild_eeg(rec[e], rec[a]); t = r["t"]; fs = r["srate"]
X = np.asarray(r["data"], float)
bad = ~np.all(np.isfinite(X), 1); X[bad] = np.nan
X = X - np.nanmean(X, 0); X[bad] = 0.0
X = sosfiltfilt(butter(2, [0.05, 20.0], "bandpass", fs=fs, output="sos"), X, axis=0)
# 60 Hz mains is a harmonic of every drive frequency here, so it would add up in the cycle average
from scipy.signal import iirnotch, filtfilt
for h in (60.0, 120.0):
    bn, an = iirnotch(h, 30.0, fs=fs); X = filtfilt(bn, an, X, axis=0)
occ, fz = X[:, OCC].mean(1), X[:, FZ]
mk = rec["HNA_markers"]; fr = rec["HNA_frames"]
ev = []
for m, ts in zip(mk["data"], mk["t"]):
    try: ev.append((json.loads(m), float(ts)))
    except (ValueError, TypeError): pass
F = np.asarray(fr["data"], float); Ft = np.asarray(fr["t"], float)
trials = []
for m, ts in ev:
    if m.get("ev") != "trial_start" or not m.get("freqs_hz"):
        continue
    ft = Ft[F[:, 0] == m["trial"]]
    trials.append(dict(f=float(m["freqs_hz"][0]), t0=ft[0], t1=ft[-1]))
FREQS = sorted({tr["f"] for tr in trials})


def related(g, f):
    return any(abs(f - h * g) < 1e-6 for h in (1, 2, 3, 4))


def cycles(tr, f):
    """(occ, fz, tau) per cycle of length 1/f, from the first whole cycle after SKIP."""
    out = []
    n = int(round(fs / f))
    k = int(np.ceil(SKIP * f))
    while tr["t0"] + (k + 1) / f <= tr["t1"]:
        c0 = tr["t0"] + k / f
        i0 = np.searchsorted(t, c0)
        if i0 + n > len(t):
            break
        tau = t[i0:i0 + n] - c0                              # time within the cycle, on the stimulus clock
        out.append((occ[i0:i0 + n], fz[i0:i0 + n], tau))
        k += 1
    return out


def clean(cs):
    keep = [c for c in cs if np.ptp(detrend(c[0])) < THR and np.ptp(detrend(c[1])) < THR]
    return keep


def coef(c, f, h=1):
    y = detrend(c[0])
    return np.mean(y * np.exp(-2j * np.pi * h * f * c[2]))


res = {"threshold_uv": THR, "freqs": FREQS}
fig, axs = plt.subplots(2, len(FREQS), figsize=(2.3 * len(FREQS) + 1, 5.2), gridspec_kw=dict(height_ratios=[2.2, 1]))
for j, f in enumerate(FREQS):
    drv = [c for tr in trials if tr["f"] == f for c in cycles(tr, f)]
    ok = clean(drv)
    oth_all = [c for tr in trials if not related(tr["f"], f) for c in cycles(tr, f)]
    oth = clean(oth_all)
    row = dict(cycles=len(drv), kept=len(ok), null_pool=len(oth))
    rng = np.random.default_rng(j)
    for h in (1, 2):
        z = np.array([coef(c, f, h) for c in ok])
        itc = float(np.abs(np.mean(z / np.abs(z))))
        zo = np.array([coef(c, f, h) for c in oth])
        null = np.array([np.abs(np.mean((s := zo[rng.choice(len(zo), len(z), replace=len(zo) < len(z))]) / np.abs(s)))
                         for _ in range(2000)]) if len(zo) >= 3 else np.array([np.nan])
        p = float((np.sum(null >= itc) + 1) / (null.size + 1))
        row[f"itc_{h}f"] = round(itc, 3); row[f"null95_{h}f"] = round(float(np.nanpercentile(null, 95)), 3)
        row[f"p_{h}f"] = round(p, 4)
        row[f"rayleigh_p_{h}f"] = float(np.exp(-len(z) * itc ** 2))
    res[f"{f:g}"] = row
    # waveform panel
    n = int(round(fs / f)); ph = np.arange(n) / n
    W = np.array([detrend(c[0]) for c in ok]); Wf = np.array([detrend(c[1]) for c in ok])
    m_, se = W.mean(0), W.std(0, ddof=1) / np.sqrt(len(W))
    Wo = np.array([detrend(c[0]) for c in oth])
    nb = np.array([Wo[rng.choice(len(Wo), len(W), replace=len(Wo) < len(W))].mean(0) for _ in range(500)])
    lo, hi = np.percentile(nb, [2.5, 97.5], axis=0)
    ax = axs[0, j]
    ax.fill_between(ph, lo, hi, color=GRID, lw=0, label="other trials, 95% band")
    ax.fill_between(ph, m_ - se, m_ + se, color=BLUE, alpha=0.25, lw=0)
    ax.plot(ph, m_, color=BLUE, lw=1.8, label="PO7 Oz PO8")
    ax.plot(ph, Wf.mean(0), color=ORANGE, lw=0.8, alpha=0.6, label="Fz")
    ax.axhline(0, color=GRID, lw=0.8)
    ax.text(0.03, 0.97, f"{f:g} Hz, {len(ok)} cycles", transform=ax.transAxes, va="top", color=INK, fontsize=8.5)
    if j == 0: ax.set_ylabel("EEG (µV)")
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels([])
    lum = 0.45 + 0.4 * np.cos(2 * np.pi * ph)
    axs[1, j].fill_between(ph, 0, lum, color="#ffe8a3", lw=0)
    axs[1, j].plot(ph, lum, color="#b88a00", lw=1.2)
    axs[1, j].set_ylim(0, 1); axs[1, j].set_xticks([0, 0.5, 1]); axs[1, j].set_xticklabels(["0", "½", "1"])
    axs[1, j].set_xlabel(f"cycle ({1 / f:g} s)")
    if j == 0: axs[1, j].set_ylabel("disk luminance")
    else: axs[1, j].set_yticklabels([])
axs[0, -1].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(out / "slow_cycles.png", dpi=150); plt.close(fig)

# ITC figure
fig, ax = plt.subplots(figsize=(6.4, 2.8))
for j, f in enumerate(FREQS):
    rr = res[f"{f:g}"]
    for h, dx, col in ((1, -0.12, BLUE), (2, 0.12, "#00b894")):
        ax.plot([j + dx - 0.08, j + dx + 0.08], [rr[f"null95_{h}f"]] * 2, color=MUTED, lw=1.5)
        ax.scatter([j + dx], [rr[f"itc_{h}f"]], s=40, color=col, zorder=3, edgecolors="#ffffff", linewidths=1,
                   label=("at the drive frequency" if h == 1 else "at twice the drive frequency") if j == 0 else None)
ax.plot([], [], color=MUTED, lw=1.5, label="95th percentile of the null")
ax.set_xticks(range(len(FREQS))); ax.set_xticklabels([f"{f:g} Hz" for f in FREQS])
ax.set_ylabel("Phase coherence over cycles"); ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig(out / "slow_itc.png", dpi=150); plt.close(fig)
json.dump(res, open(out / "slow_cycles.json", "w"), indent=1)
print(json.dumps(res, indent=1))
