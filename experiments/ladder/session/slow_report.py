"""Slow-tier analysis: does the EEG, or its band power, follow a slow drive at its own frequency?

For every trial and every slow frequency F, the complex amplitude at F over a whole number of cycles of
the detrended trial. A trial driven at F is compared with the trials driven at other frequencies,
measured at the same F: driven amplitude over the mean undriven amplitude (ratio), and a permutation
p-value over trials. The same for the theta, alpha and beta power envelopes.
"""
import json, sys
from pathlib import Path
import numpy as np
pass  # HNA comes from the installed toolbox
from HNA.acquisition import sync
from scipy.signal import butter, sosfiltfilt, hilbert, detrend
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

path = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
BLUES = LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
LABS = "Fz C3 Cz C4 Pz PO7 Oz PO8".split()
OCC = [LABS.index(c) for c in ("PO7", "Oz", "PO8")]
FRONT = [LABS.index("Fz")]
BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 12.0), "beta": (13.0, 30.0)}
SKIP = 2.0

rec = sync.load_recording(path)
e = sync.find_stream(rec, "EEG"); a = [k for k in rec if k.endswith("_AUX")][0]
r = sync.rebuild_eeg(rec[e], rec[a]); t = r["t"]; fs = r["srate"]
X = np.asarray(r["data"], float)
bad = ~np.all(np.isfinite(X), 1)
X[bad] = np.nan
X = X - np.nanmean(X, 0); X[bad] = 0.0
mk = rec["HNA_markers"]; fr = rec["HNA_frames"]
ev = []
for m, ts in zip(mk["data"], mk["t"]):
    try: ev.append((json.loads(m), float(ts)))
    except (ValueError, TypeError): pass
starts = [(m, ts) for m, ts in ev if m.get("ev") == "trial_start"]
F = np.asarray(fr["data"], float); Ft = np.asarray(fr["t"], float)
FREQS = sorted({float(m["freqs_hz"][0]) for m, _ in starts if m.get("freqs_hz")})
print("slow frequencies", FREQS)

env_cache = {b: np.stack([np.abs(hilbert(sosfiltfilt(butter(4, lim, "bandpass", fs=fs, output="sos"), X[:, c])))
                          for c in range(8)], 1) for b, lim in BANDS.items()}


def at(x, f, delta):
    """Complex amplitude of x at f over a whole number of cycles, phase referenced to the window start."""
    n = int(round(int(np.floor(len(x) / fs * f)) * fs / f))
    tt = np.arange(n) / fs + delta
    y = detrend(x[:n])
    return 2.0 * np.mean(y * np.exp(-2j * np.pi * f * tt))


trials = []
for m, ts in starts:
    if not m.get("freqs_hz"):
        continue
    sel = F[:, 0] == m["trial"]
    ft = Ft[sel]
    T0, T1 = ft[0] + SKIP, ft[-1]
    i0, i1 = np.searchsorted(t, T0), np.searchsorted(t, T1)
    delta = t[i0] - T0
    row = dict(label=m["label"], f=float(m["freqs_hz"][0]), fl=[float(x) for x in m["freqs_hz"]],
               cond=m.get("cond") or {}, seconds=(i1 - i0) / fs)
    sig = {"occ": X[i0:i1, OCC].mean(1), "front": X[i0:i1, FRONT].mean(1)}
    row["eeg"] = {reg: {f: at(s, f, delta) for f in FREQS} for reg, s in sig.items()}
    row["env"] = {b: {f: at(env_cache[b][i0:i1, OCC].mean(1), f, delta) for f in FREQS} for b in BANDS}
    row["env_mean"] = {b: float(env_cache[b][i0:i1, OCC].mean()) for b in BANDS}
    row["chan"] = {f: [abs(at(X[i0:i1, c], f, delta)) for c in range(8)] for f in FREQS}
    trials.append(row)
print(len(trials), "trials")


def related(tr, f):
    """True when f is a drive frequency of the trial or one of its harmonics 2 to 4."""
    return any(abs(f - h * g) < 1e-6 for g in tr["fl"] for h in (1, 2, 3, 4))


def contrast(get, f, n_perm=5000, seed=0):
    """Mean amplitude at f of trials driven at f over the mean of the unrelated trials, and a permutation p.

    Trials with a harmonic at f (a 2 Hz trial measured at 4 Hz) belong to neither group."""
    keep = [tr["f"] == f or not related(tr, f) for tr in trials]
    sub = [tr for tr, k in zip(trials, keep) if k]
    amp = np.array([abs(get(tr, f)) for tr in sub])
    drv = np.array([tr["f"] == f for tr in sub])
    stat = amp[drv].mean() / amp[~drv].mean()
    rng = np.random.default_rng(seed)
    null = np.array([(lambda p: amp[p].mean() / amp[~p].mean())(rng.permutation(drv)) for _ in range(n_perm)])
    return float(stat), float((np.sum(null >= stat) + 1) / (n_perm + 1)), amp, drv


res = {"freqs": FREQS, "eeg_occ": {}, "eeg_front": {}, "env": {b: {} for b in BANDS}}
for f in FREQS:
    s, p, _, _ = contrast(lambda tr, f: tr["eeg"]["occ"][f], f); res["eeg_occ"][f] = dict(ratio=s, p=p)
    s, p, _, _ = contrast(lambda tr, f: tr["eeg"]["front"][f], f); res["eeg_front"][f] = dict(ratio=s, p=p)
    for b in BANDS:
        s, p, _, _ = contrast(lambda tr, f, b=b: tr["env"][b][f] / tr["env_mean"][b], f)
        res["env"][b][f] = dict(ratio=s, p=p)

# figure 1: driven vs undriven amplitude at each frequency, occipital EEG and alpha envelope
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
for ax, (name, get, unit) in zip(axs, (("EEG, PO7 Oz PO8", lambda tr, f: tr["eeg"]["occ"][f], "Amplitude (µV)"),
                                      ("Alpha power envelope", lambda tr, f: tr["env"]["alpha"][f] / tr["env_mean"]["alpha"],
                                       "Modulation depth"))):
    for i, f in enumerate(FREQS):
        _, _, amp, drv = contrast(get, f, n_perm=1)
        rng = np.random.default_rng(i)
        ax.scatter(i - 0.16 + rng.uniform(-0.06, 0.06, (~drv).sum()), amp[~drv], s=12, color="#b8c2cc", zorder=2)
        forms = [tr["cond"].get("source", "") + "/" + tr["cond"].get("prop", "") for tr, d in zip(trials, drv) if d]
        ax.scatter(np.full(drv.sum(), i + 0.16), amp[drv], s=28, color=C[0], zorder=3, edgecolors="#ffffff", linewidths=1)
        ax.plot([i - 0.3, -0.02 + i], [amp[~drv].mean()] * 2, color=MUTED, lw=1.5)
        ax.plot([i + 0.02, i + 0.3], [amp[drv].mean()] * 2, color=C[0], lw=2)
    ax.set_xticks(range(len(FREQS))); ax.set_xticklabels([f"{f:g}" for f in FREQS])
    ax.set_xlabel("Frequency measured (Hz)"); ax.set_ylabel(unit)
    ax.text(0.01, 0.98, name, transform=ax.transAxes, va="top", color=INK)
axs[1].scatter([], [], s=28, color=C[0], label="trials driven at this frequency")
axs[1].scatter([], [], s=12, color="#b8c2cc", label="trials driven at other frequencies")
axs[1].legend(frameon=False, loc="upper right", fontsize=8)
fig.tight_layout(); fig.savefig(out / "slow_fig1_driven_vs_other.png", dpi=150); plt.close(fig)

# figure 2: matrix trial frequency x measured frequency, EEG occipital, amplitude normalised per column
rows = FREQS
M = np.zeros((len(rows), len(FREQS)))
for j, f in enumerate(FREQS):
    allamp = np.array([abs(tr["eeg"]["occ"][f]) for tr in trials])
    for i, fd in enumerate(rows):
        M[i, j] = np.mean([abs(tr["eeg"]["occ"][f]) for tr in trials if tr["f"] == fd]) / np.mean(
            [abs(tr["eeg"]["occ"][f]) for tr in trials if not related(tr, f)])
fig, ax = plt.subplots(figsize=(4.8, 3.8))
im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=max(3, M.max()))
for i in range(len(rows)):
    for j in range(len(FREQS)):
        ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8,
                color="#ffffff" if M[i, j] > 0.55 * max(3, M.max()) else INK)
ax.set_xticks(range(len(FREQS))); ax.set_xticklabels([f"{f:g}" for f in FREQS]); ax.set_xlabel("Frequency measured (Hz)")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{f:g} Hz" for f in rows]); ax.set_ylabel("Drive frequency of the trials")
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.04); cb.set_label("Amplitude over undriven trials", color=MUTED); cb.outline.set_visible(False)
fig.tight_layout(); fig.savefig(out / "slow_fig2_matrix.png", dpi=150); plt.close(fig)

# figure 3: per form, occipital EEG ratio at the drive frequency (each trial over undriven mean at f)
forms = [("light", "disk"), ("motion", "texture"), ("light", "scene"), ("motion", "scene")]
fig, ax = plt.subplots(figsize=(7.6, 3.0))
w = 0.2
per_form = {}
for k, (prop, src) in enumerate(forms):
    vals = []
    for f in FREQS:
        und = np.mean([abs(tr["eeg"]["occ"][f]) for tr in trials if not related(tr, f)])
        v = [abs(tr["eeg"]["occ"][f]) / und for tr in trials if tr["f"] == f and tr["cond"].get("prop") == prop
             and tr["cond"].get("source") == src]
        vals.append(v[0] if v else np.nan)
    per_form[f"{prop}_{src}"] = dict(zip([f"{f:g}" for f in FREQS], np.round(vals, 2).tolist()))
    ax.bar(np.arange(len(FREQS)) + (k - 1.5) * w, vals, w * 0.92, color=C[k], label=f"{prop}, {src}")
ax.axhline(1, color=MUTED, lw=0.7, ls=(0, (2, 3)))
ax.set_xticks(range(len(FREQS))); ax.set_xticklabels([f"{f:g} Hz" for f in FREQS])
ax.set_ylabel("Amplitude over undriven trials"); ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(out / "slow_fig3_forms.png", dpi=150); plt.close(fig)
res["per_form_occ_ratio"] = per_form
res["clock"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["clock"].items()}
res["lost_samples"] = r["lost_samples"]
json.dump(res, open(out / "slow_results.json", "w"), indent=1, default=float)
print(json.dumps({k: res[k] for k in ("eeg_occ", "eeg_front", "env", "per_form_occ_ratio")}, indent=1, default=float))
