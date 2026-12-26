"""Slow-envelope analysis: does the 12 Hz response follow a slow envelope on the flicker depth?

The occipital EEG (PO7 Oz PO8) is demodulated at the 12 Hz carrier on the stimulus clock and low-passed
at 6 Hz. The complex result is projected on its trial-mean phase, which gives the 12 Hz response
amplitude over time (µV, signed, noise averages towards zero). For each envelope frequency fm:
- the cycle-averaged response envelope, against the stimulus envelope, with a band from the trials
  driven at other envelope frequencies cut at the same cycle length;
- the amplitude at fm of the response envelope, per trial, driven over undriven trials, permutation p;
- the same at the EEG sidebands 12 - fm and 12 + fm.
"""
import json, sys
from pathlib import Path
import numpy as np
pass  # HNA comes from the installed toolbox
from HNA.acquisition import sync
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, GOLD = "#257de0", "#b88a00"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
LABS = "Fz C3 Cz C4 Pz PO7 Oz PO8".split()
OCC = [LABS.index(c) for c in ("PO7", "Oz", "PO8")]
SKIP, CAR, LP = 2.0, 12.0, 6.0

rec = sync.load_recording(path)
e = sync.find_stream(rec, "EEG"); a = [k for k in rec if k.endswith("_AUX")][0]
r = sync.rebuild_eeg(rec[e], rec[a]); t = r["t"]; fs = r["srate"]
X = np.asarray(r["data"], float)
bad = ~np.all(np.isfinite(X), 1); X[bad] = np.nan
X = X - np.nanmean(X, 0); X[bad] = 0.0
X = sosfiltfilt(butter(4, [1.0, 45.0], "bandpass", fs=fs, output="sos"), X, axis=0)
bn, an = iirnotch(60.0, 30.0, fs=fs); X = filtfilt(bn, an, X, axis=0)
occ = X[:, OCC].mean(1)
lp = butter(4, LP, "lowpass", fs=fs, output="sos")
mk = rec["HNA_markers"]; fr = rec["HNA_frames"]
F = np.asarray(fr["data"], float); Ft = np.asarray(fr["t"], float)
trials = []
for m in mk["data"]:
    try: d = json.loads(m)
    except (ValueError, TypeError): continue
    if d.get("ev") != "trial_start" or not (d.get("cond") or {}).get("carrier_hz"):
        continue
    ft = Ft[F[:, 0] == d["trial"]]
    fm = float(d["cond"]["freq_hz"])
    T0 = ft[0]
    i0 = np.searchsorted(t, T0 + SKIP)
    n_cyc = int(np.floor((ft[-1] - T0 - SKIP) * fm))
    i1 = i0 + int(round(n_cyc / fm * fs))
    tau = t[i0:i1] - T0                                     # stimulus time
    x = occ[i0:i1]
    z = x * np.exp(-2j * np.pi * CAR * tau)                 # demodulate on the stimulus clock
    zz = sosfiltfilt(lp, z.real) + 1j * sosfiltfilt(lp, z.imag)
    ph = np.angle(zz.mean())
    env = 2 * np.real(zz * np.exp(-1j * ph))                # 12 Hz response amplitude over time, µV
    stim_env = 1 - 0.9 * (0.5 - 0.5 * np.sin(2 * np.pi * fm * tau + np.pi / 2))
    trials.append(dict(fm=fm, tau=tau, x=x, env=env, stim=stim_env, mean_amp=float(2 * abs(zz.mean())),
                       ptp=float(np.ptp(x))))
FMS = sorted({tr["fm"] for tr in trials})
print(len(trials), "trials, envelope frequencies", FMS)
print("trial mean 12 Hz amplitude (µV):", [round(tr["mean_amp"], 2) for tr in trials])


def at(y, tau, f):
    n = int(np.floor((tau[-1] - tau[0]) * f) / f * fs)
    return 2 * np.mean((y[:n] - y[:n].mean()) * np.exp(-2j * np.pi * f * tau[:n]))


def contrast(vals, drv, n_perm=5000, seed=0):
    vals, drv = np.asarray(vals), np.asarray(drv)
    s = vals[drv].mean() / vals[~drv].mean()
    rng = np.random.default_rng(seed)
    null = np.array([(lambda p: vals[p].mean() / vals[~p].mean())(rng.permutation(drv)) for _ in range(n_perm)])
    return float(s), float((np.sum(null >= s) + 1) / (n_perm + 1))


res = {"fms": FMS, "mean_12hz_uv": float(np.mean([tr["mean_amp"] for tr in trials]))}
for fm in FMS:
    drv = [tr["fm"] == fm for tr in trials]
    e_amp = [abs(at(tr["env"], tr["tau"], fm)) for tr in trials]
    lo = [abs(at(tr["x"], tr["tau"], CAR - fm)) for tr in trials]
    hi = [abs(at(tr["x"], tr["tau"], CAR + fm)) for tr in trials]
    # correlation of response envelope and stimulus envelope in the driven trials (lag up to 300 ms)
    rs = []
    for tr in trials:
        if tr["fm"] != fm: continue
        best = max(range(0, int(0.3 * fs) + 1, 5),
                   key=lambda L: np.corrcoef(tr["env"][L:], tr["stim"][:len(tr["stim"]) - L])[0, 1])
        rs.append((round(float(np.corrcoef(tr["env"][best:], tr["stim"][:len(tr["stim"]) - best])[0, 1]), 3),
                   round(best / fs * 1000)))
    res[f"{fm:g}"] = dict(envelope=contrast(e_amp, drv), lower_sideband=contrast(lo, drv), upper_sideband=contrast(hi, drv),
                          envelope_amp_driven_uv=round(float(np.mean(np.array(e_amp)[drv])), 3),
                          r_and_lag_ms=rs)

# figure 1: cycle-averaged 12 Hz response envelope
fig, axs = plt.subplots(1, len(FMS), figsize=(2.3 * len(FMS) + 0.6, 3.0), sharey=True)
for j, fm in enumerate(FMS):
    n = int(round(fs / fm))
    def cycles(tr):
        k, outc = 0, []
        while (k + 1) * n <= len(tr["env"]):
            outc.append(tr["env"][k * n:(k + 1) * n]); k += 1
        # cycles start at the window start, which is SKIP s after onset: shift to stimulus phase 0
        return outc
    shift = lambda tr: int(round(((tr["tau"][0] * fm) % 1.0) * n))
    D = np.array([np.roll(c, shift(tr)) for tr in trials if tr["fm"] == fm for c in cycles(tr)])
    O = np.array([np.roll(c, shift(tr)) for tr in trials if tr["fm"] != fm for c in cycles(tr)])
    rng = np.random.default_rng(j)
    nb = np.array([O[rng.choice(len(O), len(D), replace=len(O) < len(D))].mean(0) for _ in range(500)])
    ph_ = np.arange(n) / n
    ax = axs[j]
    ax.fill_between(ph_, *np.percentile(nb, [2.5, 97.5], axis=0), color=GRID, lw=0)
    m_, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(len(D))
    ax.fill_between(ph_, m_ - se, m_ + se, color=BLUE, alpha=0.25, lw=0)
    ax.plot(ph_, m_, color=BLUE, lw=1.8)
    stim = 1 - 0.9 * (0.5 - 0.5 * np.cos(2 * np.pi * ph_))
    ax2 = ax.twinx(); ax2.plot(ph_, stim, color=GOLD, lw=1.0, ls=(0, (3, 2))); ax2.set_ylim(0, 1.15)
    ax2.set_yticks([] if j < len(FMS) - 1 else [0, 0.5, 1]); ax2.spines["top"].set_visible(False)
    if j == len(FMS) - 1: ax2.set_ylabel("flicker depth", color=GOLD)
    for s_ in ax2.spines.values(): s_.set_color(GRID)
    ax.text(0.03, 0.97, f"{fm:g} Hz, {len(D)} cycles", transform=ax.transAxes, va="top", color=INK, fontsize=8.5)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "½", "1"]); ax.set_xlabel(f"envelope cycle ({1 / fm:g} s)")
axs[0].set_ylabel("12 Hz response (µV)")
fig.tight_layout(); fig.savefig(out / "am_cycles.png", dpi=150); plt.close(fig)

# figure 2: time course of the slowest trials
slow = [tr for tr in trials if tr["fm"] == FMS[0]]
fig, axs = plt.subplots(len(slow), 1, figsize=(8.6, 1.7 * len(slow) + 0.3), sharex=True)
for ax, tr in zip(np.atleast_1d(axs), slow):
    sm = sosfiltfilt(butter(2, 1.0, "lowpass", fs=fs, output="sos"), tr["env"])
    ax.plot(tr["tau"], sm, color=BLUE, lw=1.4)
    ax2 = ax.twinx(); ax2.plot(tr["tau"], tr["stim"], color=GOLD, lw=1.0, ls=(0, (3, 2))); ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("flicker depth", color=GOLD)
    for s_ in ax2.spines.values(): s_.set_color(GRID)
    ax.set_ylabel("12 Hz resp. (µV)")
np.atleast_1d(axs)[-1].set_xlabel("time in trial (s)")
fig.tight_layout(); fig.savefig(out / "am_timecourse.png", dpi=150); plt.close(fig)
json.dump(res, open(out / "am_results.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
