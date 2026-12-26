"""SSVEP report for one Core-8 session: spectra, specificity, topography, latency, attention, rest.

Method
- EEG rebuilt on the device clock (packet counter), band-pass 0.5-45 Hz, notch 60 Hz.
- Each trial: the window from 1 s after the first flip to the last flip (14 s), a whole number of
  cycles of every tag, no taper. Fourier coefficients are referenced to the stimulus clock
  (time of the window start on the flip log), so their phases line up across repeats.
- Coherent average: complex mean over the repeats. Noise: the 10 bins on each side, skipping the
  adjacent bin. SNR = amplitude / mean neighbour amplitude; z = (amplitude - mean) / sd of the
  neighbours (Liu-Shuang et al. 2014). z > 2.33 is p < .01 one-tailed.
"""
import json, sys
from pathlib import Path
import numpy as np
pass  # HNA comes from the installed toolbox
from HNA.acquisition import sync
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, welch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

path = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
BLUES = LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})

rec = sync.load_recording(path)
e = sync.find_stream(rec, "EEG"); a = [k for k in rec if k.endswith("_AUX")][0]
r = sync.rebuild_eeg(rec[e], rec[a]); t = r["t"]; fs = r["srate"]
X = np.asarray(r["data"], float)
LABS = "Fz C3 Cz C4 Pz PO7 Oz PO8".split()
good = np.all(np.isfinite(X), 1); X[~good] = 0.0
X = X - X.mean(0)
X = sosfiltfilt(butter(2, [0.5, 45], "bandpass", fs=fs, output="sos"), X, axis=0)
b, aa = iirnotch(60.0, 30, fs); X = filtfilt(b, aa, X, axis=0)
OCC = [LABS.index(c) for c in ("PO7", "Oz", "PO8")]

mk = rec["HNA_markers"]; fr = rec["HNA_frames"]
ev = []
for m, ts in zip(mk["data"], mk["t"]):
    try: ev.append((json.loads(m), float(ts)))
    except (ValueError, TypeError): pass
starts = [(m, ts) for m, ts in ev if m.get("ev") == "trial_start"]
F = np.asarray(fr["data"], float); Ft = np.asarray(fr["t"], float)
SKIP, WIN = 1.0, 14.0
N = int(round(WIN * fs))
freqs = np.fft.rfftfreq(N, 1 / fs)
df = freqs[1]


def trial_spec(m):
    """Complex spectrum (n_freq, n_chan) of one trial, phase referenced to the stimulus clock."""
    sel = F[:, 0] == m["trial"]
    ft = Ft[sel]
    T0 = ft[0] + SKIP
    i0 = np.searchsorted(t, T0)
    x = X[i0:i0 + N]
    if len(x) < N:
        return None
    delta = t[i0] - T0                                  # first sample after the window start, seconds
    Z = 2.0 * np.fft.rfft(x - x.mean(0), axis=0) / N
    return Z * np.exp(-2j * np.pi * freqs * delta)[:, None]


by_label = {}
for m, ts in starts:
    Z = trial_spec(m)
    if Z is not None:
        by_label.setdefault(m["label"], []).append(Z)
print({k: len(v) for k, v in by_label.items()})


def stats(amp, f0, nb=10, skip=1):
    k = int(round(f0 / df))
    idx = np.r_[k - skip - nb:k - skip, k + skip + 1:k + skip + 1 + nb]
    noise = amp[idx]
    return dict(amp=float(amp[k]), noise=float(noise.mean()), snr=float(amp[k] / noise.mean()),
                z=float((amp[k] - noise.mean()) / noise.std(ddof=1)), bc=float(amp[k] - noise.mean()))


def coh(label, chans=OCC):
    """Coherent average over repeats, mean over channels of the complex spectrum."""
    Zs = np.stack(by_label[label])                       # (rep, f, ch)
    return Zs[:, :, chans].mean(2).mean(0)


def incoh(label, chans=OCC):
    Zs = np.stack(by_label[label])
    return np.abs(Zs[:, :, chans].mean(2)).mean(0)


FL = [("flicker_7.5Hz", 7.5), ("flicker_10Hz", 10.0), ("flicker_12Hz", 12.0), ("flicker_15Hz", 15.0)]
results = {"n_trials": {k: len(v) for k, v in by_label.items()}, "resolution_hz": df}

# ---------------------------------------------------------------- figure 1: SNR spectra
fig, axs = plt.subplots(len(FL) + 2, 1, figsize=(7.5, 9.0), sharex=True)
extra = [("checkerboard", 7.5), ("radial_motion", 6.0)]
for ax, (lab, f0), col in zip(axs, FL + extra, C):
    amp = np.abs(coh(lab))
    k = np.arange(11, len(freqs) - 11)
    snr = np.full_like(amp, np.nan)
    for kk in k:
        nb = np.r_[kk - 11:kk - 1, kk + 2:kk + 12]
        snr[kk] = amp[kk] / amp[nb].mean()
    m = (freqs >= 3) & (freqs <= 40)
    ax.plot(freqs[m], snr[m], color=col, lw=0.9)
    for h in (1, 2, 3, 4):
        if h * f0 <= 40:
            ax.axvline(h * f0, color=MUTED, lw=0.6, ls=(0, (2, 3)), zorder=0)
    ax.axhline(1, color=GRID, lw=0.8, zorder=0)
    ax.set_ylabel("SNR")
    name = lab.replace("flicker_", "flicker ").replace("_", " ").replace("Hz", " Hz")
    ax.text(0.995, 0.92, name, transform=ax.transAxes, ha="right", va="top", color=INK, fontsize=9)
    ax.set_ylim(0, max(6, np.nanmax(snr[m]) * 1.1))
axs[-1].set_xlabel("Frequency (Hz)"); axs[-1].set_xlim(3, 40)
fig.tight_layout(h_pad=0.4); fig.savefig(out / "fig1_snr_spectra.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- figure 2: specificity matrix
cond = [l for l, _ in FL] + ["rest_eyes_open", "rest_eyes_closed"]
cols = [7.5, 10.0, 12.0, 15.0]
M1 = np.zeros((len(cond), 4)); M2 = np.zeros((len(cond), 4)); Zm = np.zeros((len(cond), 4))
for i, lab in enumerate(cond):
    if lab.startswith("rest"):
        # rest: cut the 30 s block into two 14 s windows, phase-free (incoherent) mean
        Zs = by_label.get(lab, [])
    amp = np.abs(coh(lab)) if lab in by_label else None
    for j, f0 in enumerate(cols):
        s1 = stats(amp, f0); s2 = stats(amp, 2 * f0)
        M1[i, j] = s1["snr"]; M2[i, j] = s2["snr"]; Zm[i, j] = s1["z"]
results["matrix"] = dict(rows=cond, cols=cols, snr_f=M1.round(2).tolist(), snr_2f=M2.round(2).tolist(),
                         z_f=Zm.round(2).tolist())
fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.4))
for ax, M, ttl in zip(axs, (M1, M2), ("fundamental f", "second harmonic 2f")):
    im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=max(8, M.max()), aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{c:g}" if ttl[0] == "f" else f"{2 * c:g}" for c in cols])
    ax.set_yticks(range(len(cond)))
    ax.set_yticklabels([c.replace("flicker_", "flicker ").replace("rest_eyes_", "rest, eyes ").replace("Hz", " Hz")
                        for c in cond] if ax is axs[0] else [])
    ax.set_xlabel(f"Measured frequency, {ttl} (Hz)")
    for i in range(M.shape[0]):
        for j in range(4):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if M[i, j] > 0.55 * max(8, M.max()) else INK)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.set_label("SNR", color=MUTED); cb.outline.set_visible(False)
fig.savefig(out / "fig2_specificity.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- figure 3: topography
POS = {"Fz": (0, 0.6), "C3": (-0.55, 0.12), "Cz": (0, 0.12), "C4": (0.55, 0.12), "Pz": (0, -0.38),
       "PO7": (-0.55, -0.68), "Oz": (0, -0.88), "PO8": (0.55, -0.68)}
fig, axs = plt.subplots(2, 4, figsize=(8.6, 4.6))
topo = {}
for j, (lab, f0) in enumerate(FL):
    Zs = np.stack(by_label[lab]).mean(0)                 # coherent mean, (f, ch)
    for row, h in enumerate((1, 2)):
        ax = axs[row, j]
        v = np.array([stats(np.abs(Zs[:, c]), h * f0)["snr"] for c in range(8)])
        topo[f"{lab}_{h}f"] = dict(zip(LABS, v.round(2).tolist()))
        ax.add_patch(plt.Circle((0, -0.1), 1.08, fill=False, color=GRID, lw=1.2))
        ax.plot([-0.1, 0, 0.1], [0.97, 1.1, 0.97], color=GRID, lw=1.2)
        sc = ax.scatter([POS[l][0] for l in LABS], [POS[l][1] for l in LABS], c=v, cmap=BLUES, vmin=0, vmax=6,
                        s=380, edgecolors="#ffffff", linewidths=2, zorder=3)
        for l, vv in zip(LABS, v):
            ax.text(POS[l][0], POS[l][1], f"{vv:.1f}", ha="center", va="center", fontsize=6.5, zorder=4,
                    color="#ffffff" if vv > 3.3 else INK)
            ax.text(POS[l][0], POS[l][1] - 0.17, l, ha="center", va="top", fontsize=6, color=MUTED)
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.35, 1.15); ax.set_aspect("equal"); ax.axis("off")
        ax.text(0, 1.2, f"{h * f0:g} Hz" + (" (2f)" if h == 2 else ""), ha="center", fontsize=8.5, color=INK)
results["topography_snr"] = topo
cb = fig.colorbar(sc, ax=axs, fraction=0.02, pad=0.02); cb.set_label("SNR", color=MUTED); cb.outline.set_visible(False)
fig.savefig(out / "fig3_topography.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- figure 4: per-trial vectors and latency
fig, axs = plt.subplots(1, 4, figsize=(8.4, 2.5), subplot_kw=None)
lat_f, lat_ph = [], []
per_trial = {}
for j, (lab, f0) in enumerate(FL):
    ax = fig.add_subplot(1, 4, j + 1, projection="polar"); axs[j].remove()
    k = int(round(f0 / df))
    zs = np.array([Z[k, OCC].mean() for Z in by_label[lab]])
    noise = np.mean([np.abs(Z[np.r_[k - 11:k - 1, k + 2:k + 12], :][:, OCC].mean(1)).mean() for Z in by_label[lab]])
    for z in zs:
        ax.plot([0, np.angle(z)], [0, abs(z)], color=C[j], lw=1.0, alpha=0.55)
    zm = zs.mean()
    ax.plot([0, np.angle(zm)], [0, abs(zm)], color=C[j], lw=2.4)
    th = np.linspace(0, 2 * np.pi, 100); ax.plot(th, np.full(100, noise), color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.set_yticklabels([]); ax.set_xticklabels([]); ax.grid(color=GRID)
    ax.set_title(f"{f0:g} Hz", fontsize=8.5, color=INK, pad=4)
    per_trial[lab] = dict(amp_uv=[round(abs(z), 3) for z in zs], phase_rad=[round(float(np.angle(z)), 3) for z in zs],
                          noise_uv=round(float(noise), 3), mean_amp_uv=round(abs(zm), 3))
    lat_f.append(f0); lat_ph.append(np.angle(zm))
results["per_trial"] = per_trial
# phase vs frequency: response lags the stimulus by L, phase = phi0 - 2 pi f L
ph = np.unwrap(np.array(lat_ph))
slope, icpt = np.polyfit(lat_f, ph, 1)
lat_ms = -slope / (2 * np.pi) * 1000
results["apparent_latency_ms"] = round(float(lat_ms), 1)
fig.tight_layout(); fig.savefig(out / "fig4_phase.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- figure 5: hemifield attention
hemi = {}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, (chan, side) in zip(axs, (("PO8", "right hemisphere"), ("PO7", "left hemisphere"))):
    ci = [LABS.index(chan)]
    vals = []
    for cue in ("left", "right"):
        lab = f"hemifield_attend_{cue}"
        amp = np.abs(coh(lab, ci))
        vals.append([stats(amp, 7.5)["snr"], stats(amp, 12.0)["snr"]])
    vals = np.array(vals); hemi[chan] = dict(attend_left=vals[0].round(2).tolist(), attend_right=vals[1].round(2).tolist())
    x = np.arange(2); w = 0.36
    ax.bar(x - w / 2 - 0.01, vals[0], w, color=C[0], label="attend left")
    ax.bar(x + w / 2 + 0.01, vals[1], w, color=C[1], label="attend right")
    ax.axhline(1, color=MUTED, lw=0.7, ls=(0, (2, 3)))
    ax.set_xticks(x); ax.set_xticklabels(["7.5 Hz, left disk", "12 Hz, right disk"])
    ax.text(0.02, 0.95, f"{chan}, {side}", transform=ax.transAxes, va="top", color=INK)
axs[0].set_ylabel("SNR"); axs[1].legend(frameon=False, loc="upper right")
results["hemifield_snr"] = hemi
fig.tight_layout(); fig.savefig(out / "fig5_hemifield.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- figure 6: rest
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0), gridspec_kw=dict(width_ratios=[1.4, 1]))
rest = {}
ratio = []
for lab, col, nm in (("rest_eyes_open", C[1], "eyes open"), ("rest_eyes_closed", C[0], "eyes closed")):
    m, ts = [(m, ts) for m, ts in starts if m["label"] == lab][0]
    end = [tt for mm, tt in ev if mm.get("ev") == "trial_end" and mm.get("trial") == m["trial"]][0]
    w = (t >= ts + 2.0) & (t < end)
    f, P = welch(X[w], fs, nperseg=int(4 * fs), axis=0)
    rest[lab] = P
    mm_ = (f >= 1) & (f <= 30)
    axs[0].semilogy(f[mm_], P[mm_][:, OCC].mean(1), color=col, lw=1.6, label=nm)
axs[0].axvspan(8, 13, color="#f3f3f3", zorder=0)
axs[0].set_xlabel("Frequency (Hz)"); axs[0].set_ylabel("Power, PO7 Oz PO8 (µV²/Hz)"); axs[0].legend(frameon=False)
al = (f >= 8) & (f <= 13)
rat = rest["rest_eyes_closed"][al].sum(0) / rest["rest_eyes_open"][al].sum(0)
results["alpha_power_ratio_closed_open"] = dict(zip(LABS, rat.round(2).tolist()))
axs[1].bar(range(8), rat, color=[C[0] if l in ("PO7", "Oz", "PO8") else "#9dc8f7" for l in LABS])
axs[1].axhline(1, color=MUTED, lw=0.7, ls=(0, (2, 3)))
axs[1].set_xticks(range(8)); axs[1].set_xticklabels(LABS, fontsize=8); axs[1].set_ylabel("Alpha power, closed / open")
fig.tight_layout(); fig.savefig(out / "fig6_rest.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- summary table
summ = {}
for lab, f0 in FL + extra:
    amp = np.abs(coh(lab)); ai = incoh(lab)
    s1, s2 = stats(amp, f0), stats(amp, 2 * f0)
    summ[lab] = dict(f=f0, coh_amp_uv=round(s1["amp"], 3), snr_f=round(s1["snr"], 2), z_f=round(s1["z"], 2),
                     snr_2f=round(s2["snr"], 2), z_2f=round(s2["z"], 2),
                     incoh_snr_f=round(stats(ai, f0)["snr"], 2))
results["summary"] = summ
# noise level per channel: 1-40 Hz RMS during eyes open, 60 Hz before the notch
raw = np.asarray(r["data"], float); raw[~good] = 0
f, P = welch(raw - raw.mean(0), fs, nperseg=1000, axis=0)
results["line_60hz_rms_uv"] = dict(zip(LABS, np.sqrt(P[(f > 59) & (f < 61)].sum(0) * (f[1] - f[0])).round(1).tolist()))
results["clock"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["clock"].items()}
results["lost_samples"] = r["lost_samples"]
json.dump(results, open(out / "results.json", "w"), indent=1)
print(json.dumps(dict(summary=summ, latency=results["apparent_latency_ms"], hemi=hemi,
                      alpha=results["alpha_power_ratio_closed_open"]), indent=1))
