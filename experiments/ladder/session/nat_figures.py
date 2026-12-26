"""Paper figures for the natural-scene tagging round (sub-pilot01, nat_quick).

Figure 1  Stimulus: the injected frequency in the video (spectra and blind detection).
Figure 2  EEG: SNR spectra by tag frequency, frequency-specificity matrix, SNR at the tag per scene and
          method, and the label-permutation null of the pooled SNR.
EEG: PO7 Oz PO8 mean, 0.5-45 Hz band-pass, 60 Hz notch, 8 s from 1 s after trial onset (0.125 Hz bins).
SNR = amplitude / mean amplitude of 10 bins each side, the adjacent bin skipped.
"""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np
import cv2
pass  # HNA comes from the installed toolbox
from HNA.acquisition import sync
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

REC = Path(sys.argv[1]); CLIPS = Path(sys.argv[2]); OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
SRC = (Path(__file__).resolve().parents[2] / "sources/media/src")
WIN, SKIP, NB = 8.0, 1.0, 10
FREQS = (7.5, 10.0, 12.0, 15.0)
PAIRS = ["woodfire_pulse", "leaf_light", "granite_shimmer", "slate_glints"]
PNAME = {"woodfire_pulse": "Fire, brightness pulse", "leaf_light": "Leaves, highlight light",
         "granite_shimmer": "Water, detail shimmer", "slate_glints": "Water, glints"}
SHORT = {"woodfire_pulse": "Fire, pulse", "leaf_light": "Leaves, light", "granite_shimmer": "Water, shimmer",
         "slate_glints": "Water, glints"}
SRCMAP = {"granite_shimmer": "water__granite_ripples", "slate_glints": "water__slate_film",
          "woodfire_pulse": "fire__woodfire", "leaf_light": "trees__leaf_closeup"}
FCOL = {7.5: "#257de0", 10.0: "#f47230", 12.0: "#00b894", 15.0: "#9b59b6"}
INK, MUTED, GRID, LIGHT = "#191919", "#5f5f5f", "#e3e3e3", "#b8c2cc"
BLUES = LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#9a9a9a",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def letter(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left", color=INK)


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ EEG
rec = sync.load_recording(REC)
e = sync.find_stream(rec, "EEG"); a = [k for k in rec if k.endswith("_AUX")][0]
r = sync.rebuild_eeg(rec[e], rec[a]); t = r["t"]; fs = r["srate"]
X = np.asarray(r["data"], float); bad = ~np.all(np.isfinite(X), 1); X[bad] = np.nan
X = X - np.nanmean(X, 0); X[bad] = 0
X = sosfiltfilt(butter(4, [0.5, 45], "bandpass", fs=fs, output="sos"), X, axis=0)
bn, an = iirnotch(60, 30, fs=fs); X = filtfilt(bn, an, X, axis=0)
LABS = "Fz C3 Cz C4 Pz PO7 Oz PO8".split(); OCC = [LABS.index(c) for c in ("PO7", "Oz", "PO8")]
occ = X[:, OCC].mean(1)
F = np.asarray(rec["HNA_frames"]["data"], float); Ft = np.asarray(rec["HNA_frames"]["t"], float)
n = int(WIN * fs)
fq = np.fft.rfftfreq(n, 1 / fs)


def snr_spec(seg):
    A = np.abs(np.fft.rfft(seg - seg.mean())) * 2 / len(seg)
    S = np.full_like(A, np.nan)
    for i in range(NB + 2, len(A) - NB - 2):
        S[i] = A[i] / np.r_[A[i - NB - 1:i - 1], A[i + 2:i + NB + 2]].mean()
    return A, S


trials = []
for m in rec["HNA_markers"]["data"]:
    try: d = json.loads(m)
    except (ValueError, TypeError): continue
    if d.get("ev") != "trial_start" or not d.get("freqs_hz"): continue
    ft = Ft[F[:, 0] == d["trial"]]
    i0 = np.searchsorted(t, ft[0] + SKIP)
    A, S = snr_spec(occ[i0:i0 + n])
    chan = [snr_spec(X[i0:i0 + n, c])[1] for c in range(8)]
    trials.append(dict(f=float(d["freqs_hz"][0]), pair=d["cond"]["pair"], A=A, S=S, chan=chan,
                       p2p=float(np.ptp(occ[i0:i0 + n]))))
idx = lambda f: int(np.argmin(np.abs(fq - f)))
print(len(trials), "trials; occipital p2p per trial (µV):", [round(x["p2p"]) for x in trials])

# specificity matrix (tag x measured), pooled over the four scene-method pairs
M = np.array([[np.mean([x["S"][idx(fm)] for x in trials if x["f"] == fd]) for fm in FREQS] for fd in FREQS])
M2 = np.array([[np.mean([x["S"][idx(2 * fm)] for x in trials if x["f"] == fd]) for fm in FREQS] for fd in FREQS])


def pooled(lab, h=1):
    return float(np.mean([x["S"][idx(h * l)] for x, l in zip(trials, lab)]))


own = [x["f"] for x in trials]
rng = np.random.default_rng(0)
nulls = {}
for h in (1, 2):
    nl = []
    for _ in range(10000):
        lab = list(own)
        for p in PAIRS:                                   # shuffle the tag labels within each scene-method pair
            ii = [k for k, x in enumerate(trials) if x["pair"] == p]
            for k, v in zip(ii, rng.permutation([own[k] for k in ii])): lab[k] = v
        nl.append(pooled(lab, h))
    nulls[h] = np.array(nl)
stats = {h: dict(observed=pooled(own, h), null_mean=float(nulls[h].mean()),
                 p=float((np.sum(nulls[h] >= pooled(own, h)) + 1) / (len(nulls[h]) + 1))) for h in (1, 2)}
keep = [k for k, x in enumerate(trials) if x["p2p"] < 300]
rng2 = np.random.default_rng(1); obs_k = float(np.mean([trials[k]["S"][idx(trials[k]["f"])] for k in keep])); nk = []
for _ in range(10000):
    lab = list(own)
    for p in PAIRS:
        ii = [k for k in keep if trials[k]["pair"] == p]
        for k, v in zip(ii, rng2.permutation([own[k] for k in ii])): lab[k] = v
    nk.append(np.mean([trials[k]["S"][idx(lab[k])] for k in keep]))
robust = dict(n=len(keep), observed=obs_k, p=float((np.sum(np.array(nk) >= obs_k) + 1) / 10001))
print("without trials over 300 uV:", robust)
per = {p: {f: float(next(x["S"][idx(f)] for x in trials if x["pair"] == p and x["f"] == f)) for f in FREQS} for p in PAIRS}
per_off = {p: float(np.mean([x["S"][idx(g)] for x in trials if x["pair"] == p for g in FREQS if g != x["f"]])) for p in PAIRS}
chan_snr = np.array([np.mean([x["chan"][c][idx(x["f"])] for x in trials]) for c in range(8)])
print(json.dumps(dict(stats={str(k): v for k, v in stats.items()}, per=per, per_off=per_off,
                      diag=np.diag(M).round(2).tolist(), offdiag=float(M[~np.eye(4, dtype=bool)].mean()),
                      chan=dict(zip(LABS, chan_snr.round(2).tolist()))), indent=1))

# ------------------------------------------------------------------ Figure 2 (EEG)
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6), gridspec_kw=dict(hspace=0.6, wspace=0.75))
# a: paired, per trial: SNR at the tag against the mean SNR at the three untagged candidates
ax = axs[0, 0]
pt = np.array([x["S"][idx(x["f"])] for x in trials])
pc = np.array([np.mean([x["S"][idx(g)] for g in FREQS if g != x["f"]]) for x in trials])
for x, a_, c_ in zip(trials, pt, pc):
    ax.plot([0, 1], [c_, a_], color=FCOL[x["f"]], lw=0.8, alpha=0.8, marker="o", ms=3, mec="none")
for xx, arr in ((0, pc), (1, pt)):
    m_, se = arr.mean(), arr.std(ddof=1) / np.sqrt(len(arr))
    ax.errorbar([xx + (0.16 if xx else -0.16)], [m_], yerr=[se], fmt="s", ms=5, color=INK, capsize=2.5, lw=1.1)
ax.axhline(1, color=GRID, lw=0.6, zorder=0)
ax.set_xticks([0, 1]); ax.set_xticklabels(["other three\ncandidates", "tag\nfrequency"]); ax.set_xlim(-0.45, 1.45)
ax.set_ylabel("SNR"); ax.set_ylim(0, 3.6)
for f in FREQS:
    ax.plot([], [], "o", ms=3.5, color=FCOL[f], label=f"{f:g} Hz tag")
ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=0.3, labelspacing=0.3)
letter(ax, "a", x=-0.3)
# b: specificity matrix
ax = axs[0, 1]
im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=3)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7,
                color="#ffffff" if M[i, j] > 1.9 else INK)
ax.set_xticks(range(4)); ax.set_xticklabels([f"{f:g}" for f in FREQS]); ax.set_xlabel("Frequency measured (Hz)")
ax.set_yticks(range(4)); ax.set_yticklabels([f"{f:g}" for f in FREQS]); ax.set_ylabel("Tag frequency (Hz)")
ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.05, ticks=[0, 1, 2, 3]); cb.set_label("SNR", labelpad=2); cb.outline.set_visible(False)
cb.ax.tick_params(length=2, width=0.5)
letter(ax, "b", x=-0.42)
# c: SNR at the tag per scene and method
ax = axs[1, 0]
for i, p in enumerate(PAIRS):
    y = len(PAIRS) - 1 - i
    ax.plot([per_off[p]] * 2, [y - 0.32, y + 0.32], color=MUTED, lw=1.0)
    for f in FREQS:
        ax.plot(per[p][f], y + (FREQS.index(f) - 1.5) * 0.12, "o", ms=4, color=FCOL[f], mec="#ffffff", mew=0.5)
ax.axvline(1, color=GRID, lw=0.6, zorder=0)
ax.set_yticks(range(len(PAIRS))); ax.set_yticklabels([SHORT[p] for p in PAIRS][::-1])
ax.tick_params(axis="y", length=0)
ax.set_xlabel("SNR at the tag frequency"); ax.set_xlim(0, 3.6); ax.set_ylim(-0.6, len(PAIRS) - 0.4)
ax.plot([], [], color=MUTED, lw=1.0, label="other three\ncandidates")
ax.legend(fontsize=6.5, loc="lower right", handlelength=1.0, borderaxespad=0.1)
letter(ax, "c", x=-0.5)
# d: permutation null
ax = axs[1, 1]
ax.hist(nulls[1], bins=40, color=LIGHT, edgecolor="none")
ax.axvline(stats[1]["observed"], color=INK, lw=1.2)
ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
ax.text(0.03, 0.98, f"observed (line)\np = {stats[1]['p']:.3f}", transform=ax.transAxes, fontsize=7, ha="left", va="top")
ax.set_xlabel("Mean SNR at the tag frequency"); ax.set_ylabel("Label permutations")
ax.set_yticks([]); ax.spines["left"].set_visible(False)
letter(ax, "d", x=-0.12)
save(fig, "fig2_eeg")

# ------------------------------------------------------------------ Figure 1 (stimulus)
def series(path, secs):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True).stdout
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                         "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    w, h, rr = pr.strip().split(","); fps = eval(rr)
    v = np.frombuffer(raw, np.uint8).reshape(-1, int(h), int(w)).astype(np.float32) / 255
    v = v[:int(round(secs * fps))]
    lum = v.mean((1, 2)); det = np.array([np.abs(x - cv2.GaussianBlur(x, (0, 0), 1.6)).mean() for x in v])
    return fps, lum, det


def aspec(x, fps):
    x = x - x.mean(); return np.fft.rfftfreq(len(x), 1 / fps), 2 * np.abs(np.fft.rfft(x)) / len(x)


fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.0), sharex=True)
blind = {}
for ax, p in zip(axs.ravel(), PAIRS):
    key = 1 if p != "granite_shimmer" else 2
    fps, *ser = series(SRC / f"{SRCMAP[p]}.mp4", 8.0)
    q, A0 = aspec(ser[key - 1], fps)
    ax.plot(q, A0, color=LIGHT, lw=0.7, label="no tag")
    hits = 0
    for f in FREQS:
        fps, *ser = series(CLIPS / f"{p}_{f:g}Hz_r0.mp4", 8.0)
        q, A = aspec(ser[key - 1], fps)
        ax.plot(q, A, color=FCOL[f], lw=0.6, alpha=0.9, label=f"{f:g} Hz tag")
        amp = {g: A[np.argmin(np.abs(q - g))] / np.r_[A[np.argmin(np.abs(q - g)) - 11:np.argmin(np.abs(q - g)) - 1],
                                                    A[np.argmin(np.abs(q - g)) + 2:np.argmin(np.abs(q - g)) + 12]].mean() for g in FREQS}
        hits += max(amp, key=amp.get) == f
    blind[p] = hits
    ax.set_yscale("log"); ax.set_xlim(2, 20); ax.set_ylim(1e-6, 5e-2)
    ax.text(0.02, 0.97, PNAME[p] + (", fine-detail energy" if key == 2 else ", mean luminance"),
            transform=ax.transAxes, va="top", fontsize=7.5, color=INK)
for ax in axs[:, 0]: ax.set_ylabel("Amplitude")
for ax in axs[1]: ax.set_xlabel("Frequency (Hz)")
h_, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=7, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.04), handlelength=1.4, columnspacing=1.2)
for ax in axs.ravel(): ax.set_xticks([2.5, 5, 7.5, 10, 12, 15, 20]); ax.set_xticklabels(["2.5", "5", "7.5", "10", "12", "15", "20"])
for ax, s in zip(axs.ravel(), "abcd"): letter(ax, s, x=-0.17)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save(fig, "fig1_stimulus")
print("blind detection", blind)
(OUT / "numbers.json").write_text(json.dumps(dict(robust=robust, p2p=[x["p2p"] for x in trials], paired_up=int(np.sum(pt > pc)), paired_tag=float(pt.mean()), paired_ctl=float(pc.mean()), stats={str(k): v for k, v in stats.items()}, per=per, per_off=per_off,
                                                   matrix=M.round(3).tolist(), matrix_2f=M2.round(3).tolist(),
                                                   chan=dict(zip(LABS, chan_snr.round(3).tolist())), blind=blind,
                                                   n_trials=len(trials)), indent=1))
