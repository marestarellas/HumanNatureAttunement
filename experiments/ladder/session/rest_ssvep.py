"""Alpha at rest (eyes closed vs open) and pooled SSVEP spectra per flicker frequency."""
import json, sys
import numpy as np
pass  # HNA comes from the installed toolbox
from HNA.acquisition import sync
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, welch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

path = sys.argv[1]
rec = sync.load_recording(path)
e = sync.find_stream(rec, "EEG"); a = [k for k in rec if k.endswith("_AUX")][0]
r = sync.rebuild_eeg(rec[e], rec[a]); t = r["t"]; X = np.asarray(r["data"], float); fs = r["srate"]
labs = "Fz C3 Cz C4 Pz PO7 Oz PO8".split()
ok = np.all(np.isfinite(X), 1)
X = X - np.nanmean(X, 0)
X[~ok] = 0
X = sosfiltfilt(butter(2, [0.5, 45], "bandpass", fs=fs, output="sos"), X, axis=0)
for f0 in (60.0, 120.0):
    if f0 < fs / 2:
        b, aa = iirnotch(f0, 30, fs); X = filtfilt(b, aa, X, axis=0)
mk = rec[sync.find_stream(rec, "Markers")]
ev = [(float(ts), json.loads(m[0] if isinstance(m, (list, np.ndarray)) else m)) for ts, m in zip(mk["t"], mk["data"])]
starts = [(ts, m) for ts, m in ev if m.get("ev") == "trial_start"]
ends = {m["trial"]: ts for ts, m in ev if m.get("ev") == "trial_end"}
occ = [labs.index(c) for c in ("PO7", "Oz", "PO8")]


def seg(ts, trial, skip=1.0):
    m = (t >= ts + skip) & (t < ends[trial])
    return X[m]


out = {}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for lab in ("rest_eyes_closed", "rest_eyes_open"):
    S = [seg(ts, m["trial"], 2.0) for ts, m in starts if m["label"] == lab]
    if not S:
        continue
    x = np.concatenate(S)
    f, P = welch(x, fs, nperseg=int(4 * fs), axis=0)
    al = (f >= 8) & (f <= 13); ref = ((f >= 3) & (f < 7)) | ((f > 15) & (f <= 25))
    out[lab] = {c: round(float(np.sqrt(P[al, i].sum() * (f[1] - f[0]))), 2) for i, c in enumerate(labs)}
    ax[0].semilogy(f, P[:, occ].mean(1), lw=1.6, label=lab.replace("rest_", "").replace("_", " "))
print("alpha 8-13 Hz RMS uV")
for lab, d in out.items():
    print(f"  {lab:18}", " ".join(f"{c}:{v}" for c, v in d.items()))
if len(out) == 2:
    print("  closed/open ratio  ", " ".join(f"{c}:{out['rest_eyes_closed'][c] / out['rest_eyes_open'][c]:.2f}" for c in labs))
ax[0].set_xlim(1, 40); ax[0].set_xlabel("Frequency (Hz)"); ax[0].set_ylabel("Power, PO7 Oz PO8 (uV^2/Hz)"); ax[0].legend(frameon=False)

print("pooled flicker trials, PO7 Oz PO8 average (SNR = power over mean of 10 neighbouring bins on each side, 0.1 Hz bins)")
for f0 in (7.5, 10.0, 12.0, 15.0):
    S = [seg(ts, m["trial"]) for ts, m in starts if m["label"] == f"flicker_{f0:g}Hz"]
    if not S:
        continue
    L = min(len(s) for s in S)
    P = np.mean([np.abs(np.fft.rfft(s[:L, occ].mean(1) * np.hanning(L))) ** 2 for s in S], 0)
    f = np.fft.rfftfreq(L, 1 / fs)
    def snr(fx):
        k = np.argmin(abs(f - fx)); nb = np.r_[k - 12:k - 2, k + 3:k + 13]
        return 10 * np.log10(P[k] / P[nb].mean())
    print(f"  {f0:5g} Hz  n={len(S)}  SNR f {snr(f0):5.1f} dB   2f {snr(2 * f0):5.1f} dB")
    ax[1].plot(f, 10 * np.log10(P / np.median(P[(f > 3) & (f < 40)])), lw=1.0, label=f"{f0:g} Hz")
ax[1].set_xlim(3, 35); ax[1].set_xlabel("Frequency (Hz)"); ax[1].set_ylabel("Power re median (dB)"); ax[1].legend(frameon=False, fontsize=8)
for x in ax:
    for s in ("top", "right"): x.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(path.replace(".npz", ".rest_ssvep.png"), dpi=120)
print("wrote", path.replace(".npz", ".rest_ssvep.png"))
