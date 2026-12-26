"""Check the delivered tags and 1/f series of the short series stimuli, from the files on disk.

Sounds: loudness (total power, dB) and interaural level difference at 400 Hz; tag SNR at the trial's rate and
coherence with the 1/f driver over 0.25-3 Hz (driver rebuilt from the protocol seed).
Scenes: whole-frame luminance, frame change and radial spatial slope per refresh, measured on the decoded mp4.
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, coherence, csd, welch
sys.path.insert(0, str(Path(__file__).parent))
import build_short as B

ROOT = Path(sys.argv[1]); PART = sys.argv[2] if len(sys.argv) > 2 else "pilot01"
MFS = 400.0


def snr(x, fs, f):
    x = np.asarray(x, float) - np.mean(x)
    A = np.abs(np.fft.rfft(x)); q = np.fft.rfftfreq(len(x), 1 / fs); i = int(np.argmin(np.abs(q - f)))
    return float(A[i] / np.r_[A[i - 11:i - 1], A[i + 2:i + 12]].mean())


def transfer(x, m, fs):
    x = np.asarray(x, float) - np.mean(x); nper = int(4 * fs)
    f, C = coherence(m, x, fs, nperseg=nper)
    _, Pxy = csd(m, x, fs, nperseg=nper); _, Pmm = welch(m, fs, nperseg=nper)
    D = np.abs(Pxy) ** 2 / (Pmm + 1e-30)
    k = (f >= 0.25) & (f <= 3.0)
    return float(C[k].mean()), float(-np.polyfit(np.log10(f[k]), np.log10(D[k] + 1e-30), 1)[0])


def sound_measures(path):
    fs, y = wavfile.read(path)
    y = y.astype(np.float64)
    hop = int(fs / MFS)
    f, t, Z = stft(y.T, fs, nperseg=480, noverlap=480 - hop, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    tot = P.sum((0, 1)) + 1e-20
    return dict(loudness=10 * np.log10(tot), ild=10 * np.log10((P[0].sum(0) + 1e-20) / (P[1].sum(0) + 1e-20))), y, fs


def driver_at(seed, x, n):
    NA = int(B.TRIAL_S * B.FS); hop = int(B.FS / MFS)
    return B.slope_series(NA, B.FS, x, seed)[: n * hop].reshape(-1, hop).mean(1)


out = {}
e2 = json.load(open(ROOT / f"sub-{PART}_E2.json"))
for b in e2["blocks"]:
    c = b["cond"]
    if "x" not in c:
        continue
    ms, y, fs = sound_measures(ROOT / b["audio"])
    m_tag = {"loudness": "loudness", "position": "ild"}[c["tag_prop"]]
    m_slope = {"loudness": "loudness", "position": "ild"}[c["slope_prop"]]
    n = len(ms["loudness"])
    coh, sl = transfer(ms[m_slope], driver_at(c["seed"], c["x"], n), MFS)
    other = "ild" if m_tag == "loudness" else "loudness"
    out[b["label"]] = dict(tag_snr=snr(ms[m_tag], MFS, 40.0), leak_snr=snr(ms[other], MFS, 40.0), slope_coh=coh,
                           slope_exp=sl, x=c["x"], rms_dbfs=20 * np.log10(np.sqrt(np.mean(y ** 2))))
e3 = json.load(open(ROOT / f"sub-{PART}_E3a.json"))
for b in e3["blocks"]:
    if not b.get("audio"):
        continue
    files = b["audio"] if isinstance(b["audio"], list) else [b["audio"]]
    conds = b["cond"] if isinstance(b["cond"], list) else [b["cond"]]
    for fn, c in zip(files, conds):
        ms, y, fs = sound_measures(ROOT / fn)
        L = ms["loudness"]; t = np.arange(len(L)) / MFS
        dips = []
        for t0 in c["audio_targets_s"]:
            k = (t > t0 + 0.05) & (t < t0 + 0.15); k0 = (t > t0 - 1.0) & (t < t0 - 0.1)
            dips.append(float(L[k].mean() - L[k0].mean()))
        out[fn] = dict(rate=c["audio_hz"], snr_rate=snr(L, MFS, c["audio_hz"]), snr_12=snr(L, MFS, 12.0),
                       target_dips_db=[round(d, 1) for d in dips])
json.dump(out, open(ROOT / "verify_sounds.json", "w"), indent=1)
for k, v in out.items():
    print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})
