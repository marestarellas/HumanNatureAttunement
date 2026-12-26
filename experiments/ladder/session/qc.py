"""Pull N seconds from the Unicorn LSL streams and report per-channel quality."""
import sys, time
import numpy as np
from pylsl import resolve_byprop, StreamInlet
from scipy.signal import butter, sosfiltfilt, welch

dur = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
eeg = resolve_byprop("type", "EEG", timeout=5)
aux = [s for s in resolve_byprop("name", eeg[0].name() + "_AUX", timeout=5)]
ie = StreamInlet(eeg[0]); ia = StreamInlet(aux[0]) if aux else None
info = ie.info(); ch = info.desc().child("channels").child("channel"); labels = []
for _ in range(info.channel_count()):
    labels.append(ch.child_value("label")); ch = ch.next_sibling()
X, T, A = [], [], []
t0 = time.time()
while time.time() - t0 < dur:
    d, ts = ie.pull_chunk(timeout=0.2)
    if ts: X += d; T += ts
    if ia:
        a, _ = ia.pull_chunk(timeout=0.0)
        if a: A += a
X = np.asarray(X, float); fs = 250.0
print(f"{len(X)} samples in {dur:.0f} s ({len(X)/dur:.1f} Hz)")
if A:
    c = np.asarray(A)[:, 0]
    gaps = np.diff(c); print(f"packets {len(c)}, counter steps other than 1: {int(np.sum(gaps != 1))}, lost packets {int(np.sum(gaps[gaps > 1] - 1))}")
bp = butter(4, [1, 40], "bandpass", fs=fs, output="sos")
f, P = welch(X - X.mean(0), fs, nperseg=512, axis=0)
def bandp(lo, hi): m = (f >= lo) & (f < hi); return P[m].sum(0) * (f[1] - f[0])
line50, line60 = np.sqrt(bandp(49, 51)), np.sqrt(bandp(59, 61))
alpha, broad = bandp(8, 13), bandp(1, 40)
Y = sosfiltfilt(bp, X - X.mean(0), axis=0)
print(f"{'ch':5} {'offset uV':>10} {'sd 1-40':>8} {'p2p 1-40':>9} {'50Hz':>6} {'60Hz':>6} {'alpha%':>7}")
for i, l in enumerate(labels):
    print(f"{l:5} {X[:, i].mean():10.0f} {Y[:, i].std():8.1f} {np.ptp(Y[:, i]):9.0f} {line50[i]:6.1f} {line60[i]:6.1f} {100*alpha[i]/broad[i]:7.1f}")
