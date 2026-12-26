"""Every few seconds, one line of per-channel status from the Unicorn LSL stream."""
import sys, time
import numpy as np
from pylsl import resolve_byprop, StreamInlet
from scipy.signal import butter, sosfiltfilt

win = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
eeg = resolve_byprop("type", "EEG", timeout=5)
ie = StreamInlet(eeg[0]); info = ie.info()
ch = info.desc().child("channels").child("channel"); labels = []
for _ in range(info.channel_count()):
    labels.append(ch.child_value("label")); ch = ch.next_sibling()
bp = butter(4, [1, 40], "bandpass", fs=250, output="sos")
prev = None
while True:
    X = []; t0 = time.time()
    while time.time() - t0 < win:
        d, ts = ie.pull_chunk(timeout=0.2)
        if ts: X += d
    X = np.asarray(X, float)
    out = []
    for i, l in enumerate(labels):
        x = X[:, i]
        if np.abs(x).max() > 150000 or x.std() < 0.01:
            s = "RAIL"
        else:
            y = sosfiltfilt(bp, x - x.mean()); sd = y.std()
            s = f"{sd:.0f}uV" + ("!" if sd > 50 else "")
        out.append(f"{l}:{s}")
    line = " ".join(out)
    if line != prev:
        n_ok = sum(1 for o in out if "RAIL" not in o and "!" not in o)
        print(f"{n_ok}/8 ok  {line}", flush=True)
    prev = line
