"""Check every trial of the visual experiment on the decoded files.

    python verify_visual.py <experiment folder>

Per clip, frame by frame (640x360 grey): mean luminance, fine detail (mean absolute difference from a 1.6 px
Gaussian blur) and frame change (mean absolute difference from the previous frame, each frame divided by its mean).
  tag SNR    over 1-41 s, amplitude at f (and 2f for motion, which a rectified measure doubles) over 10 neighbouring bins
             on each side, in the measure of the tag: luminance (pulse, light, glints, disk), detail (shimmer),
             frame change (motion)
  1/f        coherence of the measure with the driver over 0.25-3 Hz (4 s windows), and the exponent of the
             driver-locked part, in luminance (brightness 1/f) or frame change (speed 1/f)
  leak       luminance SNR at f in motion-tag clips
Writes verify.json next to the protocols.
"""
import json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.signal import coherence, csd, welch

R = 120.0
W, H = 640, 360


def snr(x, fs, f):
    x = np.asarray(x, float)[int(fs):int(41 * fs)]          # 1-41 s, the window the EEG epochs use (whole cycles)
    x = x - x.mean()
    A = np.abs(np.fft.rfft(x)); q = np.fft.rfftfreq(len(x), 1 / fs); i = int(np.argmin(np.abs(q - f)))
    return float(A[i] / np.r_[A[i - 11:i - 1], A[i + 2:i + 12]].mean())


def transfer(x, m, fs):
    x = np.asarray(x, float) - np.mean(x); nper = int(4 * fs)
    f, C = coherence(m, x, fs, nperseg=nper)
    _, Pxy = csd(m, x, fs, nperseg=nper); _, Pmm = welch(m, fs, nperseg=nper)
    D = np.abs(Pxy) ** 2 / (Pmm + 1e-30)
    k = (f >= 0.25) & (f <= 3.0)
    return float(C[k].mean()), float(-np.polyfit(np.log10(f[k]), np.log10(D[k] + 1e-30), 1)[0])


def measures(path):
    import cv2
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         stdout=subprocess.PIPE)
    L, D, C, prev = [], [], [], None
    while True:
        b = p.stdout.read(W * H)
        if len(b) < W * H:
            break
        g = np.frombuffer(b, np.uint8).reshape(H, W).astype(np.float32) / 255
        L.append(g.mean()); D.append(np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.6)).mean())
        g = g / max(g.mean(), 1e-3)                    # frame change at equal mean, so brightness drives do not count as motion
        C.append(np.nan if prev is None else np.abs(g - prev).mean()); prev = g
    p.wait()
    C[0] = C[1]
    return dict(luminance=np.array(L), detail=np.array(D), frame_change=np.array(C))


def check(a):
    root, b = a
    c = b["cond"]; f, x = c["f"], c["x"]
    if c["kind"] == "disk":
        v = np.load(root / b["paradigm"]["file"])
        sys.path.insert(0, str(Path(__file__).parent))
        import build_visual as B
        coh, ex = transfer(v, B.slope_series(len(v), R, x, c["seed"]), R)
        return b["label"], dict(tag_measure="luminance", tag_snr=snr(v, R, f), slope_measure="luminance",
                                slope_coh=coh, slope_exp=ex, x=x)
    clip = root / b["paradigm"]["file"]
    ms = measures(clip)
    d = np.load(clip.with_suffix(".drive.npz"))
    if c["tag_kind"] == "motion":
        mt = "frame_change"; tsnr = max(snr(ms[mt], R, f), snr(ms[mt], R, 2 * f))
    else:
        mt = "detail" if c.get("method") == "shimmer" else "luminance"; tsnr = snr(ms[mt], R, f)
    msl = "luminance" if c["slope_prop"] == "brightness" else "frame_change"
    n = min(len(ms[msl]), len(d["slope"]))
    coh, ex = transfer(ms[msl][:n], d["slope"][:n], R)
    return b["label"], dict(n_frames=len(ms["luminance"]), tag_measure=mt, tag_snr=tsnr,
                            lum_snr_f=snr(ms["luminance"], R, f), slope_measure=msl, slope_coh=coh, slope_exp=ex,
                            x=x, mean_lum=float(ms["luminance"].mean()))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    prot = sorted(root.glob("sub-*_visual_long.json"))[0]
    blocks = [b for b in json.load(open(prot))["blocks"] if "cond" in b and "kind" in b["cond"]]
    blocks = [b for b in blocks if b["cond"]["kind"] == "disk" or (root / b["paradigm"]["file"]).exists()]
    res = {}
    with ProcessPoolExecutor(max_workers=int(sys.argv[2]) if len(sys.argv) > 2 else 4) as ex:
        for k, v in ex.map(check, [(root, b) for b in blocks]):
            res[k] = v
            print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()}, flush=True)
    json.dump(dict(sorted(res.items())), open(root / "verify.json", "w"), indent=1)
