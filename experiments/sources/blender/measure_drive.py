"""Does the rendered tree carry the drive? Frame change and brightness against the wind and light series."""
import json, sys
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.signal import welch, csd

pass  # HNA comes from the installed toolbox
from HNA.core.spectral import spectral_exponent, peak_snr

FS = 30.0
M = Path(sys.argv[1] if len(sys.argv) > 1 else "meas")
BAND = (0.1, 5.0)


def frames(name):
    ys = []
    for f in sorted((M / name).glob("f*.png")):
        try:
            ys.append(np.asarray(Image.open(f).convert("L"), np.float32) / 255)
        except OSError:                                  # frames cut short when the disk filled up
            break
    y = np.stack(ys)
    br = y.mean((1, 2))
    fc = np.r_[np.nan, np.abs(np.diff(y, axis=0)).mean((1, 2))]; fc[0] = fc[1]
    return br, fc


def drive(name):
    try:
        d = json.load(open(M / f"{name}.drive.json"))
        return np.array(d["U"]), np.array(d["light"])
    except ValueError:                                   # written empty when the disk filled up
        U = np.load(M / f"{name}_31.npz")["U"]
        light = np.load(M / "light_pl1.npy") if name.startswith("light_pl1") else np.ones_like(U)
        return U, light


def psd(x):
    f, p = welch(x - x.mean(), FS, nperseg=int(10 * FS))
    return f, p


def line_snr(x, f0):
    """Power at f0 over the median power 0.15 to 0.5 Hz away (Welch, 0.1 Hz bins)."""
    f, p = psd(x)
    k = np.argmin(abs(f - f0))
    nb = (abs(f - f0) > 0.15) & (abs(f - f0) < 0.5)
    return float(p[k] / np.median(p[nb]))


def coherence(x, y, lo, hi):
    f, pxy = csd(x - x.mean(), y - y.mean(), FS, nperseg=int(10 * FS))
    _, pxx = welch(x - x.mean(), FS, nperseg=int(10 * FS)); _, pyy = welch(y - y.mean(), FS, nperseg=int(10 * FS))
    c = abs(pxy) ** 2 / (pxx * pyy)
    m = (f >= lo) & (f <= hi)
    return float(c[m].mean())


def lagged_r(drv, meas, max_lag_s=1.5):
    best = (0, 0.0)
    for L in range(int(max_lag_s * FS) + 1):
        r = np.corrcoef(drv[: len(drv) - L], meas[L:])[0, 1]
        if abs(r) > abs(best[1]):
            best = (L / FS, float(r))
    return best


expo = lambda x: spectral_exponent(x, FS, *BAND, win_s=10.0)
out = {}
names = [n + v for v in ("", "_v2") for n in ("undriven", "wind_sine", "wind_pl1", "wind_pl2", "light_pl1")]
for name in names:
    if not (M / name).exists():
        continue
    kind = name.replace("_v2", "")
    br, fc = frames(name)
    U, light = drive(name)
    n = min(len(fc), len(U)); br, fc, U, light = br[:n], fc[:n], U[:n], light[:n]
    r = dict(frames=n, fc_mean=float(fc.mean()), fc_cv=float(fc.std() / fc.mean()), br_mean=float(br.mean()),
             fc_exponent=expo(fc), br_exponent=expo(br))
    if kind == "undriven":
        f, p = psd(fc); m = (f > 0.15) & (f < 6)
        top = np.argsort(p[m])[::-1][:4]
        r["fc_peaks_hz"] = [round(float(v), 2) for v in f[m][top]]
    if kind == "wind_sine":
        for f0 in (0.25, 1.0):
            r[f"fc_snr_db_{f0}"] = peak_snr(fc, FS, f0)["snr_db"]
            r[f"br_snr_db_{f0}"] = peak_snr(br, FS, f0)["snr_db"]
            r[f"U_snr_db_{f0}"] = peak_snr(U, FS, f0)["snr_db"]
    if kind == "undriven":
        for f0 in (0.25, 1.0):
            r[f"fc_snr_db_{f0}"] = peak_snr(fc, FS, f0)["snr_db"]
    if kind.startswith("wind_pl"):
        r.update(U_exponent=expo(U), lag_r=lagged_r(U, fc), coh_slow=coherence(U, fc, 0.1, 1.0),
                 coh_fast=coherence(U, fc, 1.0, 5.0), br_lag_r=lagged_r(U, br))
    if kind == "light_pl1":
        r.update(light_exponent=expo(light), lag_r=lagged_r(light, br), coh_slow=coherence(light, br, 0.1, 1.0),
                 coh_fast=coherence(light, br, 1.0, 5.0), fc_light_r=lagged_r(np.abs(np.gradient(light)), fc))
    out[name] = r
    print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
json.dump(out, open(M / "results.json", "w"), indent=1)
