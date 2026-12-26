"""Calibrate the wind drive so the frame change of the rendered tree has the target 1/f slope.

The gain of the render, from wind speed to frame change, is the cross-spectrum over the drive
spectrum (|Pxy| / Pxx), which ignores motion the drive does not cause. A smooth fit of
log gain against log frequency gives G(f). A drive with spectrum f^-beta / G(f)^2 then gives
frame change with spectrum f^-beta.
"""
import json, sys
import numpy as np
from scipy.signal import welch, csd
sys.path.insert(0, ".")
from measure_drive import frames, drive, FS

name = sys.argv[1] if len(sys.argv) > 1 else "wind_pl1_v2"
_, fc = frames(name); U, _ = drive(name)
n = min(len(fc), len(U)); fc, U = fc[:n], U[:n]
seg = int(10 * FS)
f, pxy = csd(U - U.mean(), fc - fc.mean(), FS, nperseg=seg)
_, pxx = welch(U - U.mean(), FS, nperseg=seg); _, pyy = welch(fc - fc.mean(), FS, nperseg=seg)
coh = abs(pxy) ** 2 / (pxx * pyy)
G = abs(pxy) / pxx
m = (f >= 0.1) & (f <= 5.0)
lf = np.log10(f[m]); lg = np.log10(G[m])
c = np.polyfit(lf, lg, 2, w=np.sqrt(coh[m]))
print("log10 gain fit (quadratic in log10 f):", np.round(c, 3))
for fr in (0.1, 0.25, 0.5, 1, 2, 5):
    print(f"  G({fr} Hz) relative to G(1 Hz): {10 ** (np.polyval(c, np.log10(fr)) - np.polyval(c, 0)):.2f}")
json.dump(dict(poly=c.tolist(), band=[0.1, 5.0], source=name), open("meas/gain_fit.json", "w"))


def gain(fr, poly=c, band=(0.1, 5.0)):
    """Relative gain, held at its band-edge value outside the fitted band."""
    x = np.log10(np.clip(fr, *band))
    return 10 ** (np.polyval(poly, x) - np.polyval(poly, 0))


def pl_eq(beta, seed, n=1200, fps=30, sd=0.3):
    """Same phases as make_series.pl, with the amplitude divided by the render gain."""
    rng = np.random.default_rng(seed); M = 4 * n
    fr = np.fft.rfftfreq(M, 1 / fps); a = np.zeros(fr.size)
    band = (fr >= 0.05) & (fr <= 15); a[band] = fr[band] ** (-beta / 2) / gain(fr[band])
    x = np.fft.irfft(a * np.exp(2j * np.pi * rng.random(fr.size)), M)[:n]
    x = (x - x.mean()) / x.std() * sd
    return np.clip(1 + x, 0.25, None)


if __name__ == "__main__":
    np.save("meas/pl1_eq.npy", pl_eq(1, 1))
    print("saved meas/pl1_eq.npy")
