"""Image properties that carry a 10 Hz tag or a 1/f slope, applied to one rendered water scene, and their measures.

Properties (each driven by m(t) in [-1, 1]):
  pulse     mean brightness gain (reference)
  speed     playback speed of the scene, 1 + 0.8 m, frames interpolated along optical flow
  shift     the whole image translates (camera sway)
  curl      a smooth rotational (divergence-free) displacement field
  div       a smooth compressive (curl-free) displacement field
  sslope    spatial spectral slope of the frame, at constant mean and RMS contrast
  wave      a band of brightness travelling across the frame (local oscillation, flat global mean)
  mode      gain of the scene's own main dynamic mode (POD)
Signals: tag (cos 10 Hz), slope1 and slope3 (1/f^x, x = 1 or 3, notched at the tag set and harmonics).
Output frames run at 120 Hz (content at 60 fps). Measures on every output frame, before encoding:
luminance, motion energy (frame difference), flow speed, |curl|, |divergence|, global flow (x), spatial
spectral slope, fine detail, and per-pixel amplitude at 10 Hz.
"""
import json, os, subprocess, sys
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import cv2

SRC = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
R, CF, DUR, F = 120.0, 60.0, 20.0, 10.0
W, H = 640, 360
N = int(DUR * R)
TAGS = (7.5, 10.0, 12.0, 17.5)
DEPTH = {  # (tag, slope)
    "pulse": (0.08, 0.30), "speed": (0.8, 0.8), "shift": (1.6, 6.0), "curl": (1.6, 6.0), "div": (1.6, 6.0),
    "sslope": (0.6, 0.8), "wave": (0.15, 0.30), "mode": (1.0, 1.0)}
PROPS = list(DEPTH)


def read_src(seconds):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-t", str(seconds), "-i", str(SRC), "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def slope_series(x, seed=0):
    """1/f^x noise at R Hz over DUR s, notched at +-0.5 Hz around the tags and their 2nd harmonics, in [-1, 1]."""
    n = N
    f = np.fft.rfftfreq(n, 1 / R)
    rng = np.random.default_rng(seed)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
    g = np.zeros_like(f); ok = f >= 0.05; g[ok] = f[ok] ** (-x / 2)
    for t in TAGS:
        for h in (1, 2):
            g[np.abs(f - h * t) <= 0.5] = 0
    s = np.fft.irfft(spec * g, n)
    s = s / (3 * s.std())
    return np.clip(s, -1, 1)


def drive(sig):
    t = np.arange(N) / R
    if sig == "tag":
        return np.cos(2 * np.pi * F * t)
    if sig == "plain":
        return np.zeros(N)
    return slope_series(float(sig[-1]), seed=int(sig[-1]))


def smooth_field(rng, sigma):
    n = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), sigma)
    return n / n.std()


def fields(seed=0):
    rng = np.random.default_rng(seed)
    psi = smooth_field(rng, 25); phi = smooth_field(rng, 25)
    gy, gx = np.gradient(psi); curl = np.stack([gy, -gx])          # divergence-free
    gy2, gx2 = np.gradient(phi); div = np.stack([gx2, gy2])         # curl-free
    curl /= np.sqrt((curl ** 2).sum(0)).mean(); div /= np.sqrt((div ** 2).sum(0)).mean()
    return curl.astype(np.float32), div.astype(np.float32)


GX, GY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
KY, KX = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
KR = np.sqrt(KX ** 2 + KY ** 2); KR[0, 0] = 1.0
K0 = 0.05


def warp(x, dx, dy):
    return cv2.remap(x, (GX + dx).astype(np.float32), (GY + dy).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


def lumf(x):
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def render(prop, sig):
    m = drive(sig)
    d = DEPTH[prop][0 if sig == "tag" else 1] if sig != "plain" else 0.0
    t = np.arange(N) / R
    if prop == "speed":
        speed = np.clip(1 + d * m, 0.05, None)
        pos = np.concatenate([[0.0], np.cumsum(speed[:-1] / R)]) * CF + 2   # source frame position, 2-frame margin
        src = read_src(int(pos.max() / CF) + 3)
    else:
        src = read_src(DUR + 1)
    curl, div = fields()
    if prop == "mode":
        small = np.stack([cv2.resize(lumf(f.astype(np.float32) / 255), (80, 45), interpolation=cv2.INTER_AREA).ravel()
                          for f in src[: int(DUR * CF)]])
        mu = small.mean(0); U, S, Vt = np.linalg.svd(small - mu, full_matrices=False)
        a1 = U[:, 0] * S[0]
        mode_img = cv2.resize(Vt[0].reshape(45, 80).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    flows = {}
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def flow(j):
        if j not in flows:
            a = cv2.resize(cv2.cvtColor(src[j], cv2.COLOR_RGB2GRAY), (W // 2, H // 2))
            b = cv2.resize(cv2.cvtColor(src[j + 1], cv2.COLOR_RGB2GRAY), (W // 2, H // 2))
            fl = dis.calc(a, b, None)
            flows[j] = cv2.resize(fl, (W, H)) * 2
            for k in [k for k in flows if k < j - 2]:
                del flows[k]
        return flows[j]

    for k in range(N):
        j = k // 2
        if prop == "speed":
            p = pos[k]; j = int(p); a = p - j
            f0 = src[j].astype(np.float32) / 255
            if a > 1e-3 and sig != "plain":
                fl = flow(j)
                f1 = src[j + 1].astype(np.float32) / 255
                w0 = warp(f0, -a * fl[..., 0], -a * fl[..., 1])
                w1 = warp(f1, (1 - a) * fl[..., 0], (1 - a) * fl[..., 1])
                x = (1 - a) * w0 + a * w1
            else:
                x = f0
        else:
            x = src[j].astype(np.float32) / 255
            v = d * m[k]
            if prop == "pulse":
                x = x * (1 + v)
            elif prop == "shift":
                x = warp(x, np.full((H, W), v * 0.7071, np.float32), np.full((H, W), v * 0.7071, np.float32))
            elif prop == "curl":
                x = warp(x, v * curl[0], v * curl[1])
            elif prop == "div":
                x = warp(x, v * div[0], v * div[1])
            elif prop == "sslope":
                L0 = lumf(x); mu0, sd0 = L0.mean(), L0.std()
                gain = (KR / K0) ** (-v); gain[0, 0] = 1.0
                y = np.stack([np.real(np.fft.ifft2(np.fft.fft2(x[..., c]) * gain)) for c in range(3)], -1)
                L1 = lumf(y); y = (y - L1.mean()) * (sd0 / L1.std()) + mu0
                x = y
            elif prop == "wave":
                if sig == "tag":
                    g = 1 + d * np.cos(2 * np.pi * (F * t[k] - GX[0] / W))
                else:
                    lag = t[k] - GX[0] / W                       # one frame width per second
                    g = 1 + d * np.interp(lag, t, m, left=m[0], right=m[-1])
                x = x * g[None, :, None]
            elif prop == "mode":
                x = x + (v * a1[min(j, len(a1) - 1)] * mode_img)[..., None]
        yield np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)


def measures(g):
    """Per-frame measures at 120 Hz on a 160 x 90 grey version (uint8 stack)."""
    gf = g.astype(np.float32) / 255
    out = {k: np.zeros(len(g)) for k in ("luminance", "motion", "flow_speed", "curl", "divergence", "flow_x",
                                          "spatial_slope", "detail")}
    ky, kx = np.meshgrid(np.fft.fftfreq(90), np.fft.fftfreq(160), indexing="ij")
    kr = np.sqrt(kx ** 2 + ky ** 2); band = (kr > 0.02) & (kr < 0.3)
    lk = np.log10(kr[band])
    for i in range(len(g)):
        L = gf[i]
        out["luminance"][i] = L.mean()
        out["detail"][i] = np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.0)).mean()
        P = np.abs(np.fft.fft2(L - L.mean())) ** 2
        out["spatial_slope"][i] = np.polyfit(lk, np.log10(P[band] + 1e-12), 1)[0]
        if i:
            out["motion"][i] = np.abs(L - gf[i - 1]).mean()
            fl = cv2.calcOpticalFlowFarneback(g[i - 1], g[i], None, 0.5, 3, 9, 3, 5, 1.1, 0)
            u, v = fl[..., 0], fl[..., 1]
            uy, ux = np.gradient(u); vy, vx = np.gradient(v)
            out["flow_speed"][i] = np.sqrt(u ** 2 + v ** 2).mean()
            out["curl"][i] = np.abs(vx - uy).mean()
            out["divergence"][i] = np.abs(ux + vy).mean()
            out["flow_x"][i] = (u.mean() + v.mean()) / np.sqrt(2)
    for k in out:
        out[k][0] = out[k][1]
    # per-pixel oscillation at F: amplitude at F over neighbours, averaged over pixels
    Z = np.fft.rfft(gf - gf.mean(0), axis=0)
    q = np.fft.rfftfreq(len(gf), 1 / R); i0 = int(np.argmin(np.abs(q - F)))
    A = np.abs(Z)
    nb = np.r_[A[i0 - 11:i0 - 1], A[i0 + 2:i0 + 12]].mean(0)
    pix = float((A[i0] / nb).mean())
    return out, pix


def snr(x, f):
    x = np.asarray(x, float) - np.mean(x)
    A = np.abs(np.fft.rfft(x)); q = np.fft.rfftfreq(len(x), 1 / R); i = int(np.argmin(np.abs(q - f)))
    return float(A[i] / np.r_[A[i - 11:i - 1], A[i + 2:i + 12]].mean())


def slope_fit(x, lo=0.1, hi=5.0):
    from scipy.signal import welch
    f, p = welch(np.asarray(x, float) - np.mean(x), R, nperseg=int(10 * R))
    s = (f >= lo) & (f <= hi)
    return float(-np.polyfit(np.log10(f[s]), np.log10(p[s] + 1e-20), 1)[0])


def job(a):
    prop, sig = a
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "60",
                          "-i", "-", "-vf", "scale=480:270", "-c:v", "libx264", "-crf", "24", "-preset", "medium",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / f"{prop}_{sig}.mp4")], stdin=subprocess.PIPE)
    g = np.empty((N, 90, 160), np.uint8)
    for k, fr in enumerate(render(prop, sig)):
        g[k] = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
        if k % 2 == 0 and k < 12 * R:
            p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait()
    ms, pix = measures(g)
    res = dict(prop=prop, sig=sig, pixel_snr_10=pix,
               snr_f={k: snr(v, F) for k, v in ms.items()}, snr_2f={k: snr(v, 2 * F) for k, v in ms.items()},
               slope={k: slope_fit(v) for k, v in ms.items()})
    np.savez_compressed(OUT / f"{prop}_{sig}_measures.npz", **ms)
    return res


if __name__ == "__main__":
    jobs = [("pulse", "plain")] + [(p, s) for p in PROPS for s in ("tag", "slope1", "slope3")]
    res = []
    with ProcessPoolExecutor(max_workers=int(sys.argv[3]) if len(sys.argv) > 3 else 4) as ex:
        for r in ex.map(job, jobs):
            print(r["prop"], r["sig"], "pix", round(r["pixel_snr_10"], 1),
                  {k: round(v, 1) for k, v in r["snr_f"].items()} if r["sig"] == "tag" else {k: round(v, 2) for k, v in r["slope"].items()},
                  flush=True)
            res.append(r)
    json.dump(res, open(OUT / "props_visual.json", "w"), indent=1)
