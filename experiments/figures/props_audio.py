"""Sound properties that carry a tag (7.5 or 40 Hz) or a 1/f slope, and how each shows in measures of the result.

Bases
  texture  a stream of short noise grains (1 to 8 ms, 2 to 9 kHz) over a soft 200 Hz to 2 kHz bed, like a brook
  surf     the first minute of a pilot surf recording (TASCAM, made mono)
Properties, each driven by m(t) in [-1, 1]
  loudness   gain 1 + d m (reference)
  timbre     power moves between the band above and below 1.5 kHz, total power held constant
  density    grain rate 150 (1 + d m) per s with grain amplitude scaled so the expected power stays constant (texture only)
  position   equal-power pan, left-right balance follows m, total power constant
Measures at 400 Hz: loudness (total power envelope, dB), spectral centroid, grain onset rate, interaural level difference.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch, stft
from scipy.io import wavfile

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SURF = sys.argv[2]
FS, DUR, MFS = 48000, 40.0, 400.0
N = int(FS * DUR)
TAGS = (4.0, 7.5, 17.5, 40.0)
DEPTH = {"loudness": (0.5, 0.5), "timbre": (0.8, 0.8), "density": (0.8, 0.8), "position": (0.8, 0.8)}


def band(x, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], "bandpass", fs=FS, output="sos"), x, axis=0)


def slope_series(x, seed):
    f = np.fft.rfftfreq(N, 1 / FS)
    rng = np.random.default_rng(seed)
    spec = rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))
    g = np.zeros_like(f); ok = (f >= 0.05) & (f <= 60); g[ok] = f[ok] ** (-x / 2)
    for t in TAGS:
        for h in (1, 2):
            g[np.abs(f - h * t) <= 0.5] = 0
    s = np.fft.irfft(spec * g, N)
    return np.clip(s / (3 * s.std()), -1, 1)


def drive(sig):
    t = np.arange(N) / FS
    if sig.startswith("tag"):
        return np.cos(2 * np.pi * float(sig[3:]) * t)
    return slope_series(float(sig[-1]), int(sig[-1]))


def grains(rate, seed, amp_scale=None):
    rng = np.random.default_rng(seed)
    lam = np.cumsum(rate) / FS
    k = rng.poisson(lam[-1])
    t0 = np.searchsorted(lam, np.sort(rng.uniform(0, lam[-1], k)))
    out = np.zeros(N + 500)
    lens = (rng.uniform(1, 8, k) * FS / 1000).astype(int) + 2
    a = rng.lognormal(0, 0.5, k)
    if amp_scale is not None:
        a = a * amp_scale[np.minimum(t0, N - 1)]
    for i0, m, ai in zip(t0, lens, a):
        s = np.arange(m)
        out[i0:i0 + m] += ai * rng.standard_normal(m) * np.exp(-s / (0.3 * m))
    return band(out[:N], 2000, 9000)


def texture(rate_mod=None, seed=0):
    rng = np.random.default_rng(seed + 100)
    bed = band(rng.standard_normal(N), 200, 2000)
    base = 150.0
    if rate_mod is None:
        g = grains(np.full(N, base), seed)
    else:
        rate = base * np.clip(rate_mod, 0.05, None)
        g = grains(rate, seed, amp_scale=1 / np.sqrt(rate / base))
    g = g / np.sqrt(np.mean(g ** 2)); bed = bed / np.sqrt(np.mean(bed ** 2))
    return 0.8 * g + 0.5 * bed


def surf():
    fs, x = wavfile.read(SURF)
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(1)
    i0 = int(30 * fs)
    x = x[i0:i0 + int(DUR * fs) + 10]
    if fs != FS:
        from scipy.signal import resample_poly
        x = resample_poly(x, FS, fs)
    x = x[:N]
    return x / np.sqrt(np.mean(x ** 2))


def render(base, prop, sig):
    m = drive(sig)
    d = DEPTH[prop][0 if sig.startswith("tag") else 1]
    if prop == "density":
        x = texture(1 + d * m)
        return np.stack([x, x], 1) / np.sqrt(2)
    x = texture() if base == "texture" else surf()
    if prop == "loudness":
        x = x * (1 + d * m)
        return np.stack([x, x], 1) / np.sqrt(2)
    if prop == "timbre":
        lo, hi = band(x, 20, 1500), band(x, 1500, 16000)
        plo, phi = np.mean(lo ** 2), np.mean(hi ** 2)
        w = np.clip(0.5 + 0.5 * d * m, 0.02, 0.98)              # share of power above 1.5 kHz
        y = lo * np.sqrt((1 - w) / plo) + hi * np.sqrt(w / phi)
        y = y / np.sqrt(np.mean(y ** 2))
        return np.stack([y, y], 1) / np.sqrt(2)
    if prop == "position":
        th = (0.5 + 0.5 * d * m) * np.pi / 2                     # 0 = left, pi/2 = right
        return np.stack([x * np.cos(th), x * np.sin(th)], 1)
    raise ValueError(prop)


def measures(y):
    """Envelope measures at MFS Hz."""
    hop = int(FS / MFS)
    nper = 480
    f, t, Z = stft(y.T, FS, nperseg=nper, noverlap=nper - hop, boundary=None, padded=False)
    P = np.abs(Z) ** 2                                          # (2, F, T)
    Pm = P.sum(0)
    tot = Pm.sum(0) + 1e-20
    out = dict(loudness=10 * np.log10(tot), centroid=(f[:, None] * Pm).sum(0) / tot,
               ild=10 * np.log10((P[0].sum(0) + 1e-20) / (P[1].sum(0) + 1e-20)))
    # grain onsets: positive jumps of the 2-9 kHz envelope (1 ms smoothing), counted per measure bin
    hb = band(y.mean(1), 2000, 9000) ** 2
    k = int(0.001 * FS); env = np.convolve(hb, np.ones(k) / k, "same")
    le = np.log(env + 1e-12)
    jump = np.diff(le[::k // 2])
    ons = np.zeros(len(le)); idx = np.where((jump[1:] > 1.0) & (jump[:-1] <= 1.0))[0] * (k // 2)
    ons[idx] = 1
    m = len(out["loudness"])
    rate = np.add.reduceat(ons, np.arange(0, m * hop, hop))[:m] * MFS
    out["onset_rate"] = np.convolve(rate, np.ones(4) / 4, "same")
    return {k_: v[:m] for k_, v in out.items()}


def snr(x, f):
    x = np.asarray(x, float) - np.mean(x)
    if not np.any(x):
        return 0.0
    A = np.abs(np.fft.rfft(x)); q = np.fft.rfftfreq(len(x), 1 / MFS); i = int(np.argmin(np.abs(q - f)))
    return float(A[i] / np.r_[A[i - 11:i - 1], A[i + 2:i + 12]].mean())


def driven(x, m, lo=0.2, hi=8.0):
    """Coherence of a measure with its driver (mean over lo-hi) and the slope of the driver-locked part |Pxy|^2/Pxx."""
    from scipy.signal import csd, coherence
    x = np.asarray(x, float) - np.mean(x)
    nper = int(8 * MFS)
    f, C = coherence(m, x, MFS, nperseg=nper)
    _, Pxy = csd(m, x, MFS, nperseg=nper); _, Pmm = welch(m, MFS, nperseg=nper)
    D = np.abs(Pxy) ** 2 / (Pmm + 1e-30)
    keep = (f >= lo) & (f <= hi)
    for t in TAGS:
        keep &= np.abs(f - t) > 0.6
    if not np.any(D[keep] > 0):
        return dict(coh=0.0, slope=float("nan"))
    return dict(coh=float(C[keep].mean()), slope=float(-np.polyfit(np.log10(f[keep]), np.log10(D[keep] + 1e-30), 1)[0]))


if __name__ == "__main__":
    res = []
    jobs = [("texture", p) for p in DEPTH] + [("surf", p) for p in ("loudness", "timbre", "position")]
    for base, prop in jobs:
        for sig in ("tag7.5", "tag40", "slope1", "slope3"):
            y = render(base, prop, sig)
            ms = measures(y)
            np.savez_compressed(OUT / f"{base}_{prop}_{sig}_measures.npz", **ms)
            r = dict(base=base, prop=prop, sig=sig)
            if sig.startswith("tag"):
                f0 = float(sig[3:]); r["snr"] = {k: snr(v, f0) for k, v in ms.items()}
            else:
                hop = int(FS / MFS); mm = drive(sig)[: len(ms["loudness"]) * hop].reshape(-1, hop).mean(1)
                r["slope"] = {k: driven(v, mm) for k, v in ms.items()}
            res.append(r)
            print(base, prop, sig, {k: (round(v, 1) if not isinstance(v, dict) else (round(v["coh"], 2), round(v["slope"], 2))) for k, v in r.get("snr", r.get("slope", {})).items()}, flush=True)
            if sig in ("tag7.5", "slope1"):
                wavfile.write(OUT / f"{base}_{prop}_{sig}.wav", FS, (0.25 * y / np.abs(y).max() * 32767).astype(np.int16))
    json.dump(res, open(OUT / "props_audio.json", "w"), indent=1)
