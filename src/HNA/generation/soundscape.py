"""Sound for the plant scenes, driven by the same series as the picture.

Every layer is a steady texture times an envelope. The texture is noise or a
stream of short noise grains, held at a steady loudness over windows of
``FLAT_S``, so its own fluctuations add nothing slower than about 15 Hz. The
envelope is the drive itself (the wind speed of the video, divided by its
mean), so the loudness of the sound follows the drive sample for sample and
carries its 1/f exponent and its tagged frequencies.

Layers:

=========  ============================================================
wind       low noise 60 to 1200 Hz. Stronger wind brightens it: the band
           above 300 Hz rises against the band below.
leaves     rustle, a stream of 1 to 8 ms clicks of filtered noise. The
           click rate follows the leaf flutter of the video
           (``rate_hz * (f0 + fu U) / (f0 + fu mean U)``).
grass      swish, longer grains (12 to 60 ms) in a lower band.
=========  ============================================================

The click rate and the brightness change the timbre only. The loudness
envelope comes from the drive alone.

Presets give the mix for each Blender look (``tree_below``, ``canopy``,
``sun_flecks``, ``meadow_low``). ``distance`` lowers the top of a layer, for
a tree line or a canopy far above.

Use the target series for the sound and the calibrated series for the video
(``rendered motion = render gain x calibrated drive = target``), so both
carry the target.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

__all__ = ["FS", "FLAT_S", "PRESETS", "soundscape", "layer", "envelope", "check"]

FS = 48000
FLAT_S = 0.06                   # window over which every texture holds a steady loudness

PRESETS: Dict[str, dict] = {
    # gains of wind, leaves and grass, and the top of the leaf band (Hz) for distance
    "tree_below": dict(wind=0.55, leaves=1.0, grass=0.0, leaf_top=9000.0, rate_hz=450.0),
    "canopy": dict(wind=0.35, leaves=1.2, grass=0.0, leaf_top=10000.0, rate_hz=700.0),
    "sun_flecks": dict(wind=0.35, leaves=0.75, grass=0.25, leaf_top=5500.0, rate_hz=350.0),
    "meadow_low": dict(wind=0.7, leaves=0.25, grass=1.0, leaf_top=4000.0, rate_hz=250.0),
}
LEAF_F0, LEAF_FU = 1.0, 0.55     # leaf flutter of the video, Hz and Hz per m/s (wind_tree.state)


def _sos(lo, hi, fs, order=2):
    from scipy.signal import butter
    if lo and hi:
        return butter(order, [lo, min(hi, 0.45 * fs)], "bandpass", fs=fs, output="sos")
    if lo:
        return butter(order, lo, "highpass", fs=fs, output="sos")
    return butter(order, min(hi, 0.45 * fs), "lowpass", fs=fs, output="sos")


def _band(x, lo, hi, fs, order=2):
    from scipy.signal import sosfilt
    return sosfilt(_sos(lo, hi, fs, order), x)


def _flat(x, fs, win_s=FLAT_S):
    """``x`` at a steady loudness: divided by its RMS over ``win_s``, unit RMS overall."""
    from scipy.ndimage import uniform_filter1d
    k = max(3, int(win_s * fs))
    rms = np.sqrt(uniform_filter1d(x * x, k, mode="reflect") + 1e-12)
    y = x / rms
    return y / np.sqrt(np.mean(y * y))


def _grains(n, fs, rate, rng, dur_ms, decay):
    """Poisson stream of noise grains, ``rate`` (per sample, Hz) sets the local density."""
    lam = np.cumsum(rate) / fs
    k = rng.poisson(lam[-1])
    t = np.searchsorted(lam, np.sort(rng.uniform(0, lam[-1], k)))
    out = np.zeros(n + int(dur_ms[1] * fs / 1000) + 1)
    lens = (rng.uniform(*dur_ms, k) * fs / 1000).astype(int) + 2
    amps = rng.lognormal(0.0, 0.6, k)
    for i0, m, a in zip(t, lens, amps):
        s = np.arange(m)
        out[i0:i0 + m] += a * rng.normal(size=m) * np.exp(-s / (decay * m)) * np.minimum(1, s / 24 + 0.05)
    return out[:n]


def layer(kind: str, U_audio: np.ndarray, fs: int = FS, seed: int = 0, top: float = 9000.0,
          rate_hz: float = 450.0) -> np.ndarray:
    """One steady texture (unit RMS) whose timbre follows the wind ``U_audio`` (m/s, one value per sample)."""
    rng = np.random.default_rng(seed)
    n = len(U_audio)
    Um = float(np.mean(U_audio))
    if kind == "wind":
        lo = _flat(_band(rng.normal(size=n), 60.0, 300.0, fs), fs, 0.25)
        hi = _flat(_band(rng.normal(size=n), 300.0, 1200.0, fs), fs, 0.25)
        w = np.clip(U_audio / Um - 0.4, 0.0, 1.6) / 1.6         # brighter as the wind rises
        x = lo + 0.8 * w * hi
    elif kind == "leaves":
        rate = rate_hz * (LEAF_F0 + LEAF_FU * U_audio) / (LEAF_F0 + LEAF_FU * Um)
        x = _band(_grains(n, fs, np.clip(rate, 0.0, None), rng, (1.0, 8.0), 0.3), 1200.0, top, fs)
        x = x + 0.25 * _flat(_band(rng.normal(size=n), 600.0, 0.6 * top, fs), fs)
    elif kind == "grass":
        rate = 1.2 * rate_hz * (LEAF_F0 + LEAF_FU * U_audio) / (LEAF_F0 + LEAF_FU * Um)
        x = _band(_grains(n, fs, np.clip(rate, 0.0, None), rng, (12.0, 60.0), 0.45), 400.0, 5000.0, fs)
    else:
        raise ValueError(f"unknown layer {kind!r}; choose wind, leaves or grass")
    return _flat(x, fs)


def _to_audio(series, fps, n, fs, smooth_hz=14.0):
    from scipy.signal import sosfiltfilt
    y = np.interp(np.arange(n) / fs, np.arange(len(series)) / fps, series)
    return sosfiltfilt(_sos(None, smooth_hz, fs), y)


def soundscape(U, fps: float, look: str = "tree_below", seed: int = 0, fs: int = FS, level: float = 0.15,
               stereo: bool = True, mix: Optional[dict] = None) -> np.ndarray:
    """Sound for a clip driven by the wind speed ``U`` (one value per video frame, m/s).

    Returns float32 samples, ``(n, 2)`` when ``stereo`` (each side its own
    noise, one envelope) or ``(n,)``. The RMS over the clip is ``level``.
    """
    U = np.asarray(U, float)
    if np.any(U < 0):
        raise ValueError("the wind speed must be zero or positive")
    p = dict(PRESETS[look]); p.update(mix or {})
    n = int(round(len(U) / fps * fs))
    Ua = np.clip(_to_audio(U, fps, n, fs), 0.0, None)
    env = Ua / np.mean(Ua)
    chans = []
    for side in range(2 if stereo else 1):
        x = np.zeros(n)
        for li, kind in enumerate(("wind", "leaves", "grass")):
            g = p.get(kind, 0.0)
            if g > 0:
                x += g * layer(kind, Ua, fs, seed * 101 + 10 * li + side, p.get("leaf_top", 9000.0),
                               p.get("rate_hz", 450.0))
        chans.append(x * env)
    x = np.stack(chans, 1) if stereo else chans[0]
    x = x * level / np.sqrt(np.mean(x ** 2))
    x = 0.98 * np.tanh(x / 0.98)
    r = int(0.010 * fs)
    ramp = np.linspace(0, 1, r)
    x[:r] = (x[:r].T * ramp).T
    x[-r:] = (x[-r:].T * ramp[::-1]).T
    return x.astype(np.float32)


def envelope(x, fs: int, fps: float) -> np.ndarray:
    """RMS amplitude of the sound over one frame centred on each frame time (mono mix)."""
    x = np.asarray(x, float)
    if x.ndim == 2:
        x = x.mean(1)
    hop = fs / fps
    w = int(hop)
    n = int(len(x) // hop)
    xp = np.pad(x, (w // 2, w), mode="reflect")
    idx = (np.round(np.arange(n) * hop).astype(int)[:, None] + np.arange(w)[None, :])
    return np.sqrt(np.mean(xp[idx] ** 2, axis=1))


def check(x, fs: int, series, fps: float, band=(0.1, 5.0)) -> dict:
    """How closely the loudness of ``x`` follows ``series``: correlation, coherence and 1/f exponents."""
    from scipy.signal import coherence
    from HNA.core.spectral import spectral_exponent
    e = envelope(x, fs, fps)
    s = np.asarray(series, float)[: len(e)]
    e = e[: len(s)]
    f, c = coherence(s - s.mean(), e - e.mean(), fps, nperseg=int(10 * fps))
    m = (f >= band[0]) & (f <= band[1])
    return dict(r=float(np.corrcoef(s, e)[0, 1]), coherence=float(c[m].mean()),
                series_exponent=float(spectral_exponent(s, fps, *band, win_s=10.0)),
                sound_exponent=float(spectral_exponent(e, fps, *band, win_s=10.0)))
