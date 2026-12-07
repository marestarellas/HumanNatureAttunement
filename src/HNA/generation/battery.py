"""
Stimuli for the frequency-tagging battery (``scripts/acquisition/make_battery.py``).

``im_frequencies``       harmonics and intermodulation terms of two tags
``swift_sequence``       semantic wavelet-induced frequency tagging (SWIFT): one
                         cycle of frames in which an image appears once while
                         local luminance and the energy per scale stay constant
``hft_cycles``           the two image cycles of hierarchical frequency tagging
                         (Gordon et al. 2017), each blended with a noise cycle
``am_tone``              a tone with sinusoidal amplitude modulation at one or two rates
``powerlaw_modulator``   a 1/f^x series scaled to a range (Waschke et al. 2021)
``powerlaw_am_noise``    white noise multiplied by such a series
``tag_scene``            a clip with playback speed and light tagged at two frequencies

SWIFT follows Koenig-Robert and VanRullen (2013) as described in Gordon et al.
(2017): discrete Meyer wavelets, 6 levels, and at each location and scale the
three detail coefficients rotate on a circle through the original vector and
two random vectors of the same length.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .drivers import PowerLawNoise, Sine
from .score import Score

__all__ = ["im_frequencies", "swift_sequence", "hft_cycles", "am_tone", "powerlaw_modulator",
           "powerlaw_am_noise", "add_flutter", "tag_scene", "clip_to_npy", "frame_signals"]


def im_frequencies(f1: float, f2: float, order: int = 3, f_max: float = 45.0) -> Dict[str, float]:
    """Harmonics and intermodulation terms ``n f1 + m f2`` up to ``|n| + |m| = order``."""
    def term(c, name):
        return "" if c == 0 else (name if abs(c) == 1 else f"{abs(c)}{name}")
    out = {}
    for n in range(-order, order + 1):
        for m in range(-order, order + 1):
            if not 0 < abs(n) + abs(m) <= order:
                continue
            f = n * f1 + m * f2
            if not (1e-9 < f <= f_max):
                continue
            pos = [term(c, nm) for c, nm in ((n, "f1"), (m, "f2")) if c > 0]
            neg = [term(c, nm) for c, nm in ((n, "f1"), (m, "f2")) if c < 0]
            out["+".join(pos) + "".join("-" + s for s in neg)] = round(f, 6)
    return dict(sorted(out.items(), key=lambda kv: kv[1]))


# --------------------------------------------------------------------------- SWIFT
def swift_sequence(image: np.ndarray, n_frames: int, seed: int = 0, levels: int = 6, wavelet: str = "dmey",
                   n_harmonics: int = 3) -> np.ndarray:
    """One SWIFT cycle: ``(n_frames, H, W)`` floats, frame 0 is the image.

    ``image`` is a square greyscale array in [0, 1] whose side is a multiple
    of ``2 ** levels``. Each coefficient triple turns ``h`` times per cycle,
    with ``h`` drawn from 1..``n_harmonics``, so all triples line up on the
    image once per cycle.
    """
    import pywt
    rng = np.random.default_rng(seed)
    coeffs = pywt.wavedec2(np.asarray(image, float), wavelet, mode="periodization", level=levels)
    parts = []
    for cH, cV, cD in coeffs[1:]:
        v0 = np.stack([cH, cV, cD], axis=-1)
        norm = np.linalg.norm(v0, axis=-1, keepdims=True)

        def rand():
            r = rng.normal(size=v0.shape)
            return r / np.linalg.norm(r, axis=-1, keepdims=True) * norm
        v1, v2 = rand(), rand()
        axis = np.cross(v1 - v0, v2 - v0)
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True) + 1e-12
        h = rng.integers(1, n_harmonics + 1, size=v0.shape[:-1] + (1,))
        parts.append((v0, axis, h))
    out = np.empty((n_frames,) + np.asarray(image).shape)
    for k in range(n_frames):
        new = [coeffs[0]]
        for v0, u, h in parts:
            th = 2 * np.pi * k / n_frames * h
            v = (v0 * np.cos(th) + np.cross(u, v0) * np.sin(th)
                 + u * np.sum(u * v0, axis=-1, keepdims=True) * (1 - np.cos(th)))
            new.append((v[..., 0], v[..., 1], v[..., 2]))
        out[k] = pywt.waverec2(new, wavelet, mode="periodization")
    return out


def hft_cycles(img_a: np.ndarray, img_b: np.ndarray, n_frames: int, seed: int = 0) -> np.ndarray:
    """Two cycles for hierarchical frequency tagging, ``(2, n_frames, H, W)`` uint8.

    Cycle 0 shows image A at mid-cycle and cycle 1 image B. Each is blended
    half and half with a noise cycle made from the most scrambled frame of
    the other image, so every cycle holds the low-level content of both.
    """
    seq = [swift_sequence(im, n_frames, seed + i) for i, im in enumerate((img_a, img_b))]
    noise = [swift_sequence(s[n_frames // 2], n_frames, seed + 10 + i) for i, s in enumerate(seq)]
    roll = n_frames // 2                                    # image at mid-cycle, scrambled at the joins
    cyc = [0.5 * np.roll(seq[i], roll, axis=0) + 0.5 * noise[1 - i] for i in (0, 1)]
    return (np.clip(np.stack(cyc), 0.0, 1.0) * 255 + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------- sound
def _ramp(x: np.ndarray, fs: int, ms: float = 20.0) -> np.ndarray:
    n = int(fs * ms / 1e3)
    w = np.ones(x.size)
    w[:n] = np.sin(0.5 * np.pi * np.arange(n) / n) ** 2
    w[-n:] = w[:n][::-1]
    return x * w


def am_tone(duration_s: float, am_hz: Sequence[float], carrier_hz: float = 500.0, depth: float = 1.0,
            fs: int = 48000, level: float = 0.25) -> np.ndarray:
    """A tone whose amplitude follows the mean of sines at ``am_hz`` (mono float32).

    The envelope starts at its minimum, ``-cos``, so the tag phase is 0 at the
    first sample for ``sin(2 pi f t - pi / 2)``.
    """
    t = np.arange(int(round(duration_s * fs))) / fs
    env = np.mean([0.5 * (1 - depth * np.cos(2 * np.pi * f * t)) for f in am_hz], axis=0)
    x = env * np.sin(2 * np.pi * carrier_hz * t)
    return (_ramp(x / np.abs(x).max(), fs) * level).astype(np.float32)


def powerlaw_modulator(n: int, fs: float, beta: float, seed: int = 0, f_hi: Optional[float] = None,
                       lo: float = 0.0, hi: float = 1.0, f_lo: Optional[float] = None) -> np.ndarray:
    """``n`` samples of 1/f^beta noise scaled to span ``[lo, hi]``."""
    f_hi = f_hi if f_hi is not None else fs / 2
    d = PowerLawNoise(beta=beta, duration_s=n / fs, seed=seed, f_lo_hz=f_lo, f_hi_hz=min(f_hi, fs / 2),
                      fs_hz=fs, exact_spectrum=False)
    x = np.asarray(d(np.arange(n) / fs), float)
    a, b = np.percentile(x, [0.5, 99.5])
    return lo + (hi - lo) * np.clip((x - a) / (b - a), 0.0, 1.0)


def add_flutter(mod: np.ndarray, fs: float, onset_s: float, rate_hz: float = 7.0, dur_s: float = 0.4,
                depth: float = 0.5) -> np.ndarray:
    """A brief sinusoidal modulation of the series, the detection target of Waschke et al."""
    out = np.array(mod, float)
    i0, n = int(onset_s * fs), int(dur_s * fs)
    t = np.arange(n) / fs
    out[i0:i0 + n] *= 1.0 - depth * 0.5 * (1 - np.cos(2 * np.pi * rate_hz * t))
    return out


def powerlaw_am_noise(mod: np.ndarray, fs_mod: float, fs: int = 48000, seed: int = 0, level: float = 0.12,
                      highpass_hz: float = 200.0) -> np.ndarray:
    """White noise above ``highpass_hz`` multiplied by ``mod`` (mono float32)."""
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(seed)
    n = int(round(mod.size / fs_mod * fs))
    carrier = sosfilt(butter(4, highpass_hz, "highpass", fs=fs, output="sos"), rng.normal(size=n))
    m = np.interp(np.arange(n) / fs, np.arange(mod.size) / fs_mod, mod)
    x = carrier * m
    x = x / np.sqrt(np.mean(x ** 2))
    return (_ramp(np.clip(x * level, -1, 1), fs)).astype(np.float32)


# --------------------------------------------------------------------------- scenes
def clip_to_npy(src, out, duration_s: Optional[float] = None, start_s: float = 0.0,
                size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Decode a clip to ``(N, H, W, 3)`` uint8 in a ``.npy`` file."""
    from .video_io import iter_frames_rgb, probe
    info = probe(src)
    n0 = int(round(start_s * info["fps"]))
    n = int(round(duration_s * info["fps"])) if duration_s else info["n_frames"] - n0
    frames = []
    for i, fr in enumerate(iter_frames_rgb(src, size=size)):
        if i < n0:
            continue
        if len(frames) >= n:
            break
        frames.append(np.asarray(fr, np.uint8))
    arr = np.stack(frames)
    np.save(out, arr)
    return arr


def tag_scene(src, out_npy, duration_s: float, light_hz: Optional[float] = None,
              motion_hz: Optional[float] = None, light_depth: float = 0.2, motion_depth: float = 0.8,
              start_s: float = 0.0, tmp=None) -> dict:
    """Tag a clip: light gain at ``light_hz`` and playback speed at ``motion_hz``.

    Light is ``1 + light_depth sin`` times the image. Speed is
    ``1 + motion_depth sin``, so the frame-to-frame change of the scene rises
    and falls at ``motion_hz`` while its mean brightness stays flat. Writes
    the frames to ``out_npy`` and returns the frame rate and the tag
    frequencies read back from the frames.
    """
    from .channels import modulate_video
    from .video_io import probe
    fps = probe(src)["fps"]
    sc = Score(duration_s=duration_s, fps=fps)
    if light_hz:
        sc.add("image.gain", Sine(freq_hz=light_hz), base=1.0 - light_depth, depth=light_depth, label="light")
    if motion_hz:
        sc.add("time.speed", Sine(freq_hz=motion_hz), base=1.0, depth=motion_depth, lo=0.0, label="motion")
    tmp = Path(tmp or Path(out_npy).with_suffix(".mp4"))
    modulate_video(src, tmp, sc, codec="h264", crf=10, duration_s=duration_s, start_s=start_s)
    arr = clip_to_npy(tmp, out_npy)
    sig = frame_signals(arr)
    out = dict(fps=fps, n_frames=int(arr.shape[0]))
    from .validate import peak_snr
    if light_hz:
        out["light"] = peak_snr(sig["luminance"], fps, light_hz)
        out["light_in_motion"] = peak_snr(sig["frame_diff"], fps, light_hz)
    if motion_hz:
        out["motion"] = peak_snr(sig["frame_diff_norm"], fps, motion_hz)
        out["motion_in_light"] = peak_snr(sig["luminance"], fps, motion_hz)
    return out


def frame_signals(frames: np.ndarray) -> Dict[str, np.ndarray]:
    """Mean luminance and mean absolute frame difference of a frame stack.

    ``frame_diff_norm`` divides each frame by its mean before differencing, so
    a change of overall light leaves it flat.
    """
    lum = np.empty(frames.shape[0])
    diff = np.zeros(frames.shape[0])
    dn = np.zeros(frames.shape[0])
    prev = prev_n = None
    for i in range(frames.shape[0]):
        g = np.asarray(frames[i], np.float32).mean(axis=-1) if frames.ndim == 4 else np.asarray(frames[i], np.float32)
        lum[i] = g.mean()
        gn = g / max(lum[i], 1e-6)
        if prev is not None:
            diff[i] = np.abs(g - prev).mean()
            dn[i] = np.abs(gn - prev_n).mean()
        prev, prev_n = g, gn
    diff[0], dn[0] = diff[1], dn[1]
    return dict(luminance=lum, frame_diff=diff, frame_diff_norm=dn)
