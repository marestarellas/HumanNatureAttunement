"""
Frequency tags and 1/f drives carried inside rendered or filmed scenes.

A naturalistic stimulus is a source clip plus two per-frame drives at the
display rate: a tag (a cosine at the tag frequency) and a 1/f series. Each
drive acts on one property of the clip.

- **Image.** ``ImageTagger`` carries a drive in the scene's own light or
  detail. ``light`` modulates the brightest regions, ``glints`` small bright
  specks, ``shimmer`` fine detail at constant mean, ``flutter`` a sub-pixel
  tremble of textured regions, and ``pulse`` the whole frame. Masks come from
  the frame and are low-passed over frames, so they add no flicker of their own.
- **Brightness.** A gain on the frame, ``1 + depth * drive``.
- **Speed.** Playback speed ``1 + depth * drive``. ``source_time`` integrates
  it into source time, and ``FlowRetimer`` draws the source at fractional
  frame positions by optical-flow interpolation.
- **Spatial slope.** ``SpatialSlope`` tilts the amplitude spectrum of the
  frame at constant mean and contrast.

``onef_drive`` makes the 1/f series (exponent, band, notches around the tag
set), ``noise_texture`` and ``DriftingTexture`` make a non-natural control
with the same drives, and ``ClipWriter`` encodes frames all-intra so the
codec adds no rhythm. The read-back checks live in
``HNA.generation.validate`` (``tag_snr``, ``drive_transfer``, ``frame_measures``).
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

__all__ = ["NOTCH", "IMAGE_TAG_DEPTH", "onef_drive", "cosine_tag", "luminance", "smoothstep",
           "ImageTagger", "noise_texture", "DriftingTexture", "source_time", "read_frames",
           "FlowRetimer", "SpatialSlope", "ClipWriter"]

NOTCH = (4.0, 7.5, 9.25, 10.0, 12.0, 17.5, 40.0)
"""Tag frequencies (Hz) kept free of 1/f power by default, with their second harmonics."""

IMAGE_TAG_DEPTH = dict(light=0.35, glints=0.8, shimmer=0.7, flutter=1.6, pulse=0.06)
"""Depths that looked natural in the viewing checks (pulse 6 % at 12 Hz)."""


# --------------------------------------------------------------------------- drives
def onef_drive(n: int, fs: float, x: float, seed: int, fmax: float = 60.0, fmin: float = 0.05,
               notch: Sequence[float] = NOTCH, notch_half_width: float = 0.5,
               harmonics: Sequence[int] = (1, 2)) -> np.ndarray:
    """1/f^x series of ``n`` samples at ``fs``, zero mean, in [-1, 1] with a std of about 1/3.

    Power runs from ``fmin`` to ``fmax`` and is removed within ``notch_half_width``
    of every ``notch`` frequency and its ``harmonics``, so the series leaves the
    tag frequencies free. Values beyond 3 std are clipped.
    """
    f = np.fft.rfftfreq(n, 1 / fs)
    rng = np.random.default_rng(seed)
    spec = rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))
    g = np.zeros_like(f)
    ok = (f >= fmin) & (f <= fmax)
    g[ok] = f[ok] ** (-x / 2)
    for t in notch:
        for h in harmonics:
            g[np.abs(f - h * t) <= notch_half_width] = 0
    s = np.fft.irfft(spec * g, n)
    s = np.clip(s / (3 * s.std()), -1, 1)
    s = s - s.mean()
    return s / max(1.0, np.abs(s).max())


def cosine_tag(n: int, fs: float, f: float) -> np.ndarray:
    """Cosine at ``f`` Hz from sample 0 (the tag phase is pi/2 relative to a sine)."""
    return np.cos(2 * np.pi * f * np.arange(n) / fs)


# --------------------------------------------------------------------------- image tags
def luminance(x: np.ndarray) -> np.ndarray:
    """Rec. 709 luminance of RGB values (last axis)."""
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def smoothstep(x, a: float, b: float):
    t = np.clip((x - a) / max(b - a, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


class ImageTagger:
    """Carries a drive s(t) inside the image of a clip.

    ``frames`` (uint8, T x H x W x 3) set the thresholds of the masks from about
    40 sampled frames. Call the tagger with a float RGB frame in [0, 1] and the
    drive value of that frame; it returns the tagged frame, unclipped.
    """

    METHODS = ("light", "glints", "shimmer", "flutter", "pulse")

    def __init__(self, frames: np.ndarray, method: str, depth: Optional[float] = None, seed: int = 0):
        import cv2
        if method not in self.METHODS:
            raise ValueError(f"unknown image tag method {method!r}")
        self.cv2, self.method = cv2, method
        self.d = IMAGE_TAG_DEPTH[method] if depth is None else depth
        sample = frames[:: max(1, len(frames) // 40)].astype(np.float32) / 255
        L = luminance(sample)
        self.lo, self.hi = np.percentile(L, 75), np.percentile(L, 98)
        hp = L - np.stack([cv2.GaussianBlur(l, (0, 0), 3) for l in L])
        self.g_lo, self.g_hi = np.percentile(hp, 97), np.percentile(hp, 99.7)
        self.mask_prev = None
        if method == "flutter":
            H, W = frames.shape[1:3]
            rng = np.random.default_rng(seed)

            def field():
                n = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 10)
                return n / n.std()
            self.nx, self.ny = field(), field()
            self.gx, self.gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

    def _smooth_mask(self, m):
        self.mask_prev = m if self.mask_prev is None else 0.85 * self.mask_prev + 0.15 * m
        return self.mask_prev

    def __call__(self, x: np.ndarray, s: float) -> np.ndarray:
        cv2, d = self.cv2, self.d
        if self.method == "light":
            m = self._smooth_mask(cv2.GaussianBlur(smoothstep(luminance(x), self.lo, self.hi), (0, 0), 2))
            return x * (1 + d * s * m)[..., None]
        if self.method == "glints":
            L = luminance(x)
            m = smoothstep(L - cv2.GaussianBlur(L, (0, 0), 3), self.g_lo, self.g_hi)
            return x + (d * s * m)[..., None] * np.maximum(x, 0.25)
        if self.method == "shimmer":
            low = cv2.GaussianBlur(x, (0, 0), 1.6)
            return low + (1 + d * s) * (x - low)
        if self.method == "flutter":
            L = luminance(x)
            tex = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 2)), (0, 0), 6)
            m = self._smooth_mask(smoothstep(tex, np.percentile(tex, 40), np.percentile(tex, 90)))
            a = (d * s * m).astype(np.float32)
            return cv2.remap(x, (self.gx + a * self.nx).astype(np.float32), (self.gy + a * self.ny).astype(np.float32),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return x * (1 + d * s)                                          # pulse


# --------------------------------------------------------------------------- non-natural control
def noise_texture(seed: int, n: int = 1024, mean: float = 0.33, sd: float = 0.12, kmax: float = 0.25) -> np.ndarray:
    """Periodic n x n grey noise with a 1/f amplitude spectrum up to ``kmax`` cycles/px (float32 in [0, 1])."""
    rng = np.random.default_rng(seed)
    ky, kx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    kr = np.sqrt(kx ** 2 + ky ** 2)
    kr[0, 0] = 1
    amp = 1 / kr
    amp[0, 0] = 0
    amp[kr > kmax] = 0
    t = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((n, n)))))
    return np.clip(mean + sd * (t - t.mean()) / t.std(), 0, 1).astype(np.float32)


class DriftingTexture:
    """A periodic tile drifting at ``speed_px_s`` along ``direction_deg``, drawn exactly (bilinear remap).

    ``frame(t_src)`` returns the H x W grey view at source time ``t_src`` (s), so
    a speed drive acts through ``source_time``.
    """

    def __init__(self, tile: np.ndarray, size, speed_px_s: float = 45.0, direction_deg: float = 30.0):
        import cv2
        self.cv2 = cv2
        self.n = tile.shape[0]
        self.big = np.tile(tile, (2, 2))
        self.W, self.H = size
        self.speed, self.dir = speed_px_s, np.deg2rad(direction_deg)
        self.GX, self.GY = np.meshgrid(np.arange(self.W, dtype=np.float32), np.arange(self.H, dtype=np.float32))

    def frame(self, t_src: float) -> np.ndarray:
        ox = (self.speed * t_src * np.cos(self.dir)) % self.n
        oy = (self.speed * t_src * np.sin(self.dir)) % self.n
        return self.cv2.remap(self.big, self.GX + np.float32(ox), self.GY + np.float32(oy), self.cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- speed
def source_time(speed: np.ndarray, fs: float) -> np.ndarray:
    """Source time (s) of each display frame under a playback-speed drive sampled at ``fs``."""
    return np.concatenate([[0.0], np.cumsum(speed[:-1] / fs)])


def read_frames(path, size, start_s: Optional[float] = None, duration_s: Optional[float] = None,
                scale_flags: Optional[str] = None) -> np.ndarray:
    """Decode a clip to uint8 RGB frames (T x H x W x 3) at ``size`` = (W, H).

    With ``scale_flags`` (for example ``"area"``) the frames are scaled by a
    filter with those flags, otherwise by the output size option.
    """
    W, H = size
    cmd = ["ffmpeg", "-v", "error"]
    if start_s is not None:
        cmd += ["-ss", str(start_s)]
    cmd += ["-i", str(path)]
    if duration_s is not None:
        cmd += ["-t", str(duration_s)]
    if scale_flags is not None:
        cmd += ["-vf", f"scale={W}:{H}:flags={scale_flags}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    else:
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


class FlowRetimer:
    """Frames of a clip at fractional positions, by DIS optical-flow interpolation.

    ``at(pos)`` returns float RGB in [0, 1] for source frame position ``pos``.
    Between frames j and j + 1 both are warped along the flow (computed at half
    resolution) to the intermediate time and blended. ``interpolate=False``
    holds frame j instead. ``coords64=True`` adds the flow to the pixel grid in
    float64 before rounding the remap coordinates to float32 (the default rounds
    the flow first); the two differ by one grey level on a few pixels.
    """

    def __init__(self, frames: np.ndarray, coords64: bool = False):
        import cv2
        self.cv2, self.frames = cv2, frames
        self.H, self.W = frames.shape[1:3]
        self.GX, self.GY = np.meshgrid(np.arange(self.W, dtype=np.float32), np.arange(self.H, dtype=np.float32))
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.flows = {}
        self.coords64 = coords64

    def flow(self, j: int) -> np.ndarray:
        cv2, W, H = self.cv2, self.W, self.H
        if j not in self.flows:
            a = cv2.resize(cv2.cvtColor(self.frames[j], cv2.COLOR_RGB2GRAY), (W // 2, H // 2))
            b = cv2.resize(cv2.cvtColor(self.frames[j + 1], cv2.COLOR_RGB2GRAY), (W // 2, H // 2))
            self.flows[j] = cv2.resize(self.dis.calc(a, b, None), (W, H)) * 2
            for k in [k for k in self.flows if k < j - 2]:
                del self.flows[k]
        return self.flows[j]

    def _warp(self, img, dx, dy):
        if self.coords64:
            mx, my = (self.GX + dx).astype(np.float32), (self.GY + dy).astype(np.float32)
        else:
            mx, my = self.GX + dx.astype(np.float32), self.GY + dy.astype(np.float32)
        return self.cv2.remap(img, mx, my, self.cv2.INTER_LINEAR, borderMode=self.cv2.BORDER_REFLECT)

    def at(self, pos: float, interpolate: bool = True) -> np.ndarray:
        j = int(pos)
        fr = pos - j
        x0 = self.frames[j].astype(np.float32) / 255
        if not interpolate or fr <= 1e-3:
            return x0
        fl = self.flow(j)
        x1 = self.frames[j + 1].astype(np.float32) / 255
        return ((1 - fr) * self._warp(x0, -fr * fl[..., 0], -fr * fl[..., 1])
                + fr * self._warp(x1, (1 - fr) * fl[..., 0], (1 - fr) * fl[..., 1]))


# --------------------------------------------------------------------------- spatial slope
class SpatialSlope:
    """Tilts the amplitude spectrum of a frame by (k / k0)^(-v), at the frame's mean and contrast."""

    def __init__(self, size, k0: float = 0.05):
        W, H = size
        KY, KX = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
        self.KR = np.sqrt(KX ** 2 + KY ** 2)
        self.KR[0, 0] = 1.0
        self.k0 = k0

    def __call__(self, img: np.ndarray, v: float) -> np.ndarray:
        L0 = luminance(img)
        mu0, sd0 = L0.mean(), L0.std()
        gain = (self.KR / self.k0) ** (-v)
        gain[0, 0] = 1.0
        y = np.stack([np.real(np.fft.ifft2(np.fft.fft2(img[..., c]) * gain)) for c in range(3)], -1)
        L1 = luminance(y)
        return (y - L1.mean()) * (sd0 / max(L1.std(), 1e-6)) + mu0


# --------------------------------------------------------------------------- encoding
class ClipWriter:
    """Writes float RGB frames in [0, 1] to an all-intra H.264 mp4 (every frame a keyframe).

    Frames go to ``<name>.part.mp4``, renamed to ``path`` on a clean close, so an
    interrupted build leaves no file that looks finished.
    """

    def __init__(self, path, size, fps: float, crf: int = 14, preset: str = "fast"):
        self.path = Path(path)
        self.part = self.path.with_suffix(".part.mp4")
        W, H = size
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                   "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
                                   "-g", "1", "-pix_fmt", "yuv420p", "-f", "mp4", str(self.part)], stdin=subprocess.PIPE)

    def write(self, img: np.ndarray) -> None:
        self.p.stdin.write((img * 255 + 0.5).astype(np.uint8).tobytes())

    def close(self) -> Path:
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.part}")
        self.part.replace(self.path)
        return self.path

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.p.stdin.close()
            self.p.wait()
