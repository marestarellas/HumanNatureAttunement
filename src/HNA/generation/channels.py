"""
Image and time channels: score tracks that act on rendered or filmed video.

Image targets have the form ``image.<op>`` (whole frame) or
``image.<region>.<op>`` (one region, given as a mask).

=============  =======  ==================================================
op             neutral  effect
=============  =======  ==================================================
``gain``       1        multiplies light intensity, in linear light (as a
                        change of illumination would)
``warmth``     0        shifts colour temperature, red up and blue down by
                        the value, in linear light
``contrast``   1        scales deviations from the region's mean luma
``saturation`` 1        scales deviations from each pixel's luma
=============  =======  ==================================================

The time target ``time.speed`` sets the playback speed of footage (1 is
real time). Source time is the integral of the speed, and frames between
two source frames are blended.

``FrameModulator.apply(frame, t)`` transforms one frame. The offline path
(``modulate_video``) and a presentation loop (PsychoPy, one call per screen
refresh) use the same function, so a stimulus drawn live matches its
offline render frame for frame.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .score import Score, Track, write_sidecar
from .video_io import VideoWriter, probe

__all__ = ["IMAGE_OPS", "parse_image_target", "horizon_masks", "rect_mask",
           "mask_from_image", "srgb_to_linear", "linear_to_srgb",
           "FrameModulator", "source_time", "modulate_video"]

IMAGE_OPS = {"gain": 1.0, "warmth": 0.0, "contrast": 1.0, "saturation": 1.0}
_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def parse_image_target(target: str) -> Tuple[Optional[str], str]:
    parts = target.split(".")
    if parts[0] != "image" or len(parts) not in (2, 3):
        raise ValueError(f"image target must be image.<op> or image.<region>.<op>: {target!r}")
    region, op = (None, parts[1]) if len(parts) == 2 else (parts[1], parts[2])
    if op not in IMAGE_OPS:
        raise ValueError(f"unknown image op {op!r} in {target!r}; use one of {sorted(IMAGE_OPS)}")
    return region, op


# ---------------------------------------------------------------------------
# Region masks (float arrays in [0, 1], any size, resized to the frame)
# ---------------------------------------------------------------------------

def horizon_masks(width: int, height: int, horizon_frac: float = 0.42,
                  feather_frac: float = 0.02,
                  names: Tuple[str, str] = ("sky", "sea")) -> Dict[str, np.ndarray]:
    """Two masks split at a horizontal line ``horizon_frac`` down the image."""
    y = (np.arange(height) + 0.5) / height
    f = max(feather_frac, 1e-6)
    above = np.clip((horizon_frac - y) / f + 0.5, 0.0, 1.0).astype(np.float32)
    m = np.repeat(above[:, None], width, axis=1)
    return {names[0]: m, names[1]: 1.0 - m}


def rect_mask(width: int, height: int, box: Tuple[float, float, float, float],
              feather_frac: float = 0.01) -> np.ndarray:
    """Mask of a rectangle ``box=(x0, y0, x1, y1)`` in image fractions."""
    x = (np.arange(width) + 0.5) / width
    y = (np.arange(height) + 0.5) / height
    f = max(feather_frac, 1e-6)
    x0, y0, x1, y1 = box
    mx = np.clip(np.minimum(x - x0, x1 - x) / f + 0.5, 0, 1)
    my = np.clip(np.minimum(y - y0, y1 - y) / f + 0.5, 0, 1)
    return (my[:, None] * mx[None, :]).astype(np.float32)


def mask_from_image(path, width: Optional[int] = None,
                    height: Optional[int] = None) -> np.ndarray:
    """Grey-level image (white = inside) as a mask."""
    import cv2
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    if width and height:
        g = cv2.resize(g, (width, height), interpolation=cv2.INTER_AREA)
    return (g.astype(np.float32) / 255.0)


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(np.asarray(lin, dtype=np.float32), 0.0, None)
    return np.where(lin <= 0.0031308, 12.92 * lin,
                    1.055 * np.power(lin, 1 / 2.4) - 0.055).astype(np.float32)


def _op(x: np.ndarray, op: str, v: float, mask: Optional[np.ndarray]) -> np.ndarray:
    if op == "gain":
        return linear_to_srgb(srgb_to_linear(x) * np.float32(v))
    if op == "warmth":
        w = float(np.clip(v, -0.9, 0.9))
        scale = np.array([1 + w, 1.0, 1 - w], dtype=np.float32)
        return linear_to_srgb(srgb_to_linear(x) * scale)
    luma = x @ _LUMA
    if op == "contrast":
        if mask is None:
            m0 = float(luma.mean())
        else:
            m0 = float((luma * mask).sum() / max(mask.sum(), 1e-6))
        return m0 + np.float32(v) * (x - m0)
    if op == "saturation":
        return luma[..., None] + np.float32(v) * (x - luma[..., None])
    raise ValueError(op)


class FrameModulator:
    """Apply the image tracks of a score to frames.

    ``regions`` maps region names to masks. Masks of another size are
    resized to the frame on first use.
    """

    def __init__(self, score: Score, regions: Optional[Dict[str, np.ndarray]] = None):
        self.regions = dict(regions or {})
        self.items = []
        for tr in score.tracks:
            if not tr.target.startswith("image."):
                continue
            region, op = parse_image_target(tr.target)
            if region is not None and region not in self.regions:
                raise ValueError(f"track {tr.target!r} names region {region!r}; "
                                 f"pass it in regions= (have {sorted(self.regions)})")
            self.items.append((tr, region, op))
        self._cache: Dict[Tuple[str, int, int], np.ndarray] = {}

    def __bool__(self) -> bool:
        return bool(self.items)

    def _mask(self, name: str, h: int, w: int) -> np.ndarray:
        key = (name, h, w)
        if key not in self._cache:
            m = np.asarray(self.regions[name], dtype=np.float32)
            if m.shape != (h, w):
                import cv2
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            self._cache[key] = np.clip(m, 0, 1)
        return self._cache[key]

    def values(self, t: float) -> Dict[str, float]:
        return {tr.target: float(tr(t)) for tr, _, _ in self.items}

    def apply(self, rgb: np.ndarray, t: float) -> np.ndarray:
        """Return the frame at time ``t`` (RGB uint8 in, RGB uint8 out)."""
        if not self.items:
            return rgb
        h, w = rgb.shape[:2]
        x = rgb.astype(np.float32) / 255.0
        for tr, region, op in self.items:
            v = float(tr(t))
            if abs(v - IMAGE_OPS[op]) < 1e-9:
                continue
            m = None if region is None else self._mask(region, h, w)
            y = _op(x, op, v, m)
            x = y if m is None else x + (y - x) * m[..., None]
        return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------
# Footage
# ---------------------------------------------------------------------------

def source_time(speed: Track, duration_s: float, fs: float = 1000.0):
    """Return ``tau(t)``, the source time reached after ``t`` seconds of output."""
    tt = np.arange(0.0, duration_s + 2.0 / fs, 1.0 / fs)
    s = np.clip(np.asarray(speed(tt), dtype=np.float64), 0.0, None)
    tau = np.concatenate([[0.0], np.cumsum(0.5 * (s[1:] + s[:-1]) / fs)])
    return lambda t: np.interp(t, tt, tau)


def modulate_video(src, out, score: Score,
                   regions: Optional[Dict[str, np.ndarray]] = None,
                   codec: str = "h264", crf: Optional[int] = None,
                   duration_s: Optional[float] = None, start_s: float = 0.0,
                   size: Optional[Tuple[int, int]] = None,
                   sidecar: bool = True) -> dict:
    """Apply a score's ``time.speed`` and image tracks to a video file.

    The output keeps the source frame rate. ``size=(width, height)`` resizes
    before the image channels act. Raises ``ValueError`` when the speed track
    needs more footage than the source holds after ``start_s``.
    """
    import cv2
    info = probe(src)
    fps = info["fps"]
    dur = float(duration_s if duration_s is not None else score.duration_s)
    n_out = int(round(dur * fps))
    retime = "time.speed" in score
    tau = source_time(score["time.speed"], dur) if retime else (lambda t: np.asarray(t))
    t_out = np.arange(n_out) / fps
    pos = (start_s + np.asarray(tau(t_out))) * fps          # source frame position
    last_needed = int(np.floor(pos[-1])) + (1 if retime else 0)
    if last_needed >= info["n_frames"]:
        raise ValueError(f"score needs source frame {last_needed} "
                         f"({(last_needed + 1) / fps:.1f} s), {src} has "
                         f"{info['n_frames']} frames ({info['duration_s']:.1f} s).")
    w, h = size or (info["width"], info["height"])
    mod = FrameModulator(score, regions)
    cap = cv2.VideoCapture(str(src))

    def read():
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"could not read frame from {src}")
        if (bgr.shape[1], bgr.shape[0]) != (w, h):
            bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    cur_i, cur, nxt = 0, read(), None
    try:
        with VideoWriter(out, fps, (w, h), codec=codec, crf=crf) as wr:
            for k in range(n_out):
                p = pos[k]
                i = int(np.floor(p + 1e-9))
                frac = p - i
                while cur_i < i:
                    cur = nxt if nxt is not None else read()
                    nxt = None
                    cur_i += 1
                if retime and frac > 1e-3:
                    if nxt is None:
                        nxt = read()
                    frame = (1 - frac) * cur + frac * nxt
                else:
                    frame = cur
                rgb = (frame + 0.5).astype(np.uint8)
                wr.write(mod.apply(rgb, t_out[k]))
    finally:
        cap.release()
    result = dict(out=str(out), fps=fps, n_frames=n_out, size=(w, h),
                  source_used_s=float(pos[-1] / fps - start_s), retimed=retime)
    if sidecar:
        write_sidecar(out, score, source=str(src), start_s=start_s, codec=codec,
                      fps=fps, size=[w, h], retimed=retime)
    return result
