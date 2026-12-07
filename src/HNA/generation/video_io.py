"""
Video reading and writing for the generators.

``VideoWriter`` pipes RGB frames to ffmpeg with one of five presets.

=================  =========  ===============================================
codec              container  use
=================  =========  ===============================================
``h264``           .mp4       stimuli for video players and PsychoPy: every
                              frame a keyframe (all-intra), CRF 16, yuv420p
``h264_lossless``  .mp4       all-intra CRF 0, yuv444p, keeps every pixel
                              value (some players refuse yuv444p)
``ffv1``           .mkv       lossless RGB, for tagged or flickering stimuli
                              that PsychoPy or an engine decodes
``h264_gop``       .mp4       small preview files (default x264 GOP); not
                              for stimuli or analysis
``mp4v``           .mp4       OpenCV's MPEG-4 Part 2 writer, no ffmpeg
                              needed; keyframe every 12 frames
=================  =========  ===============================================

Inter-frame codecs encode keyframes at higher quality than the frames
between them. Frame-difference energy then pulses at the keyframe rate (with
default x264 settings, every 250 frames, 0.12 Hz at 30 fps, inside the
breathing band) and at the P-frame spacing. All-intra and lossless files
carry no such rhythm. Lossy H.264 also smooths frame-to-frame luminance
steps, so flicker and tagging stimuli belong in ``ffv1`` or
``h264_lossless`` files, or are drawn at presentation time.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np

__all__ = ["VideoWriter", "ffmpeg_path", "probe", "iter_frames_rgb"]

CODECS = ("h264", "h264_lossless", "ffv1", "h264_gop", "mp4v")


def ffmpeg_path() -> Optional[str]:
    return os.environ.get("HNA_FFMPEG") or shutil.which("ffmpeg")


class VideoWriter:
    """Write RGB uint8 frames of size ``(width, height)`` at ``fps``."""

    def __init__(self, path, fps: float, size: Tuple[int, int],
                 codec: str = "h264", crf: Optional[int] = None):
        if codec not in CODECS:
            raise ValueError(f"codec must be one of {CODECS}, got {codec!r}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = (int(size[0]), int(size[1]))
        self.codec = codec
        self._proc = None
        self._cv = None
        exe = ffmpeg_path()
        if codec == "mp4v" or exe is None:
            if codec != "mp4v":
                raise RuntimeError(f"codec {codec!r} needs ffmpeg on PATH (or HNA_FFMPEG).")
            import cv2
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                       float(fps), self.size)
            if not self._cv.isOpened():
                raise RuntimeError(f"Could not open writer for {self.path}")
            return
        w, h = self.size
        cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-"]
        pad = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
        if codec == "h264":
            cmd += pad + ["-c:v", "libx264", "-crf", str(16 if crf is None else crf),
                          "-g", "1", "-bf", "0", "-preset", "medium",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        elif codec == "h264_gop":
            cmd += pad + ["-c:v", "libx264", "-crf", str(22 if crf is None else crf),
                          "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        elif codec == "h264_lossless":
            cmd += ["-c:v", "libx264", "-crf", "0", "-g", "1", "-bf", "0",
                    "-preset", "medium", "-pix_fmt", "yuv444p", "-movflags", "+faststart"]
        elif codec == "ffv1":
            cmd += ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]
        cmd.append(str(self.path))
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, rgb: np.ndarray) -> None:
        if rgb.dtype != np.uint8 or rgb.shape[:2] != (self.size[1], self.size[0]):
            raise ValueError(f"expected uint8 frame of shape {(self.size[1], self.size[0], 3)}, "
                             f"got {rgb.dtype} {rgb.shape}")
        if self._cv is not None:
            import cv2
            self._cv.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        else:
            self._proc.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def close(self) -> None:
        if self._cv is not None:
            self._cv.release()
            self._cv = None
        if self._proc is not None:
            self._proc.stdin.close()
            err = self._proc.stderr.read().decode(errors="replace")
            code = self._proc.wait()
            self._proc = None
            if code != 0:
                raise RuntimeError(f"ffmpeg failed ({code}) writing {self.path}: {err}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def probe(path) -> dict:
    """``fps``, ``n_frames``, ``width``, ``height``, ``duration_s`` of a video."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return dict(fps=fps, n_frames=n, width=w, height=h,
                duration_s=n / fps if fps > 0 else float("nan"))


def iter_frames_rgb(path, size: Optional[Tuple[int, int]] = None,
                    max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
    """Yield RGB uint8 frames, resized to ``size=(width, height)`` if given."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    k = 0
    try:
        while max_frames is None or k < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if size is not None and (bgr.shape[1], bgr.shape[0]) != tuple(size):
                bgr = cv2.resize(bgr, tuple(size), interpolation=cv2.INTER_AREA)
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            k += 1
    finally:
        cap.release()
