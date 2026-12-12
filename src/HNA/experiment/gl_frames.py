"""Frames into PsychoPy by direct texture upload.

``FrameImage`` shows RGB uint8 frames. Assigning an array to
``ImageStim.image`` takes about 10 ms for a 640 by 360 frame and changed the
pixel values in a readback test. ``FrameImage.put`` writes the frame into the
texture of the stimulus in about 1 ms and shows the stored values.

``ClipReader`` reads the frames of a video file in order, from a chosen frame.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["FrameImage", "ClipReader", "as_rgb_u8"]


def as_rgb_u8(fr) -> np.ndarray:
    """A frame as contiguous RGB uint8 with the bottom row first, as OpenGL stores it."""
    a = np.asarray(fr)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    return np.ascontiguousarray(a[::-1, :, :3])


class FrameImage:
    """An image stimulus whose frames are written straight into its texture."""

    def __init__(self, win, first_frame, size_px):
        from PIL import Image
        from psychopy import visual
        fr = np.asarray(first_frame)
        fr = np.repeat(fr[..., None], 3, axis=2) if fr.ndim == 2 else fr
        self.h, self.w = fr.shape[:2]
        self.stim = visual.ImageStim(win, image=Image.fromarray(np.ascontiguousarray(fr[..., :3]).astype(np.uint8)),
                                     size=size_px, units="pix", interpolate=True)

    def put(self, rgb_bottom_first: np.ndarray) -> None:
        import ctypes
        from pyglet import gl as GL
        fr = rgb_bottom_first
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.stim._texID)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, self.w, self.h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE,
                           fr.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))

    def draw(self) -> None:
        self.stim.draw()


class ClipReader:
    """Frames of a video file in order, RGB with the bottom row first."""

    def __init__(self, path):
        import cv2
        self.cv2 = cv2
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(self.path)
        self.last = None

    def seek(self, frame: int) -> None:
        self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, int(frame))

    def next(self) -> np.ndarray:
        ok, fr = self.cap.read()
        if ok:
            self.last = np.ascontiguousarray(fr[::-1, :, ::-1])
        if self.last is None:
            raise RuntimeError(f"{self.path} gave no frame")
        return self.last

    def first(self) -> np.ndarray:
        self.seek(0)
        fr = self.next()[::-1]
        self.seek(0)
        return fr
