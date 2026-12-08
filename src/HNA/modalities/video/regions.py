"""Time courses of a video per region of the frame.

``region_signals(path, ...)`` measures, at every frame and in every region,

- ``luminance``: mean grey level (0 to 1),
- ``contrast``: SD of the grey level inside the region,
- ``saturation``: mean colour saturation (0 to 1),
- ``frame_diff``: mean absolute change from the previous frame (motion energy),
- ``flow_mag``: mean optical-flow speed in pixels per frame of the analysed
  image (with ``flow=True``).

Regions come from one of three arguments.

- ``grid=(rows, cols)``: equal tiles, named ``r0c0`` (top left) to
  ``r<rows-1>c<cols-1>``.
- ``patch_frac=0.25`` or ``patch_px=48``: square tiles whose side is a
  fraction of the frame height, or a number of pixels of the analysed image
  (long side ``target_long``). Tiles that would cross the right or bottom
  edge are left out, so every tile has the same size.
- ``regions={"sky": (0, 0, 1, 0.4), "water": (0, 0.4, 1, 1)}``: named boxes
  ``(x0, y0, x1, y1)`` in fractions of the frame, origin at the top left. A
  value can also be a boolean mask (any size, resized to the analysed image)
  or an array of one box per frame, for a region that moves, such as a window
  around a gaze position.

Boxes may overlap. The whole frame is added as region ``frame`` with
``include_frame=True``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = ["RegionResult", "region_signals", "grid_boxes", "patch_boxes", "MEASURES"]

MEASURES = ("luminance", "contrast", "saturation", "frame_diff", "flow_mag")
Box = Tuple[float, float, float, float]


@dataclass
class RegionResult:
    fs: float
    names: List[str]
    signals: Dict[str, np.ndarray]                 # measure -> (T, n_regions)
    boxes: Dict[str, Optional[Box]]                # None for masks and moving boxes
    grid_shape: Optional[Tuple[int, int]] = None   # (rows, cols) when the regions form a grid
    image_size: Tuple[int, int] = (0, 0)           # (width, height) of the analysed image
    meta: dict = field(default_factory=dict)

    def map(self, measure: str, values: Optional[np.ndarray] = None) -> np.ndarray:
        """Per-region numbers as a ``(rows, cols)`` image, for a grid. ``values``
        defaults to the time mean of ``measure``."""
        if self.grid_shape is None:
            raise ValueError("map needs regions that form a grid")
        v = np.nanmean(self.signals[measure], axis=0) if values is None else np.asarray(values, float)
        n = self.grid_shape[0] * self.grid_shape[1]
        return v[:n].reshape(self.grid_shape)


def grid_boxes(rows: int, cols: int) -> Dict[str, Box]:
    """Equal tiles of a ``rows`` by ``cols`` grid, as named boxes."""
    if rows < 1 or cols < 1:
        raise ValueError("grid needs at least one row and one column")
    return {f"r{r}c{c}": (c / cols, r / rows, (c + 1) / cols, (r + 1) / rows)
            for r in range(rows) for c in range(cols)}


def patch_boxes(width: int, height: int, patch_px: int) -> Tuple[Dict[str, Box], Tuple[int, int]]:
    """Square tiles of ``patch_px`` pixels on an image of ``width`` by ``height``."""
    patch_px = int(patch_px)
    rows, cols = height // patch_px, width // patch_px
    if rows < 1 or cols < 1:
        raise ValueError(f"a patch of {patch_px} px is larger than the analysed image ({width}x{height})")
    boxes = {f"r{r}c{c}": (c * patch_px / width, r * patch_px / height,
                           (c + 1) * patch_px / width, (r + 1) * patch_px / height)
             for r in range(rows) for c in range(cols)}
    return boxes, (rows, cols)


def _slice(box, w, h):
    x0, y0, x1, y1 = (float(v) for v in box)
    if not (0 <= x0 < x1 <= 1 + 1e-9 and 0 <= y0 < y1 <= 1 + 1e-9):
        raise ValueError(f"box {tuple(box)} must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    xs, xe = int(round(x0 * w)), int(round(x1 * w))
    ys, ye = int(round(y0 * h)), int(round(y1 * h))
    return slice(ys, max(ye, ys + 1)), slice(xs, max(xe, xs + 1))


def region_signals(path, regions: Optional[dict] = None, grid: Optional[Tuple[int, int]] = None,
                   patch_frac: Optional[float] = None, patch_px: Optional[int] = None,
                   target_long: int = 192, stride: int = 1, max_frames: Optional[int] = None,
                   flow: bool = True, include_frame: bool = False,
                   measures: Sequence[str] = MEASURES) -> RegionResult:
    """Per-region time courses of a video (see the module docstring)."""
    import cv2
    from ._common import iter_frames, probe_video
    given = [a is not None for a in (regions, grid, patch_frac, patch_px)]
    if sum(given) != 1:
        raise ValueError("pass exactly one of regions, grid, patch_frac, patch_px")
    measures = tuple(m for m in measures if flow or m != "flow_mag")
    unknown = set(measures) - set(MEASURES)
    if unknown:
        raise ValueError(f"unknown measures {sorted(unknown)}, known: {MEASURES}")
    meta = probe_video(str(path))
    fs = float(meta.fps) / stride

    spec: Dict[str, object] = {}
    grid_shape = None
    names: List[str] = []
    sel: List[object] = []
    cols: Dict[str, List[np.ndarray]] = {m: [] for m in measures}
    prev = None
    w = h = 0
    for k, (_, gray, bgr) in enumerate(iter_frames(str(path), target_long, stride, max_frames)):
        if k == 0:
            h, w = gray.shape
            if grid is not None:
                spec, grid_shape = dict(grid_boxes(*grid)), (int(grid[0]), int(grid[1]))
            elif patch_frac is not None or patch_px is not None:
                px = int(patch_px) if patch_px is not None else max(1, int(round(float(patch_frac) * h)))
                spec, grid_shape = patch_boxes(w, h, px)
                spec = dict(spec)
            else:
                spec = dict(regions)
            if include_frame:
                spec["frame"] = (0.0, 0.0, 1.0, 1.0)
            for name, r in spec.items():
                a = np.asarray(r)
                if a.dtype == bool or (a.ndim == 2 and a.shape[1] != 4):
                    m = cv2.resize(a.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    if not m.any():
                        raise ValueError(f"mask of region {name!r} is empty")
                    sel.append(("mask", m))
                elif a.ndim == 2:
                    sel.append(("moving", a.astype(float)))
                else:
                    sel.append(("box", _slice(a, w, h)))
                names.append(name)
        g = gray.astype(np.float32) / 255.0
        need_sat = "saturation" in measures
        if need_sat:
            b = bgr.astype(np.float32) / 255.0
            mx, mn = b.max(axis=2), b.min(axis=2)
            sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
        diff = np.abs(g - prev) if prev is not None else np.zeros_like(g)
        if "flow_mag" in measures:
            if prev is not None:
                fl = cv2.calcOpticalFlowFarneback((prev * 255).astype(np.uint8), gray, None,
                                                  0.5, 3, 15, 3, 5, 1.2, 0)
                mag = np.hypot(fl[..., 0], fl[..., 1])
            else:
                mag = np.zeros_like(g)
        row = {m: np.empty(len(sel), np.float32) for m in measures}
        for i, (kind, s) in enumerate(sel):
            if kind == "moving":
                s = _slice(s[min(k, len(s) - 1)], w, h)
            pick = (lambda a: a[s])
            if "luminance" in row:
                row["luminance"][i] = pick(g).mean()
            if "contrast" in row:
                row["contrast"][i] = pick(g).std()
            if "saturation" in row:
                row["saturation"][i] = pick(sat).mean()
            if "frame_diff" in row:
                row["frame_diff"][i] = pick(diff).mean()
            if "flow_mag" in row:
                row["flow_mag"][i] = pick(mag).mean()
        for m in measures:
            cols[m].append(row[m])
        prev = g
    if not names:
        raise IOError(f"no frame read from {path}")
    signals = {m: np.vstack(v).astype(np.float64) for m, v in cols.items()}
    for m in ("frame_diff", "flow_mag"):          # the first frame has no predecessor
        if m in signals and len(signals[m]) > 1:
            signals[m][0] = signals[m][1]
    boxes = {n: (tuple(float(v) for v in spec[n]) if kind == "box" else None)
             for n, (kind, _) in zip(names, sel)}
    return RegionResult(fs=fs, names=names, signals=signals, boxes=boxes, grid_shape=grid_shape,
                        image_size=(w, h), meta={"path": str(path), "target_long": target_long})
