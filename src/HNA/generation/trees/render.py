"""
NumPy/OpenCV renderer for trees in wind.

Frames are drawn on a canvas ``supersample`` times the output size and
reduced with area averaging, which antialiases edges and keeps sub-pixel
motion. Leaves are drawn in batches with ``cv2.fillPoly`` (antialiased,
fractional coordinates), grouped by depth layer, colour variant and shade
bin: back leaves, then the branches, then the middle and front leaves.

Two backgrounds:

- ``meadow``: sky gradient with drifting clouds, two ridges of distant
  hills and tree line with aerial perspective, a grass field with soft tree
  shadows and grass blades that bend in the wind.
- ``canopy``: the sky seen from under a crown, with the sun disc and its
  glow. Leaves are lit from behind (bright yellow-green where one leaf
  layer covers the sky, dark where several overlap), and branches read as
  silhouettes. Moving leaves cover and uncover the sun.
- ``forest``: the inside of a wood. Hazy light behind three depth layers
  of trunks and foliage, a forest floor with sun flecks, and light shafts
  in the haze. Flecks and shafts follow the sway of a few canopy
  oscillators, so their rhythm is the rhythm of the wind.
- ``bokeh``: out-of-focus foliage and sky behind a close-up, as blurred
  discs of light that follow the same canopy oscillators.

Every moving texture is either a bounded displacement of a fixed field or
a sample of a lattice noise with an unbounded domain (``_drift_noise``),
so no field wraps during a clip.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .structure import TreeStructure
from .dynamics import OscillatorBank

__all__ = ["Placement", "Scene"]

_LEAF = np.array([(0.5, 0.0), (0.24, 0.17), (-0.16, 0.18), (-0.5, 0.0),
                  (-0.16, -0.18), (0.24, -0.17)], dtype=np.float32)
# small leaves (under about 14 canvas pixels) use a 4-point leaf, which fills faster
_LEAF4 = np.array([(0.5, 0.0), (0.0, 0.2), (-0.5, 0.0), (0.0, -0.2)], dtype=np.float32)
_LEAF_ROUND = np.array([(0.5, 0.0), (0.27, 0.27), (-0.08, 0.38), (-0.40, 0.25), (-0.46, 0.0),
                        (-0.40, -0.25), (-0.08, -0.38), (0.27, -0.27)], dtype=np.float32)
_LEAF_LANCE = np.array([(0.5, 0.0), (0.12, 0.085), (-0.28, 0.07), (-0.5, 0.0),
                        (-0.28, -0.07), (0.12, -0.085)], dtype=np.float32)
_LEAF_LOBED = np.array([(0.5, 0.0), (0.22, 0.12), (0.30, 0.40), (0.02, 0.24), (-0.24, 0.42),
                        (-0.26, 0.14), (-0.5, 0.0), (-0.26, -0.14), (-0.24, -0.42),
                        (0.02, -0.24), (0.30, -0.40), (0.22, -0.12)], dtype=np.float32)
_LEAF_SPRAY = np.array([(0.5, 0.0), (0.12, 0.10), (-0.38, 0.13), (-0.5, 0.0),
                        (-0.38, -0.13), (0.12, -0.10)], dtype=np.float32)
# each leaf shape has an outline for large leaves and a 4-point outline for small ones
_TEMPLATES = {
    "ovate": (_LEAF, _LEAF4),
    "round": (_LEAF_ROUND, np.array([(0.5, 0.0), (0.0, 0.36), (-0.46, 0.0), (0.0, -0.36)], np.float32)),
    "lance": (_LEAF_LANCE, np.array([(0.5, 0.0), (0.0, 0.085), (-0.5, 0.0), (0.0, -0.085)], np.float32)),
    "lobed": (_LEAF_LOBED, np.array([(0.5, 0.0), (0.0, 0.40), (-0.5, 0.0), (0.0, -0.40)], np.float32)),
    "needle": (_LEAF_SPRAY, np.array([(0.5, 0.0), (-0.12, 0.12), (-0.5, 0.0), (-0.12, -0.12)], np.float32)),
}
_DETAIL_PX = 44.0  # median leaf length on the canvas from which leaves get a midrib and two tones


def _detail_outline(shape: str, n: int = 9) -> np.ndarray:
    """Smooth outline of one leaf for close-ups (upper edge from tip to base, then the lower edge)."""
    t = np.linspace(0.0, 1.0, n)
    x = 0.5 - t
    if shape == "round":
        w = 0.40 * np.sin(np.pi * t) ** 0.55 * (1.0 - 0.25 * (1 - t) ** 3)
    elif shape == "lance":
        w = 0.10 * np.sin(np.pi * t ** 0.8) ** 0.8
    elif shape == "lobed":
        w = 0.30 * np.sin(np.pi * t) ** 0.5 * (1.0 + 0.45 * np.cos(5 * np.pi * t))
        w = np.maximum(w, 0.0)
    else:
        w = 0.21 * np.sin(np.pi * t ** 0.72) ** 0.75
    w[0] = w[-1] = 0.0
    up = np.c_[x, w]
    return np.concatenate([up, np.c_[x[-2:0:-1], -w[-2:0:-1]]]).astype(np.float32)


def _hash01(ix, iy, seed):
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 2147483647).astype(np.uint64)
    h = (h ^ (h >> np.uint64(13))) * np.uint64(1274126177)
    h = h ^ (h >> np.uint64(16))
    return (h & np.uint64(0xFFFFFF)).astype(np.float32) / np.float32(0xFFFFFF)


def _drift_noise(x, y, seed: int, octaves: int = 3):
    """Smooth noise in [0, 1] at any coordinates, from a hashed integer lattice.

    The lattice covers the whole plane, so a field that drifts along ``x``
    shows new values for as long as the clip runs.
    """
    out = np.zeros(np.broadcast(x, y).shape, np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        xs, ys = x * 2 ** o, y * 2 ** o
        ix, iy = np.floor(xs), np.floor(ys)
        fx, fy = (xs - ix).astype(np.float32), (ys - iy).astype(np.float32)
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        a, b = _hash01(ix, iy, seed + o), _hash01(ix + 1, iy, seed + o)
        c, d = _hash01(ix, iy + 1, seed + o), _hash01(ix + 1, iy + 1, seed + o)
        out += amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        tot += amp
        amp *= 0.5
    return out / tot


_NB = 12          # shade bins
_SHIFT = 4        # fractional bits for cv2 coordinates
_ONE = float(1 << _SHIFT)


@dataclass
class Placement:
    structure: TreeStructure
    x_m: float = 0.0          # scene position of the root
    y_m: float = 0.0
    scale: float = 1.0        # drawing scale (smaller for distant trees)
    fog: float = 0.0          # aerial perspective, 0 near to 1 at the horizon
    osc: slice = field(default_factory=lambda: slice(0, 0))
    leaf_bank: np.ndarray = None
    leaf_phase: np.ndarray = None
    colors: Optional[tuple] = None       # leaf colours of this tree (scene colours when None)
    bark_color: Optional[tuple] = None   # bark colour of this tree (scene colour when None)
    marks: Optional[dict] = None         # dark marks across the bark (pale-barked trees)


def _fbm2(h, w, rng, octaves=5, base=4, periodic_x=True):
    """Smooth 2-D noise in [0, 1] (periodic along x)."""
    import cv2
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        gx = base * 2 ** o
        gy = max(2, int(round(gx * h / w)))
        g = rng.random((gy + 1, gx + 1)).astype(np.float32)
        if periodic_x:
            g[:, -1] = g[:, 0]
        up = cv2.resize(g, (w + w // gx, h + h // gy), interpolation=cv2.INTER_CUBIC)[:h, :w]
        out += amp * up
        tot += amp
        amp *= 0.55
    out /= tot
    out -= out.min()
    out /= max(out.max(), 1e-6)
    return out


def _fbm1(n, rng, octaves=5, base=3):
    x = np.zeros(n)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        k = base * 2 ** o
        g = rng.normal(0, 1, k + 1)
        x += amp * np.interp(np.linspace(0, k, n), np.arange(k + 1), g)
        tot += amp
        amp *= 0.5
    return x / tot


def _mix(a, b, f):
    return np.asarray(a, np.float32) * (1 - f) + np.asarray(b, np.float32) * f


class Scene:
    """Trees, background and grass for one clip."""

    def __init__(self, placements: List[Placement], camera: dict, background: str,
                 resolution: Tuple[int, int], supersample: int, sky, leaves, sun,
                 dynamics, seed: int = 0, grass: bool = True, n_flutter: int = 48):
        import cv2
        self.cv2 = cv2
        self.pl = placements
        self.bg_kind = background
        self.W, self.H = int(resolution[0]), int(resolution[1])
        self.ss = int(supersample)
        self.W2, self.H2 = self.W * self.ss, self.H * self.ss
        self.sky, self.leaves, self.sun, self.dyn = sky, leaves, sun, dynamics
        self.rng = np.random.default_rng(seed + 3)
        self.rng_seed = int(seed)
        self.mist = float(np.clip(getattr(sky, "mist", 0.0), 0.0, 1.5))
        self.view_w = float(camera["view_w_m"])
        self.scale = self.W2 / self.view_w
        self.cx = float(camera.get("cx_m", 0.0))
        gf = float(camera.get("ground_frac", 0.88))
        self.cy = (gf - 0.5) * self.H2 / self.scale + float(camera.get("cy_m", 0.0))
        self.horizon = int(round(float(camera.get("horizon_frac", 0.64)) * self.H2))
        self.light = np.asarray(getattr(sun, "direction", (-0.55, 0.83)), float)
        self.light /= np.linalg.norm(self.light)
        self.n_flutter = n_flutter
        for p in self.pl:
            n = p.structure.n_leaves
            p.leaf_bank = self.rng.integers(0, n_flutter, n)
            p.leaf_phase = self.rng.uniform(0, 2 * np.pi, n).astype(np.float32)
        self.warm = np.float32(1.0) - np.float32(max(float(getattr(sun, "warmth", 0.0)), 0.0)) \
            * np.array([0.0, 0.20, 0.52], np.float32)
        self.dof = float(camera.get("dof_frac", 0.0)) * self.W2
        self.bgosc = None
        self._fall = (None, None)
        self._snow = (None, None)
        self._run = (None, None)
        marks = float(getattr(leaves, "bark_marks", 0.0))
        if marks > 0:
            for p in self.pl:
                self._build_marks(p, marks)
        if background == "canopy":
            self._build_canopy_bg()
            self.grass = None
        elif background == "forest":
            self._build_forest_bg()
            self.grass = self._build_grass(density=0.10, height=1.3) if grass else None
        elif background == "bokeh":
            self._build_bokeh_bg()
            self.grass = None
        else:
            self._build_meadow_bg()
            self.grass = self._build_grass() if grass else None

    # ------------------------------------------------------------------
    # coordinates
    def to_canvas(self, p: Placement, xy: np.ndarray) -> np.ndarray:
        X = (p.x_m + p.scale * xy[..., 0] - self.cx) * self.scale + self.W2 / 2
        Y = self.H2 / 2 - (p.y_m + p.scale * xy[..., 1] - self.cy) * self.scale
        return np.stack([X, Y], axis=-1)

    def canvas_to_world_x(self, X):
        return (X - self.W2 / 2) / self.scale + self.cx

    # ------------------------------------------------------------------
    # oscillators
    def oscillator_bank(self, n_cells: int = 8) -> OscillatorBank:
        f, z, c, g, x, cell = [], [], [], [], [], []
        dyn = self.dyn
        start = 0
        xs_all = [p.x_m + p.scale * p.structure.branch_mid[:, 0] for p in self.pl]
        xmin = min(float(v.min()) for v in xs_all) if xs_all else 0.0
        xmax = max(float(v.max()) for v in xs_all) if xs_all else 1.0
        for p, xs in zip(self.pl, xs_all):
            st = p.structure
            rng = np.random.default_rng(st.n_segments + 17)
            o = st.branch_order.astype(float)
            frac = o / max(st.shape.orders, 1)
            fn = dyn.trunk_hz * (dyn.twig_hz / dyn.trunk_hz) ** frac
            fn = fn * rng.uniform(0.85, 1.15, fn.size)
            # smaller trees sway faster (about 1/height^0.7)
            fn = fn * (12.0 / st.shape.height_m) ** 0.7
            comp = 0.022 + 0.055 * frac
            if st.branch_fn is not None and np.isfinite(st.branch_fn).any():
                fn = np.where(np.isfinite(st.branch_fn), st.branch_fn, fn)
            if st.branch_flex is not None and np.any(st.branch_flex != 1.0):
                comp = comp * st.branch_flex
            f.append(fn)
            z.append(dyn.damping * (1.0 + 0.4 * frac))
            c.append(comp)
            g.append(-np.sin(st.branch_angle))
            x.append(xs)
            ys = p.y_m + p.scale * st.branch_mid[:, 1]
            ccx = np.clip(((xs - xmin) / max(xmax - xmin, 1e-6) * (n_cells // 2)).astype(int), 0, n_cells // 2 - 1)
            ccy = (ys > p.y_m + p.scale * st.shape.height_m * 0.6).astype(int)
            cell.append(ccx * 2 + ccy)
            p.osc = slice(start, start + st.n_branches)
            start += st.n_branches
        if self.grass is not None:
            gr = self.grass
            ng = gr["n_groups"]
            rng = np.random.default_rng(99)
            f.append(rng.uniform(1.2, 2.6, ng))
            z.append(np.full(ng, 0.08))
            c.append(np.full(ng, 0.22))
            g.append(np.full(ng, -1.0))
            gx = self.canvas_to_world_x((np.arange(ng) + 0.5) / ng * self.W2)
            x.append(gx)
            cell.append(np.clip(((gx - xmin) / max(xmax - xmin, 1e-6) * (n_cells // 2)).astype(int), 0, n_cells // 2 - 1) * 2)
            gr["osc"] = slice(start, start + ng)
            start += ng
        if self.bgosc is not None:
            # a few large boughs of the canopy outside the frame move flecks, shafts and bokeh
            nb = self.bgosc["n"]
            rng = np.random.default_rng(57)
            f.append(dyn.trunk_hz * rng.uniform(1.1, 2.6, nb))
            z.append(np.full(nb, dyn.damping * 1.2))
            c.append(np.full(nb, 0.05))
            g.append(np.full(nb, -1.0))
            bx = np.linspace(xmin, xmax, nb)
            x.append(bx)
            cell.append(np.clip(((bx - xmin) / max(xmax - xmin, 1e-6) * (n_cells // 2)).astype(int), 0, n_cells // 2 - 1) * 2 + 1)
            self.bgosc["osc"] = slice(start, start + nb)
            start += nb
        cat = lambda v: np.concatenate(v) if v else np.zeros(0)
        return OscillatorBank(f_n=cat(f), zeta=cat(z), compliance=cat(c), gain=cat(g),
                              x=cat(x), cell=cat(cell).astype(int))

    # ------------------------------------------------------------------
    # backgrounds
    def _build_meadow_bg(self):
        cv2, rng = self.cv2, self.rng
        W2, H2, hz = self.W2, self.H2, self.horizon
        zen = np.asarray(self.sky.zenith_color, np.float32)
        hor = np.asarray(self.sky.horizon_color, np.float32)
        # the sky is smooth: build it at output resolution, upsample per frame
        self.hz_lo = hl = int(np.ceil(hz / self.ss))
        wl = self.W
        yy = np.linspace(0, 1, hl, dtype=np.float32)[:, None, None] ** 0.8
        self.sky_grad = _mix(zen, hor, yy) * np.ones((1, wl, 1), np.float32)
        # clouds: periodic in x, twice the width; cover maps to an area quantile
        self.cloud_tex = _fbm2(hl, 2 * wl, rng, octaves=6, base=5)
        self.cloud_q = np.quantile(self.cloud_tex, np.linspace(0, 1, 101))
        self.cloud_fade = (1.0 - 0.5 * np.linspace(0, 1, hl, dtype=np.float32) ** 1.5)[:, None]
        # hills: far ridge and tree line, alpha over the sky rows
        layer = np.zeros((hl, wl, 3), np.float32)
        alpha = np.zeros((hl, wl), np.float32)
        Hl = self.H
        far = hl - (0.10 + 0.05 * _fbm1(wl, rng, 4, 2)) * Hl
        near = hl - (0.032 + 0.010 * _fbm1(wl, rng, 6, 12) + 0.012 * np.abs(_fbm1(wl, rng, 3, 40))) * Hl
        rows = np.arange(hl)[:, None]
        for prof, col, soft in ((far, _mix(hor, (0.34, 0.44, 0.44), 0.36), 0.8),
                                (near, _mix(hor, (0.12, 0.20, 0.11), 0.60), 0.6)):
            a = np.clip((rows - prof[None, :]) / soft + 0.5, 0, 1).astype(np.float32)
            tex = 0.90 + 0.10 * _fbm2(hl, wl, rng, octaves=4, base=24)
            layer = layer * (1 - a[..., None]) + (np.asarray(col, np.float32) * tex[..., None]) * a[..., None]
            alpha = alpha + (1 - alpha) * a
        self.hill_rgb, self.hill_a = layer, alpha[..., None]
        self._ground_cache = (None, None)
        # ground: ambient and direct layers
        gh = H2 - hz
        v = np.linspace(0, 1, gh, dtype=np.float32)[:, None, None]
        grass = np.asarray(getattr(self.leaves, "grass_color", (0.30, 0.42, 0.14)), np.float32)
        base = _mix(_mix(hor, grass, 0.55), grass, v ** 0.6)
        mist = min(self.mist, 1.0)
        if mist > 0:
            base = _mix(base, hor, mist * 0.85 * (1 - v) ** 2.2)
            self.hill_rgb = _mix(self.hill_rgb, hor, mist * 0.8)
        streak = _fbm2(gh, W2, rng, octaves=5, base=8)
        fine = rng.normal(0, 1, (gh, W2)).astype(np.float32)
        fine = cv2.GaussianBlur(fine, (0, 0), 1.2)
        tex = (0.85 + 0.25 * streak + 0.05 * fine * v[..., 0] * 2)[..., None]
        albedo = base * tex
        litter = float(getattr(self.leaves, "litter", 0.0))
        if litter > 0:
            # fallen leaves under the crowns, flattened by the viewing angle
            for p in self.pl:
                st = p.structure
                if p.fog > 0.5 or st.n_leaves == 0:
                    continue
                cols = np.asarray(p.colors if p.colors is not None else self.leaves.colors, np.float32)
                root = self.to_canvas(p, np.zeros(2))
                cw = st.shape.crown_radii[0] * st.shape.height_m * p.scale * self.scale
                lp = st.shape.leaf_size_m * p.scale * self.scale
                n = int(litter * 1400 * p.scale)
                lx = root[0] + rng.normal(0.15 * cw, 0.85 * cw, n)
                ly = root[1] - hz + np.abs(rng.normal(0, 1, n)) * 0.06 * H2 * p.scale * np.sign(rng.uniform(-0.3, 1, n))
                for x, y in zip(lx, ly):
                    if 0 <= y < gh:
                        c = cols[int(rng.integers(0, len(cols)))] * rng.uniform(0.75, 1.25)
                        cv2.ellipse(albedo, (int(x), int(y)), (max(1, int(lp * rng.uniform(0.3, 0.55))),
                                    max(1, int(lp * 0.16))), float(rng.uniform(-25, 25)), 0, 360,
                                    tuple(float(q) for q in c), -1, cv2.LINE_AA)
        shadow = np.zeros((H2, W2), np.float32)
        for p in self.pl:
            if p.fog > 0.5:
                continue
            st = p.structure
            root = self.to_canvas(p, np.zeros(2))
            cw = st.shape.crown_radii[0] * st.shape.height_m * p.scale * self.scale
            cv2.ellipse(shadow, (int(root[0] + 0.25 * cw), int(root[1] + 0.02 * H2)),
                        (int(cw * 1.05), int(max(3, 0.035 * H2 * p.scale))), 0, 0, 360, 1.0, -1)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 0.012 * W2)
        sh = shadow[hz:, :, None]
        self.ground_amb = albedo * 0.48
        self.ground_dir = albedo * 0.60 * (1 - 0.8 * np.clip(sh * 1.4, 0, 1))

    def _build_canopy_bg(self):
        W2, H2 = self.W2, self.H2
        zen = np.asarray(self.sky.zenith_color, np.float32)
        hor = np.asarray(self.sky.horizon_color, np.float32)
        sx, sy = float(self.sky.sun_xy[0]) * W2, float(self.sky.sun_xy[1]) * H2
        Y, X = np.mgrid[0:H2, 0:W2].astype(np.float32)
        d = np.sqrt((X - sx) ** 2 + (Y - sy) ** 2) / W2
        base = _mix(hor, zen, np.clip(d / 0.9, 0, 1)[..., None] ** 0.7)
        self.sky_grad = base
        self.sun_glow = (np.exp(-(d / 0.10) ** 2) * 0.55 + np.exp(-(d / 0.018) ** 2) * 1.2)[..., None] * \
            np.array([1.0, 0.97, 0.88], np.float32)
        self.cloud_tex = None
        self._canopy_cache = (None, None)

    def _build_forest_bg(self):
        cv2, rng = self.cv2, self.rng
        W2, H2, hz, ss = self.W2, self.H2, self.horizon, self.ss
        haze = np.asarray(self.sky.horizon_color, np.float32)
        deep = np.asarray(self.sky.zenith_color, np.float32)
        leaf = np.asarray(self.leaves.colors, np.float32).mean(axis=0)
        bark = np.asarray(self.leaves.bark_color, np.float32)
        sx, sy = float(self.sky.sun_xy[0]) * W2, float(self.sky.sun_xy[1]) * H2
        Y, X = np.mgrid[0:hz, 0:W2].astype(np.float32)
        d = np.sqrt((X - sx) ** 2 + (Y - sy) ** 2) / W2
        # hazy light, brightest toward the sun
        img = _mix(deep, haze, np.clip(1.25 - d / 0.9, 0, 1)[..., None] ** 1.3)
        rows = (np.arange(hz, dtype=np.float32) / max(hz, 1))[:, None]
        n_layers = 3
        for li in range(n_layers):
            fog = (0.80, 0.58, 0.36)[li]
            # foliage is dense at the top of the frame and open at eye level, with undergrowth at the foot
            tex = _fbm2(hz, W2, rng, octaves=6, base=6 + 3 * li, periodic_x=False)
            top = np.clip((tex - (0.30 + 0.62 * rows / (0.42 + 0.10 * li))) / 0.05, 0, 1)
            low = np.clip((tex - (1.04 - 0.55 * np.clip((rows - 0.80 + 0.03 * li) / 0.2, 0, 1))) / 0.05, 0, 1)
            a = np.maximum(top, low)[..., None]
            shade = (0.55 + 0.9 * _fbm2(hz, W2, rng, octaves=5, base=20, periodic_x=False))[..., None]
            img = img * (1 - a) + _mix(leaf * 0.62 * shade, haze, fog) * a
            # trunks
            lay = np.zeros((hz, W2), np.uint8)
            n = (15, 10, 6)[li]
            for x in rng.uniform(-0.03, 1.03, n) * W2:
                w = W2 * (0.006, 0.012, 0.021)[li] * rng.uniform(0.6, 1.5)
                lean = rng.normal(0, 0.03) * hz
                base_y = hz - 1
                pts = np.array([[x - w / 2, base_y], [x + w / 2, base_y],
                                [x + lean + w * 0.36, -4], [x + lean - w * 0.36, -4]])
                cv2.fillPoly(lay, [(pts * _ONE).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=_SHIFT)
                for _ in range(int(rng.integers(0, 3))):
                    by = rng.uniform(0.05, 0.55) * hz
                    bx = x + lean * (1 - by / hz)
                    sd = rng.choice([-1.0, 1.0])
                    ln = w * rng.uniform(4, 9)
                    cv2.line(lay, (int(bx), int(by)), (int(bx + sd * ln), int(by - ln * rng.uniform(0.3, 0.9))),
                             255, max(1, int(w * 0.25)), cv2.LINE_AA)
            blur = (1.6, 1.0, 0.6)[li] * ss
            la = cv2.GaussianBlur(lay, (0, 0), blur).astype(np.float32)[..., None] / 255
            img = img * (1 - la) + _mix(bark * 0.42, haze, fog) * la
            # haze between the layers
            img = _mix(img, haze, 0.10)
        self.forest_sky = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
        # the forest floor is litter with moss patches, hazy toward the far edge
        gh = H2 - hz
        v = np.linspace(0, 1, gh, dtype=np.float32)[:, None, None]
        floor = np.asarray(getattr(self.leaves, "grass_color", (0.30, 0.26, 0.14)), np.float32)
        moss = _fbm2(gh, W2, rng, octaves=5, base=10, periodic_x=False)[..., None]
        fine = cv2.GaussianBlur(rng.normal(0, 1, (gh, W2)).astype(np.float32), (0, 0), 1.0 * ss)[..., None]
        albedo = _mix(floor, leaf * 0.9, np.clip((moss - 0.52) / 0.2, 0, 1))
        albedo = albedo * (0.82 + 0.3 * moss + 0.9 * fine * (0.3 + v))
        albedo = _mix(_mix(albedo, haze, 0.55), albedo, np.clip(v * 3.0, 0, 1) ** 0.7)
        self.ground_amb = albedo * 0.62
        self.ground_dir = albedo * 1.25 * np.array([1.0, 0.98, 0.88], np.float32)
        # sun flecks come from two fields that slide over each other with the canopy
        self.fl_pad = pad = max(8, self.W // 10)
        gl = max(2, gh // ss)
        # the fields are built three times taller and squeezed, which flattens the flecks as
        # the viewing angle does
        self.fleck = [cv2.resize(_fbm2(3 * gl, self.W + 2 * pad, rng, octaves=4, base=26, periodic_x=False),
                                 (self.W + 2 * pad, gl), interpolation=cv2.INTER_AREA)
                      for _ in range(2)]
        for f in self.fleck:
            f -= f.min()
            f /= max(float(f.max()), 1e-6)
        self.fleck_fade = np.clip(np.linspace(0, 1, gl, dtype=np.float32) * 4.0, 0.25, 1)[:, None]
        # the brightness of a light shaft depends on the direction from the sun
        hl, wl = self.H // 2, self.W // 2
        Yl, Xl = np.mgrid[0:hl, 0:wl].astype(np.float32)
        Xl, Yl = (Xl + 0.5) / wl * W2, (Yl + 0.5) / hl * H2
        ang = np.arctan2(Yl - sy, Xl - sx)
        self.sh_n = 2048
        self.sh_u = (ang - ang.min()) / max(float(np.ptp(ang)), 1e-6) * 0.8 + 0.1     # in [0.1, 0.9]
        self.sh_pat = [np.clip(_fbm1(self.sh_n, rng, 6, 14) * 2.2 + 0.5, 0, 1).astype(np.float32)
                       for _ in range(2)]
        dl = np.sqrt((Xl - sx) ** 2 + (Yl - sy) ** 2) / H2
        self.sh_env = (np.clip(1.5 - dl / 1.1, 0, 1) * np.clip((hz * 1.12 - Yl) / (0.35 * H2), 0, 1)
                       * np.clip(dl / 0.35, 0, 1)).astype(np.float32)
        self.bgosc = dict(n=6, osc=slice(0, 0))
        self._ground_cache = (None, None)

    def _build_bokeh_bg(self):
        cv2, rng = self.cv2, self.rng
        hl, wl = max(2, self.H // 2), max(2, self.W // 2)
        leaf = np.asarray(self.leaves.colors, np.float32).mean(axis=0)
        hor = np.asarray(self.sky.horizon_color, np.float32)
        zen = np.asarray(self.sky.zenith_color, np.float32)
        a = cv2.GaussianBlur(_fbm2(hl, wl, rng, octaves=3, base=3, periodic_x=False), (0, 0), wl * 0.04)
        b = cv2.GaussianBlur(_fbm2(hl, wl, rng, octaves=3, base=2, periodic_x=False), (0, 0), wl * 0.05)
        a = (a - a.min()) / max(float(np.ptp(a)), 1e-6)
        b = (b - b.min()) / max(float(np.ptp(b)), 1e-6)
        base = _mix(leaf * 0.38, leaf * 1.05 + np.array([0.05, 0.06, 0.0], np.float32), a[..., None])
        self.bokeh_amb = base * 0.55 + _mix(zen, hor, 0.5) * 0.25 * np.clip((b[..., None] - 0.55) / 0.3, 0, 1)
        self.bokeh_dir = base * 0.60
        # discs of light on three layers that follow separate boughs
        self.bk_pad = pad = max(6, wl // 8)
        self.bokeh_layers = []
        for li in range(3):
            lay = np.zeros((hl + 2 * pad, wl + 2 * pad, 3), np.float32)
            for _ in range(int(26 * (1 + 0.5 * li))):
                r = wl * rng.uniform(0.018, 0.055) * (1.0 - 0.2 * li)
                c = (rng.uniform(0, wl + 2 * pad), rng.uniform(0, hl + 2 * pad))
                sky_gap = rng.random() < 0.35
                col = (_mix(hor, (1.0, 1.0, 0.95), 0.5) * rng.uniform(0.25, 0.5) if sky_gap
                       else (leaf * 1.6 + np.array([0.10, 0.12, 0.0], np.float32)) * rng.uniform(0.12, 0.34))
                one = np.zeros(lay.shape[:2], np.float32)
                cv2.circle(one, (int(c[0] * _ONE), int(c[1] * _ONE)), int(r * _ONE), 1.0, -1, cv2.LINE_AA, _SHIFT)
                lay += one[..., None] * np.asarray(col, np.float32)
            self.bokeh_layers.append(cv2.GaussianBlur(lay, (0, 0), max(0.6, wl * 0.004)))
        self.bgosc = dict(n=3, osc=slice(0, 0))

    def _build_marks(self, p: Placement, strength: float):
        """Dark marks across the bark of the thick segments, at fixed places on each segment."""
        st = p.structure
        rng = np.random.default_rng(st.n_segments + 31)
        w_px = st.w0 * self.scale * p.scale
        segs = np.flatnonzero(w_px > 2.0)
        if segs.size == 0:
            return
        n_per = np.maximum(1, (st.length[segs] / np.maximum(st.w0[segs], 1e-3) * 1.1 * strength).astype(int))
        seg = np.repeat(segs, n_per)
        n = seg.size
        p.marks = dict(seg=seg, t=rng.uniform(0.03, 0.97, n), u0=rng.uniform(-0.5, 0.2, n),
                       du=rng.uniform(0.15, 0.55, n), th=rng.uniform(0.04, 0.11, n))

    def _build_grass(self, density: float = 1.0, height: float = 1.0):
        rng = self.rng
        W2, H2, hz = self.W2, self.H2, self.horizon
        n = int(2600 * density * (W2 * (H2 - hz)) / (960 * 190))
        v = rng.random(n) ** 0.7                     # more blades near the camera
        y = hz + 2 + v * (H2 - hz - 2)
        x = rng.uniform(-10, W2 + 10, n)
        h = (0.004 + 0.05 * v ** 1.8) * H2 * rng.uniform(0.6, 1.3, n) * height
        w = np.maximum(0.6, h * 0.08)
        lean = rng.normal(0.0, 0.16, n)
        shade = np.clip(0.30 + 0.38 * rng.random(n) + 0.18 * v, 0, 1)
        n_groups = 64
        grp = np.clip((x / W2 * n_groups).astype(int), 0, n_groups - 1)
        resp = rng.uniform(0.6, 1.4, n)
        order = np.argsort(y)
        return dict(x=x[order], y=y[order], h=h[order], w=w[order], lean=lean[order],
                    shade=shade[order], grp=grp[order], resp=resp[order],
                    n_groups=n_groups, osc=slice(0, 0))

    # ------------------------------------------------------------------
    # palettes
    def _leaf_palette(self, p: Placement, sun_i: float, nb: int = _NB,
                      one_hue: bool = False) -> np.ndarray:
        cols = np.asarray(p.colors if p.colors is not None else self.leaves.colors,
                          np.float32)                               # hues x 3
        warm = float(getattr(self.sun, "warmth", 0.0)) > 0
        if one_hue:
            cols = cols.mean(axis=0, keepdims=True)
        s = (np.arange(nb, dtype=np.float32) + 0.5) / nb
        if self.bg_kind == "canopy":
            dark = np.array([0.05, 0.08, 0.03], np.float32)
            lite = (cols * np.array([2.5, 2.05, 1.6], np.float32) + np.array([0.04, 0.04, 0.0], np.float32)) \
                * (0.55 + 0.45 * sun_i)
            if warm:
                lite = lite * self.warm
            f = (s ** 1.25)[None, :, None]
            pal = dark[None, None, :] * (1 - f) + lite[:, None, :] * f
        else:
            light = 0.30 + 1.25 * s * (0.30 + 0.70 * sun_i)
            if warm:
                # the ambient part keeps the sky colour, the direct part takes the sun colour
                amb = 0.30 + 1.25 * s * 0.30
                light3 = amb[:, None] + (light - amb)[:, None] * self.warm[None, :] * 1.15
                pal = cols[:, None, :] * light3[None, :, :]
            else:
                pal = cols[:, None, :] * light[None, :, None]
            hi = np.clip((s - 0.72) / 0.28, 0, 1)[None, :, None] * 0.22 * sun_i
            glint = np.array([0.78, 0.86, 0.62], np.float32)
            if getattr(self.leaves, "glint_color", None) is not None:
                glint = np.asarray(self.leaves.glint_color, np.float32)
            elif p.colors is not None:
                # a tree with its own colours glints in its own hue
                glint = np.clip(cols[:, None, :] * 1.9 + 0.12, 0, 1)
            if warm:
                glint = glint * self.warm
            pal = pal * (1 - hi) + glint * hi
        if p.fog > 0:
            hor = np.asarray(self.sky.horizon_color, np.float32)
            pal = pal * (1 - p.fog) + hor * p.fog
        return np.clip(pal, 0, 1)                                    # hues x bins x 3

    def _bark(self, p: Placement, sun_i: float):
        bark = np.asarray(p.bark_color if p.bark_color is not None else self.leaves.bark_color,
                          np.float32)
        if float(getattr(self.sun, "warmth", 0.0)) > 0 and self.bg_kind != "canopy":
            dark, lit = bark * (0.38 + 0.14 * sun_i), bark * (0.55 + 0.55 * sun_i) * self.warm * 1.12
        elif self.bg_kind == "canopy":
            dark = bark * 0.20
            lit = dark * (1.25 + 0.25 * sun_i)
        else:
            dark, lit = bark * (0.38 + 0.14 * sun_i), bark * (0.55 + 0.55 * sun_i)
        if p.fog > 0:
            hor = np.asarray(self.sky.horizon_color, np.float32)
            dark, lit = dark * (1 - p.fog) + hor * p.fog, lit * (1 - p.fog) + hor * p.fog
        return np.clip(dark, 0, 1), np.clip(lit, 0, 1)

    # ------------------------------------------------------------------
    # frame
    def background(self, sun_i: float, cover: float, cloud_off: float) -> np.ndarray:
        """Background as uint8 RGB at canvas size."""
        cv2 = self.cv2
        key = round(float(sun_i), 4)
        if self.bg_kind == "canopy":
            if self._canopy_cache[0] != key:
                img = np.clip(self.sky_grad + self.sun_glow * (0.6 + 0.4 * sun_i), 0, 1)
                self._canopy_cache = (key, (img * 255 + 0.5).astype(np.uint8))
            return self._canopy_cache[1].copy()
        if self.bg_kind == "forest":
            return self._forest_background(sun_i)
        if self.bg_kind == "bokeh":
            return self._bokeh_background(sun_i)
        hz = self.horizon
        img = np.empty((self.H2, self.W2, 3), np.uint8)
        sky = self.sky_grad
        off = cloud_off / self.ss
        if cover > 1e-3:
            Wt = self.cloud_tex.shape[1]
            i0 = int(np.floor(off))
            fr = np.float32(off - i0)
            cols = (np.arange(self.W) + i0) % Wt
            tex = self.cloud_tex[:, cols] * (1 - fr) + self.cloud_tex[:, (cols + 1) % Wt] * fr
            thr = float(np.interp(1.0 - min(cover, 1.0), np.linspace(0, 1, 101), self.cloud_q))
            c = np.clip((tex - thr) / 0.12, 0, 1) * self.cloud_fade
            c = c * c * (3 - 2 * c)
            ccol = np.array([0.97, 0.97, 0.98], np.float32) * (0.72 + 0.28 * sun_i)
            shade = (0.80 + 0.20 * np.clip((tex - thr) / 0.25, 0, 1))[..., None]
            sky = sky * (1 - c[..., None]) + (ccol * shade) * c[..., None]
        sky = sky * (1 - self.hill_a) + self.hill_rgb * self.hill_a
        sky8 = (np.clip(sky, 0, 1) * 255 + 0.5).astype(np.uint8)
        img[:hz] = cv2.resize(sky8, (self.W2, self.hz_lo * self.ss), interpolation=cv2.INTER_LINEAR)[:hz]
        if self._ground_cache[0] != key:
            g = np.clip(self.ground_amb + sun_i * self.ground_dir, 0, 1)
            self._ground_cache = (key, (g * 255 + 0.5).astype(np.uint8))
        img[hz:] = self._ground_cache[1]
        return img

    def _bg_theta(self):
        th = getattr(self, "_theta_now", None)
        if th is None or self.bgosc is None:
            return np.zeros(self.bgosc["n"] if self.bgosc else 0)
        return np.asarray(th[self.bgosc["osc"]], np.float64)

    def _shift(self, a, dx, dy):
        """Translate an array by a fraction of a pixel (bounded moves of a padded field)."""
        cv2 = self.cv2
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(a, M, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)

    def _forest_background(self, sun_i: float) -> np.ndarray:
        cv2 = self.cv2
        hz, W2, H2, pad = self.horizon, self.W2, self.H2, self.fl_pad
        th = self._bg_theta()
        img = np.empty((H2, W2, 3), np.uint8)
        img[:hz] = self.forest_sky if sun_i >= 0.999 and sun_i <= 1.001 else \
            cv2.convertScaleAbs(self.forest_sky, alpha=0.62 + 0.38 * float(np.clip(sun_i, 0, 1.6)))
        # canopy gaps slide with the boughs (0.05 rad of sway moves a fleck by the pad width)
        k = pad / 0.05
        d = np.clip(th[:4] * k, -pad + 1, pad - 1) if th.size >= 4 else np.zeros(4)
        a = self._shift(self.fleck[0], d[0], 0.25 * d[1])[:, pad:-pad]
        b = self._shift(self.fleck[1], -d[2], 0.25 * d[3])[:, pad:-pad]
        f = np.clip((0.5 * (a + b) - 0.53) / 0.10, 0, 1) * self.fleck_fade
        f = cv2.resize(f, (W2, H2 - hz), interpolation=cv2.INTER_LINEAR)[..., None]
        g = self.ground_amb * (0.75 + 0.25 * sun_i) + self.ground_dir * (sun_i * f)
        img[hz:] = (np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8)
        return img

    def _shafts(self, img, sun_i: float):
        """Add the light shafts of the forest haze to the canvas."""
        cv2 = self.cv2
        gain = self.mist
        if gain <= 0 or sun_i <= 0:
            return img
        th = self._bg_theta()
        d = np.clip(th[-2:] * 1.6, -0.09, 0.09) if th.size >= 2 else np.zeros(2)
        xs = np.arange(self.sh_n, dtype=np.float32) / (self.sh_n - 1)
        s1 = np.interp(self.sh_u + d[0], xs, self.sh_pat[0])
        s2 = np.interp(self.sh_u - d[1], xs, self.sh_pat[1])
        s = np.clip((s1 * s2 - 0.12) / 0.5, 0, 1).astype(np.float32) * self.sh_env * (0.55 * gain * sun_i)
        col = np.array([1.0, 0.95, 0.74], np.float32) * self.warm
        add = cv2.resize(s, (self.W2, self.H2), interpolation=cv2.INTER_LINEAR)[..., None] * (col * 255)
        return cv2.add(img, add.astype(np.uint8))

    def _bokeh_background(self, sun_i: float) -> np.ndarray:
        cv2 = self.cv2
        pad = self.bk_pad
        th = self._bg_theta()
        acc = self.bokeh_amb + self.bokeh_dir * sun_i
        k = pad / 0.06
        for i, lay in enumerate(self.bokeh_layers):
            dx = float(np.clip(th[i] * k, -pad + 1, pad - 1)) if th.size > i else 0.0
            dy = 0.3 * float(np.clip(th[(i + 1) % 3] * k, -pad + 1, pad - 1)) if th.size > i else 0.0
            acc = acc + self._shift(lay, dx, dy)[pad:-pad, pad:-pad] * (0.45 + 0.55 * sun_i)
        out = (np.clip(acc, 0, 1) * 255 + 0.5).astype(np.uint8)
        return cv2.resize(out, (self.W2, self.H2), interpolation=cv2.INTER_CUBIC)

    def _wind_run(self, sim):
        """Distance the wind has travelled at each frame (m), cached per simulation."""
        if self._run[0] is not sim:
            t = sim["t"]
            dt = float(t[1] - t[0]) if t.size > 1 else 0.0
            self._run = (sim, np.cumsum(np.asarray(sim["speed"], np.float64)) * dt)
        return self._run[1]

    def _mist_veil(self, img, k, sim, strength: float):
        """Blend a drifting mist bank over the canvas (meadow scenes)."""
        cv2 = self.cv2
        hl, wl = max(2, self.H // 4), max(2, self.W // 4)
        run = 0.0 if sim is None else float(self._wind_run(sim)[k])
        x = (np.arange(wl, dtype=np.float64)[None, :] / wl) * self.view_w / 9.0 - run * 0.35 / 9.0
        y = (np.arange(hl, dtype=np.float64)[:, None] / hl) * self.view_w / 9.0 * (self.H / self.W) * 2.2
        n = _drift_noise(x, y, 4242 + int(self.rng_seed), octaves=3)
        rows = (np.arange(hl, dtype=np.float32) + 0.5)[:, None] * 4 * self.ss
        band = np.exp(-((rows - self.horizon * 1.02) / (0.30 * self.H2)) ** 2)
        a = np.clip(strength * band * (0.25 + 1.5 * n), 0, 0.92).astype(np.float32)
        a = cv2.resize(a, (self.W2, self.H2), interpolation=cv2.INTER_LINEAR)[..., None]
        hor = np.asarray(self.sky.horizon_color, np.float32) * 255
        return (img * (1 - a) + hor * a + 0.5).astype(np.uint8)

    def _draw_snow(self, img, k, sim):
        """Snowflakes that cross the frame once, carried sideways by the wind."""
        cv2 = self.cv2
        rate = float(getattr(self.sky, "snowfall", 0.0))
        if rate <= 0 or sim is None:
            return
        t = sim["t"]
        run = self._wind_run(sim)
        if self._snow[0] is not sim:
            rng = np.random.default_rng(int(self.rng_seed) + 91)
            lead = 14.0
            n = int(rng.poisson(rate * 130.0 * (float(t[-1]) + lead)))
            t0 = rng.uniform(-lead, float(t[-1]), n)
            near = rng.uniform(0.25, 1.0, n) ** 1.5          # 1 close to the lens
            self._snow = (sim, dict(t0=t0, near=near, x0=rng.uniform(-0.9, 1.3, n),
                                    vy=(0.07 + 0.16 * near) * rng.uniform(0.8, 1.2, n),
                                    f=rng.uniform(0.2, 0.6, n), ph=rng.uniform(0, 2 * np.pi, n),
                                    r0=np.interp(np.clip(t0, 0, None), t, run)))
        sn = self._snow[1]
        age = float(t[k]) - sn["t0"]
        y = -0.03 + sn["vy"] * age                           # fraction of the frame height
        on = (age > 0) & (y < 1.03)
        if not on.any():
            return
        age, near = age[on], sn["near"][on]
        x = (sn["x0"][on] + 0.012 * near * (run[k] - sn["r0"][on])
             + 0.012 * near * np.sin(2 * np.pi * sn["f"][on] * age + sn["ph"][on]))
        X, Y = x * self.W2, y[on] * self.H2
        r = (0.0011 + 0.0028 * near) * self.W2
        for lo, hi, c in ((0.0, 0.45, 205), (0.45, 0.75, 232), (0.75, 1.01, 252)):
            for j in np.flatnonzero((near >= lo) & (near < hi) & (X > -8) & (X < self.W2 + 8)):
                cv2.circle(img, (int(X[j] * _ONE), int(Y[j] * _ONE)), max(int(r[j] * _ONE), 8),
                           (c, c, c), -1, cv2.LINE_AA, _SHIFT)

    def _draw_falling(self, img, k, sim, sun_i):
        """Leaves that the wind has shed, falling from the crowns to the ground."""
        cv2 = self.cv2
        rate = float(getattr(self.leaves, "fall_rate", 0.0))
        if rate <= 0 or sim is None:
            return
        t = sim["t"]
        run = self._wind_run(sim)
        if self._fall[0] is not sim:
            rng = np.random.default_rng(int(self.rng_seed) + 77)
            lead = 9.0
            dur = float(t[-1]) + lead
            cand = int(rng.poisson(rate * dur * max(len(self.pl), 1)))
            t0 = rng.uniform(-lead, float(t[-1]), cand)
            # a gust sheds more leaves, so a candidate stays with the squared wind speed at its start
            u = np.interp(np.clip(t0, 0, None), t, sim["speed"]) / max(float(np.max(sim["speed"])), 1e-6)
            keep = rng.random(cand) < np.clip(u ** 2, 0.08, 1.0)
            t0 = t0[keep]
            n = t0.size
            pi = rng.integers(0, len(self.pl), n)
            x0, y0, gy, sz, hue = (np.zeros(n) for _ in range(5))
            for i, p in enumerate(self.pl):
                st = p.structure
                sel = np.flatnonzero(pi == i)
                if sel.size == 0 or st.n_leaves == 0:
                    t0[sel] = 1e9
                    continue
                j = rng.integers(0, st.n_leaves, sel.size)
                sg = st.leaf_seg[j]
                pos = st.base0[sg] + st.leaf_along[j, None] * (st.end0[sg] - st.base0[sg])
                x0[sel] = p.x_m + p.scale * pos[:, 0]
                y0[sel] = p.y_m + p.scale * pos[:, 1]
                gy[sel] = p.y_m - rng.uniform(-0.1, 0.9, sel.size) * p.scale
                sz[sel] = st.leaf_size[j] * p.scale
                hue[sel] = st.leaf_hue[j]
            self._fall = (sim, dict(t0=t0, x0=x0, y0=y0, gy=gy, sz=sz, hue=hue.astype(int),
                                    vy=rng.uniform(0.9, 1.7, n), f=rng.uniform(0.5, 1.3, n),
                                    ph=rng.uniform(0, 2 * np.pi, n), amp=rng.uniform(0.15, 0.5, n),
                                    spin=rng.normal(0, 3.0, n), drift=rng.uniform(0.25, 0.6, n),
                                    r0=np.interp(np.clip(t0, 0, None), t, run)))
        fl = self._fall[1]
        age = float(t[k]) - fl["t0"]
        y = fl["y0"] - fl["vy"] * age
        on = (age > 0) & (y > fl["gy"])
        if not on.any():
            return
        age, y = age[on], y[on]
        ph = 2 * np.pi * fl["f"][on] * age + fl["ph"][on]
        x = fl["x0"][on] + fl["drift"][on] * (run[k] - fl["r0"][on]) + fl["amp"][on] * np.sin(ph)
        y = y + 0.12 * np.cos(2 * ph)
        X = (x - self.cx) * self.scale + self.W2 / 2
        Y = self.H2 / 2 - (y - self.cy) * self.scale
        sz = fl["sz"][on] * self.scale
        la = fl["spin"][on] * age + 0.8 * np.sin(ph)
        wsc = 0.35 + 0.65 * np.abs(np.cos(ph * 0.5 + fl["ph"][on]))
        tm = _TEMPLATES.get(self.pl[0].structure.shape.leaf_shape, _TEMPLATES["ovate"])[1]
        u = tm[None, :, 0] * sz[:, None]
        v = tm[None, :, 1] * (sz * wsc)[:, None]
        cl, sl = np.cos(la)[:, None], np.sin(la)[:, None]
        pts = np.stack([X[:, None] + u * cl - v * sl, Y[:, None] - (u * sl + v * cl)], axis=-1)
        ptsi = (pts * _ONE).astype(np.int32)
        cols = np.asarray(self.leaves.colors, np.float32)
        hue = fl["hue"][on] % len(cols)
        lit = wsc > 0.7
        for h in range(len(cols)):
            for b, gain in ((False, 0.62), (True, 1.25)):
                sel = (hue == h) & (lit == b)
                if sel.any():
                    c = np.clip(cols[h] * gain * (0.45 + 0.55 * sun_i) * (self.warm if b else 1.0), 0, 1)
                    cv2.fillPoly(img, ptsi[sel], tuple(int(q * 255) for q in c),
                                 lineType=cv2.LINE_AA, shift=_SHIFT)

    def _draw_grass(self, img, theta_row, sun_i):
        cv2, gr = self.cv2, self.grass
        th = theta_row[gr["osc"]][gr["grp"]] * gr["resp"]
        a = np.pi / 2 + gr["lean"] + th * 1.6
        tipx = gr["x"] + gr["h"] * np.cos(a)
        tipy = gr["y"] - gr["h"] * np.sin(a)
        pts = np.stack([np.c_[gr["x"] - gr["w"], gr["y"]], np.c_[tipx, tipy],
                        np.c_[gr["x"] + gr["w"], gr["y"]]], axis=1)
        pts = (pts * _ONE).astype(np.int32)
        base = np.asarray(getattr(self.leaves, "grass_color", (0.30, 0.42, 0.14)), np.float32)
        if self.bg_kind == "forest":
            # undergrowth takes the leaf colour (the ground colour is litter)
            base = np.asarray(self.leaves.colors, np.float32).mean(axis=0) * 0.8
        bins = np.minimum((gr["shade"] * 6).astype(int), 5)
        for b in range(6):
            sel = bins == b
            if not sel.any():
                continue
            s = (b + 0.5) / 6
            col = np.clip(base * (0.42 + 0.95 * s * (0.35 + 0.65 * sun_i)), 0, 1)
            cv2.fillPoly(img, pts[sel], tuple(int(v * 255) for v in col),
                         lineType=cv2.LINE_AA, shift=_SHIFT)

    def _kinematics(self, p: Placement, theta_b: Optional[np.ndarray]):
        st = p.structure
        n = st.n_segments
        dth = np.zeros(n) if theta_b is None else theta_b[st.branch] / st.nsub
        ang = np.empty(n)
        base = np.empty((n, 2))
        end = np.empty((n, 2))
        for idx in st.levels:
            par = st.parent[idx]
            root = par < 0
            pa = np.where(root, 0.0, ang[np.maximum(par, 0)])
            ang[idx] = pa + st.rel_angle[idx] + dth[idx]
            b = end[np.maximum(par, 0)]
            b[root] = 0.0
            base[idx] = b
            end[idx] = b + st.length[idx, None] * np.c_[np.cos(ang[idx]), np.sin(ang[idx])]
        return ang, base, end

    def _draw_tree(self, img, p: Placement, theta_row, flut_phase, flut_amp, sun_i,
                   mask_only=False):
        cv2 = self.cv2
        st = p.structure
        theta_b = None if theta_row is None else theta_row[p.osc]
        ang, base, end = self._kinematics(p, theta_b)
        px = self.scale * p.scale
        # ---- leaves
        groups = None
        big = False
        if st.n_leaves:
            seg = st.leaf_seg
            a = ang[seg]
            ca, sa = np.cos(a), np.sin(a)
            Ls = st.length[seg]
            if flut_phase is None:
                phi = np.zeros(st.n_leaves, np.float32)
                A = 0.0
            else:
                phi = flut_phase[p.leaf_bank] + p.leaf_phase
                A = float(flut_amp)
            sphi = np.sin(phi)
            perp = st.leaf_perp + A * 0.22 * st.leaf_size * sphi
            cx = base[seg, 0] + st.leaf_along * Ls * ca - perp * sa
            cy = base[seg, 1] + st.leaf_along * Ls * sa + perp * ca
            C = self.to_canvas(p, np.c_[cx, cy])
            la = a + st.leaf_angle + A * 0.55 * np.sin(phi + 1.1)
            C_att = C
            if st.shape.leaf_stalk > 0:
                # the blade sits at the end of its stalk and swings about the stalk base
                r = st.leaf_stalk + 0.5 * st.leaf_size
                C = self.to_canvas(p, np.c_[cx + r * np.cos(la), cy + r * np.sin(la)])
            sz = st.leaf_size * px
            # width foreshortens as the leaf turns
            wsc = 0.55 + 0.45 * np.abs(np.cos(phi * 0.5 + 0.3)) if A > 0 else 1.0
            cl, sl = np.cos(la), np.sin(la)
            big = float(np.median(sz)) >= 14.0
            t_big, t_small = _TEMPLATES.get(st.shape.leaf_shape, _TEMPLATES["ovate"])
            tmpl = t_big if big else t_small
            detail = (not mask_only) and float(np.median(sz)) >= _DETAIL_PX
            if detail:
                tmpl = _detail_outline(st.shape.leaf_shape)
            u = tmpl[None, :, 0] * sz[:, None]
            v = tmpl[None, :, 1] * (sz * wsc)[:, None]
            ox = u * cl[:, None] - v * sl[:, None]
            oy = u * sl[:, None] + v * cl[:, None]
            pts = np.stack([C[:, 0, None] + ox, C[:, 1, None] - oy], axis=-1)
            vis = ((C[:, 0] > -40) & (C[:, 0] < self.W2 + 40) &
                   (C[:, 1] > -40) & (C[:, 1] < self.H2 + 40))
            shade = np.clip(st.leaf_shade + A * 0.20 * sphi, 0, 0.999)
            if self.bg_kind == "canopy":
                shade = np.clip(shade * np.where(st.leaf_z < -0.25, 0.55, 1.0), 0, 0.999)
            layer = np.where(st.leaf_z < -0.25, 0, np.where(st.leaf_z < 0.35, 1, 2))
            # tiny leaves (distant trees): fewer colour groups, fewer draw calls
            small = float(np.median(sz)) < 12.5
            nh = 1 if small else len(self.leaves.colors)
            nb = 6 if small else _NB
            hue = 0 if small else st.leaf_hue
            key = (layer * nh + hue) * nb + (shade * nb).astype(int)
            key = np.where(vis, key, -1)
            ptsi = (pts * _ONE).astype(np.int32)
            order = np.argsort(key, kind="stable")
            ks = key[order]
            bounds = np.searchsorted(ks, np.arange(-1, 3 * nh * nb + 1))
            groups = (order, ks, bounds, ptsi, nh, nb)
            pal = self._leaf_palette(p, sun_i, nb, one_hue=small)
            if detail:
                # a single layer of leaves close to the lens passes light, which lifts the darkest shades
                shade = np.clip(0.30 + 0.70 * shade, 0, 0.999)
                groups = None
                nu = (tmpl.shape[0] + 2) // 2                 # points of the upper edge, tip to base
                # the half of the blade that faces away from the light is darker
                up_dark = (-sl * self.light[0] + cl * self.light[1]) < 0
                att = (C_att * _ONE).astype(np.int32)
                sbin = (shade * nb).astype(int)
                z_order = np.argsort(st.leaf_z, kind="stable")
                lay_of = layer

        def draw_detail(lay):
            for i in z_order:
                if lay_of[i] != lay or not vis[i]:
                    continue
                h, b = int(st.leaf_hue[i]) % pal.shape[0], int(sbin[i])
                P = ptsi[i]
                cv2.fillPoly(img, [P], tuple(int(v * 255) for v in pal[h, b]), lineType=cv2.LINE_AA,
                             shift=_SHIFT)
                half = P[:nu] if up_dark[i] else np.concatenate([P[:1], P[:nu - 1:-1], P[nu - 1:nu]])
                cv2.fillPoly(img, [half], tuple(int(v * 255) for v in pal[h, max(b - 2, 0)]),
                             lineType=cv2.LINE_AA, shift=_SHIFT)
                rib = tuple(int(v * 255) for v in np.clip(pal[h, min(b + 2, nb - 1)] * 1.15 + 0.06, 0, 1))
                lines = [np.stack([P[0], P[nu - 1]])]
                if sz[i] > 70:
                    for j in (2, 4, 6):
                        m = P[nu - 1] + (P[0] - P[nu - 1]) * (1.0 - (j + 1.4) / (nu - 1))
                        lines += [np.stack([m.astype(np.int32), P[j]]),
                                  np.stack([m.astype(np.int32), P[-j]])]
                cv2.polylines(img, lines, False, rib, max(1, int(sz[i] / 90)), cv2.LINE_AA, _SHIFT)
                stem = tuple(int(v * 255) for v in pal[h, max(b - 3, 0)] * 0.8)
                cv2.line(img, tuple(int(v) for v in att[i]), tuple(int(v) for v in P[nu - 1]), stem,
                         max(1, int(sz[i] / 45)), cv2.LINE_AA, _SHIFT)

        lt = cv2.LINE_AA if (groups is not None and big and self.ss < 3) else cv2.LINE_8

        def draw_layer(lay):
            if st.n_leaves and detail:
                draw_detail(lay)
                return
            if groups is None:
                return
            order, ks, bounds, ptsi, nh, nb = groups
            for h in range(nh):
                for b in range(nb):
                    k = (lay * nh + h) * nb + b
                    i0, i1 = bounds[k + 1], bounds[k + 2]
                    if i1 <= i0:
                        continue
                    col = (255, 255, 255) if mask_only else tuple(int(v * 255) for v in pal[h, b])
                    cv2.fillPoly(img, ptsi[order[i0:i1]], col, lineType=lt, shift=_SHIFT)

        draw_layer(0)
        if self.dof > 0 and not mask_only and st.n_leaves:
            # leaves behind the focal plane are out of focus
            cv2.GaussianBlur(img, (0, 0), self.dof, dst=img)
        # ---- branches
        dark, lit = self._bark(p, sun_i)
        if mask_only:
            dark = lit = np.ones(3, np.float32)
        B = self.to_canvas(p, base)
        E = self.to_canvas(p, end)
        w0 = st.w0 * px
        w1 = st.w1 * px
        dvec = E - B
        dl = np.maximum(np.linalg.norm(dvec, axis=1), 1e-6)
        nrm = np.c_[-dvec[:, 1], dvec[:, 0]] / dl[:, None]     # canvas normal
        thin = w0 < 1.3
        dcol = tuple(int(v * 255) for v in dark)
        if thin.any():
            lines = (np.stack([B[thin], E[thin]], axis=1) * _ONE).astype(np.int32)
            cv2.polylines(img, lines, False, dcol, 1, cv2.LINE_AA, _SHIFT)
        thick = ~thin
        if thick.any():
            q = np.stack([B + nrm * w0[:, None] / 2, E + nrm * w1[:, None] / 2,
                          E - nrm * w1[:, None] / 2, B - nrm * w0[:, None] / 2], axis=1)[thick]
            cv2.fillPoly(img, (q * _ONE).astype(np.int32), dcol, lineType=cv2.LINE_AA, shift=_SHIFT)
            for i in np.flatnonzero(w0 > 2.5):
                cv2.circle(img, (int(B[i, 0] * _ONE), int(B[i, 1] * _ONE)),
                           int(w0[i] / 2 * _ONE), dcol, -1, cv2.LINE_AA, _SHIFT)
            # lit side (light comes from self.light; canvas y points down)
            Lc = np.array([self.light[0], -self.light[1]])
            sgn = np.sign(nrm @ Lc)[:, None]
            nl = nrm * sgn
            wide = thick & (w0 > 2.0)
            if wide.any() and not mask_only:
                q2 = np.stack([B + nl * w0[:, None] * 0.5, E + nl * w1[:, None] * 0.5,
                               E + nl * w1[:, None] * 0.02, B + nl * w0[:, None] * 0.02], axis=1)[wide]
                cv2.fillPoly(img, (q2 * _ONE).astype(np.int32), tuple(int(v * 255) for v in lit),
                             lineType=cv2.LINE_AA, shift=_SHIFT)
            if p.marks is not None and not mask_only:
                m = p.marks
                sg = m["seg"]
                wm = w0[sg] + (w1[sg] - w0[sg]) * m["t"]
                c = B[sg] + dvec[sg] * m["t"][:, None]
                a0 = c + nrm[sg] * (wm * m["u0"])[:, None]
                a1 = c + nrm[sg] * (wm * np.minimum(m["u0"] + m["du"], 0.5))[:, None]
                hh = (dvec[sg] / dl[sg, None]) * (wm * m["th"])[:, None]
                qm = np.stack([a0 - hh, a1 - hh * 0.4, a1 + hh * 0.4, a0 + hh], axis=1)
                mcol = np.array([0.13, 0.12, 0.11], np.float32) * (0.6 + 0.4 * sun_i)
                if p.fog > 0:
                    mcol = mcol * (1 - p.fog) + np.asarray(self.sky.horizon_color, np.float32) * p.fog
                cv2.fillPoly(img, (qm * _ONE).astype(np.int32), tuple(int(v * 255) for v in mcol),
                             lineType=cv2.LINE_AA, shift=_SHIFT)
        draw_layer(1)
        draw_layer(2)

    def frame(self, k: int, sim: Optional[dict], sun_i: float, cover: float,
              cloud_off: float) -> np.ndarray:
        cv2 = self.cv2
        theta = None if sim is None else sim["theta"][k]
        self._theta_now = theta
        img = self.background(sun_i, cover, cloud_off)
        if self.grass is not None and theta is not None:
            self._draw_grass(img, theta, sun_i)
        fp = None if sim is None else sim["flutter_phase"][k]
        fa = 0.0 if sim is None else sim["flutter_amp"][k]
        veil = self.mist > 0 and self.bg_kind in ("meadow", "forest")
        if veil and self.bg_kind == "meadow":
            img = self._mist_veil(img, k, sim, 0.55 * self.mist)
        for p in sorted(self.pl, key=lambda q: -q.fog):
            if veil and p.fog < 0.2:
                # haze lies between the distant and the near trees
                img = (self._shafts(img, sun_i) if self.bg_kind == "forest"
                       else self._mist_veil(img, k, sim, 0.30 * self.mist))
                veil = False
            self._draw_tree(img, p, theta, fp, fa, sun_i)
        if veil:
            img = (self._shafts(img, sun_i) if self.bg_kind == "forest"
                   else self._mist_veil(img, k, sim, 0.30 * self.mist))
        self._draw_falling(img, k, sim, sun_i)
        self._draw_snow(img, k, sim)
        if self.ss > 1:
            img = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA)
        return img

    def masks(self) -> Dict[str, np.ndarray]:
        """Region masks at the output size: ``trees``, ``sky`` and (meadow) ``ground``."""
        cv2 = self.cv2
        m = np.zeros((self.H2, self.W2, 3), np.uint8)
        for p in self.pl:
            self._draw_tree(m, p, None, None, 0.0, 1.0, mask_only=True)
        m = cv2.resize(m[..., 0], (self.W, self.H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        trees = cv2.dilate((m > 0.05).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        out = {"trees": trees}
        rows = np.arange(self.H)[:, None] * np.ones((1, self.W))
        if self.bg_kind in ("canopy", "bokeh"):
            out["sky"] = 1.0 - trees
        else:
            hz = self.horizon / self.ss
            out["sky"] = ((rows < hz) * (1 - trees)).astype(np.float32)
            out["ground"] = ((rows >= hz) * (1 - trees)).astype(np.float32)
        return out
