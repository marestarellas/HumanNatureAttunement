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
        if background == "canopy":
            self._build_canopy_bg()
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
            f.append(fn)
            z.append(dyn.damping * (1.0 + 0.4 * frac))
            c.append(0.022 + 0.055 * frac)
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
        streak = _fbm2(gh, W2, rng, octaves=5, base=8)
        fine = rng.normal(0, 1, (gh, W2)).astype(np.float32)
        fine = cv2.GaussianBlur(fine, (0, 0), 1.2)
        tex = (0.85 + 0.25 * streak + 0.05 * fine * v[..., 0] * 2)[..., None]
        albedo = base * tex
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

    def _build_grass(self):
        rng = self.rng
        W2, H2, hz = self.W2, self.H2, self.horizon
        n = int(2600 * (W2 * (H2 - hz)) / (960 * 190))
        v = rng.random(n) ** 0.7                     # more blades near the camera
        y = hz + 2 + v * (H2 - hz - 2)
        x = rng.uniform(-10, W2 + 10, n)
        h = (0.004 + 0.05 * v ** 1.8) * H2 * rng.uniform(0.6, 1.3, n)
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
        cols = np.asarray(self.leaves.colors, np.float32)          # hues x 3
        if one_hue:
            cols = cols.mean(axis=0, keepdims=True)
        s = (np.arange(nb, dtype=np.float32) + 0.5) / nb
        if self.bg_kind == "canopy":
            dark = np.array([0.05, 0.08, 0.03], np.float32)
            lite = (cols * np.array([2.5, 2.05, 1.6], np.float32) + np.array([0.04, 0.04, 0.0], np.float32)) \
                * (0.55 + 0.45 * sun_i)
            f = (s ** 1.25)[None, :, None]
            pal = dark[None, None, :] * (1 - f) + lite[:, None, :] * f
        else:
            light = 0.30 + 1.25 * s * (0.30 + 0.70 * sun_i)
            pal = cols[:, None, :] * light[None, :, None]
            hi = np.clip((s - 0.72) / 0.28, 0, 1)[None, :, None] * 0.22 * sun_i
            pal = pal * (1 - hi) + np.array([0.78, 0.86, 0.62], np.float32) * hi
        if p.fog > 0:
            hor = np.asarray(self.sky.horizon_color, np.float32)
            pal = pal * (1 - p.fog) + hor * p.fog
        return np.clip(pal, 0, 1)                                    # hues x bins x 3

    def _bark(self, p: Placement, sun_i: float):
        bark = np.asarray(self.leaves.bark_color, np.float32)
        if self.bg_kind == "canopy":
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
            sz = st.leaf_size * px
            # width foreshortens as the leaf turns
            wsc = 0.55 + 0.45 * np.abs(np.cos(phi * 0.5 + 0.3)) if A > 0 else 1.0
            cl, sl = np.cos(la), np.sin(la)
            big = float(np.median(sz)) >= 14.0
            tmpl = _LEAF if big else _LEAF4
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

        lt = cv2.LINE_AA if (groups is not None and big and self.ss < 3) else cv2.LINE_8

        def draw_layer(lay):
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
        draw_layer(1)
        draw_layer(2)

    def frame(self, k: int, sim: Optional[dict], sun_i: float, cover: float,
              cloud_off: float) -> np.ndarray:
        cv2 = self.cv2
        img = self.background(sun_i, cover, cloud_off)
        theta = None if sim is None else sim["theta"][k]
        if self.grass is not None and theta is not None:
            self._draw_grass(img, theta, sun_i)
        fp = None if sim is None else sim["flutter_phase"][k]
        fa = 0.0 if sim is None else sim["flutter_amp"][k]
        for p in sorted(self.pl, key=lambda q: -q.fog):
            self._draw_tree(img, p, theta, fp, fa, sun_i)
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
        if self.bg_kind == "canopy":
            out["sky"] = 1.0 - trees
        else:
            hz = self.horizon / self.ss
            out["sky"] = ((rows < hz) * (1 - trees)).astype(np.float32)
            out["ground"] = ((rows >= hz) * (1 - trees)).astype(np.float32)
        return out
