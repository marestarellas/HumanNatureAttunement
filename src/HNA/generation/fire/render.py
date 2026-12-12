"""
NumPy renderer for the fire generator.

The scene is ray-traced once per clip (floor, walls, logs, stones, candle)
into static maps: albedo, the direct-light factor from the fire, ambient
light, and a mask of surfaces in front of the flame. Each frame then

1. builds the flame temperature field in a box around the fire. With
   ``Flame.model="tongues"`` each tongue is a tapered profile whose width
   carries the puffing wave (a bulge that travels upward at the puffing
   frequency), bent by the lean, displaced by a domain-warp field and eroded
   by upward-scrolling noise. With ``model="advected"`` the fuel bed feeds
   heat into a field that a buoyant, turbulent flow carries upward while it
   burns out, so the flames curl, tear and shed pockets. That field keeps
   its state from frame to frame, so frames are asked in order,
2. maps temperature to emitted light through a blackbody-like palette,
3. lights the scene with the flame's total emitted power, so the flicker
   reaches the floor, walls and logs as it does in a filmed fireplace,
4. adds glowing embers, rising sparks and a bloom, then tone-maps.

All time integrals (puffing phase, noise scroll) are accumulated over the
frame times, so a parameter that follows a track changes the rhythm
smoothly, without phase jumps.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

_G = 9.81
_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# Emission (linear RGB, HDR) against normalised temperature, from dull red
# through orange and yellow to a white-yellow core.
_PALETTE = np.array([
    # T,    R,     G,     B
    [0.00, 0.000, 0.000, 0.000],
    [0.10, 0.040, 0.004, 0.000],
    [0.25, 0.300, 0.030, 0.002],
    [0.40, 0.950, 0.160, 0.010],
    [0.55, 2.000, 0.600, 0.060],
    [0.72, 3.400, 1.600, 0.300],
    [0.88, 4.600, 3.100, 1.100],
    [1.00, 5.400, 4.400, 2.400],
], dtype=np.float32)


# Other fuels. ``gas`` is a premixed blue flame, ``spirit`` an alcohol flame
# (blue body, warm tips), ``copper`` the green of copper salts, ``ember`` a
# cool red flame that stays below yellow.
PALETTES = {
    "wood": _PALETTE,
    "gas": np.array([
        [0.00, 0.000, 0.000, 0.000], [0.15, 0.000, 0.010, 0.080], [0.35, 0.020, 0.100, 0.600],
        [0.60, 0.100, 0.500, 2.000], [0.80, 0.500, 1.600, 3.600], [1.00, 2.200, 3.600, 5.000]], np.float32),
    "spirit": np.array([
        [0.00, 0.000, 0.000, 0.000], [0.15, 0.010, 0.010, 0.100], [0.35, 0.050, 0.080, 0.550],
        [0.55, 0.250, 0.300, 1.200], [0.75, 1.400, 0.900, 1.000], [0.90, 3.200, 2.000, 0.900],
        [1.00, 4.600, 3.600, 1.800]], np.float32),
    "copper": np.array([
        [0.00, 0.000, 0.000, 0.000], [0.15, 0.000, 0.030, 0.010], [0.35, 0.020, 0.350, 0.100],
        [0.60, 0.150, 1.500, 0.500], [0.80, 0.900, 3.000, 1.200], [1.00, 3.000, 4.600, 2.600]], np.float32),
    "ember": np.array([
        [0.00, 0.000, 0.000, 0.000], [0.10, 0.030, 0.002, 0.000], [0.30, 0.250, 0.020, 0.000],
        [0.50, 0.800, 0.090, 0.005], [0.75, 1.800, 0.350, 0.030], [1.00, 3.000, 1.000, 0.120]], np.float32),
}


def _palette_lut(name: str = "wood", n: int = 1024) -> np.ndarray:
    if name not in PALETTES:
        raise ValueError(f"unknown flame palette {name!r}; choose from {sorted(PALETTES)}")
    p = PALETTES[name]
    x = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return np.stack([np.interp(x, p[:, 0], p[:, c]) for c in (1, 2, 3)],
                    axis=-1).astype(np.float32)


def _noise_tex(rng: np.random.Generator, n: int = 256, k_lo: float = 2.0,
               k_hi: float = 64.0, slope: float = 1.0) -> np.ndarray:
    """Periodic band-limited noise with amplitude k^-slope, zero mean, unit SD."""
    kx = np.fft.fftfreq(n) * n
    k = np.sqrt(kx[:, None] ** 2 + kx[None, :] ** 2)
    amp = np.where((k >= k_lo) & (k <= k_hi), np.maximum(k, 1e-6) ** (-slope), 0.0)
    ph = np.exp(2j * np.pi * rng.random((n, n)))
    f = np.real(np.fft.ifft2(amp * ph))
    f = (f - f.mean()) / (f.std() + 1e-12)
    return f.astype(np.float32)


def _sample(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    import cv2
    n = tex.shape[0]
    u, v = np.broadcast_arrays(u, v)
    shape = u.shape
    mx = np.mod(u, n).astype(np.float32)
    my = np.mod(v, n).astype(np.float32)
    if mx.ndim == 2 and max(shape) < 32000:
        return cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    # remap needs a 2-D map with sides below 32767: fold long vectors into rows.
    flat_x, flat_y = mx.ravel(), my.ravel()
    m = flat_x.size
    cols = 1024
    pad = (-m) % cols
    fx = np.concatenate([flat_x, np.zeros(pad, np.float32)]).reshape(-1, cols)
    fy = np.concatenate([flat_y, np.zeros(pad, np.float32)]).reshape(-1, cols)
    out = cv2.remap(tex, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return out.ravel()[:m].reshape(shape)


def _scroll(tex: np.ndarray, u, v, off: float) -> np.ndarray:
    """Sample a periodic texture scrolled by ``off`` texels along ``v`` without
    ever repeating. Two copies half a period apart are cross-faded, and each
    takes a new sideways offset while its weight is zero, so the pattern that
    comes round after one period is a different part of the texture."""
    n = tex.shape[0]
    ph = float(off) / n
    out, norm = 0.0, 0.0
    for j in (0, 1):
        p = ph + 0.5 * j
        cyc = np.floor(p)
        w = 1.0 - abs(2.0 * (p - cyc) - 1.0)
        if w <= 1e-6:
            continue
        shift = ((cyc * 0.6180339887 + j * 0.37) % 1.0) * n
        out = out + w * _sample(tex, u + np.float32(shift), v - np.float32((p - 0.5 * j - cyc) * n + 0.5 * j * n))
        norm += w * w
    return out / np.sqrt(norm)


# Flicker (Flame.flicker = 1): spectral exponent and relative SD of the tongue-height
# noise and of the emitted-light noise, set against filmed fires.
_FL_HB, _FL_HA = 2.0, 0.10
_FL_LB, _FL_LA = 1.4, 0.14


def _series(v, t: np.ndarray) -> np.ndarray:
    """A field value (number or track) sampled at the frame times."""
    if callable(v):
        return np.asarray(v(t), dtype=np.float64) * np.ones_like(t)
    return np.full(t.shape, float(v), dtype=np.float64)


def _smooth_noise(seed: int, duration_s: float, f_hi: float, beta: float = 2.0):
    from ..drivers import PowerLawNoise
    return PowerLawNoise(beta=beta, duration_s=max(duration_s, 4.0) + 2.0, seed=seed,
                         f_lo_hz=None, f_hi_hz=f_hi, fs_hz=max(4 * f_hi, 20.0))


def _aces(x: np.ndarray) -> np.ndarray:
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


_TONE_MAX = 24.0
_TONE_N = 8192
_TONE_LUT = None


def _tone8(lin: np.ndarray, exposure: float) -> np.ndarray:
    """ACES filmic tone map and sRGB encoding through one lookup table.

    The table is indexed by sqrt(x / x_max), which gives fine steps in the
    shadows where the eye sees them.
    """
    import cv2
    global _TONE_LUT
    if _TONE_LUT is None:
        q = np.linspace(0, 1, _TONE_N)
        x = _aces(q * q * _TONE_MAX)
        srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
        _TONE_LUT = np.clip(srgb * 255 + 0.5, 0, 255).astype(np.uint8)
    y = np.minimum(np.maximum(lin * np.float32(exposure / _TONE_MAX), 0), 1).astype(np.float32)
    idx = (cv2.sqrt(y) * np.float32(_TONE_N - 1)).astype(np.int32)
    return _TONE_LUT[idx]


# ---------------------------------------------------------------------------
# Static scene (ray-traced once)
# ---------------------------------------------------------------------------

class _Hits:
    """Nearest-hit buffers for a set of camera rays."""

    def __init__(self, n):
        self.t = np.full(n, np.inf)
        self.P = np.zeros((n, 3))
        self.N = np.zeros((n, 3))
        self.mat = np.full(n, -1, dtype=np.int32)
        self.uv = np.zeros((n, 2))   # surface coordinates (m) for textures
        self.aux = np.zeros(n)       # material-specific (log axis coordinate, etc.)

    def take(self, t, mask, P, N, mat, uv, aux=None):
        better = mask & (t > 1e-6) & (t < self.t)
        if not better.any():
            return
        self.t[better] = t[better]
        self.P[better] = P[better]
        self.N[better] = N[better]
        self.mat[better] = mat
        self.uv[better] = uv[better]
        if aux is not None:
            self.aux[better] = aux[better]


def _plane(O, D, hits, point, normal, mat, uv_axes, inside=None):
    point = np.asarray(point, float)
    normal = np.asarray(normal, float)
    normal = normal / np.linalg.norm(normal)
    den = D @ normal
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((point - O) @ normal) / den
    P = O + t[:, None] * D
    ok = np.isfinite(t) & (np.abs(den) > 1e-9)
    if inside is not None:
        ok &= inside(P)
    N = np.broadcast_to(normal if True else normal, P.shape).copy()
    flip = (D @ normal) > 0
    N[flip] *= -1
    uv = np.stack([P @ np.asarray(uv_axes[0], float), P @ np.asarray(uv_axes[1], float)], -1)
    hits.take(t, ok, P, N, mat, uv)


def _ellipsoid(O, D, hits, c, radii, mat):
    with np.errstate(all="ignore"):
        _ellipsoid_(O, D, hits, c, radii, mat)


def _ellipsoid_(O, D, hits, c, radii, mat):
    c = np.asarray(c, float)
    r = np.asarray(radii, float)
    o = (O - c) / r
    d = D / r
    a = (d * d).sum(1)
    b = 2 * (o * d).sum(1)
    cc = (o * o).sum() - 1.0
    disc = b * b - 4 * a * cc
    ok = disc > 0
    t = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.inf)
    P = O + t[:, None] * D
    N = (P - c) / (r * r)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    uv = np.stack([(P - c)[:, 0] * 40 + c[0] * 97, (P - c)[:, 1] * 40 + c[2] * 53], -1)
    hits.take(t, ok, P, N, mat, uv)


def _cylinder(O, D, hits, a0, a1, radius, mat):
    """Finite cylinder from a0 to a1 with flat caps."""
    with np.errstate(all="ignore"):
        _cylinder_(O, D, hits, a0, a1, radius, mat)


def _cylinder_(O, D, hits, a0, a1, radius, mat):
    a0 = np.asarray(a0, float)
    a1 = np.asarray(a1, float)
    ax = a1 - a0
    L = np.linalg.norm(ax)
    ax = ax / L
    oc = O - a0
    d_perp = D - (D @ ax)[:, None] * ax
    o_perp = oc - (oc @ ax) * ax
    A = (d_perp * d_perp).sum(1)
    B = 2 * (d_perp * o_perp).sum(1)
    C = (o_perp * o_perp).sum() - radius ** 2
    disc = B * B - 4 * A * C
    ok = (disc > 0) & (A > 1e-12)
    t = np.where(ok, (-B - np.sqrt(np.maximum(disc, 0))) / (2 * np.maximum(A, 1e-12)), np.inf)
    P = O + t[:, None] * D
    s = (P - a0) @ ax
    ok &= (s >= 0) & (s <= L)
    rad = (P - a0) - s[:, None] * ax
    N = rad / (np.linalg.norm(rad, axis=1, keepdims=True) + 1e-12)
    # angle around the axis, for bark texture
    ref = np.cross(ax, [0.0, 1.0, 0.0])
    if np.linalg.norm(ref) < 1e-6:
        ref = np.cross(ax, [1.0, 0.0, 0.0])
    ref /= np.linalg.norm(ref)
    ref2 = np.cross(ax, ref)
    ang = np.arctan2(N @ ref2, N @ ref)
    uv = np.stack([s, ang * radius], -1)
    hits.take(t, ok, P, N, mat, uv, aux=np.full(len(t), 0.0))
    # caps
    for cap, nrm in ((a0, -ax), (a1, ax)):
        den = D @ nrm
        with np.errstate(divide="ignore", invalid="ignore"):
            tc = ((cap - O) @ nrm) / den
        Pc = O + tc[:, None] * D
        okc = np.isfinite(tc) & (np.linalg.norm(Pc - cap, axis=1) <= radius) & (den < 0)
        Nc = np.broadcast_to(nrm, Pc.shape).copy()
        rr = np.linalg.norm(Pc - cap, axis=1)
        uvc = np.stack([rr, rr], -1)
        hits.take(tc, okc, Pc, Nc, mat, uvc, aux=np.full(len(tc), 1.0))


class SceneMaps:
    """Static per-pixel maps of the scene around the fire."""

    def __init__(self, scene, flame, resolution: Tuple[int, int], rng: np.random.Generator,
                 supersample: int = 2):
        import cv2
        W, H = resolution
        ss = supersample
        Ws, Hs = W * ss, H * ss
        self.W, self.H = W, H
        self.mpp = scene.view_height_m / H
        self.cx = W * (0.5 + scene.offset_x_frac)
        self.v_h = scene.horizon_frac * H
        self.v_base = scene.base_frac * H
        self.d0 = scene.distance_m
        f_px = self.d0 / self.mpp
        hc = (self.v_base - self.v_h) * self.mpp
        self.cam = np.array([0.0, hc, -self.d0])
        self.fuel_h = scene.fuel_height_m
        # Rays through supersampled pixel centres.
        us = (np.arange(Ws) + 0.5) / ss
        vs = (np.arange(Hs) + 0.5) / ss
        U, V = np.meshgrid(us, vs)
        Dr = np.stack([U - self.cx, -(V - self.v_h), np.full_like(U, f_px)], -1).reshape(-1, 3)
        Dr /= np.linalg.norm(Dr, axis=1, keepdims=True)
        O = self.cam
        hits = _Hits(Dr.shape[0])
        mats = self._build(scene, O, Dr, hits, rng)
        n = Dr.shape[0]
        # Light source: centre of the flame.
        H0 = flame_height_nominal(flame)
        L = np.array([0.0, self.fuel_h + 0.35 * H0, 0.0])
        r0 = max(0.25 * H0, 0.02)
        hit = np.isfinite(hits.t)
        toL = L - hits.P
        dist2 = (toL * toL).sum(1)
        cosv = np.clip((hits.N * toL).sum(1) / np.sqrt(dist2 + 1e-12), 0, 1)
        direct = np.where(hit, cosv / (dist2 + r0 * r0), 0.0) * (r0 * r0 + 0.25 * H0 * H0)
        # Normalised so a surface facing the fire at about one flame height gets ~1.
        direct = np.minimum(direct, 1.0)
        albedo = np.zeros((n, 3))
        ambient = np.zeros((n, 3))
        emis = np.zeros((n, 3))
        ember = np.zeros(n)
        sss = np.zeros(n)
        tex = _noise_tex(rng, 256, 2, 90, 0.9)
        tex2 = _noise_tex(rng, 256, 8, 120, 0.6)
        for mid, m in mats.items():
            sel = hits.mat == mid
            if not sel.any():
                continue
            uv = hits.uv[sel]
            n1 = _sample(tex, uv[:, 0:1] * m.get("tex_scale", 30.0),
                         uv[:, 1:2] * m.get("tex_scale", 30.0)).ravel()
            n2 = _sample(tex2, uv[:, 0:1] * m.get("tex_scale", 30.0) * 3.1 + 17,
                         uv[:, 1:2] * m.get("tex_scale", 30.0) * 3.1 + 5).ravel()
            base = np.asarray(m["albedo"], float)[None, :]
            var = m.get("variation", 0.25)
            a = base * np.clip(1 + var * (0.7 * n1 + 0.3 * n2), 0.2, 2.0)[:, None]
            if m.get("bricks"):
                a = a * self._bricks(hits.uv[sel], rng)[:, None]
            if m.get("bark"):
                along = hits.uv[sel][:, 0]
                around = hits.uv[sel][:, 1]
                stripes = _sample(tex2, along[:, None] * 8.0 + 3, around[:, None] * 160.0).ravel()
                cap = hits.aux[sel] > 0.5
                a = a * np.where(cap, 1.25, np.clip(0.75 + 0.25 * stripes, 0.4, 1.3))[:, None]
                a[cap] = np.asarray(m.get("cap_albedo", m["albedo"]), float) * \
                    np.clip(1 + 0.15 * n1[cap], 0.5, 1.5)[:, None]
                # glowing cracks on the side facing the fire
                cr = np.abs(_sample(tex, along[:, None] * 22.0 + 9, around[:, None] * 60.0 + 3).ravel())
                face = np.clip(cosv[sel] * 1.4, 0, 1)
                ember[sel] = np.clip((0.22 - cr) / 0.22, 0, 1) ** 1.5 * face * m.get("ember", 0.0)
                ember[sel] += np.where(cap, np.clip(0.6 - hits.uv[sel][:, 0] / 0.07, 0, 1), 0.0) * \
                    m.get("ember", 0.0) * 0.6 * face
            albedo[sel] = a
            ambient[sel] = a * np.asarray(m.get("ambient", scene.ambient_rgb), float)[None, :]
            if "emission" in m:
                emis[sel] = np.asarray(m["emission"], float)[None, :] * np.clip(1 + 0.3 * n1, 0.3, 2)[:, None]
            if m.get("sss"):
                ytop = m["sss_top"]
                sss[sel] = np.exp(-np.clip(ytop - hits.P[sel][:, 1], 0, None) / m["sss_depth"]) * \
                    np.clip(hits.N[sel][:, 2] * -1, 0.2, 1)
            if m.get("ember_bed"):
                cr = _sample(tex2, uv[:, 0:1] * 60.0 + 11, uv[:, 1:2] * 60.0 + 4).ravel()
                rad = np.hypot(hits.P[sel][:, 0], hits.P[sel][:, 2]) / max(scene.ring_radius_m * 0.6, 1e-3)
                ember[sel] = np.clip(cr - 0.3, 0, 1.5) * np.clip(1 - rad, 0, 1) * 0.8
            if m.get("indirect_only"):
                direct[sel] = 0.0
        # Sky (no hit)
        if scene.kind == "campfire":
            sky_t = np.clip(-(Dr[:, 1]) * 4 + 1, 0, 1)
            sky = np.array([0.003, 0.005, 0.011])[None, :] * (1 + 1.6 * sky_t[:, None])
            stars = (rng.random(n) > 0.9993) & (Dr[:, 1] > 0.05)
            sky = sky + stars[:, None] * rng.uniform(0.02, 0.12, n)[:, None] * np.array([0.9, 0.95, 1.0])
            emis[~hit] = sky[~hit]
        front = (hit & (hits.P[:, 2] < -0.005)).astype(np.float32)

        def down(x):
            x = x.reshape(Hs, Ws, -1).astype(np.float32)
            y = cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA)
            return y if y.ndim == 3 else y

        self.albedo = down(albedo)
        self.ambient = down(ambient)
        self.direct = down(direct)
        if self.direct.ndim == 3:
            self.direct = self.direct[..., 0]
        self.emission = down(emis)
        self.front = down(front)
        if self.front.ndim == 3:
            self.front = self.front[..., 0]
        self.ember = down(ember)
        if self.ember.ndim == 3:
            self.ember = self.ember[..., 0]
        self.sss = down(sss)
        if self.sss.ndim == 3:
            self.sss = self.sss[..., 0]
        self.lit = (self.albedo * self.direct[..., None]).astype(np.float32)

    # -- helpers ------------------------------------------------------------
    def _bricks(self, uv, rng):
        bw, bh = 0.21, 0.07
        row = np.floor(uv[:, 1] / bh)
        x = uv[:, 0] / bw + 0.5 * (row % 2)
        col = np.floor(x)
        fx = x - col
        fy = uv[:, 1] / bh - row
        mortar = (fx < 0.05) | (fy < 0.08)
        h = np.sin(row * 12.9898 + col * 78.233) * 43758.5453
        tint = 0.75 + 0.5 * (h - np.floor(h))
        return np.where(mortar, 0.55, tint)

    def _build(self, scene, O, D, hits, rng) -> Dict[int, dict]:
        mats: Dict[int, dict] = {}
        kind = scene.kind
        k = 0

        def mat(**m):
            nonlocal k
            k += 1
            mats[k] = m
            return k

        if kind == "campfire":
            m_floor = mat(albedo=(0.17, 0.13, 0.10), tex_scale=6.0, variation=0.45)
            _plane(O, D, hits, (0, 0, 0), (0, 1, 0), m_floor, ((1, 0, 0), (0, 0, 1)))
            # distant tree line: a dark wall far away with a ragged top
            ridge = _noise_tex(rng, 256, 1, 12, 1.2)

            def tree_top(P):
                h = 1.3 + 0.9 * _sample(ridge, P[:, 0:1] * 6.0, np.zeros((len(P), 1))).ravel()
                return P[:, 1] < h
            m_trees = mat(albedo=(0.02, 0.025, 0.02), tex_scale=2.0, variation=0.3,
                          ambient=(0.004, 0.006, 0.010))
            _plane(O, D, hits, (0, 0, 22.0), (0, 0, -1), m_trees, ((1, 0, 0), (0, 1, 0)), inside=tree_top)
            # stone ring
            m_stone = mat(albedo=(0.30, 0.28, 0.26), tex_scale=40.0, variation=0.35)
            ns = 12
            R = scene.ring_radius_m
            for i in range(ns):
                th = 2 * np.pi * (i + 0.5 * rng.random()) / ns
                rx = rng.uniform(0.09, 0.14)
                _ellipsoid(O, D, hits, (R * np.cos(th), rx * 0.45, R * np.sin(th) * 0.9),
                           (rx, rx * rng.uniform(0.55, 0.8), rx * rng.uniform(0.7, 1.0)), m_stone)
            m_log = mat(albedo=(0.10, 0.07, 0.05), tex_scale=30.0, variation=0.3, bark=True,
                        cap_albedo=(0.30, 0.22, 0.14), ember=1.0)
            for (x0, y0, z0, x1, y1, z1, r) in scene.logs:
                _cylinder(O, D, hits, (x0, y0, z0), (x1, y1, z1), r, m_log)
            # ash and coals under the logs
            m_ash = mat(albedo=(0.22, 0.21, 0.20), tex_scale=50.0, variation=0.5, ember_bed=True)
            _ellipsoid(O, D, hits, (0.0, -0.02, 0.0), (R * 0.75, 0.05, R * 0.6), m_ash)
        elif kind == "fireplace":
            gap = scene.wall_gap_m
            ow, oh, oz = scene.opening_half_width_m, scene.opening_height_m, -scene.opening_depth_m
            bw = scene.back_half_width_m
            m_hearth = mat(albedo=(0.20, 0.19, 0.18), tex_scale=25.0, variation=0.5)
            _plane(O, D, hits, (0, 0, 0), (0, 1, 0), m_hearth, ((1, 0, 0), (0, 0, 1)),
                   inside=lambda P: (P[:, 2] > oz - 0.4) & (P[:, 2] < gap))
            m_back = mat(albedo=(0.30, 0.15, 0.10), tex_scale=8.0, variation=0.35, bricks=True)
            _plane(O, D, hits, (0, 0, gap), (0, 0, -1), m_back, ((1, 0, 0), (0, 1, 0)),
                   inside=lambda P: (np.abs(P[:, 0]) <= bw) & (P[:, 1] < oh + 0.3))
            m_side = mat(albedo=(0.24, 0.12, 0.08), tex_scale=8.0, variation=0.35, bricks=True)
            for sgn in (-1, 1):
                p0 = np.array([sgn * ow, 0, oz])
                p1 = np.array([sgn * bw, 0, gap])
                dirv = p1 - p0
                nrm = np.cross(dirv, [0, 1, 0])
                nrm = nrm / np.linalg.norm(nrm)
                if nrm[0] * sgn > 0:
                    nrm = -nrm
                tang = dirv / np.linalg.norm(dirv)
                _plane(O, D, hits, p0, nrm, m_side, (tuple(tang), (0, 1, 0)),
                       inside=lambda P, p0=p0, p1=p1: ((P[:, 2] >= p0[2]) & (P[:, 2] <= p1[2])
                                                       & (P[:, 1] < oh + 0.3)))
            # lintel and surround: a stone face in front of the fire with an opening
            m_sur = mat(albedo=(0.42, 0.40, 0.37), tex_scale=10.0, variation=0.25,
                        indirect_only=True, ambient=(0.010, 0.008, 0.007))
            _plane(O, D, hits, (0, 0, oz), (0, 0, -1), m_sur, ((1, 0, 0), (0, 1, 0)),
                   inside=lambda P: ~((np.abs(P[:, 0]) < ow) & (P[:, 1] < oh)))
            m_log = mat(albedo=(0.11, 0.08, 0.055), tex_scale=30.0, variation=0.3, bark=True,
                        cap_albedo=(0.34, 0.25, 0.16), ember=1.0)
            for (x0, y0, z0, x1, y1, z1, r) in scene.logs:
                _cylinder(O, D, hits, (x0, y0, z0), (x1, y1, z1), r, m_log)
            m_grate = mat(albedo=(0.03, 0.03, 0.03), tex_scale=40.0, variation=0.2)
            for x in np.linspace(-0.3, 0.3, 4):
                _cylinder(O, D, hits, (x, 0.05, -0.16), (x, 0.05, 0.14), 0.012, m_grate)
            _cylinder(O, D, hits, (-0.36, 0.06, -0.16), (0.36, 0.06, -0.16), 0.014, m_grate)
        elif kind == "candle":
            gap = scene.wall_gap_m
            m_table = mat(albedo=(0.32, 0.19, 0.10), tex_scale=14.0, variation=0.35)
            _plane(O, D, hits, (0, 0, 0), (0, 1, 0), m_table, ((1, 0, 0), (0, 0, 1)),
                   inside=lambda P: P[:, 2] < gap)
            m_wall = mat(albedo=(0.55, 0.47, 0.38), tex_scale=10.0, variation=0.08)
            _plane(O, D, hits, (0, 0, gap), (0, 0, -1), m_wall, ((1, 0, 0), (0, 1, 0)))
            r = scene.candle_radius_m
            h = scene.fuel_height_m
            m_wax = mat(albedo=(0.80, 0.74, 0.62), tex_scale=60.0, variation=0.05,
                        sss=True, sss_top=h, sss_depth=0.022)
            _cylinder(O, D, hits, (0, 0, 0), (0, h, 0), r, m_wax)
            m_wick = mat(albedo=(0.02, 0.02, 0.02), tex_scale=40.0, variation=0.1,
                         indirect_only=True)
            _cylinder(O, D, hits, (0.0, h - 0.002, 0.0), (0.0008, h + 0.009, 0.0), 0.0007, m_wick)
            # a holder plate
            m_plate = mat(albedo=(0.45, 0.40, 0.32), tex_scale=50.0, variation=0.1)
            _cylinder(O, D, hits, (0, 0, 0), (0, 0.006, 0), r * 2.1, m_plate)
        elif kind == "bare":
            # a dark floor and a burner disc, for a flame shown on its own
            m_floor = mat(albedo=(0.10, 0.10, 0.11), tex_scale=10.0, variation=0.3)
            _plane(O, D, hits, (0, 0, 0), (0, 1, 0), m_floor, ((1, 0, 0), (0, 0, 1)))
            if scene.ring_radius_m > 0 and scene.fuel_height_m > 0:
                m_disc = mat(albedo=(0.22, 0.22, 0.24), tex_scale=40.0, variation=0.2)
                _cylinder(O, D, hits, (0, 0, 0), (0, scene.fuel_height_m * 0.92, 0), scene.ring_radius_m, m_disc)
        else:
            raise ValueError(f"unknown scene kind {kind!r}")
        return mats


def flame_height_nominal(flame) -> float:
    h = flame.height_m
    if callable(h):
        h = float(np.mean(h(np.linspace(0, 10, 50))))
    if h is None:
        h = 2.0 * flame.diameter_m
    return float(h)


# ---------------------------------------------------------------------------
# Per-frame renderer
# ---------------------------------------------------------------------------

class FireRenderer:
    """Render frames of one fire clip. ``frame(k)`` returns RGB uint8."""

    SCALAR_FIELDS = ("intensity", "height_m", "lean", "sway", "turbulence", "puff_hz",
                     "puff_depth", "puff_jitter", "color_temp", "sparks", "roughness",
                     "brightness", "flicker")

    def __init__(self, flame, scene, resolution: Tuple[int, int], fps: float,
                 n_frames: int, seed: int = 0):
        import cv2  # noqa: F401
        self.flame, self.scene = flame, scene
        self.W, self.H = resolution
        self.fps = float(fps)
        self.n = int(n_frames)
        rng = np.random.default_rng(seed)
        t = np.arange(self.n) / self.fps
        self.t = t
        dur = self.n / self.fps
        D = float(flame.diameter_m)
        self.D = D
        S = {}
        for name in self.SCALAR_FIELDS:
            v = getattr(flame, name)
            if name == "height_m" and v is None:
                v = 2.0 * D
            if name == "puff_hz" and v is None:
                v = 1.5 / np.sqrt(D)          # Cetegen and Ahmed (1993)
            S[name] = _series(v, t)
        self.S = S
        self.SS = {name: _series(getattr(scene, name), t) for name in
                   ("light_gain", "ember_gain", "sss_gain", "flame_exposure", "bloom", "exposure")}
        self.maps = SceneMaps(scene, flame, resolution, rng)
        m = self.maps
        # Tongues
        nt = max(int(flame.n_tongues), 1)
        spread = float(flame.spread_m if flame.spread_m is not None else 0.0)
        if nt == 1:
            xs = np.array([0.0])
        else:
            xs = np.linspace(-spread / 2, spread / 2, nt) + rng.normal(0, 0.06 * spread / nt, nt)
        rel = np.abs(xs) / max(spread / 2, 1e-9)
        self.tx = xs
        self.tr = np.full(nt, D / 2 if nt == 1 else max(D / 2 / np.sqrt(nt), spread / (2.2 * nt)) * 1.25)
        self.th = (1 - 0.35 * rel ** 2) * rng.uniform(0.85, 1.12, nt) if nt > 1 else np.ones(1)
        self.y_w = float(flame.base_width_at)
        # Puffing: one toroidal vortex forms over the whole fuel bed, so the
        # tongues share a master phase, each with a slowly wandering offset.
        puff = S["puff_hz"]
        jn = _smooth_noise(int(rng.integers(1 << 30)), dur, f_hi=max(0.6, 0.15 * puff.mean()))
        f0 = puff * np.clip(1 + S["puff_jitter"] * jn(t), 0.3, 2.0)
        phi0 = 2 * np.pi * np.cumsum(f0) / self.fps + rng.uniform(0, 2 * np.pi)
        self.phase = np.zeros((nt, self.n))
        self.pamp = np.zeros((nt, self.n))
        self.freq = np.repeat(f0[None, :], nt, 0)
        for i in range(nt):
            dn = _smooth_noise(int(rng.integers(1 << 30)), dur, f_hi=0.5, beta=2.0)
            an = _smooth_noise(int(rng.integers(1 << 30)), dur, f_hi=max(0.8, 0.2 * puff.mean()), beta=1.0)
            off = (rng.normal(0, 0.5) + 0.5 * dn(t)) if nt > 1 else 0.0
            self.phase[i] = phi0 + off
            self.pamp[i] = np.clip(1 + 0.2 * an(t), 0.4, 1.6)
        # Broadband flicker: 1/f noise up to 14 Hz, one series per tongue for the
        # height and one shared series for the emitted light.
        f_fl = min(14.0, 0.45 * self.fps)
        self.fl_h = np.zeros((nt, self.n))
        for i in range(nt):
            hn = _smooth_noise(int(rng.integers(1 << 30)), dur, f_hi=f_fl, beta=_FL_HB)
            self.fl_h[i] = np.clip(hn(t), -3, 3)
        ln = _smooth_noise(int(rng.integers(1 << 30)), dur, f_hi=f_fl, beta=_FL_LB)
        self.fl_l = np.clip(ln(t), -3, 3)
        # Intrinsic slow sway (draughts), added to the lean.
        sw = _smooth_noise(int(rng.integers(1 << 30)), dur, f_hi=0.8, beta=1.5)
        self.lean = S["lean"] + S["sway"] * np.clip(sw(t), -3, 3)
        # Rise speed and noise scroll (integrals, so a varying turbulence stays smooth).
        self.v_rise = 1.1 * np.sqrt(_G * D) * float(flame.rise_scale)
        sp = self.v_rise * S["turbulence"]
        self.offA = np.cumsum(sp) / self.fps
        self.offB = np.cumsum(sp * 1.6) / self.fps
        self.offW = np.cumsum(sp * 0.55) / self.fps
        self.texA = _noise_tex(rng, 256, 3, 64, 1.0)
        self.texB = _noise_tex(rng, 256, 6, 100, 0.8)
        self.texW = _noise_tex(rng, 256, 2, 16, 1.2)
        self.texW2 = _noise_tex(rng, 256, 2, 16, 1.2)
        self.texE = _noise_tex(rng, 256, 3, 40, 1.0)
        self.lut = _palette_lut(getattr(flame, "palette", "wood"))
        # Flame box in pixels.
        Hmax = float(np.max(S["height_m"] * np.clip(S["intensity"], 0, None) ** 0.4)) * 1.6 + 1e-3
        if getattr(flame, "model", "tongues") == "advected":
            Hmax *= 1.35                            # detached pockets rise above the flame tips
        Lmax = float(np.max(np.abs(self.lean))) * Hmax
        half = spread / 2 + float(np.max(self.tr)) * 1.6 + Lmax + 0.1 * Hmax
        if getattr(flame, "model", "tongues") == "advected":
            half += 0.3 * Hmax                      # room for the flow to carry flames sideways
        x0 = int(max(0, np.floor(m.cx - half / m.mpp)))
        x1 = int(min(self.W, np.ceil(m.cx + half / m.mpp)))
        v_fuel = m.v_base - self.scene.fuel_height_m / m.mpp
        y0 = int(max(0, np.floor(v_fuel - Hmax / m.mpp)))
        y1 = int(np.ceil(v_fuel + 0.15 * Hmax / m.mpp + 2))
        if getattr(flame, "model", "tongues") != "advected":
            y1 = min(self.H, y1)                    # the advected flame keeps its base, also below the frame
        y1 = max(y1, y0 + 2)
        self.box = (x0, x1, y0, y1)
        u = np.arange(x0, x1) + 0.5
        v = np.arange(y0, y1) + 0.5
        self.Xb = ((u - m.cx) * m.mpp)[None, :].repeat(len(v), 0).astype(np.float32)
        self.Yb = ((v_fuel - v) * m.mpp)[:, None].repeat(len(u), 1).astype(np.float32)
        self.w0 = float(np.mean(self.tr)) * 2
        # Column range of each tongue inside the box (tongues are narrow).
        reach = self.tr * 1.8 + Lmax + 0.35 * self.w0 * 1.7 * float(flame.warp) + 2 * m.mpp
        xcol = self.Xb[0]
        self.cols = []
        for i in range(nt):
            sel = np.flatnonzero(np.abs(xcol - self.tx[i]) <= reach[i])
            self.cols.append((int(sel.min()), int(sel.max()) + 1) if sel.size else (0, 0))
        # Sparks
        self._init_sparks(rng, dur)
        # Embers on logs: slow glow noise
        self.ember_tex = _noise_tex(rng, 256, 2, 24, 1.0)
        ys_, xs_ = np.nonzero(m.ember > 1e-3)
        if ys_.size:
            self.ebox = (int(xs_.min()), int(xs_.max()) + 1, int(ys_.min()), int(ys_.max()) + 1)
            ex0, ex1, ey0, ey1 = self.ebox
            self.eu = (np.arange(ex0, ex1)[None, :] * 0.7).repeat(ey1 - ey0, 0).astype(np.float32)
            self.ev = (np.arange(ey0, ey1)[:, None] * 0.7).repeat(ex1 - ex0, 1).astype(np.float32)
            self.emask = m.ember[ey0:ey1, ex0:ex1][..., None]
        else:
            self.ebox = None
        self.fl = np.zeros((self.H, self.W, 3), np.float32)
        self.vis = (1 - m.front)[..., None].astype(np.float32)
        # Power reference at nominal intensity, for scene lighting.
        self.model = getattr(flame, "model", "tongues")
        if self.model == "advected":
            self._adv_init(rng, dur)
            self._adv_reset(0, nominal=True, warm=30)
            ps = []
            for _ in range(16):
                self._adv_step(0, nominal=True)
                ps.append(self._flame_advected(0, nominal=True, advance=False)[1])
            self.P_ref = float(np.mean(ps)) + 1e-9
            self._adv_T = None
        elif self.model == "tongues":
            ks = np.linspace(0, self.n - 1, min(24, self.n)).astype(int)
            self.P_ref = float(np.mean([self._flame(k, nominal=True)[1] for k in ks])) + 1e-9
        else:
            raise ValueError(f"unknown flame model {self.model!r}; choose 'tongues' or 'advected'")
        self._E_prev = None

    # -- sparks -------------------------------------------------------------
    def _init_sparks(self, rng, dur):
        rate = self.S["sparks"]
        rmax = float(np.max(rate)) if rate.size else 0.0
        if rmax <= 0:
            self.sp = None
            return
        n = rng.poisson(rmax * (dur + 3))
        b = rng.uniform(-3, dur, n)
        keep = rng.random(n) < np.interp(np.clip(b, 0, dur), self.t, rate) / rmax
        b = b[keep]
        n = b.size
        H0 = float(np.mean(self.S["height_m"]))
        self.sp = dict(
            b=b, life=rng.uniform(0.5, 2.2, n),
            x0=rng.normal(0, 0.25 * max(self.flame.spread_m or self.D, self.D), n),
            y0=rng.uniform(0.0, 0.5, n) * H0,
            vy=rng.uniform(0.6, 1.4, n) * self.v_rise * 0.8,
            wa=rng.uniform(0.01, 0.06, n) * H0, wf=rng.uniform(0.5, 2.5, n),
            wp=rng.uniform(0, 2 * np.pi, n), br=rng.uniform(0.4, 1.0, n))

    def _sparks(self, k, img):
        import cv2
        if self.sp is None:
            return
        s = self.sp
        t = self.t[k]
        age = t - s["b"]
        alive = (age > 0) & (age < s["life"])
        if not alive.any():
            return
        m = self.maps
        lean = self.lean[k]
        v_fuel = m.v_base - self.scene.fuel_height_m / m.mpp
        dt = 0.8 / self.fps
        for j in np.flatnonzero(alive):
            pts = []
            for a in (age[j] - dt, age[j]):
                a = max(a, 0)
                y = s["y0"][j] + s["vy"][j] * 1.2 * (1 - np.exp(-a / 1.2))
                x = s["x0"][j] + s["wa"][j] * np.sin(2 * np.pi * s["wf"][j] * a + s["wp"][j]) + lean * y * 0.8
                pts.append((m.cx + x / m.mpp, v_fuel - y / m.mpp))
            fade = (1 - age[j] / s["life"][j]) ** 1.3
            c = s["br"][j] * fade * 3.0
            p0 = (int(round(pts[0][0] * 4)), int(round(pts[0][1] * 4)))
            p1 = (int(round(pts[1][0] * 4)), int(round(pts[1][1] * 4)))
            cv2.line(img, p0, p1, (c * 1.0, c * 0.45, c * 0.08), 1, cv2.LINE_AA, shift=2)

    # -- flame --------------------------------------------------------------
    def _flame(self, k: int, nominal: bool = False):
        if getattr(self, "model", "tongues") == "advected":
            return self._flame_advected(k, nominal)
        S = self.S
        I = 1.0 if nominal else max(float(S["intensity"][k]), 0.0)
        Ht = float(S["height_m"][k]) * I ** 0.4 + 1e-6
        lean = 0.0 if nominal else float(self.lean[k])
        rough = float(S["roughness"][k])
        pd = float(S["puff_depth"][k])
        fk = 0.0 if nominal else float(S["flicker"][k])
        Xb, Yb, w0 = self.Xb, self.Yb, self.w0
        ysg = np.clip(Yb / Ht, 0, None)
        xl = Xb - lean * Ht * ysg ** 2
        sc = 1.0 / w0
        nA = _scroll(self.texA, xl * sc * 40.0, Yb * sc * 20.0, self.offA[k] * sc * 20.0)
        nB = _scroll(self.texB, xl * sc * 60.0 + 37.0, Yb * sc * 30.0, self.offB[k] * sc * 30.0)
        wx = _scroll(self.texW, xl * sc * 14.0, Yb * sc * 8.0, self.offW[k] * sc * 8.0)
        wy = _scroll(self.texW2, xl * sc * 14.0 + 91.0, Yb * sc * 8.0, self.offW[k] * sc * 8.0)
        ero = 0.5 + 0.5 * np.tanh(0.9 * (0.75 * nA + 0.30 * nB))
        Sum = np.zeros_like(Yb)
        blue = np.zeros_like(Yb) if self.flame.blue_base > 0 else None
        Xfull, Yfull, wxf, wyf, erof, xlf = Xb, Yb, wx, wy, ero, xl
        for i in range(len(self.tx)):
            c0, c1 = self.cols[i]
            if c1 <= c0:
                continue
            Yb, wx, wy, ero, xl = (Yfull[:, c0:c1], wxf[:, c0:c1], wyf[:, c0:c1],
                                   erof[:, c0:c1], xlf[:, c0:c1])
            ph = self.phase[i, k]
            amp = self.pamp[i, k] * pd
            Hi = Ht * self.th[i] * (1 + 0.45 * amp * np.sin(ph))
            if fk:
                Hi = Hi * max(1 + _FL_HA * fk * self.fl_h[i, k], 0.3)
            ys = Yb / Hi
            xw = xl - self.tx[i] + 0.35 * w0 * wx * (0.12 + np.clip(ys, 0, 1.5)) * self.flame.warp
            ysw = ys + 0.06 * wy * self.flame.warp
            yw = self.y_w
            prof = np.minimum(np.sqrt(np.clip(ysw / yw, 0, 1)), 1.0) * \
                np.clip((1.25 - ysw) / (1.25 - yw), 0, 1) ** 1.1
            lam = max(self.v_rise / (max(self.freq[i, k], 0.05) * Hi), 0.2)
            wmod = np.clip(1 + amp * np.sin(ph - 2 * np.pi * ysw / lam), 0.05, None)
            w = self.tr[i] * prof * wmod + 1e-6
            core = np.clip(1 - np.abs(xw) / w, 0, 1)
            vert = np.clip(1 - 0.35 * ysw, 0, 1) * np.clip((ysw + 0.04) / 0.30, 0, 1) ** 0.6
            Ti = core ** 0.75 * vert * (1 + 0.3 * amp * np.sin(ph)) -                 rough * ero * (0.12 + 0.88 * np.clip(ysw, 0, 1.6))
            if blue is not None:
                blue[:, c0:c1] += core * np.clip(1 - ysw / 0.25, 0, 1) * np.clip((ysw + 0.02) / 0.06, 0, 1)
                Ti = Ti * np.clip((ysw - 0.10) / 0.18, 0, 1) ** 0.8
            Sum[:, c0:c1] += np.clip(Ti, 0, None)
        Yb = Yfull
        import cv2
        det = float(getattr(self.flame, "detail", 0.0))
        if det:
            # streaks inside the flame body, rising with the gas
            st = _scroll(self.texB, xlf * sc * 26.0 + 11.0, Yb * sc * 7.0, self.offB[k] * sc * 7.0)
            Sum = Sum * np.clip(1.0 - det * (0.5 + 0.5 * np.tanh(1.3 * st + 0.5 * nA)), 0.05, 1.0)
        Sum = cv2.GaussianBlur(Sum.astype(np.float32), (0, 0), 0.7)
        T = 1 - np.exp(-1.7 * Sum)
        ct = float(S["color_temp"][k])
        idx = (np.clip(T * ct, 0, 0.999) * (len(self.lut) - 1)).astype(np.int32)
        emis = self.lut[idx] * (float(S["brightness"][k]) * I ** 0.6 *
                                max(1 + _FL_LA * fk * self.fl_l[k], 0.2))
        if blue is not None:
            emis = emis + (np.clip(blue, 0, 1) * self.flame.blue_base * I ** 0.6)[..., None] * \
                np.array([0.10, 0.22, 1.0], dtype=np.float32)
        P = float((emis @ _LUMA).sum())
        return emis.astype(np.float32), P


    # -- advected flame -------------------------------------------------------
    def _adv_init(self, rng, dur):
        """Grid, noise and source series of the advected flame model."""
        import cv2
        x0, x1, y0, y1 = self.box
        bh, bw = y1 - y0, x1 - x0
        s = min(1.0, 420.0 / max(bh, 1))
        self.gh, self.gw = max(int(round(bh * s)), 8), max(int(round(bw * s)), 8)
        self.g_dx = self.maps.mpp * bh / self.gh                       # metres per cell
        self.gX = cv2.resize(self.Xb, (self.gw, self.gh), interpolation=cv2.INTER_LINEAR)
        self.gY = cv2.resize(self.Yb, (self.gw, self.gh), interpolation=cv2.INTER_LINEAR)
        jj, ii = np.meshgrid(np.arange(self.gw, dtype=np.float32), np.arange(self.gh, dtype=np.float32))
        self.g_j, self.g_i = jj, ii
        self.psiA = _noise_tex(rng, 256, 2, 12, 1.4)
        self.psiB = _noise_tex(rng, 256, 6, 48, 1.1)
        self.coolT = _noise_tex(rng, 256, 3, 40, 1.0)
        nt = len(self.tx)
        t = self.t
        self.src_a = np.zeros((nt, self.n))
        self.src_x = np.zeros((nt, self.n))
        for i in range(nt):
            an = _smooth_noise(int(rng.integers(1 << 30)), dur, f_hi=1.6, beta=1.5)
            xn = _smooth_noise(int(rng.integers(1 << 30)), dur, f_hi=0.7, beta=2.0)
            self.src_a[i] = np.clip(0.95 + 0.30 * an(t), 0.35, 1.5)
            self.src_x[i] = 0.5 * self.tr[i] * np.clip(xn(t), -2.5, 2.5)
        self._adv_T = None
        self._adv_k = None
        self._adv_time = 0.0

    def _adv_step(self, k: int, nominal: bool = False):
        """Advance the heat field by one frame with the settings of frame ``k``."""
        import cv2
        S, fl = self.S, self.flame
        I = 1.0 if nominal else max(float(S["intensity"][k]), 0.0)
        Ht = float(S["height_m"][k]) * I ** 0.4 + 1e-6
        lean = 0.0 if nominal else float(self.lean[k])
        rough = float(S["roughness"][k])
        pd = float(S["puff_depth"][k])
        fk = 0.0 if nominal else float(S["flicker"][k])
        turb = float(S["turbulence"][k])
        v0, w0, dx = self.v_rise, self.w0, self.g_dx
        gX, gY = self.gX, self.gY
        nsub = 2
        dt = 1.0 / self.fps / nsub
        T = self._adv_T
        ysg = np.clip(gY / Ht, 0.0, 2.0)
        half = max(float(fl.spread_m or 0.0) / 2.0, 0.0) + w0
        L1, L2 = 1.3 * w0, 0.45 * w0
        ph = float(self.phase[0, k])
        puff = 1.0 + pd * np.sin(ph)
        for _ in range(nsub):
            tt = self._adv_time
            # turbulent velocity as the curl of a scrolling potential (divergence-free)
            p1 = _scroll(self.psiA, gX / L1 * 22.0, gY / L1 * 22.0, 0.55 * v0 * tt / L1 * 22.0)
            p2 = _scroll(self.psiB, gX / L2 * 16.0 + 40.0, gY / L2 * 16.0, 0.8 * v0 * tt / L2 * 16.0)
            # cv2.remap places samples on a 1/32 texel lattice, which a fine grid shows as
            # steps. Smoothing over about half a texel removes them before the gradient.
            p1 = cv2.GaussianBlur(p1, (0, 0), float(np.clip(0.6 * L1 / (22.0 * dx), 0.8, 20.0)))
            p2 = cv2.GaussianBlur(p2, (0, 0), float(np.clip(0.6 * L2 / (16.0 * dx), 0.8, 20.0)))
            gy1, gx1 = np.gradient(p1)
            gy2, gx2 = np.gradient(p2)
            n1 = float(np.sqrt(np.mean(gy1 ** 2 + gx1 ** 2))) + 1e-9
            n2 = float(np.sqrt(np.mean(gy2 ** 2 + gx2 ** 2))) + 1e-9
            grow = (0.40 + ysg) * turb * v0
            tu = (0.50 * gy1 / n1 + 0.28 * gy2 / n2) * grow
            tv = (0.50 * gx1 / n1 + 0.28 * gx2 / n2) * grow            # image rows run downward
            Ts = cv2.GaussianBlur(T, (0, 0), 2.0)
            up = v0 * (0.42 + 0.65 * np.clip(Ts, 0.0, 1.2)) * (1.0 + 0.35 * pd * np.sin(ph))
            u = tu + lean * v0 * 1.3 * (0.3 + ysg) - 0.05 * v0 * puff * (gX / half) * np.exp(-2.0 * ysg)
            mx = (self.g_j - u * (dt / dx)).astype(np.float32)
            my = (self.g_i + (up - tv) * (dt / dx)).astype(np.float32)
            T = cv2.remap(T, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            # burn-out, uneven so the tips tear and pockets detach
            cn = _scroll(self.coolT, gX / w0 * 34.0, gY / w0 * 20.0, 0.8 * v0 * tt / w0 * 20.0)
            cn = cv2.GaussianBlur(cn, (0, 0), float(np.clip(0.5 * w0 / (34.0 * dx), 0.6, 12.0)))
            rate = (0.58 * v0 / Ht) * (0.55 + 1.6 * rough * (0.5 + 0.5 * np.tanh(1.2 * cn)))
            rate = rate * np.clip((ysg - 0.12) / 0.25, 0.12, 1.0)       # the lower body keeps burning
            T = np.clip(T - dt * rate, 0.0, None)
            # fuel bed: each tongue feeds heat near the base, with wandering strength and place
            src = np.zeros_like(T)
            for i in range(len(self.tx)):
                a = self.th[i] * self.src_a[i, k] * (1.0 + 0.3 * pd * np.sin(self.phase[i, k]))
                src += a * np.exp(-((gX - self.tx[i] - self.src_x[i, k]) / (1.15 * self.tr[i])) ** 2)
            hb = max(0.10 * Ht, 0.05 * v0)                              # deep enough for the gas to heat up
            base = np.clip(1.0 - np.abs(gY - 0.4 * hb) / hb, 0.0, 1.0) ** 2
            want = (1.0 - np.exp(-1.7 * src)) * (1.02 * I ** 0.3)
            T = T + np.clip(want - T, 0.0, None) * base * 0.9
            self._adv_time += dt
        self._adv_T = cv2.GaussianBlur(T.astype(np.float32), (0, 0), 0.4)

    def _adv_reset(self, k: int, nominal: bool = False, warm: int = 30):
        self._adv_T = np.zeros((self.gh, self.gw), np.float32)
        self._adv_time = float(self.t[k]) - warm / self.fps
        for _ in range(warm):
            self._adv_step(k, nominal)

    def _flame_advected(self, k: int, nominal: bool = False, advance: bool = True):
        import cv2
        S = self.S
        if advance:
            if self._adv_T is None or self._adv_k is None or k != self._adv_k + 1:
                self._adv_reset(k, nominal)
            self._adv_step(k, nominal)
            self._adv_k = None if nominal else k
        I = 1.0 if nominal else max(float(S["intensity"][k]), 0.0)
        Ht = float(S["height_m"][k]) * I ** 0.4 + 1e-6
        fk = 0.0 if nominal else float(S["flicker"][k])
        x0, x1, y0, y1 = self.box
        T = cv2.resize(self._adv_T, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        Yb, sc = self.Yb, 1.0 / self.w0
        det = float(getattr(self.flame, "detail", 0.0))
        if det:
            tt = self._adv_time
            st = _scroll(self.texA, self.Xb * sc * 22.0 + 11.0, Yb * sc * 9.0, 0.8 * self.v_rise * tt * sc * 9.0)
            T = T * np.clip(1.0 - det * (0.5 + 0.5 * np.tanh(1.3 * st)), 0.05, 1.0)
        T = np.clip(T - 0.07, 0.0, None) * np.clip((Yb / Ht + 0.02) / 0.10, 0.0, 1.0) ** 0.5
        ct = float(S["color_temp"][k])
        idx = (np.clip(0.85 * T * ct, 0, 0.999) * (len(self.lut) - 1)).astype(np.int32)
        emis = self.lut[idx] * (float(S["brightness"][k]) * I ** 0.6 *
                                max(1 + _FL_LA * fk * self.fl_l[k], 0.2))
        if self.flame.blue_base > 0:
            blue = np.clip(T * 1.4, 0, 1) * np.clip(1 - Yb / (0.22 * Ht), 0, 1)
            emis = emis + (blue * self.flame.blue_base * I ** 0.6)[..., None] * \
                np.array([0.10, 0.22, 1.0], dtype=np.float32)
        P = float((emis @ _LUMA).sum())
        return emis.astype(np.float32), P

    # -- frame --------------------------------------------------------------
    def frame(self, k: int) -> np.ndarray:
        import cv2
        m = self.maps
        emis, P = self._flame(k)
        E = P / self.P_ref
        sc = self.scene
        q = {name: np.float32(v[k]) for name, v in self.SS.items()}
        light = np.asarray(sc.light_rgb, np.float32) * np.float32(E * q["light_gain"])
        img = m.ambient + m.lit * light + m.emission
        # Embers on logs and candle wax glow
        if self.ebox is not None:
            ex0, ex1, ey0, ey1 = self.ebox
            g = _sample(self.ember_tex, self.eu + np.float32(self.t[k] * 3.0),
                        self.ev - np.float32(self.t[k] * 1.5))
            glow = self.emask * (np.clip(0.55 + 0.45 * g, 0, 1.5)[..., None] *
                                 np.float32((0.4 + 0.6 * np.sqrt(max(E, 0))) * q["ember_gain"]))
            img[ey0:ey1, ex0:ex1] += glow * np.array([2.2, 0.55, 0.08], np.float32)
        if m.sss.any():
            img = img + m.sss[..., None] * np.array([1.0, 0.55, 0.22], np.float32) * \
                np.float32(E) * q["sss_gain"]
        # Flame (hidden behind surfaces in front of it)
        x0, x1, y0, y1 = self.box
        fl = self.fl
        fl.fill(0)
        fl[y0:min(y1, self.H), x0:x1] = emis[:max(min(y1, self.H) - y0, 0)]
        self._sparks(k, fl)
        fl *= self.vis
        img += fl * q["flame_exposure"]
        # Bloom
        small = cv2.resize(fl, (max(self.W // 4, 1), max(self.H // 4, 1)), interpolation=cv2.INTER_AREA)
        b1 = cv2.GaussianBlur(small, (0, 0), 1.5)
        b2 = cv2.GaussianBlur(small, (0, 0), 6.0)
        bloom = cv2.resize(0.6 * b1 + 0.4 * b2, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        img += bloom * q["bloom"]
        return _tone8(img, float(q["exposure"]))
