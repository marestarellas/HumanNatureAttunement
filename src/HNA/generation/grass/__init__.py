"""
Grass in wind: a meadow or a wheat field with gust waves, and blades up close.

Two views share one model of the wind.

- **Field** (``View.kind = "field"``). A camera at ``camera_m`` looks over
  grass of height ``height_m`` to the horizon, or down on it from above. The
  field is painted once, blade by blade, from far to near. Each frame leans
  that picture by the local wind, every row by a share of the blade height
  there, and brightens the bent grass (``sheen``), which is the pale wave
  that crosses a field in a gust. Blades nearest to the camera are drawn one
  by one in every frame.
- **Close-up** (``View.kind = "closeup"``). Blades or wheat ears in three
  depths against a blurred background. Each blade is a damped oscillator
  pushed by the wind at its place.

The wind is a mean speed ``speed_ms`` times a gust field that travels with
the wind and changes on the way (``gustiness``, ``gust_size_m``), plus fine
turbulence that makes single blades tremble (``flutter``). A blade bends by
``q / (1 + q)`` of its largest angle, with ``q = (U / 5.5) ** 2 / stiffness``
for a local wind speed ``U``.

The looks are presets (``PRESETS``): a green meadow, a wheat field, a flower
meadow seen from above, blades up close and wheat ears up close.

    from HNA.generation import grass
    grass.synthesise("wheat.mp4", duration_s=20, preset="wheat_field")

    from HNA.generation import Score, Sine
    score = Score(60, 30).add("wind.speed_ms", Sine(0.1), base=5.0, depth=3.0, lo=0.5)
    grass.synthesise("gusts.mp4", duration_s=60, preset="meadow", score=score)

Score targets are ``wind.<field>``, ``grass.<field>`` and ``sun.<field>`` for
the fields in ``SCORABLE_WIND``, ``SCORABLE_GRASS`` and ``SCORABLE_SUN``, and
``image.<op>`` for the frame.

The gust and turbulence fields never repeat. They drift on periodic grids,
and their shapes renew faster than the drift wraps.
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

__all__ = ["Wind", "Grass", "Sun", "View", "GrassResult", "PRESETS", "get", "synthesise", "render_frames",
           "GrassRenderer", "SCORABLE_WIND", "SCORABLE_GRASS", "SCORABLE_SUN", "bend_fraction"]

RGB = Tuple[float, float, float]


@dataclass
class Wind:
    speed_ms: float = 4.0            # mean wind speed
    gustiness: float = 0.6           # strength of the gusts relative to the mean
    gust_size_m: float = 5.0         # length of a gust along the wind
    direction_deg: float = 0.0       # 0 to the right, 90 away from the viewer, 180 to the left
    flutter: float = 1.0             # tremble of single blades in fine turbulence


@dataclass
class Grass:
    height_m: float = 0.45
    stiffness: float = 1.0           # resistance to bending
    density: float = 1.0             # blades per unit of ground, relative
    color_base: RGB = (0.16, 0.34, 0.08)     # colour low on the blade (display values, 0 to 1)
    color_tip: RGB = (0.50, 0.68, 0.22)      # colour at the tip
    variation: float = 0.25          # colour difference between blades
    sheen: float = 1.0               # brightening of bent grass
    ears: float = 0.0                # share of stems that carry an ear (wheat)
    ear_color: RGB = (0.86, 0.70, 0.36)
    flowers: float = 0.0             # flowers per square metre of meadow
    blade_mm: float = 7.0            # width of a blade


@dataclass
class Sun:
    intensity: float = 1.0           # direct light on the grass
    ambient: float = 0.45            # light that stays in a cloud shadow, relative to full sun
    cloud_shadow: float = 0.0        # 0 open sun, 1 deep cloud shadows that drift over the field
    shadow_size_m: float = 60.0
    sky_zenith: RGB = (0.25, 0.47, 0.80)
    sky_horizon: RGB = (0.72, 0.82, 0.92)
    clouds: float = 0.4              # still clouds painted in the sky


@dataclass
class View:
    kind: str = "field"              # field | closeup
    camera_m: float = 1.5            # height of the camera (field)
    pitch_deg: float = -9.0          # tilt of the camera, negative looks down (field)
    fov_deg: float = 58.0            # horizontal field of view (field)
    foreground: float = 1.0          # blades drawn singly in front of the camera, relative number (field)
    treeline: float = 1.0            # height of the dark trees on the horizon, 0 for none (field)
    width_m: float = 0.45            # width of the frame at the sharp blades (closeup)
    backdrop: str = "grass"          # blurred background, grass | sky (closeup)


SCORABLE_WIND = ("speed_ms", "gustiness", "flutter")
SCORABLE_GRASS = ("stiffness", "sheen")
SCORABLE_SUN = ("intensity", "ambient", "cloud_shadow")

_U0 = 5.5                # wind speed at which a blade of stiffness 1 bends by half its largest angle
_THETA_MAX = 1.2         # largest bend of a blade, radians


PRESETS: Dict[str, Tuple[Wind, Grass, Sun, View]] = {
    "meadow": (                # green meadow to a tree line under a blue sky, gust waves cross it
        Wind(speed_ms=4.5, gustiness=0.7, gust_size_m=5.0, direction_deg=15),
        Grass(height_m=0.45, flowers=0.0),
        Sun(intensity=1.0, cloud_shadow=0.0),
        View(kind="field", camera_m=1.45, pitch_deg=-9.0)),
    "wheat_field": (           # ripe wheat in warm light, long pale waves run to the horizon
        Wind(speed_ms=5.0, gustiness=0.8, gust_size_m=8.0, direction_deg=155),
        Grass(height_m=0.85, stiffness=1.3, color_base=(0.52, 0.38, 0.14), color_tip=(0.83, 0.66, 0.30),
              variation=0.16, sheen=1.2, ears=1.0, blade_mm=6.0),
        Sun(intensity=1.05, sky_zenith=(0.30, 0.50, 0.80), sky_horizon=(0.86, 0.84, 0.80), clouds=0.6),
        View(kind="field", camera_m=1.6, pitch_deg=-7.0, treeline=0.6)),
    "flower_meadow": (         # a meadow with daisies, buttercups and poppies seen from above
        Wind(speed_ms=3.5, gustiness=0.8, gust_size_m=3.0, direction_deg=25),
        Grass(height_m=0.35, color_base=(0.13, 0.30, 0.07), color_tip=(0.42, 0.62, 0.20), flowers=14.0),
        Sun(intensity=1.0, cloud_shadow=0.5, shadow_size_m=14.0),
        View(kind="field", camera_m=2.6, pitch_deg=-48.0, fov_deg=50, foreground=0.0, treeline=0.0)),
    "blades_closeup": (        # green blades a hand away, swaying against a blurred meadow
        Wind(speed_ms=3.0, gustiness=0.8, gust_size_m=4.0, direction_deg=0, flutter=1.0),
        Grass(height_m=0.40, color_base=(0.12, 0.33, 0.06), color_tip=(0.52, 0.74, 0.20), blade_mm=9.0),
        Sun(intensity=1.0),
        View(kind="closeup", width_m=0.42, backdrop="grass")),
    "wheat_ears_closeup": (    # golden ears nodding on their stalks against a blue sky
        Wind(speed_ms=3.5, gustiness=0.8, gust_size_m=5.0, direction_deg=180, flutter=0.8),
        Grass(height_m=0.60, stiffness=1.2, color_base=(0.55, 0.45, 0.18), color_tip=(0.80, 0.66, 0.30),
              variation=0.15, ears=1.0, blade_mm=5.0, density=0.8),
        Sun(intensity=1.0, sky_zenith=(0.22, 0.45, 0.82), sky_horizon=(0.66, 0.80, 0.94)),
        View(kind="closeup", width_m=0.55, backdrop="sky")),
}


def get(name: str) -> Tuple[Wind, Grass, Sun, View]:
    """Copies of a preset's ``(Wind, Grass, Sun, View)``."""
    if name not in PRESETS:
        raise KeyError(f"unknown grass preset {name!r}; choose from {sorted(PRESETS)}")
    return tuple(replace(x) for x in PRESETS[name])


@dataclass
class GrassResult:
    out: str
    duration_s: float
    fps: float
    resolution: Tuple[int, int]
    seed: int
    render_s: float
    notes: list = field(default_factory=list)


def bend_fraction(speed_ms, stiffness=1.0):
    """Share of its largest angle by which a blade bends in a steady wind."""
    q = (np.maximum(np.asarray(speed_ms, dtype=np.float64), 0.0) / _U0) ** 2 / np.maximum(stiffness, 1e-3)
    return q / (1.0 + q)


# --------------------------------------------------------------------------------------
# a random field that drifts and renews without repeating
# --------------------------------------------------------------------------------------
def _series(v, t: np.ndarray) -> np.ndarray:
    if callable(v):
        return np.asarray(v(t), dtype=np.float64) * np.ones_like(t)
    return np.full(t.shape, float(v), dtype=np.float64)


class EvolvingField:
    """Gaussian noise on a periodic ``n`` x ``n`` grid, of unit variance.

    The spectrum falls as ``k ** -beta`` between ``k_lo`` and ``k_hi``
    (cycles per grid). Each octave band turns from one independent random
    pattern to the next in ``t0 / 1.35 ** band`` units of ``age``, as a
    rotation ``cos(a) * g0 + sin(a) * g1`` that keeps the variance constant.
    ``shift`` moves the field by a phase ramp, exact for any distance.
    """

    def __init__(self, n: int, seed, beta: float, k_lo: float, k_hi: float, t0: float = 1.0,
                 streak: float = 1.0, streak_deg: float = 0.0):
        self.n, self.seed = int(n), [int(v) for v in np.atleast_1d(seed)]
        ky = (np.fft.fftfreq(n) * n)[:, None]
        kx = (np.fft.rfftfreq(n) * n)[None, :]
        k = np.hypot(kx, ky)
        a = np.deg2rad(streak_deg)
        ka, kb = kx * np.cos(a) + ky * np.sin(a), -kx * np.sin(a) + ky * np.cos(a)
        keff = np.hypot(ka * streak, kb / streak)
        amp = np.where((keff >= k_lo) & (k <= k_hi) & (k > 0), np.maximum(keff, 1e-6) ** (-beta / 2.0), 0.0)
        low = (keff < k_lo) & (k > 0)
        amp = np.where(low, k_lo ** (-beta / 2.0) * (np.maximum(keff, 1e-6) / k_lo) ** 2.0, amp)
        self.kx, self.ky = kx.astype(np.float32), ky.astype(np.float32)
        nb = max(1, int(np.ceil(np.log2(k_hi / k_lo))))
        edges = k_lo * 2.0 ** np.arange(nb + 1)
        edges[0], edges[-1] = 0.0, np.inf
        self.masks = [((k >= edges[j]) & (k < edges[j + 1])) for j in range(nb)]
        self.periods = [float(t0) / 1.35 ** j for j in range(nb)]
        w = np.where(kx == 0, 1.0, 2.0) * np.ones_like(k)
        if n % 2 == 0:
            w[:, -1] = 1.0
        var = float(np.sum(w * amp ** 2) * 2.0) / float(n) ** 4
        self.amp = (amp / np.sqrt(var)).astype(np.float32)
        self._cache: Dict[Tuple[int, int], np.ndarray] = {}

    def _knot(self, j: int, i: int) -> np.ndarray:
        key = (j, i)
        if key not in self._cache:
            for old in [q for q in self._cache if q[0] == j and abs(q[1] - i) > 2]:
                del self._cache[old]
            rng = np.random.default_rng(self.seed + [j, i + 1_000_000])
            g = rng.normal(size=self.amp.shape) + 1j * rng.normal(size=self.amp.shape)
            self._cache[key] = (g * self.amp * self.masks[j]).astype(np.complex64)
        return self._cache[key]

    def field(self, age: float, shift=(0.0, 0.0)) -> np.ndarray:
        c = 0.0
        for j, per in enumerate(self.periods):
            p = age / per
            i = int(np.floor(p))
            a = 0.5 * np.pi * (p - i)
            c = c + np.float32(np.cos(a)) * self._knot(j, i) + np.float32(np.sin(a)) * self._knot(j, i + 1)
        sx, sy = float(shift[0]) % self.n, float(shift[1]) % self.n
        ramp = np.exp(np.complex64(-2j * np.pi / self.n) * (self.kx * np.float32(sx) + self.ky * np.float32(sy)))
        return np.fft.irfft2(c * ramp, s=(self.n, self.n)).astype(np.float32)


def _at(img: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Values of a periodic image at the points ``(px, py)`` in pixels."""
    import cv2
    n = img.shape[0]
    mx = (np.asarray(px, np.float64) % n).astype(np.float32).reshape(-1, 1)
    my = (np.asarray(py, np.float64) % n).astype(np.float32).reshape(-1, 1)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).ravel()


def _u8(c) -> Tuple[int, int, int]:
    return tuple(int(round(float(np.clip(v, 0, 1)) * 255)) for v in c)


_GN, _TN, _SN = 128, 128, 64          # grids of the gusts, of the fine turbulence, of the cloud shadows
_SH = 4                               # fractional bits of the drawn coordinates (1/16 pixel)


# --------------------------------------------------------------------------------------
# single blades, drawn in every frame
# --------------------------------------------------------------------------------------
class _Blades:
    """A set of blades with their own motion. Coordinates are pixels of the frame."""

    def __init__(self, rng, x0, y0, length, width, grass: Grass, depth, gx, gy, shade=1.0):
        n = len(x0)
        self.n = n
        self.x0, self.y0 = np.asarray(x0, float), np.asarray(y0, float)
        self.len, self.wid = np.asarray(length, float), np.asarray(width, float)
        self.depth = np.asarray(depth, float) * np.ones(n)             # 0 sharp and near, 1 far and blurred
        self.gx, self.gy = np.asarray(gx, float), np.asarray(gy, float)   # place on the ground, metres
        self.lean = rng.normal(0, 0.16, n) if grass.ears < 0.5 else rng.normal(0, 0.06, n)
        self.curl = rng.normal(0, 0.45, n) if grass.ears < 0.5 else rng.normal(0, 0.08, n)
        self.f0 = rng.uniform(1.1, 2.6, n)                             # natural frequency, Hz
        self.zeta = rng.uniform(0.45, 0.7, n)
        self.gain = rng.uniform(0.8, 1.2, n)
        self.ear = rng.random(n) < grass.ears
        v = 1 + grass.variation * rng.normal(0, 1, (n, 1))
        tint = 1 + 0.5 * grass.variation * rng.normal(0, 1, (n, 3))
        self.c_base = np.clip(np.asarray(grass.color_base) * v * tint * shade, 0, 1)
        self.c_tip = np.clip(np.asarray(grass.color_tip) * v * tint * shade, 0, 1)
        self.c_ear = np.clip(np.asarray(grass.ear_color) * (1 + 0.6 * grass.variation * rng.normal(0, 1, (n, 1)))
                             * shade, 0, 1)
        self.ear_seed = rng.integers(0, 1 << 30, n)
        self.theta = None

    def simulate(self, target: np.ndarray, fps: float):
        """Bend angle of every blade at every frame, from the angle the wind asks for (frames x blades)."""
        nf = target.shape[0]
        sub = max(1, int(np.ceil(120.0 / fps)))
        dt = 1.0 / (fps * sub)
        w = 2 * np.pi * self.f0
        th, om = target[0].copy(), np.zeros(self.n)
        out = np.empty_like(target)
        for k in range(nf):
            tg = target[k] * self.gain
            for _ in range(sub):
                om += dt * (w * w * (tg - th) - 2 * self.zeta * w * om)
                th += dt * om
            out[k] = th
        self.theta = out

    def draw(self, img: np.ndarray, k: int, wx: float, light: float, sheen: float, layer=None):
        """Draw the blades of one depth ``layer`` (or all) into the uint8 RGB image."""
        import cv2
        th = self.theta[k]
        sel = np.arange(self.n) if layer is None else np.flatnonzero(layer)
        sc = float(1 << _SH)
        for i in sel:
            # colour steps along the blade, many on a long sharp blade and few on a blurred or short one
            seg = int(np.clip(self.len[i] / 12.0, 8, 22)) if self.depth[i] < 0.75 else 8
            s = np.linspace(0, 1, seg + 1)
            t_i = th[i]
            L, w0 = self.len[i], self.wid[i]
            ear = bool(self.ear[i])
            droop = 0.35 * s ** 3 if ear else 0.0                       # a heavy ear pulls the stalk over
            phi = self.lean[i] + self.curl[i] * s ** 2 + (t_i * wx) * s ** 1.3 + np.sign(wx + 1e-9) * droop
            fore = 1.0 - 0.25 * (1 - abs(wx)) * abs(t_i)                # a blade bent away looks shorter
            dx, dy = np.sin(phi) * (L / seg), -np.cos(phi) * (L / seg) * fore
            px = self.x0[i] + np.concatenate([[0.0], np.cumsum(dx[:-1])])
            py = self.y0[i] + np.concatenate([[0.0], np.cumsum(dy[:-1])])
            nx, ny = np.cos(phi), np.sin(phi)
            wid = (w0 * 0.42 * np.ones_like(s)) if ear else w0 * (1 - s) ** 0.75 * np.minimum(1.0, 0.55 + 2.2 * s)
            lum = light * (1 + 0.22 * sheen * min(abs(t_i) / _THETA_MAX, 1.0))
            cb, ct = self.c_base[i] * lum, self.c_tip[i] * lum
            if ear:                                                     # a dry stalk is pale along its length
                cb = 0.45 * cb + 0.55 * ct
            mid = np.stack([px, py], 1)
            left = np.stack([px - nx * wid / 2, py - ny * wid / 2], 1)
            right = np.stack([px + nx * wid / 2, py + ny * wid / 2], 1)
            M, Lf, Rt = (np.round(a * sc).astype(np.int32) for a in (mid, left, right))
            two = (not ear) and w0 > 3.0                                # a broad blade shows its two halves
            grad = cb[None, :] + (ct - cb)[None, :] * (((s[:-1] + 0.5 / seg) ** 0.8)[:, None])
            # each colour step is one polygon from its height to the tip, so the steps meet without seams
            if two:
                c1 = np.clip(grad * (0.86 * 255), 0, 255).astype(int).tolist()
                c2 = np.clip(grad * (1.06 * 255), 0, 255).astype(int).tolist()
                for j in range(seg):
                    cv2.fillPoly(img, [np.concatenate([Lf[j:], M[j:][::-1]])], c1[j], cv2.LINE_AA, _SH)
                    cv2.fillPoly(img, [np.concatenate([M[j:], Rt[j:][::-1]])], c2[j], cv2.LINE_AA, _SH)
            else:
                c1 = np.clip(grad * 255, 0, 255).astype(int).tolist()
                for j in range(seg):
                    cv2.fillPoly(img, [np.concatenate([Lf[j:], Rt[j:][::-1]])], c1[j], cv2.LINE_AA, _SH)
            if ear:
                self._ear(img, i, px[-1], py[-1], phi[-1], L, w0, lum, sc)

    def _ear(self, img, i, x, y, phi, L, w0, lum, sc):
        """A wheat ear on the tip of stalk ``i``, as two rows of grains with their awns."""
        import cv2
        rng = np.random.default_rng(int(self.ear_seed[i]))
        le = min(0.17 * L, 9.0 * w0 + 0.05 * L) * rng.uniform(0.85, 1.15)
        ng = 9
        gw = max(w0 * 1.7, 1.2)
        ux, uy = np.sin(phi), -np.cos(phi)
        nx, ny = np.cos(phi), np.sin(phi)
        col = self.c_ear[i] * lum
        dark, lightc = _u8(col * 0.72), _u8(np.minimum(col * 1.08, 1))
        awn = _u8(np.minimum(col * 1.15 + 0.03, 1))
        deg = float(np.degrees(np.arctan2(uy, ux)))
        for j in range(ng):
            f = (j + 0.5) / ng
            side = -1.0 if j % 2 else 1.0
            cx = x + ux * le * f + nx * side * gw * 0.42 * (1 - 0.5 * f)
            cy = y + uy * le * f + ny * side * gw * 0.42 * (1 - 0.5 * f)
            ax = (max(le / ng * 0.95, 0.8), max(gw * 0.55 * (1 - 0.45 * f), 0.6))
            a = deg + side * 16.0
            if gw >= 2.0:
                cv2.ellipse(img, (int(round(cx * sc)), int(round(cy * sc))),
                            (int(round(ax[0] * sc)), int(round(ax[1] * sc))), a, 0, 360,
                            dark if side < 0 else lightc, -1, cv2.LINE_AA, shift=_SH)
            ar = np.deg2rad(a + side * rng.uniform(2, 10))
            al = le * rng.uniform(0.45, 0.8)
            cv2.line(img, (int(round(cx * sc)), int(round(cy * sc))),
                     (int(round((cx + np.cos(ar) * al) * sc)), int(round((cy + np.sin(ar) * al) * sc))),
                     awn, 1, cv2.LINE_AA, shift=_SH)
        if gw < 2.0:                                                    # a far ear is one soft stroke
            cv2.line(img, (int(round(x * sc)), int(round(y * sc))),
                     (int(round((x + ux * le) * sc)), int(round((y + uy * le) * sc))),
                     lightc, max(1, int(round(gw))), cv2.LINE_AA, shift=_SH)


# --------------------------------------------------------------------------------------
# renderer
# --------------------------------------------------------------------------------------
class GrassRenderer:
    """Frames of a grass clip. ``frame(k)`` returns HxWx3 uint8 RGB, in any order."""

    def __init__(self, wind: Wind, grass: Grass, sun: Sun, view: View, resolution: Tuple[int, int],
                 fps: float, n_frames: int, seed: int = 0):
        if view.kind not in ("field", "closeup"):
            raise ValueError(f"View.kind must be 'field' or 'closeup', got {view.kind!r}")
        self.wind, self.grass, self.sun, self.view = wind, grass, sun, view
        self.W, self.H = int(resolution[0]), int(resolution[1])
        self.fps, self.n = float(fps), int(n_frames)
        t = np.arange(self.n) / self.fps
        self.t = t
        self.Wd = {k: _series(getattr(wind, k), t) for k in SCORABLE_WIND}
        self.G = {k: _series(getattr(grass, k), t) for k in SCORABLE_GRASS}
        self.S = {k: _series(getattr(sun, k), t) for k in SCORABLE_SUN}
        self.seed = int(seed)
        rng = np.random.default_rng([self.seed, 0])
        wd = np.deg2rad(float(wind.direction_deg))
        self.wdir = np.array([np.cos(wd), np.sin(wd)])
        self.dist = np.cumsum(self.Wd["speed_ms"]) / self.fps            # metres of air that passed

        # gusts are fronts a few metres long that travel at 0.7 of the wind speed and renew on the way
        gs = max(float(wind.gust_size_m), 0.2)
        self.Lg = 10.0 * gs
        self.fg = EvolvingField(_GN, [self.seed, 1], 3.0, k_lo=10.0, k_hi=48.0, t0=1.0, streak=0.6,
                                streak_deg=float(wind.direction_deg))
        rate_g = 0.12 + 2.0 * 0.7 * np.abs(self.Wd["speed_ms"]) / self.Lg
        self.age_g = np.cumsum(rate_g) / self.fps
        # fine turbulence, a few blade spacings wide, that lives for about half a second
        self.Lt = 3.0
        self.ft = EvolvingField(_TN, [self.seed, 2], 2.2, k_lo=6.0, k_hi=40.0, t0=1.0,
                                streak=1.0)
        rate_t = 1.6 + 2.0 * np.abs(self.Wd["speed_ms"]) / self.Lt
        self.age_t = np.cumsum(rate_t) / self.fps
        # cloud shadows
        self.Ls = 6.0 * max(float(sun.shadow_size_m), 1.0)
        self.fs = EvolvingField(_SN, [self.seed, 3], 3.4, k_lo=6.0, k_hi=24.0, t0=1.0)
        self.age_s = np.cumsum(0.02 + 2.0 * 0.5 * np.abs(self.Wd["speed_ms"]) / self.Ls) / self.fps
        self.blades: Optional[_Blades] = None
        if view.kind == "field":
            self._init_field(rng)
        else:
            self._init_closeup(rng)
        if self.blades is not None and self.blades.n:
            self._simulate_blades()

    # -- wind ------------------------------------------------------------------------
    def _gust(self, k: int) -> np.ndarray:
        return self.fg.field(float(self.age_g[k]), 0.7 * self.dist[k] * self.wdir / self.Lg * _GN)

    def _turb(self, k: int) -> np.ndarray:
        return self.ft.field(float(self.age_t[k]), self.dist[k] * self.wdir / self.Lt * _TN)

    def _shadow(self, k: int) -> np.ndarray:
        return self.fs.field(float(self.age_s[k]), 0.5 * self.dist[k] * self.wdir / self.Ls * _SN)

    def _speed(self, k: int, gust, turb=None):
        """Local wind speed from the gust field (and the fine turbulence) at frame ``k``."""
        u = 1.0 + 0.55 * float(self.Wd["gustiness"][k]) * gust
        if turb is not None:
            u = u + 0.22 * float(self.Wd["flutter"][k]) * turb
        return float(self.Wd["speed_ms"][k]) * np.maximum(u, 0.0)

    def _simulate_blades(self):
        b = self.blades
        target = np.empty((self.n, b.n))
        for k in range(self.n):
            g = _at(self._gust(k), b.gx / self.Lg * _GN, b.gy / self.Lg * _GN)
            tb = _at(self._turb(k), b.gx / self.Lt * _TN, b.gy / self.Lt * _TN)
            target[k] = _THETA_MAX * bend_fraction(self._speed(k, g, tb), float(self.G["stiffness"][k]))
        b.simulate(target, self.fps)

    # -- field -----------------------------------------------------------------------
    def _init_field(self, rng):
        import cv2
        W, H, v, gr = self.W, self.H, self.view, self.grass
        f = float(0.5 * W / np.tan(np.deg2rad(v.fov_deg) / 2))
        p = np.deg2rad(v.pitch_deg)
        fwd = np.array([0.0, np.cos(p), np.sin(p)])
        up = np.array([0.0, -np.sin(p), np.cos(p)])
        cam = float(v.camera_m)
        hg = float(gr.height_m)
        cx, cy = 0.5 * (W - 1), 0.5 * (H - 1)
        self.f = f

        def proj(X, Y, Z):
            zc = Y * fwd[1] + (Z - cam) * fwd[2]
            zc = np.maximum(zc, 1e-3)
            return cx + f * X / zc, cy - f * (Y * up[1] + (Z - cam) * up[2]) / zc, zc

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.xx, self.yy = xx, yy
        xs, ys = (xx - cx) / f, (cy - yy) / f
        dz = fwd[2] + ys * up[2]
        dy = fwd[1] + ys * up[1]
        y_h = cy + f * np.tan(p)                                         # row of the horizon
        self.y_h = float(y_h)
        d_far = 220.0
        tt = np.where(dz < -1e-4, (cam - hg) / np.maximum(-dz, 1e-4), d_far * 4)
        tt = np.minimum(tt, d_far * 4)
        X, Y = (tt * xs).astype(np.float32), (tt * dy).astype(np.float32)
        self.ground = (dz < -1e-4)
        self.map_s = [((X / self.Ls * _SN) % _SN).astype(np.float32), ((Y / self.Ls * _SN) % _SN).astype(np.float32)]
        self.haze = (1 - np.exp(-np.hypot(X, Y) / 260.0)).astype(np.float32)
        wx, wy = float(self.wdir[0]), float(self.wdir[1])
        self.wx = wx
        # a tip pushed away from the camera rises on the screen by the sine of the view angle
        self.lift = (-wy * np.clip(-dz, 0, 1)).astype(np.float32)

        # ---- paint the field, far to near
        base, tip = np.asarray(gr.color_base), np.asarray(gr.color_tip)
        ear_c = np.asarray(gr.ear_color)
        hor = np.asarray(self.sun.sky_horizon)
        pad = int(round(0.22 * W))                                       # the picture is wider than the frame,
        self.pad = pad                                                   # so the lean finds grass beyond the edges
        Wp = W + 2 * pad
        pic = np.zeros((H, Wp, 3), np.uint8)

        def projp(X, Y, Z):
            x, y, z = proj(X, Y, Z)
            return x + pad, y, z
        y0 = int(np.clip(np.floor(y_h), 0, H))
        if y0 < H:
            # the far field, where a blade is smaller than a pixel
            rows = np.arange(y0, H)
            dzr = fwd[2] + (cy - rows) / f * up[2]
            dr = np.where(dzr < -1e-4, cam / np.maximum(-dzr, 1e-4), d_far * 4)
            hz = (1 - np.exp(-np.minimum(dr, d_far * 4) / 260.0))[:, None, None]
            mix = rng.random((H - y0, Wp, 1)) ** 1.5
            far = (base * 0.75) * (1 - mix) + (ear_c if gr.ears > 0.5 else tip) * mix
            far = far * (1 - hz) + hor * hz
            pic[y0:] = (np.clip(cv2.GaussianBlur(far.astype(np.float32), (0, 0), 0.6), 0, 1) * 255).astype(np.uint8)
        fg_depth = self._front_depth(proj, hg) if v.foreground > 0 else 0.0
        bw = float(gr.blade_mm) * 1e-3
        sc = float(1 << _SH)
        stems = []
        D = d_far
        while D > 0.05:
            x_b, y_b, zc = proj(0.0, D, 0.0)
            _, y_t, _ = proj(0.0, D, hg)
            hb = float(y_b - y_t)                                        # height of a blade here, pixels
            if y_b < -2 or hb < 0.5:                                     # above the frame, or too far
                D *= 0.97
                continue
            if y_t > H + 2:
                break
            wb = max(bw * f / float(zc) * 1.6, 1.0)
            half = float(zc) * (0.5 * Wp / f) + hg
            n = int(np.ceil(gr.density * (Wp + 2 * hb) / (wb * 1.9)))
            Xs = rng.uniform(-half * 1.05, half * 1.05, n)
            Ds = D * rng.uniform(0.985, 1.015, n)
            hs = hg * (rng.uniform(0.9, 1.06, n) if gr.ears > 0.5 else rng.uniform(0.7, 1.12, n))
            stems.append((Xs, Ds, hs, np.full(n, wb), np.full(n, hb)))
            _, y_b2, _ = proj(0.0, D * 0.99, 0.0)
            rows_per_m = max(float(y_b2 - y_b) / (0.01 * D), 1e-6)       # rows that one metre toward the camera covers
            D -= max(1.0, 0.11 * hb) / rows_per_m
        hz_col = hor
        hb_rows = np.zeros(H, np.float32)                               # blade height at each row, pixels
        for Xs, Ds, hs, wbs, hbs in stems:
            xb, yb, zc = projp(Xs, Ds, 0.0)
            lean = rng.normal(0, 0.12 if gr.ears < 0.5 else 0.05, Xs.size)
            xt, yt, _ = projp(Xs + lean * hs, Ds, hs)
            xm, ym = 0.5 * (xb + xt) + rng.normal(0, 0.03, Xs.size) * (yb - yt), 0.5 * (yb + yt)
            r0 = int(np.clip(np.mean(yt), 0, H - 1))
            hb_rows[r0:] = float(hbs[0])
            vv = 1 + gr.variation * rng.normal(0, 1, (Xs.size, 1))
            tint = 1 + 0.5 * gr.variation * rng.normal(0, 1, (Xs.size, 3))
            hz = (1 - np.exp(-Ds / 260.0))[:, None]
            q8 = lambda c: np.round(np.clip(c, 0, 1) * 255).astype(int).tolist()
            c_lo = q8(np.clip(base * vv * tint * 0.62, 0, 1) * (1 - hz) + hz_col * hz)
            c_hi = q8(np.clip(tip * vv * tint, 0, 1) * (1 - hz) + hz_col * hz)
            c_er = q8(np.clip(ear_c * vv, 0, 1) * (1 - hz) + hz_col * hz)
            has_ear = (rng.random(Xs.size) < gr.ears).tolist()
            pt8 = lambda x, y: np.round(np.stack([x, y], 1) * sc).astype(int).tolist()
            Pb, Pm, Pt = pt8(xb, yb), pt8(xm, ym), pt8(xt, yt)
            Pe = pt8(0.80 * xt + 0.20 * xm, 0.80 * yt + 0.20 * ym)
            th = max(1, int(round(float(wbs[0]))))
            the = max(th + 1, int(round(float(wbs[0]) * 2.2)))
            for i in range(Xs.size):
                cv2.line(pic, Pb[i], Pm[i], c_lo[i], th, cv2.LINE_AA, shift=_SH)
                cv2.line(pic, Pm[i], Pt[i], c_hi[i], th, cv2.LINE_AA, shift=_SH)
                if has_ear[i]:
                    cv2.line(pic, Pe[i], Pt[i], c_er[i], the, cv2.LINE_AA, shift=_SH)
            if gr.flowers > 0:
                self._paint_flowers(rng, pic, projp, Xs, Ds, hs)
        self.pic = pic
        # the picture leans as a whole, and every row travels by a share of the blade height there
        first = int(np.argmax(hb_rows > 0)) if np.any(hb_rows > 0) else 0
        hb_rows[:first] = hb_rows[first] if hb_rows.size else 0.0
        hb_s = cv2.GaussianBlur(hb_rows.reshape(-1, 1), (0, 0), 4.0).ravel()
        self.gain = (0.55 * hb_s[:, None] * np.ones((1, W))).astype(np.float32)
        self.map_g = [((X / self.Lg * _GN) % _GN).astype(np.float32), ((Y / self.Lg * _GN) % _GN).astype(np.float32)]
        # the tremble is a sum of octaves that each depend on the screen column alone, so one blade
        # trembles as a whole. A row takes the octaves whose cells match the blade width at its distance.
        d_row = np.maximum(Y[:, W // 2].astype(np.float64), 0.05)
        vis = np.flatnonzero(self.ground[:, W // 2])
        d_near = float(d_row[vis].min()) if vis.size else 1.0
        n_oct = 7
        lv = np.log2(d_row / d_near)[:, None] - np.arange(n_oct)[None, :]
        wgt = np.clip(1.0 - np.abs(lv), 0, 1) * np.clip((0.2 / np.maximum(d_row / f, 1e-6) - 1.0) / 3.0, 0, 1)[:, None]
        self.trem_w = np.ascontiguousarray(wgt.astype(np.float32))
        cols = (np.arange(W) - cx) / f
        self.trem_u = np.stack([(cols * d_near * 2.0 ** o / self.Lt * _TN) % _TN for o in range(n_oct)]).astype(np.float32)
        self.trem_v = (np.arange(n_oct, dtype=np.float32)[:, None] * 17.0 + 3.0) * np.ones((1, W), np.float32)
        foot = np.hypot(X, Y) / f                                        # metres of ground across one pixel
        gs = float(self.wind.gust_size_m)
        # the brightness of a gust fades where a gust is finer than the pixels, and its lean fades
        # where one blade covers more depth on the screen than a gust is long
        self.lod_g = np.clip((gs / np.maximum(foot, 1e-6) - 1.0) / 3.0, 0, 1).astype(np.float32)
        span = hg * dy / np.maximum(-dz, 1e-4)
        self.lod_d = (self.lod_g * np.clip((gs / np.maximum(span, 1e-6) - 2.0) / 2.0, 0, 1)).astype(np.float32)
        self.sky_img, self.sky_mask = self._paint_sky(rng, y_h)
        self._make_front(rng, proj, hg, fg_depth)

    def _front_depth(self, proj, hg) -> float:
        """Ground distance inside which blades are drawn singly (their height exceeds 0.2 of the frame)."""
        for D in np.geomspace(0.3, 40.0, 200):
            _, y_b, _ = proj(0.0, D, 0.0)
            _, y_t, _ = proj(0.0, D, hg)
            if (y_b - y_t) < 0.20 * self.H:
                return float(D)
        return 0.0

    def _paint_flowers(self, rng, pic, proj, Xs, Ds, hs):
        import cv2
        # flowers per metre of this row, which covers about a tenth of a blade height in depth
        span = float(np.ptp(Xs))
        depth = 0.085 * float(np.mean(hs)) * float(np.mean(Ds)) / max(float(self.view.camera_m), 0.1) + 0.02
        n = rng.poisson(self.grass.flowers * span * depth)
        if n <= 0:
            return
        kinds = [((0.97, 0.97, 0.93), (0.95, 0.78, 0.10), 0.030), ((0.98, 0.84, 0.10), (0.85, 0.60, 0.05), 0.020),
                 ((0.86, 0.10, 0.07), (0.10, 0.05, 0.05), 0.045), ((0.62, 0.45, 0.85), (0.90, 0.80, 0.30), 0.022)]
        sc = float(1 << _SH)
        idx = rng.integers(0, Xs.size, n)
        for i in idx:
            pet, cen, size = kinds[int(rng.choice(4, p=[0.45, 0.30, 0.10, 0.15]))]
            h = hs[i] * rng.uniform(0.85, 1.1)
            x, y, zc = proj(Xs[i], Ds[i], h)
            rad = size * self.f / zc * rng.uniform(0.8, 1.2)
            if rad < 0.6:
                continue
            c = (int(round(float(x) * sc)), int(round(float(y) * sc)))
            sq = float(np.clip(1.0 - 0.55 * np.cos(np.deg2rad(-self.view.pitch_deg)), 0.35, 1.0))
            ax = (int(round(rad * sc)), int(round(max(rad * sq, 0.5) * sc)))
            cv2.ellipse(pic, c, ax, 0, 0, 360, _u8(pet), -1, cv2.LINE_AA, shift=_SH)
            if rad > 1.6:
                ax2 = (int(round(rad * 0.38 * sc)), int(round(max(rad * sq * 0.38, 0.4) * sc)))
                cv2.ellipse(pic, c, ax2, 0, 0, 360, _u8(cen), -1, cv2.LINE_AA, shift=_SH)

    def _paint_sky(self, rng, y_h):
        """A still sky above the horizon and the trees on it, ``(image, mask)`` as float32."""
        import cv2
        W, H, s = self.W, self.H, self.sun
        yy = self.yy
        e = np.clip((y_h - yy) / max(y_h, 1.0), 0, 1)[..., None]
        sky = np.asarray(s.sky_horizon) * (1 - e) ** 2.0 + np.asarray(s.sky_zenith) * (1 - (1 - e) ** 2.0)
        if s.clouds > 0 and y_h > 4:
            n = 256
            ky = (np.fft.fftfreq(n) * n)[:, None]
            kx = (np.fft.rfftfreq(n) * n)[None, :]
            k = np.hypot(kx * 3.0, ky)
            amp = np.where(k >= 3, np.maximum(k, 1) ** -1.9, 0)
            fld = np.fft.irfft2(amp * (rng.normal(size=amp.shape) + 1j * rng.normal(size=amp.shape)), s=(n, n))
            fld = fld / (np.std(fld) + 1e-9)
            c = cv2.resize(fld.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
            a = np.clip((c - (1.0 - 1.4 * s.clouds)) * 0.7, 0, 0.85)[..., None] * np.clip(e * 6, 0, 1)
            white = np.array([0.97, 0.97, 0.96]) * (0.78 + 0.22 * np.clip(c[..., None] * 0.4 + 0.5, 0, 1))
            sky = sky * (1 - a) + white * a
        mask = np.clip(y_h - yy + 0.5, 0, 1)
        if self.view.treeline > 0 and 0 < y_h < H:
            n = 1024
            kf = np.fft.rfftfreq(n) * n
            a = np.where((kf > 2) & (kf < 90), np.maximum(kf, 1) ** -1.0, 0)
            prof = np.fft.irfft(a * (rng.normal(size=kf.size) + 1j * rng.normal(size=kf.size)), n)
            prof = np.interp(np.linspace(0, n * 0.35, W), np.arange(n), prof / (np.std(prof) + 1e-9))
            top = y_h - self.view.treeline * H * (0.022 + 0.012 * prof)
            tm = np.clip(yy - top[None, :] + 0.5, 0, 1) * np.clip(y_h - yy + 1.5, 0, 1)
            tree = np.array([0.10, 0.17, 0.10]) * 0.75 + 0.25 * np.asarray(s.sky_horizon)
            tex = cv2.GaussianBlur(rng.random((H, W)).astype(np.float32), (0, 0), 1.0)[..., None]
            sky = sky * (1 - tm[..., None]) + tree * (0.8 + 0.4 * tex) * tm[..., None]
        return sky.astype(np.float32), mask.astype(np.float32)

    def _make_front(self, rng, proj, hg, fg_depth):
        """The blades between the camera and ``fg_depth``, drawn singly in every frame."""
        v, gr = self.view, self.grass
        if v.foreground <= 0 or fg_depth <= 0:
            return
        _, y_b, _ = proj(0.0, fg_depth, 0.0)
        if y_b < self.H * 0.5:
            return
        n = int(46 * v.foreground * gr.density * (0.6 if gr.ears > 0.5 else 1.0))
        D = fg_depth * rng.uniform(0.45, 1.0, n) ** 0.7
        half = D * (0.5 * self.W / self.f)
        X = rng.uniform(-1.1, 1.1, n) * half
        order = np.argsort(-D)
        X, D = X[order], D[order]
        h = hg * rng.uniform(0.8, 1.15, n)
        xb, yb, zc = proj(X, D, 0.0)
        _, yt, _ = proj(X, D, h)
        wid = np.maximum(float(gr.blade_mm) * 1e-3 * self.f / zc * (0.8 if gr.ears > 0.5 else 1.6), 1.2)
        self.blades = _Blades(rng, xb, yb, (yb - yt), wid, gr, 0.0, X, D)

    def _field_frame(self, k: int) -> np.ndarray:
        import cv2
        f32 = np.float32
        gust = cv2.remap(self._gust(k), self.map_g[0], self.map_g[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        turb = self.trem_w @ cv2.remap(self._turb(k), self.trem_u, self.trem_v, cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_WRAP)
        u = 1.0 + f32(0.55 * float(self.Wd["gustiness"][k])) * gust * self.lod_g
        u = np.maximum(u, 0.0) * f32(float(self.Wd["speed_ms"][k]) / _U0)
        q = u * u * f32(1.0 / max(float(self.G["stiffness"][k]), 1e-3))
        b = q / (1.0 + q)                                                # bend, 0 upright to 1 flat
        # sideways travel of this point in pixels, around the mean lean where gusts are too fine to follow
        b0 = float(bend_fraction(float(self.Wd["speed_ms"][k]), float(self.G["stiffness"][k])))
        bd = b0 + (b - b0) * self.lod_d
        lean = np.sin(bd * f32(_THETA_MAX)) * self.gain
        # single blades tremble by a few percent of their height, more in stronger wind
        trem = turb * self.gain * (f32(0.035 * float(self.Wd["flutter"][k])) * np.minimum(u, 1.5))
        mx = self.xx + f32(self.pad) - lean * f32(self.wx) - trem
        my = self.yy - lean * self.lift + (1 - np.cos(bd * f32(_THETA_MAX))) * self.gain * f32(-0.6)
        img = cv2.remap(self.pic, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # light from the sun under cloud shadow, and the sheen of bent grass
        inten = float(self.S["intensity"][k])
        amb = float(np.clip(self.S["ambient"][k], 0, 1))
        cs = float(np.clip(self.S["cloud_shadow"][k], 0, 1))
        if cs > 0:
            sh = cv2.remap(self._shadow(k), self.map_s[0], self.map_s[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            lit = 1.0 - cs * np.clip(0.5 + 0.9 * sh, 0, 1)
            direct = lit * f32(inten)
        else:
            direct = f32(inten)
        light = amb + (1 - amb) * direct
        sheen = f32(0.85 * float(self.G["sheen"][k])) * (b - 0.12) * (0.35 + 0.65 * direct)
        m = np.sqrt(np.maximum(light * (1.0 + sheen), 0.02))             # display values follow the root of light
        hz = self.haze
        m = m * (1 - hz) + hz * f32(np.sqrt(amb + (1 - amb) * inten))
        m3 = cv2.merge([m, m, m])
        out = cv2.multiply(img.astype(np.float32), m3)
        sky = self.sky_img * f32(255.0 * (0.72 + 0.28 * np.sqrt(max(inten, 0.0))))
        a3 = cv2.merge([self.sky_mask] * 3)
        out = out + (sky - out) * a3
        out = cv2.convertScaleAbs(out)
        if self.blades is not None and self.blades.n:
            lf = float(np.sqrt(amb + (1 - amb) * inten))
            self.blades.draw(out, k, self.wx if abs(self.wx) > 0.15 else 0.15, lf, float(self.G["sheen"][k]))
        return out

    # -- closeup ---------------------------------------------------------------------
    def _init_closeup(self, rng):
        import cv2
        W, H, v, gr, s = self.W, self.H, self.view, self.grass, self.sun
        ppm = W / float(v.width_m)                                       # pixels per metre at the sharp blades
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        # the backdrop is blurred light and dark patches of meadow, or sky over a blurred field
        n1 = cv2.resize(rng.random((9, 16)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        n2 = cv2.resize(rng.random((27, 48)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        tex = np.clip(0.6 * n1 + 0.4 * n2, 0, 1)[..., None]
        base, tip = np.asarray(gr.color_base), np.asarray(gr.color_tip)
        v01 = (yy / max(H - 1, 1))[..., None]
        if v.backdrop == "sky":
            sky = np.asarray(s.sky_zenith) * (1 - v01) ** 1.2 + np.asarray(s.sky_horizon) * (1 - (1 - v01) ** 1.2)
            fld = (0.75 * base + 0.25 * tip) * (0.8 + 0.5 * tex)
            edge = np.clip((v01 - 0.70 - 0.05 * (n1[..., None] - 0.5)) / 0.10, 0, 1)
            bg = sky * (1 - edge) + fld * edge
        else:
            dark = base * 0.55
            bg = dark * (1 - tex) + (0.55 * tip + 0.2 * base) * tex
            glow = np.clip(1.15 - 1.3 * v01, 0, 1) ** 2
            bg = bg * (0.75 + 0.2 * glow) + np.asarray(s.sky_horizon) * 0.38 * glow * tex
        self.bg = (np.clip(cv2.GaussianBlur(bg.astype(np.float32), (0, 0), 0.04 * W), 0, 1) * 255).astype(np.float32)

        hg = float(gr.height_m)
        bw = float(gr.blade_mm) * 1e-3
        xs, ys, ln, wd, dp, gx, gy, shade = [], [], [], [], [], [], [], []
        wheat = gr.ears > 0.5
        for depth, count, scale, sh in ((1.0, 34, 0.55, 0.80), (0.5, 26, 0.78, 0.90), (0.0, 18, 1.0, 1.0)):
            n = max(1, int(round(count * gr.density * (0.7 if wheat else 1.0))))
            x = rng.uniform(-0.12, 1.12, n) * W
            L = hg * ppm * scale * rng.uniform(0.75, 1.2, n)
            base_y = H * (1.04 + 0.10 * rng.random(n))
            if wheat:
                # ears stand at different heights across the frame
                L = (H * rng.uniform(0.45, 1.0, n)) * (0.85 + 0.15 * scale)
            xs.append(x); ys.append(base_y); ln.append(L)
            wd.append(np.maximum(bw * ppm * scale * rng.uniform(0.7, 1.3, n) * (0.55 if wheat else 1.0), 1.2))
            dp.append(np.full(n, depth)); shade.append(np.full(n, sh))
            gx.append(x / ppm / scale); gy.append(np.full(n, depth * 0.6) + rng.uniform(0, 0.2, n))
        cat = np.concatenate
        self.blades = _Blades(rng, cat(xs), cat(ys), cat(ln), cat(wd), gr, cat(dp), cat(gx), cat(gy),
                              shade=cat(shade)[:, None])
        self.wx = float(self.wdir[0]) if abs(self.wdir[0]) > 0.15 else 0.15

    def _closeup_frame(self, k: int) -> np.ndarray:
        import cv2
        inten = float(self.S["intensity"][k])
        amb = float(np.clip(self.S["ambient"][k], 0, 1))
        cs = float(np.clip(self.S["cloud_shadow"][k], 0, 1))
        direct = inten
        if cs > 0:                                                       # one shadow value for the small scene
            sh = float(self._shadow(k)[0, 0])
            direct = inten * (1.0 - cs * float(np.clip(0.5 + 0.9 * sh, 0, 1)))
        lf = float(np.sqrt(max(amb + (1 - amb) * direct, 0.0)))
        sheen = float(self.G["sheen"][k])
        b = self.blades
        img = cv2.convertScaleAbs(self.bg, alpha=0.55 + 0.45 * lf)
        b.draw(img, k, self.wx, lf * 0.9, sheen, layer=b.depth > 0.75)
        img = cv2.GaussianBlur(img, (0, 0), 0.011 * self.W)
        b.draw(img, k, self.wx, lf * 0.95, sheen, layer=(b.depth > 0.25) & (b.depth <= 0.75))
        img = cv2.GaussianBlur(img, (0, 0), 0.0035 * self.W)
        b.draw(img, k, self.wx, lf, sheen, layer=b.depth <= 0.25)
        return img

    def frame(self, k: int) -> np.ndarray:
        return self._field_frame(k) if self.view.kind == "field" else self._closeup_frame(k)


def _bind_score(score, wind: Wind, grass: Grass, sun: Sun):
    wk, gk, sk = {}, {}, {}
    for tr in score.tracks:
        head, _, name = tr.target.partition(".")
        if head == "image":
            continue
        if head == "wind" and name in SCORABLE_WIND:
            wk[name] = tr
        elif head == "grass" and name in SCORABLE_GRASS:
            gk[name] = tr
        elif head == "sun" and name in SCORABLE_SUN:
            sk[name] = tr
        else:
            raise ValueError(f"unknown grass target {tr.target!r} (wind.<field> of {SCORABLE_WIND}, "
                             f"grass.<field> of {SCORABLE_GRASS}, sun.<field> of {SCORABLE_SUN}, image.<op>)")
    return replace(wind, **wk), replace(grass, **gk), replace(sun, **sk)


def _setup(preset, wind, grass, sun, view, score, regions, fps):
    pw, pg, ps, pv = get(preset)
    wind = wind if wind is not None else pw
    grass = grass if grass is not None else pg
    sun = sun if sun is not None else ps
    view = view if view is not None else pv
    static = (wind, grass, sun, view)
    post, notes = None, []
    if score is not None:
        wind, grass, sun = _bind_score(score, wind, grass, sun)
        from ..channels import FrameModulator
        mod = FrameModulator(score, regions)
        if mod:
            post = mod.apply
        notes.extend(score.check(fps))
    return (wind, grass, sun, view), static, post, notes


def render_frames(duration_s: float = 10.0, fps: float = 30.0, resolution: Tuple[int, int] = (640, 360),
                  preset: str = "meadow", wind: Optional[Wind] = None, grass: Optional[Grass] = None,
                  sun: Optional[Sun] = None, view: Optional[View] = None, seed: int = 0, score=None,
                  regions: Optional[dict] = None):
    """Yield the frames of a grass clip as HxWx3 uint8 RGB arrays."""
    (wind, grass, sun, view), _, post, _ = _setup(preset, wind, grass, sun, view, score, regions, fps)
    n = int(round(duration_s * fps))
    r = GrassRenderer(wind, grass, sun, view, resolution, fps, n, seed=seed)
    for k in range(n):
        fr = r.frame(k)
        yield post(fr, k / fps) if post is not None else fr


def synthesise(out, duration_s: float = 10.0, fps: float = 30.0, resolution: Tuple[int, int] = (640, 360),
               preset: str = "meadow", wind: Optional[Wind] = None, grass: Optional[Grass] = None,
               sun: Optional[Sun] = None, view: Optional[View] = None, seed: int = 0, score=None,
               regions: Optional[dict] = None, codec: str = "h264", crf: Optional[int] = None,
               progress: bool = False) -> GrassResult:
    """Render a grass clip to ``out``.

    ``wind``, ``grass``, ``sun`` and ``view`` default to the preset's. With
    ``score``, tracks bind to ``wind.<field>``, ``grass.<field>`` and
    ``sun.<field>``, image tracks act on each frame, and a ``.score.json``
    sidecar is written.
    """
    from ..video_io import VideoWriter
    (wind, grass, sun, view), static, post, notes = _setup(preset, wind, grass, sun, view, score, regions, fps)
    n = int(round(duration_s * fps))
    t0 = _time.perf_counter()
    r = GrassRenderer(wind, grass, sun, view, resolution, fps, n, seed=seed)
    out = Path(out)
    with VideoWriter(out, fps, resolution, codec=codec, crf=crf) as wr:
        for k in range(n):
            fr = r.frame(k)
            if post is not None:
                fr = post(fr, k / fps)
            wr.write(fr)
            if progress and k % int(max(fps * 5, 1)) == 0:
                print(f"  frame {k}/{n}", flush=True)
    if score is not None:
        from ..score import write_sidecar
        write_sidecar(out, score, generator="HNA.generation.grass", preset=preset, duration_s=duration_s,
                      fps=fps, resolution=list(resolution), wind=static[0], grass=static[1], sun=static[2],
                      view=static[3], seed=seed, codec=codec)
    return GrassResult(str(out), float(duration_s), float(fps), tuple(resolution), int(seed),
                       _time.perf_counter() - t0, notes)
