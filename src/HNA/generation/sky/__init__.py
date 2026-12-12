"""
Sky seen from the ground: clouds that drift and change, and a sun they hide.

The clouds are one layer at height ``base_m``, seen in perspective by a camera
that looks up by ``pitch_deg``. The layer is a random field with a power-law
spectrum. A threshold set by ``cover`` cuts it into clouds, so ``cover`` is
the covered fraction of the layer. The field drifts with the wind
(``wind_ms``, ``wind_dir_deg``) and its shapes renew at the rate
``evolution``, small billows faster than large masses.

The light has three parts.

1. **Sunlit cloud.** Each point of a cloud receives the sunlight that the
   cloud lets through on the way to the sun, so the side that faces the sun
   is bright and the far side is grey.
2. **Sky.** A gradient from ``zenith`` to ``horizon`` colour, with a glow
   around the sun and haze toward the horizon.
3. **The sun behind the clouds.** The clouds that cross the sun dim its disc,
   its glow, the light on the land and (by ``shade``) the light on the
   clouds. This gives the slow changes of light of a day with broken cloud.

The looks are presets of this one scene (``PRESETS``): fair-weather cumulus,
an overcast that breaks up, a sunset, high cirrus and a close view of cloud
straight overhead.

    from HNA.generation import sky
    sky.synthesise("clouds.mp4", duration_s=20, preset="cumulus")

    from HNA.generation import Score, Sine
    score = Score(60, 30).add("clouds.cover", Sine(0.05), base=0.5, depth=0.3)
    sky.synthesise("breathing.mp4", duration_s=60, preset="cumulus", score=score)

Score targets are ``clouds.<field>``, ``sun.<field>`` and ``air.<field>`` for
the numeric fields listed in ``SCORABLE_CLOUDS``, ``SCORABLE_SUN`` and
``SCORABLE_AIR``, and ``image.<op>`` for the frame.

The field never repeats. Its drift wraps on a periodic grid, and the shapes
renew at least twice per wrap, so the pattern that returns is a new one.
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

__all__ = ["Clouds", "Sun", "Air", "View", "SkyResult", "PRESETS", "get", "synthesise", "render_frames",
           "SkyRenderer", "SCORABLE_CLOUDS", "SCORABLE_SUN", "SCORABLE_AIR"]


@dataclass
class Clouds:
    cover: float = 0.45              # covered fraction of the layer, 0 to 1
    base_m: float = 1200.0           # height of the layer
    size_m: float = 1100.0           # size of the largest cloud masses
    wind_ms: float = 12.0            # speed of the layer
    wind_dir_deg: float = 0.0        # 0 to the right, 90 away from the viewer, 180 to the left
    evolution: float = 1.0           # rate of change of the shapes (at 1 a large mass renews in about 50 s)
    softness: float = 0.22           # width of the cloud edge (small for crisp cumulus, large for a diffuse sheet)
    thickness: float = 1.0           # optical thickness, darkens the shaded side and the hidden sun
    opacity: float = 1.0             # how fully a cloud hides the sky behind it
    detail: float = 1.0              # strength of the small billows on the cloud edge
    roughness: float = 1.0           # share of fine structure in the field (spectral slope 3.6 - roughness)
    streak: float = 1.0              # elongation of the shapes along the wind (cirrus near 4)
    veil: float = 0.0                # thin high cloud above the layer, 0 to 1


@dataclass
class Sun:
    intensity: float = 1.0
    elevation_deg: float = 55.0      # height above the horizon
    azimuth_deg: float = 20.0        # angle to the right of the view centre
    color: Tuple[float, float, float] = (1.0, 0.97, 0.90)
    glow: float = 1.0                # brightness of the halo around the sun
    shade: float = 0.3               # share of the cloud light lost while the sun is hidden
    silver: float = 1.0              # bright lining of thin cloud near the sun


@dataclass
class Air:
    zenith: Tuple[float, float, float] = (0.10, 0.27, 0.62)      # sky colour overhead (linear light)
    horizon: Tuple[float, float, float] = (0.50, 0.66, 0.86)     # sky colour at the horizon
    ambient: Tuple[float, float, float] = (0.50, 0.56, 0.68)     # light on the shaded side of a cloud
    haze: float = 1.0                # fading of distant cloud into the horizon colour
    exposure: float = 1.0


@dataclass
class View:
    pitch_deg: float = 28.0          # camera tilt above the horizon (90 looks straight up)
    fov_deg: float = 62.0            # horizontal field of view
    land: float = 1.0                # 1 draws hills where the view reaches below the horizon, 0 leaves haze
    land_color: Tuple[float, float, float] = (0.045, 0.085, 0.03)


SCORABLE_CLOUDS = ("cover", "wind_ms", "evolution", "softness", "thickness", "opacity", "detail", "veil")
SCORABLE_SUN = ("intensity", "elevation_deg", "azimuth_deg", "glow", "shade", "silver")
SCORABLE_AIR = ("haze", "exposure")


PRESETS: Dict[str, Tuple[Clouds, Sun, Air, View]] = {
    "cumulus": (               # fair-weather cumulus on a blue sky above low hills, sun above the frame
        Clouds(cover=0.42, base_m=1100, size_m=1300, wind_ms=14, wind_dir_deg=10, softness=0.16,
               thickness=1.1, detail=1.1),
        Sun(intensity=1.0, elevation_deg=58, azimuth_deg=14, glow=0.8, shade=0.35),
        Air(), View(pitch_deg=17, fov_deg=64)),
    "overcast_breaking": (     # a grey sheet with moving gaps of blue, a pale sun disc behind thin places
        Clouds(cover=0.66, base_m=900, size_m=2200, wind_ms=16, wind_dir_deg=165, evolution=1.3,
               softness=0.30, thickness=1.5, detail=0.7, roughness=0.7),
        Sun(intensity=1.0, elevation_deg=42, azimuth_deg=-12, glow=1.2, shade=0.5, silver=1.6),
        Air(zenith=(0.16, 0.30, 0.56), horizon=(0.50, 0.58, 0.68), ambient=(0.34, 0.37, 0.43), haze=1.3),
        View(pitch_deg=30, fov_deg=66)),
    "sunset": (                # low sun under broken cloud, orange undersides on a sky from amber to deep blue
        Clouds(cover=0.50, base_m=2200, size_m=2600, wind_ms=16, wind_dir_deg=25, softness=0.30,
               thickness=1.3, detail=0.6, roughness=0.8, streak=1.8, veil=0.25),
        Sun(intensity=1.25, elevation_deg=4.0, azimuth_deg=-8, color=(1.0, 0.50, 0.16), glow=1.5,
            shade=0.2, silver=1.4),
        Air(zenith=(0.05, 0.10, 0.30), horizon=(0.95, 0.42, 0.12), ambient=(0.16, 0.13, 0.22), haze=0.8),
        View(pitch_deg=17, fov_deg=64, land_color=(0.012, 0.012, 0.016))),
    "cirrus": (                # thin fibrous streaks of high cloud on a deep blue sky
        Clouds(cover=0.24, base_m=8000, size_m=9000, wind_ms=38, wind_dir_deg=20, evolution=0.7,
               softness=0.55, thickness=0.2, opacity=0.5, detail=0.3, roughness=1.35, streak=4.0, veil=0.12),
        Sun(intensity=1.0, elevation_deg=66, azimuth_deg=48, glow=0.7, shade=0.25, silver=0.6),
        Air(zenith=(0.05, 0.19, 0.58), horizon=(0.36, 0.56, 0.85), ambient=(0.66, 0.72, 0.82), haze=0.9),
        View(pitch_deg=48, fov_deg=60, land=0.0)),
    "overhead_closeup": (      # straight up into the billows of one large cloud mass, blue in the gaps
        Clouds(cover=0.58, base_m=700, size_m=600, wind_ms=7, wind_dir_deg=-30, evolution=1.4,
               softness=0.30, thickness=0.9, detail=1.0, roughness=0.75),
        Sun(intensity=1.0, elevation_deg=50, azimuth_deg=35, glow=1.0, shade=0.4, silver=1.3),
        Air(zenith=(0.08, 0.24, 0.62), horizon=(0.30, 0.50, 0.82), ambient=(0.42, 0.47, 0.58), haze=0.0),
        View(pitch_deg=90, fov_deg=42, land=0.0)),
}


def get(name: str) -> Tuple[Clouds, Sun, Air, View]:
    """Copies of a preset's ``(Clouds, Sun, Air, View)``."""
    if name not in PRESETS:
        raise KeyError(f"unknown sky preset {name!r}; choose from {sorted(PRESETS)}")
    return tuple(replace(x) for x in PRESETS[name])


@dataclass
class SkyResult:
    out: str
    duration_s: float
    fps: float
    resolution: Tuple[int, int]
    seed: int
    render_s: float
    notes: list = field(default_factory=list)


# --------------------------------------------------------------------------------------
# a random field that drifts and renews without repeating
# --------------------------------------------------------------------------------------
def _series(v, t: np.ndarray) -> np.ndarray:
    if callable(v):
        return np.asarray(v(t), dtype=np.float64) * np.ones_like(t)
    return np.full(t.shape, float(v), dtype=np.float64)


class EvolvingField:
    """Gaussian noise on a periodic ``n`` x ``n`` grid, of unit variance.

    The spectrum falls as ``k ** -beta`` above ``k_lo`` (cycles per grid).
    The field is split in octave bands. Each band turns from one independent
    random pattern to the next in ``t0 / 1.35 ** band`` units of ``age``, as a
    rotation ``cos(a) * g0 + sin(a) * g1`` that keeps the variance constant.
    ``shift`` moves the whole field by a phase ramp, exact for any sub-pixel
    distance.
    """

    def __init__(self, n: int, seed, beta: float, k_lo: float = 1.0, k_hi: Optional[float] = None,
                 t0: float = 1.0, streak: float = 1.0, streak_deg: float = 0.0, low_tail: bool = True):
        self.n, self.seed, self.t0 = int(n), list(np.atleast_1d(seed)), float(t0)
        ky = (np.fft.fftfreq(n) * n)[:, None]
        kx = (np.fft.rfftfreq(n) * n)[None, :]
        k = np.hypot(kx, ky)
        a = np.deg2rad(streak_deg)
        ka, kb = kx * np.cos(a) + ky * np.sin(a), -kx * np.sin(a) + ky * np.cos(a)
        keff = np.hypot(ka * streak, kb / streak)
        k_hi = float(k_hi) if k_hi is not None else 0.45 * n
        amp = np.where((keff >= k_lo) & (k <= k_hi) & (k > 0), np.maximum(keff, 1e-6) ** (-beta / 2.0), 0.0)
        # a soft start below k_lo keeps a little of the larger scales, so the pattern has no single size
        soft = (keff < k_lo) & (k > 0) & bool(low_tail)
        amp = np.where(soft, k_lo ** (-beta / 2.0) * (np.maximum(keff, 1e-6) / k_lo) ** 2.0, amp)
        amp[k > k_hi] = 0.0
        self.kx, self.ky = kx.astype(np.float32), ky.astype(np.float32)
        nb = max(1, int(np.ceil(np.log2(k_hi / k_lo))))
        edges = k_lo * 2.0 ** np.arange(nb + 1)
        edges[0], edges[-1] = 0.0, np.inf
        self.masks = [((k >= edges[j]) & (k < edges[j + 1])) for j in range(nb)]
        self.band_k = [k_lo * 2.0 ** (j + 0.5) for j in range(nb)]      # centre of each band, cycles per grid
        self.periods = [self.t0 / 1.35 ** j for j in range(nb)]
        w = np.where(kx == 0, 1.0, 2.0) * np.ones_like(k)                # weight of the half plane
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

    def _band(self, j: int, age: float) -> np.ndarray:
        p = age / self.periods[j]
        i = int(np.floor(p))
        a = 0.5 * np.pi * (p - i)
        return np.float32(np.cos(a)) * self._knot(j, i) + np.float32(np.sin(a)) * self._knot(j, i + 1)

    def _ramp(self, shift) -> np.ndarray:
        sx, sy = float(shift[0]) % self.n, float(shift[1]) % self.n
        return np.exp(np.complex64(-2j * np.pi / self.n) * (self.kx * np.float32(sx) + self.ky * np.float32(sy)))

    def bands(self, age: float, shift=(0.0, 0.0), keep=None):
        """One image per octave band (their sum is the field), or the bands listed in ``keep``."""
        r = self._ramp(shift)
        return [np.fft.irfft2(self._band(j, age) * r, s=(self.n, self.n)).astype(np.float32)
                for j in (range(len(self.masks)) if keep is None else keep)]

    def field(self, age: float, shift=(0.0, 0.0)) -> np.ndarray:
        c = self._band(0, age)
        for j in range(1, len(self.masks)):
            c = c + self._band(j, age)
        return np.fft.irfft2(c * self._ramp(shift), s=(self.n, self.n)).astype(np.float32)


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# --------------------------------------------------------------------------------------
# renderer
# --------------------------------------------------------------------------------------
_N = 256                             # grid of every field
_LEVELS = 3                          # nested cloud fields, each 8 times finer than the one before
_KLO, _KHI = 5.0, 40.0               # cycles per grid kept in each level (three octaves)
_SPAN_A, _SPAN_B = 5.0, 23.0         # widths of the first level and of the field of large masses, in size_m
_NB = 128
_SPLIT = 2                           # the first two octaves are the masses, the finer ones the billows
_DOME = 0.10                         # the layer bends down toward the horizon, which limits its distance


def _remap(img, m):
    import cv2
    return cv2.remap(img, m[0], m[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


class SkyRenderer:
    """Frames of a sky clip. ``frame(k)`` returns HxWx3 uint8 RGB, in any order."""

    def __init__(self, clouds: Clouds, sun: Sun, air: Air, view: View, resolution: Tuple[int, int],
                 fps: float, n_frames: int, seed: int = 0):
        self.clouds, self.sun, self.air, self.view = clouds, sun, air, view
        self.W, self.H = int(resolution[0]), int(resolution[1])
        self.fps, self.n = float(fps), int(n_frames)
        t = np.arange(self.n) / self.fps
        self.t = t
        self.C = {k: _series(getattr(clouds, k), t) for k in SCORABLE_CLOUDS}
        self.S = {k: _series(getattr(sun, k), t) for k in SCORABLE_SUN}
        self.A = {k: _series(getattr(air, k), t) for k in SCORABLE_AIR}
        size = float(clouds.size_m)
        self.La, self.Lb = _SPAN_A * size, _SPAN_B * size
        wd = np.deg2rad(float(clouds.wind_dir_deg))
        self.wdir = np.array([np.cos(wd), np.sin(wd)])
        self.dist = np.cumsum(self.C["wind_ms"]) / self.fps              # metres travelled by the layer
        # shapes renew with ``evolution`` and, at the least, twice per wrap of the drift
        rate = self.C["evolution"] / 50.0 + 2.0 * np.abs(self.C["wind_ms"]) / self.La
        self.age = np.cumsum(rate) / self.fps
        beta = 3.6 - float(clouds.roughness)
        sdeg = float(clouds.wind_dir_deg)
        streak = float(clouds.streak)
        self.fields, self.Ls, self.gains = [], [], []
        for lv in range(_LEVELS):
            self.fields.append(EvolvingField(_N, [seed, 1, lv], beta, k_lo=_KLO, k_hi=_KHI,
                                             t0=1.35 ** (-3 * lv), streak=streak,
                                             streak_deg=sdeg + (0.0, 16.0, -11.0)[lv % 3],   # fibres cross
                                             low_tail=(lv == 0)))
            self.Ls.append(self.La / 8.0 ** lv)
            self.gains.append(8.0 ** (lv * (2.0 - beta) / 2.0))          # the power law continues across levels
        self.fb = EvolvingField(_NB, [seed, 2], 3.2, k_lo=4.0, k_hi=24.0, t0=3.0,
                                streak=streak ** 0.5, streak_deg=sdeg)
        self.fv = EvolvingField(128, [seed, 3], 2.6, k_lo=3.0, t0=2.5, streak=5.0, streak_deg=sdeg + 25.0)
        self.band_sd = [[float(np.std(b)) * g + 1e-9 for b in f.bands(0.37)]
                        for f, g in zip(self.fields, self.gains)]
        nb = len(self.band_sd[0])
        w = np.array([0.75 ** max(o - _SPLIT, 0) for o in range(_LEVELS * nb)])
        self.bil_w = w / np.sqrt(np.sum(w[_SPLIT:] ** 2))

        # ---- rays of the camera, and where they meet the layer
        f = float(0.5 * self.W / np.tan(np.deg2rad(view.fov_deg) / 2))
        self.f = f
        p = np.deg2rad(view.pitch_deg)
        self.fwd = np.array([0.0, np.cos(p), np.sin(p)])
        self.up = np.array([0.0, -np.sin(p), np.cos(p)])
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.xx, self.yy = xx, yy
        x = (xx - 0.5 * (self.W - 1)) / f
        y = (0.5 * (self.H - 1) - yy) / f
        d = np.stack([x, self.fwd[1] + y * self.up[1], self.fwd[2] + y * self.up[2]], axis=-1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        self.dir = d.astype(np.float32)
        self.elev = d[..., 2].astype(np.float32)                         # sine of the elevation of each ray
        h = float(clouds.base_m)
        sz = np.maximum(self.elev, 0.0) + _DOME
        rng_m = h * (1.0 + _DOME) / sz                                   # distance to the layer along the ray
        X, Y = rng_m * d[..., 0], rng_m * d[..., 1]
        self.rel = (float(np.min(rng_m)) / rng_m).astype(np.float32)     # 1 at the nearest cloud
        self.far = (rng_m / h - 1.0).astype(np.float32)
        self.veil_fade = np.clip(self.elev * 5, 0, 1).astype(np.float32)
        foot = rng_m / f / np.sqrt(sz / (1.0 + _DOME))                   # metres of layer under one pixel
        self.maps = self._maps(X, Y, foot)
        Lv = 25.0 * size
        self.Lv = Lv
        self.mapv = [((X / Lv * 128) % 128).astype(np.float32), ((Y / Lv * 128) % 128).astype(np.float32)]

        # ---- threshold of the field for a given cover, from a sample of the layer
        rs = np.random.default_rng([seed, 7])
        Xr, Yr = rs.uniform(0, self.La, (2, 160, 160))
        ref = self._raw(self._fields(0, self._maps(Xr, Yr, None)), float(np.mean(self.C["detail"])))
        self.quant = np.quantile(ref, np.linspace(0, 1, 513)).astype(np.float64)

        # ---- sky gradient and land
        e = np.clip(self.elev, 0, 1)
        self.gz = ((1 - e) ** 3.0).astype(np.float32)                    # 0 zenith colour, 1 horizon colour
        self.zen = np.asarray(air.zenith, np.float32)
        self.hor = np.asarray(air.horizon, np.float32)
        self.amb = np.asarray(air.ambient, np.float32)
        self.suncol = np.asarray(sun.color, np.float32)
        self.land = None
        rng = np.random.default_rng([seed, 9])
        y_h = 0.5 * (self.H - 1) + f * np.tan(p)                         # row of the horizon
        if view.land > 0 and y_h < self.H + 0.06 * self.H:
            self.land = self._make_land(rng, y_h)
        self._sunmaps = None

    # -- helpers -----------------------------------------------------------------------
    def _maps(self, X, Y, foot):
        """Where each pixel reads every field, and how much of each octave it keeps."""
        out = dict(levels=[], lod=[])
        for lv, L in enumerate(self.Ls):
            out["levels"].append([((X / L * _N) % _N).astype(np.float32), ((Y / L * _N) % _N).astype(np.float32)])
            row = []
            for kc in self.fields[lv].band_k:
                if foot is None:
                    row.append(1.0)
                    continue
                # an octave fades where its waves become finer than about three pixels
                wgt = _smooth((L / kc / np.maximum(foot, 1e-6) - 2.0) / 3.0).astype(np.float32)
                row.append(None if float(wgt.max()) < 0.02 else (1.0 if float(wgt.min()) > 0.98 else wgt))
            out["lod"].append(row)
        c, s = np.cos(0.6), np.sin(0.6)
        self.rot = np.array([[c, -s], [s, c]])
        Xb, Yb = c * X - s * Y, s * X + c * Y                            # the masses lie on a turned grid
        out["b"] = [((Xb / self.Lb * _NB) % _NB).astype(np.float32), ((Yb / self.Lb * _NB) % _NB).astype(np.float32)]
        out["lodb"] = 1.0 if foot is None else _smooth((self.Lb / 24.0 / np.maximum(foot, 1e-6) - 1.0) / 2.0).astype(np.float32)
        if foot is not None:                                             # fixed-point maps read faster
            import cv2
            out["levels"] = [list(cv2.convertMaps(m[0], m[1], cv2.CV_16SC2)) for m in out["levels"]]
            out["b"] = list(cv2.convertMaps(out["b"][0], out["b"][1], cv2.CV_16SC2))
        return out

    def _make_land(self, rng, y_h):
        """Two ridges of hills below the horizon, as ``(first row, alpha, colour times alpha)``."""
        import cv2
        W, H = self.W, self.H

        def ridge(scale, amp, y0):
            n = 1024
            kf = np.fft.rfftfreq(n) * n
            a = np.where(kf > 0, np.maximum(kf, 1) ** -1.1, 0)
            a[kf < scale] *= 0.3
            prof = np.fft.irfft(a * (rng.normal(size=kf.size) + 1j * rng.normal(size=kf.size)), n)
            prof = prof / (np.std(prof) + 1e-9)
            xs = np.linspace(0, n * 0.5, W)
            return y0 - amp * np.interp(xs, np.arange(n), prof)

        r_far = ridge(3, 0.012 * H, y_h - 0.022 * H)
        r_near = ridge(6, 0.010 * H, y_h + 0.018 * H)
        trees = ridge(60, 0.006 * H, 0.0)
        r_near = r_near + np.minimum(trees, 0) * 1.2
        y0 = int(max(0, np.floor(min(r_far.min(), r_near.min())) - 2))
        yy = self.yy[y0:]
        a_far = np.clip(yy - r_far[None, :] + 0.5, 0, 1)
        a_near = np.clip(yy - r_near[None, :] + 0.5, 0, 1)
        col = np.asarray(self.view.land_color, np.float32)
        far = 0.45 * col + 0.55 * self.hor * 0.55
        tex = 0.85 + 0.3 * rng.random(yy.shape).astype(np.float32)
        tex = cv2.GaussianBlur(tex, (0, 0), 1.2)[..., None]
        rgb = far[None, None, :] * (1 - a_near[..., None]) + col[None, None, :] * tex * a_near[..., None]
        a3 = np.repeat(a_far[..., None], 3, axis=2).astype(np.float32)
        return y0, np.ascontiguousarray(1 - a3), np.ascontiguousarray((rgb * a3).astype(np.float32))

    def _fields(self, k: int, maps=None):
        """Every octave of the cloud field at frame ``k``, read through ``maps``.

        Returns ``(octaves, masses)``. ``octaves`` holds ``(image, weight,
        octave index, sd)`` for each octave that some pixel keeps.
        """
        maps = maps if maps is not None else self.maps
        age = float(self.age[k])
        s = self.dist[k] * self.wdir
        octs = []
        for lv, (fld, L, g) in enumerate(zip(self.fields, self.Ls, self.gains)):
            keep = [j for j, w in enumerate(maps["lod"][lv]) if w is not None]
            if not keep:
                continue
            for j, img in zip(keep, fld.bands(age, s / L * _N, keep)):
                octs.append((_remap(img, maps["levels"][lv]) * np.float32(g), maps["lod"][lv][j],
                             lv * len(fld.band_k) + j, self.band_sd[lv][j]))
        fb = _remap(self.fb.field(age, self.rot @ s / self.Lb * _NB), maps["b"])
        return octs, fb * maps["lodb"]

    def _raw(self, fields, detail: float):
        """The cloud field before the threshold."""
        octs, big = fields
        lo, hi, bil = 0.0, 0.0, 0.0
        for img, w, o, sd in octs:
            g = img if isinstance(w, float) else img * w
            if o < _SPLIT:
                lo = lo + g
            else:
                # billows, where a fine octave folded upward gives round lobes with sharp creases between them
                hi = hi + g
                bil = bil + (np.abs(g) * np.float32(1.0 / sd) - 0.8 * w) * np.float32(self.bil_w[o])
        return 0.60 * big + 0.62 * lo + 0.11 * hi + np.float32(0.20 * detail) * bil

    def _thr(self, cover: float) -> float:
        q = np.clip(1.0 - cover, 0.0, 1.0) * 512.0
        i = int(min(np.floor(q), 511))
        v = self.quant[i] + (q - i) * (self.quant[i + 1] - self.quant[i])
        return float(v) + (10.0 if cover <= 0 else 0.0)

    def sun_dir(self, k: int) -> np.ndarray:
        e, a = np.deg2rad(self.S["elevation_deg"][k]), np.deg2rad(self.S["azimuth_deg"][k])
        return np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])

    def sun_px(self, k: int) -> Tuple[float, float]:
        """Screen position of the sun in pixels (it may lie outside the frame)."""
        s = self.sun_dir(k)
        z = max(float(s @ self.fwd), 0.05)
        return (float(0.5 * (self.W - 1) + self.f * float(s[0]) / z),
                float(0.5 * (self.H - 1) - self.f * float(s @ self.up) / z))

    def sun_visibility(self, k: int) -> float:
        """Share of the direct sunlight that passes the clouds at frame ``k``, 0 to 1.

        The cloud masses are read over a patch of about 3 degrees around the
        sun's place in the layer, so the light changes smoothly as an edge
        crosses the sun.
        """
        s = self.sun_dir(k)
        r = float(self.clouds.base_m) * (1.0 + _DOME) / (max(s[2], 0.0) + _DOME)
        g = np.linspace(-1, 1, 5)
        X = r * s[0] + 0.03 * r * g[None, :] + 0 * g[:, None]
        Y = r * s[1] + 0.03 * r * g[:, None] + 0 * g[None, :]
        m = self._maps(X, Y, None)
        m["lod"] = [[1.0 if (lv == 0 and j < _SPLIT) else None for j in range(len(row))]
                    for lv, row in enumerate(m["lod"])]
        octs, big = self._fields(k, m)
        n = 0.60 * big + 0.62 * sum(o[0] for o in octs)
        thr = self._thr(float(self.C["cover"][k]))
        soft = max(float(self.C["softness"][k]), 0.02)
        dens = _smooth((n - thr) / (2.5 * soft) + 0.5) * float(np.clip(self.C["opacity"][k], 0, 1))
        return float(np.mean(np.exp(-3.0 * float(self.C["thickness"][k]) * dens)))

    def _sun_geometry(self, k: int):
        """Per-pixel quantities that depend on the sun's place, kept while the sun stays."""
        key = (float(self.S["elevation_deg"][k]), float(self.S["azimuth_deg"][k]))
        if self._sunmaps is None or self._sunmaps[0] != key:
            sx, sy = self.sun_px(k)
            ux, uy = sx - self.xx, sy - self.yy
            inv = 1.0 / (np.sqrt(ux * ux + uy * uy) + 1e-3)
            step = (0.020 * self.W) * self.rel
            r1 = np.minimum(0.4 * step * inv, 0.5)
            r3 = np.minimum(3.0 * step * inv, 0.5)
            sdir = self.sun_dir(k).astype(np.float32)
            ang = np.degrees(np.arccos(np.clip(self.dir @ sdir, -1, 1))).astype(np.float32)
            halo = (0.55 * np.exp(-ang / 2.2) + 0.16 * np.exp(-ang / 9.0) + 0.05 * np.exp(-ang / 30.0))
            disc = 30.0 * _smooth((0.75 - ang) / 0.25 + 0.5)
            self._sunmaps = (key, dict(m1=(self.xx + ux * r1, self.yy + uy * r1),
                                       m3=(self.xx + ux * r3, self.yy + uy * r3),
                                       halo=halo.astype(np.float32), disc=disc.astype(np.float32),
                                       near=np.exp(-ang / 9.0).astype(np.float32),
                                       sin_e=max(float(sdir[2]), 0.05)))
        return self._sunmaps[1]

    # -- frame -------------------------------------------------------------------------
    def frame(self, k: int) -> np.ndarray:
        import cv2
        C, S, A = self.C, self.S, self.A
        f32 = np.float32
        detail = float(C["detail"][k])
        n = self._raw(self._fields(k), detail)
        thr = self._thr(float(C["cover"][k]))
        soft = max(float(C["softness"][k]), 0.02)
        thick = float(C["thickness"][k])
        opac = float(np.clip(C["opacity"][k], 0, 1))
        x = n - f32(thr)
        dens = _smooth(x * f32(0.5 / soft) + 0.5)                        # 0 clear sky, 1 inside a cloud
        tau = np.clip(x + f32(0.5 * soft), 0, 3.0) * f32(thick)          # optical depth into the cloud

        # relief, where a point is bright when the cloud is thinner on its side toward the sun
        g = self._sun_geometry(k)
        blur = cv2.GaussianBlur(dens, (0, 0), 0.010 * self.W)
        far = cv2.remap(blur, g["m3"][0], g["m3"][1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        near = cv2.remap(n, g["m1"][0], g["m1"][1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        tk = min(thick, 1.6)
        relief = (blur - far) * f32(0.85 * tk) + np.tanh((n - near) * 2.0) * f32(0.22 * tk * min(detail, 1.5))
        thin = np.exp(tau * f32(-0.55))                                  # light that crosses the cloud
        lit = np.clip(relief + 0.62, 0.08, 1.25) * (0.50 + 0.50 * thin)

        vis = self.sun_visibility(k)
        inten = float(S["intensity"][k])
        direct = inten * (1.0 - float(np.clip(S["shade"][k], 0, 1)) * (1.0 - vis))
        edge = dens * thin * thin
        lit = lit * f32(direct) + g["near"] * edge * f32(float(S["silver"][k]) * 1.6 * inten * vis ** 0.5)
        halo = g["halo"] * f32(float(S["glow"][k]) * inten)
        alpha = np.sqrt(dens) * f32(opac)
        clear = 1 - alpha
        # weights of the four colours (zenith, horizon, sun, ambient)
        b_sun = alpha * (lit + halo * edge * f32(1.5 * vis)) + clear * (halo * f32(0.25 + 0.75 * vis))
        b_amb = alpha * (0.20 + 0.40 * thin)                             # sky light, less under thick cloud
        veil = float(C["veil"][k])
        if veil > 0:
            fv = self.fv.field(float(self.age[k]) * 0.5, self.dist[k] * 0.35 * self.wdir / self.Lv * 128)
            v = cv2.remap(fv, self.mapv[0], self.mapv[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            va = np.clip(0.5 + 0.45 * v, 0, 1) ** 2 * self.veil_fade * f32(veil * 0.8) * clear
            clear = clear - va
            b_sun += va * f32(0.75 * inten)
            b_amb += va * 0.35
        b_sun += (1 - alpha * (1 - 0.02 * edge)) * g["disc"] * f32(inten * vis)   # the disc, pale through thin cloud
        b_zen = clear * (1 - self.gz)
        b_hor = clear * self.gz
        hz = float(A["haze"][k])
        if hz > 0:                                                       # haze toward the horizon
            keep = np.exp(self.far * f32(-hz * 0.085))
            fade = 1 - keep
            b_zen *= keep
            b_amb *= keep
            b_hor = b_hor * keep + fade * f32(0.85 + 0.25 * direct)
            b_sun = b_sun * keep + fade * halo * 0.6
        ex = 0.92 * float(A["exposure"][k])
        M = np.stack([self.zen, self.hor, self.suncol, self.amb]).astype(np.float32) * f32(ex)
        img = (np.stack([b_zen, b_hor, b_sun, b_amb], axis=-1).reshape(-1, 4) @ M).reshape(self.H, self.W, 3)

        if self.land is not None:
            y0, keep3, rgb = self.land
            light = 0.35 + 0.65 * inten * (0.25 + 0.75 * vis) * g["sin_e"] ** 0.5
            img[y0:] = img[y0:] * keep3 + rgb * f32(light * 2.4 * ex)

        img = cv2.divide(img, 1 + 0.45 * np.maximum(img - 0.75, 0))      # shoulder for the highlights
        img = cv2.sqrt(np.clip(img, 0, 1))                               # display gamma of 2
        return cv2.convertScaleAbs(img, alpha=255.0)


def _bind_score(score, clouds: Clouds, sun: Sun, air: Air):
    ck, sk, ak = {}, {}, {}
    for tr in score.tracks:
        head, _, name = tr.target.partition(".")
        if head == "image":
            continue
        if head == "clouds" and name in SCORABLE_CLOUDS:
            ck[name] = tr
        elif head == "sun" and name in SCORABLE_SUN:
            sk[name] = tr
        elif head == "air" and name in SCORABLE_AIR:
            ak[name] = tr
        else:
            raise ValueError(f"unknown sky target {tr.target!r} (clouds.<field> of {SCORABLE_CLOUDS}, "
                             f"sun.<field> of {SCORABLE_SUN}, air.<field> of {SCORABLE_AIR}, image.<op>)")
    return replace(clouds, **ck), replace(sun, **sk), replace(air, **ak)


def _setup(preset, clouds, sun, air, view, score, regions, fps):
    pc, ps, pa, pv = get(preset)
    clouds = clouds if clouds is not None else pc
    sun = sun if sun is not None else ps
    air = air if air is not None else pa
    view = view if view is not None else pv
    static = (clouds, sun, air, view)
    post, notes = None, []
    if score is not None:
        clouds, sun, air = _bind_score(score, clouds, sun, air)
        from ..channels import FrameModulator
        mod = FrameModulator(score, regions)
        if mod:
            post = mod.apply
        notes.extend(score.check(fps))
    return (clouds, sun, air, view), static, post, notes


def render_frames(duration_s: float = 10.0, fps: float = 30.0, resolution: Tuple[int, int] = (640, 360),
                  preset: str = "cumulus", clouds: Optional[Clouds] = None, sun: Optional[Sun] = None,
                  air: Optional[Air] = None, view: Optional[View] = None, seed: int = 0, score=None,
                  regions: Optional[dict] = None):
    """Yield the frames of a sky clip as HxWx3 uint8 RGB arrays."""
    (clouds, sun, air, view), _, post, _ = _setup(preset, clouds, sun, air, view, score, regions, fps)
    n = int(round(duration_s * fps))
    r = SkyRenderer(clouds, sun, air, view, resolution, fps, n, seed=seed)
    for k in range(n):
        fr = r.frame(k)
        yield post(fr, k / fps) if post is not None else fr


def synthesise(out, duration_s: float = 10.0, fps: float = 30.0, resolution: Tuple[int, int] = (640, 360),
               preset: str = "cumulus", clouds: Optional[Clouds] = None, sun: Optional[Sun] = None,
               air: Optional[Air] = None, view: Optional[View] = None, seed: int = 0, score=None,
               regions: Optional[dict] = None, codec: str = "h264", crf: Optional[int] = None,
               progress: bool = False) -> SkyResult:
    """Render a sky clip to ``out``.

    ``clouds``, ``sun``, ``air`` and ``view`` default to the preset's. With
    ``score``, tracks bind to ``clouds.<field>``, ``sun.<field>`` and
    ``air.<field>``, image tracks act on each frame, and a ``.score.json``
    sidecar is written.
    """
    from ..video_io import VideoWriter
    (clouds, sun, air, view), static, post, notes = _setup(preset, clouds, sun, air, view, score, regions, fps)
    n = int(round(duration_s * fps))
    t0 = _time.perf_counter()
    r = SkyRenderer(clouds, sun, air, view, resolution, fps, n, seed=seed)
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
        write_sidecar(out, score, generator="HNA.generation.sky", preset=preset, duration_s=duration_s,
                      fps=fps, resolution=list(resolution), clouds=static[0], sun=static[1], air=static[2],
                      view=static[3], seed=seed, codec=codec)
    return SkyResult(str(out), float(duration_s), float(fps), tuple(resolution), int(seed),
                     _time.perf_counter() - t0, notes)
