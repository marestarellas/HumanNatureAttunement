"""
Clear shallow water seen from above: a stream bed, a shore, a rock pool.

The picture is built from four optical effects on a moving surface.

1. **Refraction.** The bottom is seen through the surface, displaced by the
   local slope, so stones stretch and wobble.
2. **Caustics.** The surface focuses sunlight into a bright moving network on
   the bottom (rays are traced from every surface point to the bed).
3. **Reflection.** The surface mirrors the sky and, with ``canopy``, dark
   foliage, more strongly at grazing angles (Fresnel) and with sun glints.
4. **Absorption and scattering.** Water tints and veils the bottom with depth
   (``visibility_m``), from tropical-clear to murky.

The surface is a field of capillary-gravity ripples with the dispersion
relation of water of depth ``depth_m``. A fraction ``standing`` of the ripples
stays in place, as over the stones of a stream, and the rest travels. Long
undulations (``swell``), fine capillary trains (``micro``), calm and rough
zones (``patchiness``) and bending around the stones (``warp``) add structure.
The current (``flow_ms``) carries the zones and the foam.

Two fields set how the surface moves in time. ``tempo`` is the speed of the
waves relative to free ripples of that size. Free centimetre ripples move near
8 Hz, which a 30 frames per second clip shows as flicker, so the default is
0.15. ``drift`` is the share of the current speed at which the ripple pattern
itself travels. Over a stream bed the pattern stands almost still.

The looks are presets of this one scene (``PRESETS``): granite ripples, golden
sand, pebble pool, slate film, blue rapids, murky shallow, turquoise lagoon,
forest stream, blue cove and moss brook.

    from HNA.generation import water
    water.synthesise("stream.mp4", duration_s=20, preset="golden_sand")

    from HNA.generation import Score, Sine
    score = Score(20, 30).add("water.visibility_m", Sine(0.1), base=1.5, depth=1.2)
    water.synthesise("veil.mp4", duration_s=20, preset="granite_ripples", score=score)

Score targets are ``water.<field>`` and ``light.<field>`` for the numeric
fields of ``Water`` and ``Light`` (``SCORABLE_WATER``, ``SCORABLE_LIGHT``), and
``image.<op>`` for the frame.
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

__all__ = ["Water", "Light", "Bottom", "WaterResult", "PRESETS", "get", "synthesise",
           "WaterRenderer", "SCORABLE_WATER", "SCORABLE_LIGHT", "QUALITY"]

_G = 9.81
_T = 7.3e-5          # surface tension over density (m^3 / s^2)
_N = 1.333           # refractive index of water


@dataclass
class Water:
    depth_m: float = 0.12            # mean depth
    visibility_m: float = 3.0        # path length over which the bottom fades (clarity)
    tint: Tuple[float, float, float] = (0.10, 0.30, 0.32)   # colour of the veil in turbid water
    ripple_cm: float = 4.0           # dominant ripple wavelength
    ripple_range: float = 3.0        # ratio of the longest to the shortest ripple
    steepness: float = 0.12          # RMS slope of the ripples
    flow_ms: float = 0.25            # current speed (carries the foam and the calm and rough zones)
    tempo: float = 0.15              # speed of the waves relative to free ripples of that size (1: physical)
    drift: float = 0.08              # share of the current speed at which the ripple pattern itself moves
    flow_dir_deg: float = 0.0        # current direction, 0 to the right, 90 down the frame
    spread_deg: float = 70.0         # spread of ripple directions around the current (180: all)
    standing: float = 0.5            # fraction of ripple energy that stays in place
    swell: float = 0.3               # slope of long undulations (5 ripple lengths), relative to the ripples
    micro: float = 0.25              # slope of fine capillary trains (a quarter ripple length), relative
    patchiness: float = 0.5          # 0 even surface, 1 calm and rough zones that drift with the current
    warp: float = 0.5                # bending of the ripple pattern around the stones of the bed
    foam: float = 0.0                # foam born on steep water, carried and fading downstream


@dataclass
class Light:
    sun_intensity: float = 1.0
    sun_elevation_deg: float = 55.0
    sun_azimuth_deg: float = 35.0
    sun_color: Tuple[float, float, float] = (1.0, 0.95, 0.85)
    sky_intensity: float = 0.35
    sky_color: Tuple[float, float, float] = (0.45, 0.62, 0.95)
    caustics: float = 1.0            # strength of the focused sunlight on the bottom
    reflection: float = 1.0          # strength of the mirrored sky
    canopy: float = 0.0              # fraction of the sky hidden by dark foliage
    clouds: float = 0.2              # bright cloud patches in the mirrored sky
    glints: float = 1.0              # sun sparkles on the surface
    env_scale: float = 3.0           # how fast the mirrored scene sweeps as the surface tilts
    view_angle_deg: float = 20.0     # camera tilt from straight down
    exposure: float = 1.0


@dataclass
class Bottom:
    kind: str = "pebbles"            # pebbles | granite | sand | slate
    scale_cm: float = 5.0            # size of the stones or patches
    relief: float = 0.4              # depth variation over the bed, 0 flat
    image: Optional[str] = None      # picture of a bed to use in place of the procedural one
    brightness: float = 1.0
    bank: float = 0.0                # share of the frame where rock rises out of the water
    bank_dir_deg: float = 0.0        # side of the bank, 0 right, 90 bottom, 180 left, 270 top


SCORABLE_WATER = ("depth_m", "visibility_m", "steepness", "flow_ms", "tempo", "standing", "swell", "micro",
                  "patchiness", "foam")
SCORABLE_LIGHT = ("sun_intensity", "sky_intensity", "caustics", "reflection", "canopy", "clouds",
                  "glints", "exposure")

#: supersampling factor of the surface and the bed
QUALITY = {"draft": 1.0, "standard": 1.5, "fine": 2.0}


PRESETS: Dict[str, Tuple[Water, Light, Bottom, float]] = {
    # (water, light, bottom, width of the frame in metres)
    "granite_ripples": (       # fast shallow stream over dark speckled rock, tight bright caustics
        Water(depth_m=0.09, ripple_cm=2.8, ripple_range=2.6, steepness=0.19, flow_ms=0.4, flow_dir_deg=25,
              standing=0.65, swell=0.6, micro=0.15, patchiness=0.6, warp=0.8, tempo=0.08, drift=0.05),
        Light(sun_intensity=1.5, sky_intensity=0.16, reflection=1.0, view_angle_deg=35,
              sky_color=(0.8, 0.85, 0.95), glints=0.6),
        Bottom(kind="granite", scale_cm=5.0, relief=0.5), 0.42),
    "golden_sand": (           # still clear water over sand in low warm sun, a rock at the side
        Water(depth_m=0.15, ripple_cm=5.5, steepness=0.12, flow_ms=0.12, spread_deg=180, standing=0.3,
              swell=0.4, micro=0.15, patchiness=0.4, warp=0.4),
        Light(sun_intensity=1.9, sky_intensity=0.12, reflection=0.4, view_angle_deg=12,
              sun_color=(1.0, 0.80, 0.45), glints=0.4),
        Bottom(kind="sand", scale_cm=5.0, relief=0.35, bank=0.3), 0.40),
    "blue_rapids": (           # deep fast water mirroring a blue sky, foam where it breaks
        Water(depth_m=0.30, ripple_cm=4.0, ripple_range=4.0, steepness=0.13, flow_ms=1.0, flow_dir_deg=12,
              standing=0.75, foam=0.9, visibility_m=1.0, swell=2.6, micro=0.3, patchiness=0.9, warp=0.8,
              tint=(0.02, 0.05, 0.13)),
        Light(sun_intensity=1.0, sky_intensity=0.55, reflection=2.4, canopy=0.42, clouds=0.3,
              view_angle_deg=60, sky_color=(0.14, 0.28, 0.95), caustics=0.4, env_scale=1.4, glints=1.0),
        Bottom(kind="pebbles", scale_cm=10.0, relief=0.7, brightness=0.5), 1.0),
    "murky_shallow": (         # slow turbid water, soft light patches, long undulations
        Water(depth_m=0.40, visibility_m=0.6, tint=(0.42, 0.25, 0.06), ripple_cm=6.0, steepness=0.035,
              flow_ms=0.12, spread_deg=180, standing=0.4, swell=3.0, micro=0.35, patchiness=0.9, warp=0.3,
              foam=0.0),
        Light(sun_intensity=1.2, sky_intensity=0.42, reflection=1.5, clouds=0.6, view_angle_deg=52,
              sky_color=(0.75, 0.78, 0.85), sun_color=(1.0, 0.88, 0.62), caustics=0.9, env_scale=6.0,
              glints=2.5),
        Bottom(kind="sand", scale_cm=16.0, relief=1.0, brightness=1.1), 1.3),
    "slate_film": (            # a thin film sliding over rock, mirroring sky and trees
        Water(depth_m=0.012, ripple_cm=7.0, ripple_range=3.0, steepness=0.05, flow_ms=0.18, flow_dir_deg=-20,
              spread_deg=180, standing=0.8, swell=1.6, micro=0.1, patchiness=0.7, warp=1.0),
        Light(sun_intensity=0.5, sky_intensity=0.5, reflection=3.2, canopy=0.5, clouds=0.3,
              view_angle_deg=64, caustics=0.3, sky_color=(0.28, 0.36, 0.9), env_scale=4.5, glints=0.5),
        Bottom(kind="slate", scale_cm=14.0, relief=0.2), 0.6),
    "pebble_pool": (           # a quiet pool over coloured pebbles
        Water(depth_m=0.20, ripple_cm=6.0, steepness=0.09, flow_ms=0.05, spread_deg=180, standing=0.2,
              swell=0.5, micro=0.2, patchiness=0.5, warp=0.3),
        Light(sun_intensity=1.6, sky_intensity=0.16, reflection=0.8, view_angle_deg=18, glints=0.5),
        Bottom(kind="pebbles", scale_cm=5.0, relief=0.5), 0.6),
    "turquoise_lagoon": (      # waist-deep clear water over pale sand, a wide slow caustic net
        Water(depth_m=0.45, visibility_m=1.8, tint=(0.04, 0.50, 0.55), ripple_cm=9.0, ripple_range=3.5,
              steepness=0.10, flow_ms=0.08, spread_deg=180, standing=0.15, swell=0.8, micro=0.2,
              patchiness=0.3, warp=0.2, tempo=0.12),
        Light(sun_intensity=1.45, sun_elevation_deg=70, sky_intensity=0.2, reflection=0.5, view_angle_deg=10,
              sky_color=(0.35, 0.75, 0.95), caustics=1.1, glints=0.5),
        Bottom(kind="sand", scale_cm=9.0, relief=0.3, brightness=1.25), 1.2),
    "forest_stream": (         # tea-coloured water over pebbles under trees, dappled light
        Water(depth_m=0.18, visibility_m=0.9, tint=(0.36, 0.20, 0.05), ripple_cm=4.5, ripple_range=3.0,
              steepness=0.11, flow_ms=0.3, flow_dir_deg=-15, standing=0.6, swell=0.9, micro=0.2,
              patchiness=0.7, warp=0.7, tempo=0.1),
        Light(sun_intensity=1.4, sky_intensity=0.3, reflection=1.6, canopy=0.6, clouds=0.2,
              view_angle_deg=42, sun_color=(1.0, 0.9, 0.7), sky_color=(0.5, 0.7, 0.9), caustics=0.9,
              env_scale=3.5, glints=0.8),
        Bottom(kind="pebbles", scale_cm=6.0, relief=0.6, brightness=0.9), 0.7),
    "blue_cove": (             # deep clear sea water over boulders, a broad slow light net in blue
        Water(depth_m=0.6, visibility_m=1.3, tint=(0.02, 0.20, 0.50), ripple_cm=10.0, ripple_range=3.5,
              steepness=0.11, flow_ms=0.1, spread_deg=180, standing=0.2, swell=1.0, micro=0.2,
              patchiness=0.4, warp=0.3, tempo=0.1),
        Light(sun_intensity=1.7, sun_elevation_deg=62, sky_intensity=0.25, reflection=0.7, view_angle_deg=15,
              sky_color=(0.20, 0.45, 0.95), caustics=1.1, glints=0.6),
        Bottom(kind="pebbles", scale_cm=14.0, relief=0.8, brightness=0.9), 1.6),
    "moss_brook": (            # green shaded water over granite, fine light threads between leaf shadows
        Water(depth_m=0.14, visibility_m=1.1, tint=(0.10, 0.30, 0.08), ripple_cm=3.5, ripple_range=3.0,
              steepness=0.14, flow_ms=0.35, flow_dir_deg=20, standing=0.7, swell=0.7, micro=0.25,
              patchiness=0.8, warp=0.8, tempo=0.09),
        Light(sun_intensity=1.5, sky_intensity=0.22, reflection=1.2, canopy=0.7, clouds=0.1,
              view_angle_deg=38, sun_color=(0.95, 1.0, 0.75), sky_color=(0.45, 0.75, 0.55), caustics=1.2,
              env_scale=3.0, glints=0.7),
        Bottom(kind="granite", scale_cm=7.0, relief=0.5, brightness=0.9), 0.5),
}


def get(name: str) -> Tuple[Water, Light, Bottom, float]:
    """Copies of a preset's ``(Water, Light, Bottom, width_m)``."""
    if name not in PRESETS:
        raise KeyError(f"unknown water preset {name!r}; choose from {sorted(PRESETS)}")
    w, l, b, width = PRESETS[name]
    return replace(w), replace(l), replace(b), float(width)


@dataclass
class WaterResult:
    out: str
    duration_s: float
    fps: float
    resolution: Tuple[int, int]
    seed: int
    render_s: float
    notes: list = field(default_factory=list)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _series(v, t: np.ndarray) -> np.ndarray:
    if callable(v):
        return np.asarray(v(t), dtype=np.float64) * np.ones_like(t)
    return np.full(t.shape, float(v), dtype=np.float64)


def _fbm(shape, beta: float, rng, k_lo: float = 1.0) -> np.ndarray:
    """Tiling 1/f^beta noise on ``shape``, scaled to 0..1."""
    h, w = shape
    ky = np.fft.fftfreq(h)[:, None] * max(h, w)
    kx = np.fft.rfftfreq(w)[None, :] * max(h, w)
    k = np.hypot(kx, ky)                                             # cycles per long side, same both ways
    amp = np.where(k >= k_lo, np.maximum(k, 1e-6) ** (-beta / 2.0), 0.0)
    f = np.fft.irfft2((rng.normal(size=amp.shape) + 1j * rng.normal(size=amp.shape)) * amp, s=shape)
    lo, hi = np.percentile(f, [1, 99])
    return np.clip((f - lo) / (hi - lo + 1e-12), 0, 1)


def _palette(kind: str) -> np.ndarray:
    return {
        "pebbles": np.array([[0.30, 0.22, 0.15], [0.09, 0.09, 0.10], [0.42, 0.31, 0.18],
                             [0.16, 0.14, 0.17], [0.48, 0.25, 0.10], [0.05, 0.06, 0.07]]),
        "granite": np.array([[0.13, 0.12, 0.11], [0.02, 0.02, 0.025], [0.30, 0.27, 0.23],
                             [0.24, 0.12, 0.05], [0.07, 0.07, 0.09]]),
        "sand": np.array([[0.50, 0.33, 0.11], [0.36, 0.22, 0.07], [0.66, 0.47, 0.18], [0.16, 0.10, 0.04]]),
        "slate": np.array([[0.06, 0.06, 0.17], [0.13, 0.08, 0.15], [0.34, 0.16, 0.05],
                           [0.03, 0.035, 0.09], [0.50, 0.38, 0.14]]),
    }[kind]


def make_bottom(bottom: Bottom, shape, px_per_m: float, rng) -> Tuple[np.ndarray, np.ndarray]:
    """``(albedo HxWx3 in linear light, height HxW in 0..1)`` of the bed."""
    import cv2
    h, w = shape
    if bottom.image:
        img = cv2.imread(str(bottom.image), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"could not read the bottom image {bottom.image}")
        ih, iw = img.shape[:2]
        s = max(h / ih, w / iw)
        img = cv2.resize(img, (int(np.ceil(iw * s)), int(np.ceil(ih * s))), interpolation=cv2.INTER_AREA)
        y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
        rgb = (img[y0:y0 + h, x0:x0 + w, ::-1].astype(np.float32) / 255.0) ** 2.2
        height = cv2.GaussianBlur(rgb.mean(axis=2), (0, 0), max(1.0, 0.01 * px_per_m))
        height = (height - height.min()) / (np.ptp(height) + 1e-9)
        return rgb * bottom.brightness, height.astype(np.float32)
    if bottom.kind not in ("pebbles", "granite", "sand", "slate"):
        raise ValueError(f"unknown bottom kind {bottom.kind!r}")
    pal = _palette(bottom.kind)
    cell = max(bottom.scale_cm * 0.01 * px_per_m, 3.0)          # feature size in pixels
    fine = _fbm(shape, 0.6, rng, k_lo=min(h, w) / 6.0)
    mid = _fbm(shape, 2.0, rng, k_lo=max(1.0, min(h, w) / (cell * 2)))
    large = _fbm(shape, 3.0, rng)
    if bottom.kind == "pebbles":
        from scipy.spatial import cKDTree
        n = int(max(8, h * w / (cell * cell)))
        pts = rng.uniform(0, 1, (n, 2)) * [w, h]
        tiles = np.vstack([pts + [dx * w, dy * h] for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
        yy, xx = np.mgrid[0:h, 0:w]
        d, idx = cKDTree(tiles).query(np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5], k=2)
        ids = (idx[:, 0] % n).reshape(h, w)
        gap = np.clip((d[:, 1] - d[:, 0]) / (0.35 * cell), 0, 1).reshape(h, w)
        dome = np.clip(1 - (d[:, 0].reshape(h, w) / (0.75 * cell)) ** 2, 0, 1)
        col = pal[rng.integers(0, len(pal), n)] * rng.uniform(0.7, 1.2, (n, 1))
        rgb = col[ids] * (0.35 + 0.65 * gap[..., None]) * (0.88 + 0.24 * fine[..., None])
        height = dome * gap
    elif bottom.kind == "sand":
        rgb = (pal[0] * (1 - mid[..., None]) + pal[2] * mid[..., None]) * (0.9 + 0.2 * fine[..., None])
        dark = np.clip((large - 0.62) * 4, 0, 1)[..., None]
        rgb = rgb * (1 - 0.55 * dark) + pal[3] * 0.55 * dark
        height = 0.6 * large + 0.4 * mid
    else:                                                        # granite, slate
        a, b = pal[0], pal[1]
        rgb = a * (1 - large[..., None]) + b * large[..., None]
        for i, c in enumerate(pal[2:]):
            soft = 6.0 if bottom.kind == "granite" else 2.2
            m = np.clip((_fbm(shape, 3.0, rng, k_lo=1.0 + i) - 0.55) * soft, 0, 1)[..., None]
            rgb = rgb * (1 - m) + c * m
        speck = 0.65 + 0.7 * fine[..., None] if bottom.kind == "granite" else 0.9 + 0.2 * fine[..., None]
        rgb = rgb * speck
        height = 0.7 * large + 0.3 * mid
    height = (height - height.min()) / (np.ptp(height) + 1e-9)
    return (np.clip(rgb, 0, 1) * bottom.brightness).astype(np.float32), height.astype(np.float32)


# --------------------------------------------------------------------------------------
# renderer
# --------------------------------------------------------------------------------------
class WaterRenderer:
    """Frames of a shallow-water clip. ``frame(k)`` returns HxWx3 uint8 RGB.

    Frames are meant to be asked in order. Foam carries over from one frame
    to the next, so a frame asked out of order is preceded by a short warm-up.
    """

    def __init__(self, water: Water, light: Light, bottom: Bottom, resolution: Tuple[int, int],
                 fps: float, n_frames: int, width_m: float = 0.5, seed: int = 0, quality: str = "standard"):
        import cv2
        if quality not in QUALITY:
            raise ValueError(f"quality must be one of {sorted(QUALITY)}")
        self.water, self.light, self.bottom = water, light, bottom
        self.W, self.H = int(resolution[0]), int(resolution[1])
        ss = QUALITY[quality]
        self.w, self.h = int(round(self.W * ss)), int(round(self.H * ss))
        self.fps, self.n = float(fps), int(n_frames)
        rng = np.random.default_rng(seed)
        self.dx = width_m / self.w                                  # metres per pixel
        t = np.arange(self.n) / self.fps
        self.t = t
        self.S = {k: _series(getattr(water, k), t) for k in SCORABLE_WATER}
        self.L = {k: _series(getattr(light, k), t) for k in SCORABLE_LIGHT}
        fd = np.deg2rad(float(water.flow_dir_deg))
        self.flow_dir = np.array([np.cos(fd), np.sin(fd)])
        self.shift = np.cumsum(self.S["flow_ms"]) / self.fps       # metres travelled by the current
        self.clock = np.cumsum(self.S["tempo"]) / self.fps          # wave time, so a varying tempo stays smooth
        self.pattern_shift = float(water.drift) * self.shift

        # ---- three bands of waves on the half plane of rfft2
        ky = 2 * np.pi * np.fft.fftfreq(self.h, self.dx)[:, None]
        kx = 2 * np.pi * np.fft.rfftfreq(self.w, self.dx)[None, :]
        k = np.hypot(kx, ky)
        self.kx, self.ky = kx, ky
        kp = 2 * np.pi / (float(water.ripple_cm) * 0.01)
        ang = np.arctan2(ky, kx + 0 * ky) - fd
        along = np.arccos(np.clip(np.abs(np.cos(ang)), 0, 1))       # angle to the current, either way
        sp = np.deg2rad(float(water.spread_deg))

        def band(k0, log_sd, k_min, directional):
            a = np.exp(-0.5 * (np.log(np.maximum(k, 1e-9) / k0) / log_sd) ** 2) / np.maximum(k, 1e-9) ** 1.5
            a[k < k_min] = 0.0
            a[k > 0.45 * np.pi / self.dx] = 0.0                      # keep clear of the pixel grid
            if directional and sp < np.pi - 1e-6:
                a = a * np.exp(-0.5 * (along / max(sp / 2, 0.05)) ** 2)
            c = (rng.normal(size=k.shape) + 1j * rng.normal(size=k.shape)) * a
            slope = np.sqrt(np.mean(np.fft.irfft2(1j * kx * c, s=(self.h, self.w)) ** 2 +
                                    np.fft.irfft2(1j * ky * c, s=(self.h, self.w)) ** 2))
            return (c / slope) if slope > 0 else None                # unit RMS slope

        sig = np.log(max(float(water.ripple_range), 1.05)) / 2.0
        self.c_trav = band(kp, sig, 2 * np.pi / (0.6 * width_m), True)
        self.c_stand = band(kp, sig, 2 * np.pi / (0.6 * width_m), True)
        self.c_swell = band(kp / 5.0, 0.45, 2 * np.pi / (0.9 * width_m), False)
        self.c_micro = band(kp * 4.0, 0.35, 0.0, True)
        d0 = max(float(np.mean(self.S["depth_m"])), 1e-3)
        self.d0 = d0
        self.omega = np.sqrt((_G * k + _T * k ** 3) * np.tanh(k * d0))
        # waves finer than the ripples follow a gentler law, so fine trains glide where free
        # capillary waves of that size would flicker at tens of hertz
        w_p = float(np.sqrt((_G * kp + _T * kp ** 3) * np.tanh(kp * d0)))
        self.omega = np.where(k > kp, w_p * np.sqrt(k / kp), self.omega)
        self.sgn = rng.choice([-1.0, 1.0], size=k.shape)
        self.wob_f = rng.uniform(0.05, 0.3, size=k.shape)            # slow wobble of the standing part
        self.wob_p = rng.uniform(0, 2 * np.pi, size=k.shape)
        self.kdotu = kx * self.flow_dir[0] + ky * self.flow_dir[1]

        # ---- bed, bank, depth map
        self.albedo, self.bed = make_bottom(bottom, (self.h, self.w), 1.0 / self.dx, rng)
        self.albedo = cv2.GaussianBlur(self.albedo, (0, 0), 0.7)
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        self.xx, self.yy = xx.astype(np.float32), yy.astype(np.float32)
        self.rise = np.zeros((self.h, self.w), np.float32)
        if bottom.bank > 0:
            bd = np.deg2rad(float(bottom.bank_dir_deg))
            proj = ((xx / self.w - 0.5) * np.cos(bd) + (yy / self.h - 0.5) * np.sin(bd)) + 0.5
            edge = 1 - float(bottom.bank) + 0.22 * (_fbm((self.h, self.w), 3.2, rng) - 0.5)
            self.rise = np.clip((proj - edge) / 0.12, 0, 3).astype(np.float32)
            rock = _fbm((self.h, self.w), 2.2, rng)[..., None]
            crack = np.clip(1 - np.abs(_fbm((self.h, self.w), 2.8, rng, k_lo=3.0) - 0.5) * 14, 0, 1)[..., None]
            rock_rgb = (np.array([0.07, 0.055, 0.035]) * (1 - rock) + np.array([0.20, 0.15, 0.08]) * rock)
            rock_rgb = rock_rgb * (1 - 0.7 * crack) * (0.8 + 0.4 * _fbm((self.h, self.w), 1.0, rng)[..., None])
            m = np.clip(self.rise / 0.6, 0, 1)[..., None]
            self.albedo = (self.albedo * (1 - m) + rock_rgb * m).astype(np.float32)

        # ---- fields that shape the surface in space
        cell = max(bottom.scale_cm * 0.01 / self.dx, 4.0)
        k_cell = max(1.0, min(self.h, self.w) / (cell * 3.0))
        self.env_a = _fbm((self.h, self.w), 3.0, rng, k_lo=1.0).astype(np.float32)      # calm and rough zones
        self.env_b = _fbm((self.h, self.w), 3.0, rng, k_lo=2.0).astype(np.float32)      # where capillary trains run
        def smooth_field():
            f = _fbm((self.h, self.w), 4.0, rng, k_lo=1.0) - 0.5      # tiling, dominated by the longest scales
            f = cv2.GaussianBlur(f.astype(np.float32), (0, 0), 0.5 * cell)
            return f / (float(np.std(f)) + 1e-9)
        wsc = float(water.warp) * 0.45 * cell
        self.warp_x = (wsc * smooth_field()).astype(np.float32)
        self.warp_y = (wsc * smooth_field()).astype(np.float32)
        self.canopy_tex = _fbm((512, 512), 3.4, rng, k_lo=1.0).astype(np.float32)
        self.cloud_tex = _fbm((512, 512), 3.0, rng, k_lo=1.0).astype(np.float32)
        lace = np.abs(_fbm((self.h, self.w), 1.6, rng, k_lo=min(self.h, self.w) / 30.0) - 0.5) * 2
        self.lace = cv2.GaussianBlur((1 - np.clip(lace * 2.2, 0, 1)).astype(np.float32), (0, 0), 0.8)
        self.foam_f = np.zeros((self.h, self.w), np.float32)
        self._foam_k = -1

        se, sa = np.deg2rad(light.sun_elevation_deg), np.deg2rad(light.sun_azimuth_deg)
        self.sun_dir = np.array([np.cos(se) * np.cos(sa), np.cos(se) * np.sin(sa), np.sin(se)])
        va = np.deg2rad(light.view_angle_deg)
        self.view = np.array([0.0, np.sin(va), np.cos(va)])          # from the surface to the camera
        self.sun_col = np.asarray(light.sun_color, np.float32)
        self.sky_col = np.asarray(light.sky_color, np.float32)
        self.tint = np.asarray(water.tint, np.float32)

    # -- surface ---------------------------------------------------------------------
    def _field(self, c):
        hx = np.fft.irfft2(1j * self.kx * c, s=(self.h, self.w)).astype(np.float32)
        hy = np.fft.irfft2(1j * self.ky * c, s=(self.h, self.w)).astype(np.float32)
        return hx, hy

    def _drift(self, tex, k, speed=1.0):
        import cv2
        px = speed * self.shift[k] / self.dx
        return cv2.remap(tex, self.xx - np.float32(px * self.flow_dir[0]),
                         self.yy - np.float32(px * self.flow_dir[1]), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_WRAP)

    def depth(self, k: int) -> np.ndarray:
        """Water depth in metres at frame ``k`` (negative where rock stands out of the water)."""
        d = float(self.S["depth_m"][k])
        relief = float(np.clip(self.bottom.relief, 0, 1.5))
        return (d * (1 - relief * (self.bed - 0.5) * 1.6) - self.rise * 2.5 * self.d0).astype(np.float32)

    def slopes(self, k: int, depth: Optional[np.ndarray] = None):
        """Surface slopes ``(hx, hy)`` at frame ``k``."""
        import cv2
        t = self.t[k]
        W = self.S
        st = float(np.clip(W["standing"][k], 0, 1))
        phase = np.exp(-1j * (self.sgn * self.omega * self.clock[k] + self.kdotu * self.pattern_shift[k]))
        stand = np.exp(1j * 0.7 * np.sin(2 * np.pi * self.wob_f * t + self.wob_p))
        steep = float(W["steepness"][k])
        hx = np.zeros((self.h, self.w), np.float32)
        hy = np.zeros((self.h, self.w), np.float32)
        if self.c_trav is not None:
            rx, ry = self._field(np.sqrt(1 - st) * self.c_trav * phase + np.sqrt(st) * self.c_stand * stand)
            if self.water.warp > 0:                                  # the pattern bends around the stones
                mx, my = self.xx + self.warp_x, self.yy + self.warp_y
                rx = cv2.remap(rx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
                ry = cv2.remap(ry, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            pt = float(np.clip(W["patchiness"][k], 0, 1))
            env = 1 - pt + pt * 2.0 * self._drift(self.env_a, k, 0.35)
            hx += steep * env * rx
            hy += steep * env * ry
        sw = float(W["swell"][k])
        if self.c_swell is not None and sw > 0:
            sx, sy = self._field(self.c_swell * (0.6 * phase + 0.8 * stand))
            hx += steep * sw * sx
            hy += steep * sw * sy
        mi = float(W["micro"][k])
        if self.c_micro is not None and mi > 0:
            ux, uy = self._field(self.c_micro * phase)
            envm = np.clip((self._drift(self.env_b, k, 0.6) - 0.45) * 4, 0, 1) * 1.8
            hx += steep * mi * envm * ux
            hy += steep * mi * envm * uy
        if depth is not None:                                        # ripples die out toward the shore
            damp = np.clip(depth / (0.35 * self.d0), 0.0, 1.0)
            hx *= damp
            hy *= damp
        return hx, hy

    def _caustics(self, hx, hy, depth):
        """Sunlight on the bed, by sending four rays per surface point (mean 1)."""
        import cv2
        a = np.maximum(depth, 0) * (1 - 1 / _N) / self.dx           # ray displacement in pixels per unit slope
        acc = np.zeros(self.h * self.w, np.float64)
        for ox, oy in ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)):
            px = (self.xx + ox - a * hx) % self.w
            py = (self.yy + oy - a * hy) % self.h
            x0, y0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
            fx, fy = px - x0, py - y0
            for dy, dx_, wgt in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)),
                                 (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
                idx = ((y0 + dy) % self.h) * self.w + (x0 + dx_) % self.w
                acc += np.bincount(idx.ravel(), weights=wgt.ravel(), minlength=acc.size)
        c = (acc.reshape(self.h, self.w) / 4.0).astype(np.float32)
        sd = 0.9 + 0.0045 * float(np.mean(np.maximum(depth, 0))) / self.dx
        return cv2.GaussianBlur(c, (0, 0), sd)

    def _foam(self, k: int, steep_map):
        """Foam born on steep water, carried by the current and fading (kept between frames)."""
        import cv2
        fo = float(self.S["foam"][k])
        step = float(self.S["flow_ms"][k]) / self.fps / self.dx
        f = cv2.remap(self.foam_f, self.xx - np.float32(step * self.flow_dir[0]),
                      self.yy - np.float32(step * self.flow_dir[1]), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_WRAP)
        f *= float(np.exp(-1.0 / (self.fps * 0.45)))                 # fades in about half a second
        sm = cv2.GaussianBlur(steep_map, (0, 0), 0.015 / self.dx)
        thr = float(np.percentile(sm, 100 - 5 * min(fo, 1.5)))
        src = np.clip((sm - thr) / (0.25 * thr + 1e-6), 0, 1) * min(fo, 1.5)
        self.foam_f = np.maximum(f, src).astype(np.float32)
        self._foam_k = k
        return self.foam_f

    # -- frame -----------------------------------------------------------------------
    def frame(self, k: int) -> np.ndarray:
        import cv2
        W, L = self.S, self.L
        if float(np.max(W["foam"])) > 0 and k != self._foam_k + 1:   # asked out of order: warm the foam up
            self.foam_f[:] = 0
            for j in range(max(0, k - 40), k):
                dj = self.depth(j)
                jx, jy = self.slopes(j, dj)
                self._foam(j, np.sqrt(jx * jx + jy * jy))
        depth = self.depth(k)
        hx, hy = self.slopes(k, depth)
        wet = np.clip(depth / 0.004, 0, 1)                           # 1 under water, 0 on dry rock
        dpos = np.maximum(depth, 0.0)

        # light on the bed
        caus = self._caustics(hx, hy, depth)
        caus = np.clip(1 + float(L["caustics"][k]) * (caus - 1), 0, None)
        sun = float(L["sun_intensity"][k]) * float(self.sun_dir[2])
        sky = float(L["sky_intensity"][k])

        # the bed seen through the surface
        a = dpos * (1 - 1 / _N) / self.dx
        mx, my = self.xx + a * hx, self.yy + a * hy
        alb = cv2.remap(self.albedo, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        cau = cv2.remap(caus, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        dep = cv2.remap(dpos, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        light_bed = sky * self.sky_col * 0.45 + sun * self.sun_col * cau[..., None] ** 1.25
        path = 2.2 * dep[..., None] / max(float(W["visibility_m"][k]), 1e-3)
        absorb = np.exp(-path * np.array([1.6, 0.75, 0.55], np.float32))
        glow = 0.55 + 0.45 * cv2.GaussianBlur(cau, (0, 0), 0.02 / self.dx)[..., None]   # the veil catches the light
        veil = self.tint * (1 - np.exp(-path)) * (0.6 * sky + 0.7 * sun * glow)
        below = alb * light_bed * absorb + veil

        # the mirrored sky, trees and clouds
        inv = 1.0 / np.sqrt(hx * hx + hy * hy + 1.0)
        nx, ny, nz = -hx * inv, -hy * inv, inv
        v = self.view
        ndv = np.clip(nx * v[0] + ny * v[1] + nz * v[2], 0.0, 1.0)
        fres = 0.02 + 0.98 * (1 - ndv) ** 5
        rx, ry, rz = 2 * ndv * nx - v[0], 2 * ndv * ny - v[1], 2 * ndv * nz - v[2]
        up = np.clip(rz, 0, 1)[..., None]
        env = (self.sky_col * (0.35 + 0.65 * up) + 0.25 * (1 - up) ** 3) * sky * 3.0
        g = float(self.light.env_scale)
        u = ((hx * g + 0.5) * 511).astype(np.float32)
        w_ = ((hy * g + 0.5) * 511).astype(np.float32)
        cl = float(L["clouds"][k])
        if cl > 0:
            cn = cv2.remap(self.cloud_tex, w_, u, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            env = env + np.clip((cn - 0.55) * 5, 0, 1)[..., None] * cl * sky * 2.5
        can = float(np.clip(L["canopy"][k], 0, 1))
        if can > 0:
            ln = cv2.remap(self.canopy_tex, u, w_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            leaf = np.clip((can - ln) * 12 + 0.5, 0, 1)[..., None]
            env = env * (1 - leaf) + np.array([0.012, 0.02, 0.01], np.float32) * leaf
        sd = self.sun_dir
        rs = np.clip(rx * sd[0] + ry * sd[1] + rz * sd[2], 0, 1)
        spec = (rs ** 500 * 40.0 + rs ** 60 * 0.5) * float(L["sun_intensity"][k]) * float(L["glints"][k])
        refl = float(L["reflection"][k])
        F = np.clip(fres * refl, 0, 1)[..., None]
        img = (1 - F) * below + F * env + spec[..., None] * self.sun_col

        # foam
        if float(np.max(W["foam"])) > 0:
            f = self._foam(k, np.sqrt(hx * hx + hy * hy))
            lace = self._drift(self.lace, k, 1.0)
            m = np.clip(f * 1.3 - 0.15, 0, 1) * np.clip(0.15 + 1.2 * lace, 0, 1)
            m = np.clip(m + 0.6 * np.clip(f - 0.75, 0, 1), 0, 1)[..., None]
            white = (0.55 * sky * self.sky_col + 0.75 * sun * self.sun_col) * (0.8 + 0.5 * lace[..., None])
            img = img * (1 - m) + white * m

        # dry and wet rock above the water line
        if self.bottom.bank > 0:
            damp = 0.45 + 0.55 * np.clip(-depth / 0.01, 0, 1)        # darker where the rock is still wet
            dry = self.albedo * (sky * self.sky_col * 0.6 + sun * self.sun_col * 0.9) * damp[..., None]
            img = img * wet[..., None] + dry * (1 - wet[..., None])

        img = img * (1.15 * float(L["exposure"][k]))
        img = img / (1 + 0.35 * np.maximum(img - 0.8, 0))            # shoulder for the highlights only
        img = np.clip(img, 0, 1) ** (1 / 2.2)
        img = np.clip(0.5 + 1.18 * (img - 0.5) - 0.03, 0, 1)         # contrast
        if (self.w, self.h) != (self.W, self.H):
            img = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA)
        return (img * 255 + 0.5).astype(np.uint8)


def _bind_score(score, water: Water, light: Light):
    wk, lk = {}, {}
    for tr in score.tracks:
        head, _, name = tr.target.partition(".")
        if head == "image":
            continue
        if head == "water" and name in SCORABLE_WATER:
            wk[name] = tr
        elif head == "light" and name in SCORABLE_LIGHT:
            lk[name] = tr
        else:
            raise ValueError(f"unknown water target {tr.target!r} (water.<field> of {SCORABLE_WATER}, "
                             f"light.<field> of {SCORABLE_LIGHT}, image.<op>)")
    return replace(water, **wk), replace(light, **lk)


def synthesise(out, duration_s: float = 10.0, fps: float = 30.0, resolution: Tuple[int, int] = (640, 360),
               preset: str = "pebble_pool", water: Optional[Water] = None, light: Optional[Light] = None,
               bottom: Optional[Bottom] = None, width_m: Optional[float] = None, seed: int = 0,
               score=None, regions: Optional[dict] = None, codec: str = "h264", crf: Optional[int] = None,
               quality: str = "standard", progress: bool = False) -> WaterResult:
    """Render a shallow-water clip to ``out``.

    ``water``, ``light``, ``bottom`` and ``width_m`` (width of the frame in
    metres) default to the preset's. ``quality`` is ``"draft"``,
    ``"standard"`` or ``"fine"`` (supersampling of 1, 1.5 or 2). With
    ``score``, tracks bind to ``water.<field>`` and ``light.<field>``, image
    tracks act on each frame, and a ``.score.json`` sidecar is written.
    """
    from ..video_io import VideoWriter
    pw, pl, pb, pwidth = get(preset)
    water = water if water is not None else pw
    light = light if light is not None else pl
    bottom = bottom if bottom is not None else pb
    width_m = float(width_m) if width_m is not None else pwidth
    notes: list = []
    post = None
    static_water, static_light = water, light
    if score is not None:
        water, light = _bind_score(score, water, light)
        from ..channels import FrameModulator
        mod = FrameModulator(score, regions)
        if mod:
            post = mod.apply
        notes.extend(score.check(fps))
    n = int(round(duration_s * fps))
    t0 = _time.perf_counter()
    r = WaterRenderer(water, light, bottom, resolution, fps, n, width_m=width_m, seed=seed, quality=quality)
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
        write_sidecar(out, score, generator="HNA.generation.water", preset=preset, duration_s=duration_s,
                      fps=fps, resolution=list(resolution), water=static_water, light=static_light,
                      bottom=bottom, width_m=width_m, seed=seed, codec=codec, quality=quality)
    return WaterResult(str(out), float(duration_s), float(fps), tuple(resolution), int(seed),
                       _time.perf_counter() - t0, notes)
