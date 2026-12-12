"""
Rain: rings on a pond, falling streaks, and drops on a window pane.

Three views share one description of the rain (``Rain``). It gives the number
of drops per square metre and second (``rate``), their size (``drop_mm``),
their fall speed and the slant the wind gives them.

- **Pond** (``View.kind = "pond"``). Water seen at a low angle toward a far
  bank, or from above. Every drop starts a short oscillation of the surface
  at its place, and the surface carries it outward as rings (the wave
  equation on a grid, with damping). The water mirrors the sky and the trees
  of the far bank, displaced by the local slope, so a ring shows as bent
  bands of light and dark. From above, the bed of leaves shows through.
  Streaks fall in front and a small splash marks each impact. A ring is at
  least six grid cells long, and the grid follows the frame size, so a small
  frame shows longer and slower rings than a large one.
- **Streaks** (``View.kind = "streaks"``). Rain at four depths against a dark
  blurred background, each streak as long as the drop falls during the
  exposure.
- **Pane** (``View.kind = "pane"``). A window with a blurred garden behind.
  Drops land and stay as small lenses, each showing the scene upside down.
  Large drops run down, clear a path and leave beads.

The looks are presets (``PRESETS``): pond, puddle, downpour, dark streaks and
window pane.

    from HNA.generation import rain
    rain.synthesise("pond.mp4", duration_s=20, preset="pond")

    from HNA.generation import Score, Sine
    score = Score(60, 30).add("rain.rate", Sine(0.05), base=20, depth=15, lo=0)
    rain.synthesise("shower.mp4", duration_s=60, preset="pond", score=score)

Score targets are ``rain.<field>``, ``pond.<field>`` and ``sky.<field>`` for
the fields in ``SCORABLE_RAIN``, ``SCORABLE_POND`` and ``SCORABLE_SKY``, and
``image.<op>`` for the frame.

Drops fall at random times and places drawn from the seed and the frame
number, so a clip has the same drops on every render and their arrivals
follow a Poisson process. The
pond and the pane carry state from frame to frame, so frames are made in
order. A frame asked out of order is reached by replaying the frames before
it.
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

__all__ = ["Rain", "Pond", "Sky", "View", "RainResult", "PRESETS", "get", "synthesise", "render_frames",
           "RainRenderer", "SCORABLE_RAIN", "SCORABLE_POND", "SCORABLE_SKY"]

RGB = Tuple[float, float, float]


@dataclass
class Rain:
    rate: float = 12.0               # drops per square metre and second
    drop_mm: float = 3.0             # drop diameter, sets the ring height and the streak width
    fall_ms: float = 7.5             # fall speed
    slant_deg: float = 4.0           # lean of the fall from the vertical, positive to the right
    gustiness: float = 0.4           # slow swelling of the rate and swinging of the slant
    streaks: float = 1.0             # brightness of the streaks in the air
    splash: float = 1.0              # brightness of the splash where a drop lands


@dataclass
class Pond:
    ring_speed_ms: float = 0.30      # speed of the rings
    ring_cm: float = 3.5             # wavelength of the rings
    calm_s: float = 2.2              # time in which a ring fades
    ripple: float = 1.0              # how strongly a slope bends the mirrored scene
    reflection: float = 1.0          # brightness of the mirrored sky
    depth_color: RGB = (0.03, 0.06, 0.05)    # colour of the water where it mirrors nothing (linear light)
    clarity: float = 0.0             # 0 dark water, 1 the bed shows through (from above)
    bank_m: float = 9.0              # distance of the far bank (low view)


@dataclass
class Sky:
    intensity: float = 1.0           # light of the sky
    color: RGB = (0.62, 0.66, 0.72)  # colour of the overcast (linear light)
    clouds: float = 0.5              # contrast of light and dark cloud
    mist: float = 0.3                # veil over the far bank and the far rain
    trees: float = 1.0               # height of the trees on the far bank, or density of branches overhead


@dataclass
class View:
    kind: str = "pond"               # pond | streaks | pane
    camera_m: float = 1.1            # height of the camera above the water (pond)
    pitch_deg: float = -24.0         # tilt of the camera, negative looks down (pond)
    fov_deg: float = 54.0            # horizontal field of view (pond, streaks)
    width_m: float = 0.45            # width of the pane (pane)


SCORABLE_RAIN = ("rate", "drop_mm", "fall_ms", "slant_deg", "gustiness", "streaks", "splash")
SCORABLE_POND = ("ripple", "reflection")
SCORABLE_SKY = ("intensity", "mist")


PRESETS: Dict[str, Tuple[Rain, Pond, Sky, View]] = {
    "pond": (                  # steady rain on a pond, rings in the mirrored trees of the far bank
        Rain(rate=3.5, drop_mm=3.5, slant_deg=4.0, streaks=0.6),
        Pond(bank_m=24.0, ripple=1.4),
        Sky(intensity=1.0, clouds=0.6, mist=0.35),
        View(kind="pond", camera_m=1.3, pitch_deg=-12.0)),
    "puddle": (                # a shallow pool from above, rings over fallen leaves, branches mirrored
        Rain(rate=26.0, drop_mm=2.6, slant_deg=2.0, streaks=0.0, splash=0.8),
        Pond(ring_speed_ms=0.24, ring_cm=2.6, calm_s=1.8, clarity=0.6, reflection=0.9, ripple=0.8),
        Sky(intensity=1.0, clouds=0.6, trees=1.0),
        View(kind="pond", camera_m=1.0, pitch_deg=-78.0, fov_deg=50.0)),
    "downpour": (              # heavy rain, the surface crowded with rings and splashes, dense streaks
        Rain(rate=70.0, drop_mm=4.0, fall_ms=9.0, slant_deg=11.0, gustiness=0.6, streaks=0.8, splash=1.2),
        Pond(calm_s=1.3, ripple=0.8, reflection=0.85, bank_m=16.0),
        Sky(intensity=0.72, color=(0.50, 0.54, 0.60), clouds=0.4, mist=0.75),
        View(kind="pond", camera_m=1.2, pitch_deg=-17.0)),
    "dark_streaks": (          # backlit streaks at four depths against dark blurred woods
        Rain(rate=45.0, drop_mm=3.0, fall_ms=8.0, slant_deg=9.0, gustiness=0.6, streaks=1.0),
        Pond(),
        Sky(intensity=1.0, color=(0.55, 0.62, 0.72), mist=0.4),
        View(kind="streaks", fov_deg=40.0)),
    "window_pane": (           # drops on glass in front of a blurred garden, some run down
        Rain(rate=380.0, drop_mm=3.5, slant_deg=3.0, gustiness=0.5),
        Pond(),
        Sky(intensity=1.0, color=(0.60, 0.64, 0.70)),
        View(kind="pane", width_m=0.42)),
}


def get(name: str) -> Tuple[Rain, Pond, Sky, View]:
    """Copies of a preset's ``(Rain, Pond, Sky, View)``."""
    if name not in PRESETS:
        raise KeyError(f"unknown rain preset {name!r}; choose from {sorted(PRESETS)}")
    return tuple(replace(x) for x in PRESETS[name])


@dataclass
class RainResult:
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


def _slow_noise(rng, n: int, fps: float, tau_s: float) -> np.ndarray:
    """Smooth random series of unit variance that changes over about ``tau_s`` seconds.

    White noise passes two low-pass stages of half the time constant each, so
    the spectrum is flat at low frequencies and falls as ``f ** -4`` above
    ``1 / (pi * tau_s)``, without a sharp edge.
    """
    a = float(np.exp(-2.0 / max(tau_s * fps, 1e-6)))
    warm = int(8 * tau_s * fps)
    w = rng.normal(size=n + warm)
    out = np.empty(n + warm)
    p = q = 0.0
    for i in range(n + warm):
        p = a * p + (1 - a) * w[i]
        q = a * q + (1 - a) * p
        out[i] = q
    sd = np.sqrt((1 - a) ** 4 * (1 + a * a) / (1 - a * a) ** 3)
    return out[warm:] / sd


def _fbm(shape, beta: float, rng, k_lo: float = 1.0, stretch: float = 1.0) -> np.ndarray:
    """Still 1/f^beta noise on ``shape``, zero mean and unit variance. ``stretch`` widens the shapes."""
    h, w = shape
    ky = np.fft.fftfreq(h)[:, None] * max(h, w)
    kx = np.fft.rfftfreq(w)[None, :] * max(h, w) * stretch
    k = np.hypot(kx, ky)
    amp = np.where(k >= k_lo, np.maximum(k, 1e-6) ** (-beta / 2.0), 0.0)
    f = np.fft.irfft2((rng.normal(size=amp.shape) + 1j * rng.normal(size=amp.shape)) * amp, s=shape)
    return ((f - f.mean()) / (f.std() + 1e-12)).astype(np.float32)


_SH = 4          # fractional bits of the drawn coordinates (1/16 pixel)


# --------------------------------------------------------------------------------------
# renderer
# --------------------------------------------------------------------------------------
class RainRenderer:
    """Frames of a rain clip. ``frame(k)`` returns HxWx3 uint8 RGB.

    The pond and the pane keep their state between frames. Frames asked in
    order cost one step each, and a frame asked out of order is reached by
    a replay.
    """

    def __init__(self, rain: Rain, pond: Pond, sky: Sky, view: View, resolution: Tuple[int, int],
                 fps: float, n_frames: int, seed: int = 0):
        if view.kind not in ("pond", "streaks", "pane"):
            raise ValueError(f"View.kind must be 'pond', 'streaks' or 'pane', got {view.kind!r}")
        self.rain, self.pond, self.sky, self.view = rain, pond, sky, view
        self.W, self.H = int(resolution[0]), int(resolution[1])
        self.fps, self.n = float(fps), int(n_frames)
        t = np.arange(self.n) / self.fps
        self.t = t
        self.R = {k: _series(getattr(rain, k), t) for k in SCORABLE_RAIN}
        self.P = {k: _series(getattr(pond, k), t) for k in SCORABLE_POND}
        self.S = {k: _series(getattr(sky, k), t) for k in SCORABLE_SKY}
        self.seed = int(seed)
        rng = np.random.default_rng([self.seed, 0])
        # the rain swells and the wind swings, slowly and without a cycle
        g1 = _slow_noise(rng, self.n, self.fps, 3.0)
        g2 = _slow_noise(rng, self.n, self.fps, 2.0)
        self.rate = np.maximum(self.R["rate"], 0.0) * np.exp(0.6 * self.R["gustiness"] * g1)
        self.slant = np.deg2rad(self.R["slant_deg"] + 7.0 * self.R["gustiness"] * g2)
        self.fall = np.cumsum(np.maximum(self.R["fall_ms"], 0.1)) / self.fps      # metres fallen
        self.skycol = np.asarray(sky.color, np.float32)
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.xx, self.yy = xx, yy
        self._birth_cache: Dict[Tuple[int, int], tuple] = {}
        if view.kind == "pond":
            self._init_pond(rng)
        elif view.kind == "streaks":
            self._init_streaks(rng)
        else:
            self._init_pane(rng)

    # ==================================================================================
    # streaks in the air (pond and streaks views)
    # ==================================================================================
    def _streak_layers(self, f: float, depths, gain: float):
        """Fixed numbers for each depth layer of falling drops."""
        layers = []
        for j, (z, dz) in enumerate(depths):
            s = f / z                                                    # pixels per metre at this depth
            span_y = self.H / s + 1.5                                    # metres a drop falls through the layer
            width = self.W / s + 2.0 * span_y * 0.5                      # wide enough for a slanted fall
            vol = width * span_y * dz
            layers.append(dict(z=z, s=s, span=span_y, width=width, vol=vol, id=j, gain=gain))
        return layers

    def _births(self, L, j: int):
        """The drops that enter layer ``L`` during frame ``j`` (``j`` below 0 lies before the clip).

        Their number is a Poisson draw from the seed, the layer and the frame
        number, so drops arrive without any cycle. Returns ``(column 0..1,
        relative speed, moment within the frame 0..1, relative brightness)``.
        """
        key = (L["id"], j)
        cache = self._birth_cache
        if key not in cache:
            if len(cache) > 800:
                cache.clear()
            jj = min(max(j, 0), self.n - 1)
            vfall = max(float(self.R["fall_ms"][jj]), 0.1)
            dens = min(float(self.rate[jj]) / vfall * L["vol"] * L["gain"], 2500.0)   # drops in the layer at one time
            rng = np.random.default_rng([self.seed, 11, L["id"], j + 1_000_000])
            n = int(rng.poisson(dens * vfall / (L["span"] * self.fps)))
            cache[key] = (rng.random(n), 0.85 + 0.3 * rng.random(n), rng.random(n), 0.6 + 0.8 * rng.random(n))
        return cache[key]

    def _fall_at(self, j):
        """Metres fallen at the (fractional, possibly negative) frame index ``j``."""
        j = np.asarray(j, np.float64)
        v0 = max(float(self.R["fall_ms"][0]), 0.1) / self.fps
        inside = np.interp(np.clip(j, 0, self.n - 1), np.arange(self.n), self.fall)
        return np.where(j < 0, self.fall[0] + j * v0, inside)

    def _draw_streaks(self, over: np.ndarray, k: int, layers, exposure_s: float = 1 / 55.0):
        """Draw the drops in the air at frame ``k`` into the uint8 image ``over`` (brightness 0..255)."""
        import cv2
        vfall = max(float(self.R["fall_ms"][k]), 0.1)
        bright = float(self.R["streaks"][k])
        if bright <= 0:
            return
        tan_s = float(np.tan(self.slant[k]))
        dmm = float(self.R["drop_mm"][k])
        mist = float(np.clip(self.S["mist"][k], 0, 1))
        sc = float(1 << _SH)
        for L in layers:
            # every drop born in the last frames that is still inside the layer
            back = int(min(np.ceil(L["span"] / (0.85 * vfall) * self.fps) + 1, 150))
            cols, speeds, ys, brs = [], [], [], []
            for j in range(k - back, k + 1):
                x01, sp, sub, br = self._births(L, j)
                if x01.size == 0:
                    continue
                y_m = sp * (self.fall[k] - self._fall_at(j - sub)) - 0.75      # metres below the top of the frame
                ok = (y_m > -0.75) & (y_m < L["span"] - 0.75)
                cols.append(x01[ok]); speeds.append(sp[ok]); ys.append(y_m[ok]); brs.append(br[ok])
            if not cols:
                continue
            x01, speed, y_m, br = (np.concatenate(v) for v in (cols, speeds, ys, brs))
            y1 = y_m * L["s"]
            x1 = 0.5 * self.W + (x01 - 0.5) * L["width"] * L["s"] + tan_s * (y1 - 0.5 * self.H)
            ln = speed * vfall * exposure_s * L["s"]
            y0, x0 = y1 - ln, x1 - tan_s * ln
            keep = (y1 > 0) & (y0 < self.H) & (np.maximum(x0, x1) > 0) & (np.minimum(x0, x1) < self.W)
            if not np.any(keep):
                continue
            wpx = dmm * 1e-3 * L["s"]                                    # width of a drop on the screen
            val = bright * (45.0 + 110.0 * min(wpx, 1.2)) * (1 - 0.7 * mist * min(L["z"] / 14.0, 1.0))
            val *= min(1.0, (14.0 / max(float(np.mean(ln)), 1.0)) ** 0.5)      # a long streak spreads its light
            val *= getattr(self, "streak_gain", 1.0)
            vals = np.clip(val * br, 0, 255)[keep].astype(int).tolist()
            th = int(np.clip(round(wpx * 0.8), 1, 3))
            P0 = np.round(np.stack([x0, y0], 1)[keep] * sc).astype(int).tolist()
            P1 = np.round(np.stack([x1, y1], 1)[keep] * sc).astype(int).tolist()
            for a, b, v in zip(P0, P1, vals):
                cv2.line(over, a, b, v, th, cv2.LINE_AA, shift=_SH)

    # ==================================================================================
    # pond
    # ==================================================================================
    def _init_pond(self, rng):
        import cv2
        W, H, v, pd = self.W, self.H, self.view, self.pond
        f = float(0.5 * W / np.tan(np.deg2rad(v.fov_deg) / 2))
        self.f = f
        p = np.deg2rad(v.pitch_deg)
        fwd = np.array([0.0, np.cos(p), np.sin(p)])
        up = np.array([0.0, -np.sin(p), np.cos(p)])
        cam = float(v.camera_m)
        cx, cy = 0.5 * (W - 1), 0.5 * (H - 1)
        xs, ys = (self.xx - cx) / f, (cy - self.yy) / f
        dz = fwd[2] + ys * up[2]
        dy = fwd[1] + ys * up[1]
        far = float(pd.bank_m)
        tt = np.where(dz < -1e-4, cam / np.maximum(-dz, 1e-4), 1e6)
        X, Y = tt * xs, tt * dy
        water = (dz < -1e-4) & (Y < far)
        self.water = water
        self.y_h = float(cy + f * np.tan(p))                             # row of the horizon
        rows_w = np.flatnonzero(water[:, W // 2])
        self.y_w = int(rows_w.min()) if rows_w.size else H               # first row of water
        Xw, Yw = X[water], Y[water]
        rr = np.hypot(Xw, Yw)
        self.polar = bool(rr.min() > 0.35 * cam and v.pitch_deg > -60.0)
        if self.polar:
            # a grid in the logarithm of the distance and the bearing, whose cells grow with distance as the
            # pixels do, and the wave equation keeps its form with a speed that falls as 1 / distance
            d = float(np.clip(2.0 / f, 0.0016, 0.02))
            r0, r1 = float(rr.min()) * 0.9, float(rr.max()) * 1.08
            ph = float(np.abs(np.arctan2(Xw, Yw)).max()) * 1.06 + 4 * d
            self.g_shape = (int(np.ceil(np.log(r1 / r0) / d)) + 1, int(np.ceil(2 * ph / d)) + 1)
            r_cell = r0 * np.exp(d * np.arange(self.g_shape[0]))
            self.cell = (r_cell * d)[:, None] * np.ones((1, self.g_shape[1]))
            self.area = 0.5 * (r1 ** 2 - r0 ** 2) * 2 * ph
            self._geo = (r0, r1, ph, d)
            rho = np.log(np.maximum(np.hypot(X, Y), r0 * 0.5) / r0) / d
            col = (np.arctan2(X, np.maximum(Y, 1e-6)) + ph) / d
        else:
            d = float(np.median(tt[water]) / f) * 2.0
            x0, x1 = float(Xw.min()) - 12 * d, float(Xw.max()) + 12 * d
            y0, y1 = float(Yw.min()) - 12 * d, float(Yw.max()) + 12 * d
            self.g_shape = (int(np.ceil((y1 - y0) / d)) + 1, int(np.ceil((x1 - x0) / d)) + 1)
            self.cell = np.full(self.g_shape, d)
            self.area = (x1 - x0) * (y1 - y0)
            self._geo = (x0, x1, y0, y1, d)
            rho, col = (Y - y0) / d, (X - x0) / d
        self.map_c = np.clip(col, 0, self.g_shape[1] - 1).astype(np.float32)
        self.map_r = np.clip(rho, 0, self.g_shape[0] - 1).astype(np.float32)
        c = float(pd.ring_speed_ms)
        self.c2 = ((c / self.cell) ** 2).astype(np.float32)
        dt = 1.0 / self.fps
        self.sub = int(np.ceil(np.sqrt(float(self.c2.max())) * dt / 0.6))
        self.dts = dt / self.sub
        self.c2dt = (self.c2 * self.dts).astype(np.float32)
        gh, gw = self.g_shape
        edge = np.minimum.reduce([np.arange(gh)[:, None] * np.ones((1, gw)), (gh - 1 - np.arange(gh))[:, None] * np.ones((1, gw)),
                                  np.arange(gw)[None, :] * np.ones((gh, 1)), (gw - 1 - np.arange(gw))[None, :] * np.ones((gh, 1))])
        self.sponge = (1.0 - 0.06 * np.clip(1 - edge / 14.0, 0, 1) ** 2).astype(np.float32)   # the border absorbs
        self.u = np.zeros(self.g_shape, np.float32)
        self.vel = np.zeros(self.g_shape, np.float32)
        self.drops = np.zeros((0, 6))                                    # row, col, birth time, frequency, X, Y
        self._sim_k = -10 ** 9
        lam = max(float(pd.ring_cm) * 0.01, 1e-3)
        self.lam = lam

        # ---- pixels per metre on the screen, across and along the line of sight
        r_scr = np.hypot(X, Y)
        ppm_x = f / np.maximum(tt, 1e-3)
        dr = np.abs(np.gradient(r_scr, axis=0)) + 1e-6
        ppm_y = np.where(water, 1.0 / dr, 0.0)
        if not self.polar:
            ppm_y = ppm_x
        self.ppm_x = np.where(water, ppm_x, 0).astype(np.float32)
        self.ppm_y = np.minimum(ppm_y, ppm_x * 1.2).astype(np.float32)
        # rings finer than the pixels along the line of sight fade
        self.lod = np.clip(lam * self.ppm_y / 2.5 - 0.4, 0, 1).astype(np.float32)
        self.wmask = cv2.GaussianBlur(water.astype(np.float32), (0, 0), 0.6)
        sin_e = np.clip(-dz / np.sqrt(xs * xs + dy * dy + dz * dz), 0, 1)      # sine of the angle to the water
        self.mirror = (0.30 + 0.70 * (1 - sin_e) ** 2.5).astype(np.float32)    # the water mirrors more at a low angle
        self._proj = (fwd, up, cam, cx, cy, f)
        self._paint_scene(rng)
        self.layers = self._streak_layers(f, [(1.2, 0.8), (2.5, 1.5), (5.0, 3.0)], 1.0)

    def _paint_scene(self, rng):
        """What the water mirrors, and what stands above the waterline."""
        import cv2
        W, H, sk, pd = self.W, self.H, self.sky, self.pond
        pad = int(0.15 * W)
        self.pad = pad
        Wp = W + 2 * pad
        col = np.asarray(sk.color, np.float32)
        if self.polar:
            # the far bank and the sky, on a canvas whose last row is the waterline of the bank
            Hs = int(max(2 * H, 2 * (H - self.y_w) + 8))
            self.Hs = Hs
            v = (np.arange(Hs, dtype=np.float32) / (Hs - 1))[:, None]     # 0 at the top, 1 at the waterline
            cl = _fbm((Hs, Wp), 3.0, rng, k_lo=2.0, stretch=0.45)
            lum = (0.80 + 0.30 * (1 - v) ** 1.2) * (1 + 0.28 * sk.clouds * np.tanh(cl))
            scene = col[None, None, :] * lum[..., None]
            if sk.trees > 0:
                prof = _fbm((1, 2 * Wp), 2.2, rng, k_lo=3.0)[0, :Wp]
                fine = _fbm((1, 2 * Wp), 1.2, rng, k_lo=40.0)[0, :Wp]
                top = Hs - 1 - sk.trees * H * (0.20 + 0.07 * prof + 0.012 * fine)
                rows = np.arange(Hs, dtype=np.float32)[:, None]
                tm = np.clip(rows - top[None, :] + 0.5, 0, 1)
                tex = _fbm((Hs, Wp), 1.6, rng, k_lo=12.0)
                shade = 0.75 + 0.25 * np.tanh(tex) + 0.5 * np.clip((top[None, :] + 0.10 * H - rows) / (0.10 * H), 0, 1)
                tree = np.array([0.035, 0.065, 0.035], np.float32)[None, None, :] * shade[..., None]
                mist = float(np.clip(sk.mist, 0, 1))
                tree = tree * (1 - 0.55 * mist) + col[None, None, :] * (0.55 * mist * 0.8)
                scene = scene * (1 - tm[..., None]) + tree * tm[..., None]
                # a pale strip of reeds at the foot of the trees
                reed = np.clip((rows - (Hs - 1 - 0.035 * H * (1 + 0.5 * np.tanh(fine))[None, :])) / 2.0, 0, 1)
                rc = np.array([0.16, 0.17, 0.07], np.float32) * (1 - 0.4 * mist) + col * 0.4 * mist * 0.8
                scene = scene * (1 - reed[..., None]) + rc[None, None, :] * (0.9 + 0.12 * np.tanh(tex))[..., None] * reed[..., None]
            self.scene = np.ascontiguousarray(scene.astype(np.float32))
            # each water pixel mirrors the row as far above the waterline as it lies below
            self.env_y = (Hs - 1 - (self.yy - self.y_w)).astype(np.float32)
            self.env_x = self.xx + pad
            # the part of the scene that shows above the waterline
            self.above = None
            if self.y_w > 0:
                src_y = (Hs - 1 - (self.y_w - self.yy[:self.y_w])).astype(np.float32)
                self.above = cv2.remap(self.scene, self.env_x[:self.y_w], src_y, cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
            self.bed = None
        else:
            # from above the water mirrors the sky overhead, crossed by bare branches
            cl = _fbm((H + 2 * pad, Wp), 3.0, rng, k_lo=1.5)
            scene = col[None, None, :] * (1.0 + 0.30 * sk.clouds * np.tanh(cl))[..., None]
            if sk.trees > 0:
                can = np.zeros((H + 2 * pad, Wp), np.float32)
                n_br = int(14 * sk.trees)
                for _ in range(n_br):
                    x, y = rng.uniform(0, Wp), rng.uniform(0, H + 2 * pad)
                    ang = rng.uniform(0, 2 * np.pi)
                    th = rng.uniform(1.5, 7.0) * W / 640.0
                    pts = [(x, y)]
                    for _s in range(int(rng.integers(6, 14))):
                        ang += rng.normal(0, 0.28)
                        x, y = x + np.cos(ang) * 0.05 * W, y + np.sin(ang) * 0.05 * W
                        pts.append((x, y))
                        th *= 0.9
                        cv2.line(can, (int(pts[-2][0]), int(pts[-2][1])), (int(x), int(y)), 1.0,
                                 max(1, int(round(th))), cv2.LINE_AA)
                        if rng.random() < 0.35:                          # a twig
                            a2 = ang + rng.choice([-1, 1]) * rng.uniform(0.5, 1.1)
                            cv2.line(can, (int(x), int(y)), (int(x + np.cos(a2) * 0.06 * W), int(y + np.sin(a2) * 0.06 * W)),
                                     1.0, max(1, int(round(th * 0.5))), cv2.LINE_AA)
                can = cv2.GaussianBlur(can, (0, 0), 0.0045 * W)[..., None]
                scene = scene * (1 - 0.93 * can) + np.array([0.03, 0.028, 0.025], np.float32) * 0.93 * can
            self.scene = np.ascontiguousarray(scene.astype(np.float32))
            self.env_y = self.yy + pad
            self.env_x = self.xx + pad
            self.above = None
            # the bed is dark earth with fallen leaves
            big = _fbm((H + 2 * pad, Wp), 2.6, rng, k_lo=2.0)
            fine = _fbm((H + 2 * pad, Wp), 1.2, rng, k_lo=30.0)
            earth = np.array([0.060, 0.045, 0.030], np.float32)
            bed = earth[None, None, :] * (1.0 + 0.45 * np.tanh(big) + 0.25 * np.tanh(fine))[..., None]
            bed8 = np.zeros((H + 2 * pad, Wp, 3), np.float32)
            leaf_cols = [(0.30, 0.14, 0.03), (0.38, 0.24, 0.04), (0.20, 0.09, 0.03), (0.16, 0.17, 0.05), (0.42, 0.30, 0.08)]
            lm = np.zeros((H + 2 * pad, Wp), np.float32)
            for _ in range(int(70 * (W / 640.0) ** 0)):
                c = (int(rng.uniform(0, Wp)), int(rng.uniform(0, H + 2 * pad)))
                a = rng.uniform(0.018, 0.045) * W
                ax = (int(a), int(a * rng.uniform(0.35, 0.6)))
                ang = rng.uniform(0, 180)
                lc = np.array(leaf_cols[int(rng.integers(0, len(leaf_cols)))]) * rng.uniform(0.6, 1.1)
                cv2.ellipse(bed8, c, ax, ang, 0, 360, lc.tolist(), -1, cv2.LINE_AA)
                cv2.ellipse(lm, c, ax, ang, 0, 360, 1.0, -1, cv2.LINE_AA)
                rad = np.deg2rad(ang)
                e1 = (int(c[0] - np.cos(rad) * a), int(c[1] - np.sin(rad) * a))
                e2 = (int(c[0] + np.cos(rad) * a), int(c[1] + np.sin(rad) * a))
                cv2.line(bed8, e1, e2, (lc * 0.6).tolist(), 1, cv2.LINE_AA)
            bed = bed * (1 - lm[..., None]) + bed8 * (0.85 + 0.25 * np.tanh(fine))[..., None] * lm[..., None]
            self.bed = np.ascontiguousarray(cv2.GaussianBlur(bed.astype(np.float32), (0, 0), 0.9))

    def _new_drops(self, k: int):
        """Drops that land during frame ``k``, drawn from the seed and the frame number."""
        rng = np.random.default_rng([self.seed, 5, k] if k >= 0 else [self.seed, 6, -k])
        n = int(rng.poisson(max(float(self.rate[max(k, 0)]), 0.0) * self.area / self.fps))
        if n == 0:
            return np.zeros((0, 6))
        if self.polar:
            r0, r1, ph, d = self._geo
            r = np.sqrt(rng.uniform(r0 ** 2, r1 ** 2, n))
            a = rng.uniform(-ph, ph, n)
            row, col = np.log(r / r0) / d, (a + ph) / d
            X, Y = r * np.sin(a), r * np.cos(a)
        else:
            x0, x1, y0, y1, d = self._geo
            X, Y = rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)
            row, col = (Y - y0) / d, (X - x0) / d
        gh, gw = self.g_shape
        ok = (row > 3) & (row < gh - 4) & (col > 3) & (col < gw - 4)
        row, col, X, Y = row[ok], col[ok], X[ok], Y[ok]
        cell = self.cell[row.astype(int), col.astype(int)]
        c = float(self.pond.ring_speed_ms)
        # a ring is at least six cells long, so far rings are longer than near ones
        freq = c / np.maximum(self.lam * rng.uniform(0.8, 1.25, row.size), 6.0 * cell)
        t0 = (k + rng.uniform(0, 1, row.size)) / self.fps
        return np.stack([row, col, t0, freq, X, Y], 1)

    def _pond_step(self, k: int):
        """Advance the surface through frame ``k``."""
        import cv2
        self.drops = np.concatenate([self.drops, self._new_drops(k)])
        t = k / self.fps
        self.drops = self.drops[t - self.drops[:, 2] < 0.6]              # a drop drives the surface for 0.6 s
        dr = self.drops
        amp = (float(self.R["drop_mm"][max(k, 0)]) / 3.0) ** 1.5
        calm = float(np.exp(-self.dts / max(float(self.pond.calm_s), 0.05)))
        if dr.size:
            ri, ci = np.round(dr[:, 0]).astype(int), np.round(dr[:, 1]).astype(int)
            offs = [(-1, 0, 0.6), (1, 0, 0.6), (0, -1, 0.6), (0, 1, 0.6), (0, 0, 1.0)]
            w2 = (2 * np.pi * dr[:, 3]) ** 2
        for s in range(self.sub):
            ts = t + (s + 1) * self.dts
            lap = cv2.Laplacian(self.u, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT)
            self.vel += self.c2dt * lap
            if dr.size:
                age = ts - dr[:, 2]
                on = age > 0
                # the impact is a few cycles at the ring frequency that die away
                push = np.where(on, np.sin(2 * np.pi * dr[:, 3] * age) * np.exp(-age * dr[:, 3] / 1.6), 0.0)
                push = (push * w2 * amp * self.dts * 0.0030).astype(np.float32)
                for dy_, dx_, wgt in offs:
                    np.add.at(self.vel, (ri + dy_, ci + dx_), push * np.float32(wgt))
            self.vel *= np.float32(calm)
            self.u += np.float32(self.dts) * self.vel
            self.u *= self.sponge
        self._sim_k = k

    def _pond_to(self, k: int):
        """Bring the surface to frame ``k``. A clip starts on water that has been rained on for a while
        (frames before 0 use the rain of frame 0)."""
        if k == self._sim_k:
            return
        if k != self._sim_k + 1:
            warm = int(np.ceil(4.0 * max(float(self.pond.calm_s), 0.3) * self.fps))
            self.u[:] = 0
            self.vel[:] = 0
            self.drops = np.zeros((0, 6))
            for j in range(-warm, k):
                self._pond_step(j)
        self._pond_step(k)

    def _pond_frame(self, k: int) -> np.ndarray:
        import cv2
        f32 = np.float32
        self._pond_to(k)
        h = cv2.remap(self.u, self.map_c, self.map_r, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
        gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
        # slopes of the water across and along the line of sight
        sx = gx * self.ppm_x * self.lod
        sy = gy * self.ppm_y * self.lod
        bend = 1.1 * self.f * float(self.P["ripple"][k])
        lim = 0.09 * self.W
        dx = np.clip(sx * f32(bend), -lim, lim)
        dy = np.clip(sy * f32(bend), -lim, lim)
        refl = cv2.remap(self.scene, self.env_x + dx, self.env_y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        inten = float(self.S["intensity"][k])
        # a slope that faces the viewer mirrors the bright high sky, one that faces away the darker low sky
        tilt = sy if self.polar else (sx + sy) * f32(-0.7)
        shade = np.clip(1.0 + tilt * f32((7.0 if self.polar else 5.0) * float(self.P["ripple"][k])), 0.35, 1.9)
        m = self.mirror * shade * f32(float(self.P["reflection"][k]) * inten)
        if self.bed is not None and self.pond.clarity > 0:
            # the bed seen through the water, shifted a little by the slopes
            bed = cv2.remap(self.bed, self.env_x - dx * 0.12, self.env_y - dy * 0.12, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT)
            cl = float(np.clip(self.pond.clarity, 0, 1))
            under = bed * f32(cl * inten * 3.2) + np.asarray(self.pond.depth_color, np.float32) * f32((1 - cl) * inten)
            m3 = cv2.merge([m, m, m])
            img = cv2.multiply(refl, m3) + cv2.multiply(under, 1.0 - 0.8 * m3)
        else:
            m3 = cv2.merge([m, m, m])
            deep = np.asarray(self.pond.depth_color, np.float32) * f32(inten)
            img = cv2.multiply(refl, m3) + (1.0 - m3) * deep
        if not self.polar:
            img = cv2.multiply(img, cv2.merge([shade, shade, shade]))
        if self.above is not None:
            img[:self.y_w] = self.above * f32(inten)
            # the far water takes the mist of the bank
        mist = float(np.clip(self.S["mist"][k], 0, 1))
        over = np.zeros((self.H, self.W), np.uint8)
        self._draw_streaks(over, k, self.layers)
        self._draw_splashes(over, k)
        if mist > 0:
            rate_veil = min(float(self.rate[k]) / 150.0, 1.0)
            veil = f32(0.10 * mist + 0.22 * mist * rate_veil)
            img = img * (1 - veil) + self.skycol * f32(veil * inten * 0.9)
        img = cv2.sqrt(np.clip(img, 0, 1))                               # display gamma of 2
        out = cv2.convertScaleAbs(img, alpha=255.0)
        ov = cv2.GaussianBlur(over, (0, 0), 0.6)
        tint = np.sqrt(np.clip(self.skycol * (0.75 + 0.35 * inten), 0, 1))
        return cv2.add(out, cv2.merge([cv2.convertScaleAbs(ov, alpha=float(tc)) for tc in tint]))

    def _draw_splashes(self, over: np.ndarray, k: int):
        """A bright speck with a short jet where a drop has just landed."""
        import cv2
        sp = float(self.R["splash"][k])
        dr = self.drops
        if sp <= 0 or not dr.size:
            return
        t = (k + 1) / self.fps
        age = t - dr[:, 2]
        on = (age > 0) & (age < 0.12)
        if not np.any(on):
            return
        fwd, up, cam, cx, cy, f = self._proj
        X, Y, age = dr[on, 4], dr[on, 5], age[on]
        zc = Y * fwd[1] - cam * fwd[2]
        ok = zc > 0.05
        X, Y, age, zc = X[ok], Y[ok], age[ok], zc[ok]
        px = cx + f * X / zc
        py = cy - f * (Y * up[1] - cam * up[2]) / zc
        size = float(self.R["drop_mm"][k]) * 1e-3 * f / zc               # drop diameter in pixels
        sc = float(1 << _SH)
        fade = 1.0 - age / 0.12
        tall = abs(float(up[2]))                                         # a jet stands up only in a low view
        for x, y, s, a in zip(px, py, size, fade):
            if not (0 <= x < self.W and 0 <= y < self.H):
                continue
            if s < 0.3:                                                  # too far to see
                continue
            v = int(np.clip(255 * sp * (0.45 + 0.55 * a) * min(1.0, s) ** 1.5, 0, 255))
            r = max(1.0 * s, 0.6)
            cv2.ellipse(over, (int(round(x * sc)), int(round(y * sc))),
                        (int(round(max(1.6 * r, 0.8) * sc)), int(round(max(1.6 * r * (0.35 + 0.65 * (1 - tall)), 0.6) * sc))),
                        0, 0, 360, v, -1, cv2.LINE_AA, shift=_SH)
            if tall > 0.3 and s > 0.7:
                top = y - 5.0 * s * tall * (1 - a) - 1.5 * s
                cv2.line(over, (int(round(x * sc)), int(round(y * sc))), (int(round(x * sc)), int(round(top * sc))),
                         v, max(1, int(round(0.7 * s))), cv2.LINE_AA, shift=_SH)

    # ==================================================================================
    # streaks against a dark background
    # ==================================================================================
    def _init_streaks(self, rng):
        import cv2
        W, H, sk = self.W, self.H, self.sky
        f = float(0.5 * W / np.tan(np.deg2rad(self.view.fov_deg) / 2))
        self.f = f
        col = np.asarray(sk.color, np.float32)
        # dark woods out of focus, with trunks and gaps of dim sky
        big = _fbm((H, W), 3.0, rng, k_lo=1.5)
        trunks = _fbm((H, W), 2.4, rng, k_lo=3.0, stretch=6.0)
        v = (self.yy / max(H - 1, 1))
        glow = np.clip(0.55 - 0.5 * v + 0.30 * np.tanh(big) + 0.22 * np.tanh(trunks), 0, 1) ** 2.2
        leaf = np.array([0.012, 0.028, 0.016], np.float32)
        bg = leaf[None, None, :] * (1.0 + 0.5 * np.tanh(big))[..., None] + col[None, None, :] * (0.20 * glow)[..., None]
        self.bg = cv2.GaussianBlur(bg.astype(np.float32), (0, 0), 0.03 * W)
        self.layers = self._streak_layers(f, [(1.5, 1.0), (3.0, 2.0), (6.0, 4.0), (12.0, 8.0)], 1.0)
        self.streak_gain = 1.6

    def _streaks_frame(self, k: int) -> np.ndarray:
        import cv2
        f32 = np.float32
        inten = float(self.S["intensity"][k])
        mist = float(np.clip(self.S["mist"][k], 0, 1))
        rate_veil = min(float(self.rate[k]) / 120.0, 1.0)
        veil = 0.05 * mist + 0.10 * mist * rate_veil                     # dense rain lifts the dark
        img = self.bg * f32(inten * (1 - veil)) + self.skycol * f32(veil * inten * 0.5)
        out = cv2.convertScaleAbs(cv2.sqrt(np.clip(img, 0, 1)), alpha=255.0)
        over = np.zeros((self.H, self.W), np.uint8)
        self._draw_streaks(over, k, self.layers, exposure_s=1 / 45.0)
        ov = cv2.GaussianBlur(over, (0, 0), 0.55)
        tint = np.sqrt(np.clip(self.skycol * (0.55 + 0.6 * inten), 0, 1))
        return cv2.add(out, cv2.merge([cv2.convertScaleAbs(ov, alpha=float(tc)) for tc in tint]))

    # ==================================================================================
    # window pane
    # ==================================================================================
    def _init_pane(self, rng):
        import cv2
        W, H, sk = self.W, self.H, self.sky
        self.ppm = W / float(self.view.width_m)
        col = np.asarray(sk.color, np.float32)
        pad = int(0.2 * W)
        self.pad = pad
        Hp, Wp = H + 2 * pad, W + 2 * pad
        # a garden behind the glass, with sky above, hedge and lawn below, and a few trunks
        v = (np.arange(Hp, dtype=np.float32)[:, None] - pad) / max(H - 1, 1)
        big = _fbm((Hp, Wp), 3.0, rng, k_lo=1.5)
        mid = _fbm((Hp, Wp), 2.2, rng, k_lo=6.0)
        edge = 0.42 + 0.10 * np.tanh(big)
        green = np.clip((v - edge) / 0.05, 0, 1)
        skyp = col[None, None, :] * (1.05 - 0.25 * v + 0.10 * np.tanh(big))[..., None]
        hedge = np.array([0.030, 0.075, 0.030], np.float32)[None, None, :] * (1.0 + 0.6 * np.tanh(mid) + 0.3 * np.tanh(big))[..., None]
        lawn = np.array([0.070, 0.140, 0.045], np.float32)[None, None, :] * (1.0 + 0.2 * np.tanh(mid))[..., None]
        low = np.clip((v - 0.78) / 0.06, 0, 1)[..., None]
        garden = hedge * (1 - low) + lawn * low
        scene = skyp * (1 - green[..., None]) + garden * green[..., None]
        for _ in range(3):                                               # trunks
            x = int(rng.uniform(0.1, 0.9) * Wp)
            wtr = int(rng.uniform(0.012, 0.03) * W)
            cv2.line(scene, (x, int(pad + 0.15 * H)), (x + int(rng.normal(0, 0.03) * W), Hp), (0.022, 0.02, 0.018), wtr, cv2.LINE_AA)
        self.sharp = cv2.GaussianBlur(scene.astype(np.float32), (0, 0), 0.006 * W)
        self.blur = cv2.GaussianBlur(scene.astype(np.float32), (0, 0), 0.035 * W)[pad:pad + H, pad:pad + W].copy()
        self.px_mm = self.ppm * 1e-3
        self._pane_reset()

    def _pane_reset(self):
        self.hs = np.zeros((self.H, self.W), np.float32)                 # water standing on the glass
        self.runners = np.zeros((0, 6))                                  # x, y, radius, speed, id, born
        self._pane_k = -1
        self._rid = 0
        # the pane starts wet with the drops of the last 20 seconds
        rng = np.random.default_rng([self.seed, 7])
        life = 22.0
        area = self.view.width_m * (self.view.width_m * self.H / self.W)
        n = int(rng.poisson(max(float(self.rate[0]), 0.0) * area * 0.5 * life))
        ages = rng.uniform(0, life, n)
        self._stamp(rng, n, np.exp(-ages / life), float(self.R["drop_mm"][0]))

    def _stamp(self, rng, n: int, strength, dmm: float):
        """Put ``n`` new drops on the glass, as small domes in the height map."""
        import cv2
        if n <= 0:
            return
        sc = float(1 << _SH)
        x = rng.uniform(0, self.W, n)
        y = rng.uniform(0, self.H, n)
        r = np.clip(dmm * self.px_mm * rng.lognormal(-0.2, 0.6, n) * 0.6, 0.8, dmm * self.px_mm * 1.3)
        strength = np.ones(n) * strength
        for xi, yi, ri, si in zip(x, y, r, strength):
            c = (int(round(xi * sc)), int(round(yi * sc)))
            for frac, lev in ((1.0, 0.45), (0.72, 0.75), (0.42, 1.0)):
                cv2.circle(self.hs, c, int(round(max(ri * frac, 0.5) * sc)), float(lev * si * min(ri / 3.0, 1.6)),
                           -1, cv2.LINE_AA, shift=_SH)

    def _pane_step(self, k: int):
        import cv2
        rng = np.random.default_rng([self.seed, 8, k])
        dt = 1.0 / self.fps
        dmm = float(self.R["drop_mm"][k])
        area = self.view.width_m * (self.view.width_m * self.H / self.W)
        rate = max(float(self.rate[k]), 0.0)
        self.hs *= np.float32(np.exp(-dt / 22.0))                        # standing drops dry slowly
        self._stamp(rng, int(rng.poisson(rate * area * dt)), 1.0, dmm)
        # now and then a drop grows heavy and runs
        n_new = int(rng.poisson(rate * area * dt * 0.06))
        if n_new:
            new = np.stack([rng.uniform(0, self.W, n_new), rng.uniform(-0.1, 0.7, n_new) * self.H,
                            dmm * self.px_mm * rng.uniform(1.0, 1.7, n_new), np.zeros(n_new),
                            self._rid + np.arange(n_new), np.full(n_new, k)], 1)
            self._rid += n_new
            self.runners = np.concatenate([self.runners, new])
        rn = self.runners
        if rn.size:
            sc = float(1 << _SH)
            tan_s = float(np.tan(self.slant[k]))
            for j in range(rn.shape[0]):
                x, y, r, sp, rid, born = rn[j]
                # a runner speeds up, sticks, and starts again
                target = (0.12 + 0.55 * rng.random() ** 2) * self.H * (r / (dmm * self.px_mm * 1.3)) ** 2
                if rng.random() < 0.04:
                    target = 0.0
                sp += (target - sp) * min(1.0, 4.0 * dt)
                nx = x + (rng.normal(0, 0.35) * r * 0.25 + 0.25 * tan_s * sp * dt)
                ny = y + sp * dt
                p0 = (int(round(x * sc)), int(round(y * sc)))
                p1 = (int(round(nx * sc)), int(round(ny * sc)))
                cv2.line(self.hs, p0, p1, 0.0, max(1, int(round(2.2 * r))), cv2.LINE_AA, shift=_SH)   # the path is wiped
                cv2.line(self.hs, p0, p1, 0.16, max(1, int(round(0.5 * r))), cv2.LINE_AA, shift=_SH)  # a thin film stays
                if rng.random() < min(1.0, sp * dt / (2.5 * r + 1e-6)):                               # and a bead
                    cv2.circle(self.hs, p1, int(round(max(0.3 * r, 0.8) * sc)), 0.7, -1, cv2.LINE_AA, shift=_SH)
                rn[j, 0], rn[j, 1], rn[j, 3] = nx, ny, sp
                rn[j, 2] = min(r * (1.0 + 0.02 * sp * dt / max(r, 1.0)), dmm * self.px_mm * 2.4)       # it gathers water
            self.runners = rn[rn[:, 1] < self.H + 3 * rn[:, 2]]
        self._pane_k = k

    def _pane_to(self, k: int):
        if k == self._pane_k:
            return
        if k < self._pane_k:
            self._pane_reset()
        for j in range(self._pane_k + 1, k + 1):
            self._pane_step(j)

    def _pane_frame(self, k: int) -> np.ndarray:
        import cv2
        f32 = np.float32
        self._pane_to(k)
        hmap = self.hs.copy()
        sc = float(1 << _SH)
        for x, y, r, sp, rid, born in self.runners:
            c = (int(round(x * sc)), int(round(y * sc)))
            for frac, lev in ((1.0, 0.5), (0.72, 0.85), (0.42, 1.15)):
                ax = (int(round(max(r * frac, 0.6) * sc)), int(round(max(r * frac * 1.25, 0.6) * sc)))
                cv2.ellipse(hmap, c, ax, 0, 0, 360, float(lev * min(r / 3.0, 1.8)), -1, cv2.LINE_AA, shift=_SH)
        hmap = cv2.GaussianBlur(hmap, (0, 0), max(0.9, 0.0016 * self.W))
        gx = cv2.Sobel(hmap, cv2.CV_32F, 1, 0, ksize=3, scale=0.25)
        gy = cv2.Sobel(hmap, cv2.CV_32F, 0, 1, ksize=3, scale=0.25)
        # a drop is a lens that shows the scene from the far side of its centre, upside down
        kk = 0.05 * self.W
        mx = self.xx + f32(self.pad) + gx * f32(kk)
        my = self.yy + f32(self.pad) + gy * f32(kk)
        lens = cv2.remap(self.sharp, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        a = np.clip((hmap - 0.10) / 0.16, 0, 1)
        slope = np.sqrt(gx * gx + gy * gy)
        rim = 1.0 - 0.55 * np.clip(slope * 2.2 - 0.25, 0, 1)             # the steep rim is dark
        glint = np.clip((-gx - gy) * 3.0 - 0.75, 0, 1) ** 2 * a          # light from the upper left
        inten = float(self.S["intensity"][k])
        a3 = cv2.merge([a, a, a])
        w = a * rim
        img = self.blur * (1.0 - a3) + cv2.multiply(lens, cv2.merge([w, w, w])) * 1.08
        img = img * f32(inten) + cv2.merge([glint, glint, glint]) * f32(0.8 * inten)
        img = cv2.sqrt(np.clip(img, 0, 1))
        return cv2.convertScaleAbs(img, alpha=255.0)

    # ==================================================================================
    def frame(self, k: int) -> np.ndarray:
        kind = self.view.kind
        if kind == "pond":
            return self._pond_frame(k)
        if kind == "streaks":
            return self._streaks_frame(k)
        return self._pane_frame(k)


def _bind_score(score, rain: Rain, pond: Pond, sky: Sky):
    rk, pk, sk = {}, {}, {}
    for tr in score.tracks:
        head, _, name = tr.target.partition(".")
        if head == "image":
            continue
        if head == "rain" and name in SCORABLE_RAIN:
            rk[name] = tr
        elif head == "pond" and name in SCORABLE_POND:
            pk[name] = tr
        elif head == "sky" and name in SCORABLE_SKY:
            sk[name] = tr
        else:
            raise ValueError(f"unknown rain target {tr.target!r} (rain.<field> of {SCORABLE_RAIN}, "
                             f"pond.<field> of {SCORABLE_POND}, sky.<field> of {SCORABLE_SKY}, image.<op>)")
    return replace(rain, **rk), replace(pond, **pk), replace(sky, **sk)


def _setup(preset, rain, pond, sky, view, score, regions, fps):
    pr, pp, ps, pv = get(preset)
    rain = rain if rain is not None else pr
    pond = pond if pond is not None else pp
    sky = sky if sky is not None else ps
    view = view if view is not None else pv
    static = (rain, pond, sky, view)
    post, notes = None, []
    if score is not None:
        rain, pond, sky = _bind_score(score, rain, pond, sky)
        from ..channels import FrameModulator
        mod = FrameModulator(score, regions)
        if mod:
            post = mod.apply
        notes.extend(score.check(fps))
    return (rain, pond, sky, view), static, post, notes


def render_frames(duration_s: float = 10.0, fps: float = 30.0, resolution: Tuple[int, int] = (640, 360),
                  preset: str = "pond", rain: Optional[Rain] = None, pond: Optional[Pond] = None,
                  sky: Optional[Sky] = None, view: Optional[View] = None, seed: int = 0, score=None,
                  regions: Optional[dict] = None):
    """Yield the frames of a rain clip as HxWx3 uint8 RGB arrays."""
    (rain, pond, sky, view), _, post, _ = _setup(preset, rain, pond, sky, view, score, regions, fps)
    n = int(round(duration_s * fps))
    r = RainRenderer(rain, pond, sky, view, resolution, fps, n, seed=seed)
    for k in range(n):
        fr = r.frame(k)
        yield post(fr, k / fps) if post is not None else fr


def synthesise(out, duration_s: float = 10.0, fps: float = 30.0, resolution: Tuple[int, int] = (640, 360),
               preset: str = "pond", rain: Optional[Rain] = None, pond: Optional[Pond] = None,
               sky: Optional[Sky] = None, view: Optional[View] = None, seed: int = 0, score=None,
               regions: Optional[dict] = None, codec: str = "h264", crf: Optional[int] = None,
               progress: bool = False) -> RainResult:
    """Render a rain clip to ``out``.

    ``rain``, ``pond``, ``sky`` and ``view`` default to the preset's. With
    ``score``, tracks bind to ``rain.<field>``, ``pond.<field>`` and
    ``sky.<field>``, image tracks act on each frame, and a ``.score.json``
    sidecar is written.
    """
    from ..video_io import VideoWriter
    (rain, pond, sky, view), static, post, notes = _setup(preset, rain, pond, sky, view, score, regions, fps)
    n = int(round(duration_s * fps))
    t0 = _time.perf_counter()
    r = RainRenderer(rain, pond, sky, view, resolution, fps, n, seed=seed)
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
        write_sidecar(out, score, generator="HNA.generation.rain", preset=preset, duration_s=duration_s,
                      fps=fps, resolution=list(resolution), rain=static[0], pond=static[1], sky=static[2],
                      view=static[3], seed=seed, codec=codec)
    return RainResult(str(out), float(duration_s), float(fps), tuple(resolution), int(seed),
                      _time.perf_counter() - t0, notes)
