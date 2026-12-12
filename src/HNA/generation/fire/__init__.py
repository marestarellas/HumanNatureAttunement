"""
Synthetic fire videos with set flicker, puffing and light.

A flame is described by ``Flame`` (size, puffing, lean, turbulence, colour,
sparks) and its surroundings by ``FireScene`` (campfire at night, a
fireplace, a candle on a table, or a bare dark floor). The looks are presets
(``PRESETS``). Woodfire, hearth, log closeup, flame curtain, bonfire and
glowing embers use the natural flame model. Campfire, fireplace, candle, blue
burner and spirit bowl use drawn tongues.

Flame model. ``model="tongues"`` draws each tongue as a tapered profile that
carries the puffing wave, which gives a clean flame with one clear rhythm.
``model="advected"`` lets the fuel bed feed heat into a field that a buoyant,
turbulent flow carries upward while it burns out. The flames then curl, tear
and shed pockets as filmed fire does. Both models take the same fields and
the same scores.

Fuel and texture. ``palette`` sets the colour of the flame by fuel (``wood``,
``gas``, ``spirit``, ``copper``, ``ember``), and ``detail`` adds dark streaks
that rise inside the flame body, which a close view needs. ``synthesise`` renders a clip with the NumPy
renderer in ``render.py``.

Puffing. Buoyant diffusion flames oscillate at a frequency set by the size
of the fuel bed, f = 1.5 / sqrt(D) Hz with D in metres (Cetegen and Ahmed,
Combust. Flame 93, 1993). A 0.6 m campfire puffs near 1.9 Hz, a candle near
12 Hz. With ``puff_hz=None`` the renderer uses this law. The frequency
wanders by ``puff_jitter`` (relative SD) and each tongue drifts in phase, so
the luminance spectrum shows a peak of finite width, as in filmed fire.

Light. The fire lights the floor, walls, logs and stones with its total
emitted power, frame by frame, so the flicker reaches the whole frame.

Scores. Any numeric ``Flame`` field except the structural ones
(``diameter_m``, ``n_tongues``, ``spread_m``, ``base_width_at``, ``warp``,
``blue_base``, ``rise_scale``, ``palette``, ``detail``, ``model``) can follow a track, as ``fire.<field>``, and
the scene's light settings as ``scene.<field>``. Image tracks
(``image.gain`` ...) act on the rendered frames. ``fire.macros`` builds
tracks for a breathing glow, wind gusts and 1/f flicker.

    from HNA.generation import Score, Sine
    from HNA.generation.fire import synthesise, macros
    score = Score(60, 30).extend(macros.breathing_glow(Sine(0.1), depth=0.3))
    synthesise("fire.mp4", duration_s=60, preset="campfire", score=score)
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field, fields as dc_fields, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

__all__ = ["Flame", "FireScene", "FireResult", "PRESETS", "get", "puff_frequency",
           "synthesise", "render_frames", "SCORABLE_FLAME", "SCORABLE_SCENE"]


def puff_frequency(diameter_m: float) -> float:
    """Puffing frequency (Hz) of a buoyant flame over a fuel bed of diameter ``D``."""
    return 1.5 / float(np.sqrt(diameter_m))


@dataclass
class Flame:
    diameter_m: float = 0.6          # fuel-bed diameter, sets the puffing frequency
    height_m: Optional[float] = None  # mean flame height at intensity 1 (None: 2 D)
    intensity: float = 1.0           # heat release relative to nominal; height ~ I^0.4
    lean: float = 0.0                # tip displacement / height (wind bends the flame)
    sway: float = 0.05               # SD of the slow draught-driven lean (below 0.8 Hz)
    turbulence: float = 1.0          # speed of the small-scale flicker, relative
    puff_hz: Optional[float] = None  # puffing frequency (None: 1.5 / sqrt(D))
    puff_depth: float = 0.35         # bulge and neck amplitude of the puffing wave
    puff_jitter: float = 0.08        # relative SD of the puffing frequency
    color_temp: float = 1.0          # palette temperature, below 1 redder, above 1 whiter
    sparks: float = 4.0              # sparks per second
    roughness: float = 0.5           # erosion of the flame edge by turbulence
    brightness: float = 1.0          # emitted light scale
    n_tongues: int = 4               # flame tongues across the fuel bed
    spread_m: Optional[float] = None  # width over which the tongues stand
    base_width_at: float = 0.06      # height fraction where the flame is widest
    warp: float = 1.0                # domain-warp strength (curl of the tongues)
    blue_base: float = 0.0           # blue emission at the flame base (candles)
    rise_scale: float = 1.0          # gas rise speed relative to 1.1 sqrt(g D)
    flicker: float = 0.0             # broadband 1/f flicker of tongue height and light, up to 14 Hz
    palette: str = "wood"            # fuel colour: wood | gas | spirit | copper | ember
    detail: float = 0.0              # rising dark streaks inside the flame body, 0 smooth to 1 strong
    model: str = "tongues"           # tongues (drawn profiles) | advected (heat carried by a turbulent flow)


@dataclass
class FireScene:
    kind: str = "campfire"           # campfire | fireplace | candle | bare (a dark floor and a burner disc)
    view_height_m: float = 2.4       # height of the frame at the fire's distance
    distance_m: float = 3.0          # camera to fire
    horizon_frac: float = 0.44       # horizon row, fraction of image height
    base_frac: float = 0.80          # row of the floor under the fire
    offset_x_frac: float = 0.0       # fire position left (-) or right (+) of centre
    fuel_height_m: float = 0.12      # flame base above the floor (logs, candle)
    ambient_rgb: Tuple[float, float, float] = (0.004, 0.005, 0.008)
    light_rgb: Tuple[float, float, float] = (1.0, 0.50, 0.18)
    light_gain: float = 1.0          # fire light on the surroundings
    ember_gain: float = 1.0          # glow of embers on the logs
    sss_gain: float = 0.6            # light scattered in candle wax
    flame_exposure: float = 1.0
    bloom: float = 0.4
    exposure: float = 1.0
    logs: Tuple = ()                 # (x0, y0, z0, x1, y1, z1, radius) in metres
    ring_radius_m: float = 0.55      # campfire stone ring
    wall_gap_m: float = 0.4          # fire to back wall
    opening_half_width_m: float = 0.6
    opening_height_m: float = 0.85
    opening_depth_m: float = 0.3
    back_half_width_m: float = 0.46
    candle_radius_m: float = 0.032


SCORABLE_FLAME = ("intensity", "height_m", "lean", "sway", "turbulence", "puff_hz",
                  "puff_depth", "puff_jitter", "color_temp", "sparks", "roughness",
                  "brightness", "flicker")
SCORABLE_SCENE = ("light_gain", "ember_gain", "sss_gain", "flame_exposure", "bloom",
                  "exposure")


PRESETS: Dict[str, Tuple[Flame, FireScene]] = {
    "campfire": (
        Flame(diameter_m=0.6, height_m=1.1, n_tongues=5, spread_m=0.5, puff_depth=0.15,
              puff_jitter=0.30, roughness=0.45, sparks=6.0, sway=0.04, flicker=1.0),
        FireScene(kind="campfire", view_height_m=2.4, distance_m=3.0, horizon_frac=0.44,
                  base_frac=0.80, fuel_height_m=0.12,
                  logs=((-0.42, 0.05, -0.10, 0.36, 0.15, 0.10, 0.07),
                        (0.40, 0.05, -0.14, -0.32, 0.16, 0.12, 0.065),
                        (-0.08, 0.04, -0.36, 0.06, 0.19, 0.24, 0.06)))),
    "fireplace": (
        Flame(diameter_m=0.5, height_m=0.6, n_tongues=6, spread_m=0.6, puff_depth=0.05,
              puff_jitter=0.35, roughness=0.42, sparks=1.5, sway=0.05, flicker=1.0),
        FireScene(kind="fireplace", view_height_m=1.15, distance_m=1.8, horizon_frac=0.42,
                  base_frac=0.86, fuel_height_m=0.16, light_gain=1.1, ambient_rgb=(0.002, 0.002, 0.002),
                  logs=((-0.36, 0.10, -0.06, 0.36, 0.11, -0.02, 0.07),
                        (-0.30, 0.10, 0.10, 0.34, 0.12, 0.12, 0.065),
                        (-0.14, 0.21, 0.02, 0.26, 0.23, 0.05, 0.058)))),
    "candle": (
        Flame(diameter_m=0.016, height_m=0.042, n_tongues=1, puff_depth=0.0,
              puff_jitter=0.06, roughness=0.04, turbulence=0.35, sparks=0.0, sway=0.08, flicker=0.4,
              base_width_at=0.30, warp=0.3, blue_base=0.35, brightness=1.4),
        FireScene(kind="candle", view_height_m=0.28, distance_m=0.8, horizon_frac=0.40,
                  base_frac=0.88, fuel_height_m=0.13, candle_radius_m=0.032, wall_gap_m=0.45,
                  ambient_rgb=(0.003, 0.0028, 0.0025), light_gain=14.0, bloom=0.6)),
}

_CAMP_LOGS = ((-0.42, 0.05, -0.10, 0.36, 0.15, 0.10, 0.07),
              (0.40, 0.05, -0.14, -0.32, 0.16, 0.12, 0.065),
              (-0.08, 0.04, -0.36, 0.06, 0.19, 0.24, 0.06))
_HEARTH_LOGS = ((-0.36, 0.10, -0.06, 0.36, 0.11, -0.02, 0.07),
                (-0.30, 0.10, 0.10, 0.34, 0.12, 0.12, 0.065),
                (-0.14, 0.21, 0.02, 0.26, 0.23, 0.05, 0.058))
# Natural looks: the advected flame model, where the flames curl, tear and shed pockets.
PRESETS.update({
    "woodfire": (              # a campfire at night
        Flame(diameter_m=0.6, height_m=1.1, n_tongues=5, spread_m=0.5, puff_depth=0.15, puff_jitter=0.30,
              roughness=0.45, sparks=6.0, sway=0.04, flicker=1.0, detail=0.3, model="advected"),
        FireScene(kind="campfire", view_height_m=2.4, distance_m=3.0, horizon_frac=0.44, base_frac=0.80,
                  fuel_height_m=0.12, logs=_CAMP_LOGS)),
    "hearth": (                # a fire in a brick fireplace
        Flame(diameter_m=0.5, height_m=0.6, n_tongues=6, spread_m=0.6, puff_depth=0.05, puff_jitter=0.35,
              roughness=0.42, sparks=1.5, sway=0.05, flicker=1.0, detail=0.3, model="advected"),
        FireScene(kind="fireplace", view_height_m=1.15, distance_m=1.8, horizon_frac=0.42, base_frac=0.86,
                  fuel_height_m=0.16, light_gain=1.1, ambient_rgb=(0.002, 0.002, 0.002), logs=_HEARTH_LOGS)),
    "log_closeup": (           # close on the logs of the hearth, flames rising behind them
        Flame(diameter_m=0.5, height_m=0.45, n_tongues=5, spread_m=0.55, puff_depth=0.05, puff_jitter=0.35,
              roughness=0.6, sparks=3.0, sway=0.05, flicker=1.0, detail=0.6, model="advected"),
        FireScene(kind="fireplace", view_height_m=0.55, distance_m=0.9, horizon_frac=0.35, base_frac=0.78,
                  fuel_height_m=0.16, light_gain=1.1, ambient_rgb=(0.002, 0.002, 0.002),
                  flame_exposure=0.75, bloom=0.3, logs=_HEARTH_LOGS)),
    "flame_curtain": (         # the frame filled with the body of the flames
        Flame(diameter_m=0.5, height_m=0.8, n_tongues=9, spread_m=1.3, puff_depth=0.05, puff_jitter=0.35,
              roughness=0.5, sparks=3.0, sway=0.05, flicker=1.0, detail=0.4, model="advected"),
        FireScene(kind="bare", view_height_m=0.7, distance_m=1.2, horizon_frac=0.5, base_frac=1.3,
                  fuel_height_m=0.16, ring_radius_m=0.0, ambient_rgb=(0.002, 0.002, 0.002))),
    "bonfire": (               # a tall fire seen from further away, dense sparks
        Flame(diameter_m=1.3, height_m=2.6, n_tongues=8, spread_m=1.2, puff_depth=0.15, puff_jitter=0.30,
              roughness=0.55, sparks=30.0, sway=0.04, flicker=1.0, detail=0.3, model="advected"),
        FireScene(kind="campfire", view_height_m=4.2, distance_m=5.5, horizon_frac=0.44, base_frac=0.82,
                  fuel_height_m=0.12, ring_radius_m=1.0, logs=_CAMP_LOGS)),
    "glowing_embers": (        # a fire burning down: low red flames over bright coals, seen close
        Flame(diameter_m=0.6, height_m=0.35, intensity=0.6, n_tongues=4, spread_m=0.45, puff_depth=0.10,
              puff_jitter=0.30, roughness=0.45, sparks=1.5, sway=0.025, turbulence=0.6, flicker=1.0,
              palette="ember", detail=0.3, model="advected"),
        FireScene(kind="campfire", view_height_m=1.3, distance_m=1.8, horizon_frac=0.44, base_frac=0.80,
                  fuel_height_m=0.12, ember_gain=3.5, exposure=1.8, light_rgb=(1.0, 0.32, 0.08),
                  logs=_CAMP_LOGS)),
    "blue_burner": (           # a row of small steady gas flames
        Flame(diameter_m=0.05, height_m=0.09, n_tongues=11, spread_m=0.30, puff_depth=0.0, puff_jitter=0.3,
              roughness=0.12, turbulence=0.5, sparks=0.0, sway=0.03, flicker=0.5, warp=0.4,
              base_width_at=0.2, palette="gas", detail=0.25),
        FireScene(kind="bare", view_height_m=0.32, distance_m=0.7, horizon_frac=0.3, base_frac=0.8,
                  fuel_height_m=0.03, ring_radius_m=0.17, light_rgb=(0.25, 0.45, 1.0), light_gain=2.5,
                  ambient_rgb=(0.002, 0.002, 0.003))),
    "spirit_bowl": (           # a slow alcohol flame, pale blue-violet, over a dish
        Flame(diameter_m=0.25, height_m=0.45, n_tongues=3, spread_m=0.2, puff_depth=0.25, puff_jitter=0.15,
              roughness=0.25, turbulence=0.6, sparks=0.0, sway=0.05, flicker=0.6, warp=1.3,
              color_temp=1.2, palette="spirit", detail=0.35),
        FireScene(kind="bare", view_height_m=0.9, distance_m=1.4, horizon_frac=0.4, base_frac=0.84,
                  fuel_height_m=0.05, ring_radius_m=0.16, light_rgb=(0.5, 0.5, 1.0), light_gain=1.6,
                  ambient_rgb=(0.002, 0.002, 0.003))),
})

# Presets of v0.4 to v0.6: a strong, regular puffing wave at 1.5 / sqrt(D) Hz
# (about 2 Hz for the campfire, 12 Hz for the candle) and no broadband flicker.
# They suit a stimulus with one clear flicker rhythm.
_REGULAR: Dict[str, Tuple[Flame, FireScene]] = {
    "campfire_regular": (
        Flame(diameter_m=0.6, height_m=1.1, n_tongues=5, spread_m=0.5, puff_depth=0.35,
              puff_jitter=0.10, roughness=0.45, sparks=6.0, sway=0.06),
        FireScene(kind="campfire", view_height_m=2.4, distance_m=3.0, horizon_frac=0.44,
                  base_frac=0.80, fuel_height_m=0.12,
                  logs=((-0.42, 0.05, -0.10, 0.36, 0.15, 0.10, 0.07),
                        (0.40, 0.05, -0.14, -0.32, 0.16, 0.12, 0.065),
                        (-0.08, 0.04, -0.36, 0.06, 0.19, 0.24, 0.06)))),
    "fireplace_regular": (
        Flame(diameter_m=0.5, height_m=0.6, n_tongues=6, spread_m=0.6, puff_depth=0.30,
              puff_jitter=0.08, roughness=0.42, sparks=1.5, sway=0.025),
        FireScene(kind="fireplace", view_height_m=1.15, distance_m=1.8, horizon_frac=0.42,
                  base_frac=0.86, fuel_height_m=0.16, light_gain=1.1, ambient_rgb=(0.002, 0.002, 0.002),
                  logs=((-0.36, 0.10, -0.06, 0.36, 0.11, -0.02, 0.07),
                        (-0.30, 0.10, 0.10, 0.34, 0.12, 0.12, 0.065),
                        (-0.14, 0.21, 0.02, 0.26, 0.23, 0.05, 0.058)))),
    "candle_regular": (
        Flame(diameter_m=0.016, height_m=0.042, n_tongues=1, puff_depth=0.30,
              puff_jitter=0.06, roughness=0.04, turbulence=0.35, sparks=0.0, sway=0.05,
              base_width_at=0.30, warp=0.3, blue_base=0.35, brightness=1.4),
        FireScene(kind="candle", view_height_m=0.28, distance_m=0.8, horizon_frac=0.40,
                  base_frac=0.88, fuel_height_m=0.13, candle_radius_m=0.032, wall_gap_m=0.45,
                  ambient_rgb=(0.003, 0.0028, 0.0025), light_gain=14.0, bloom=0.6)),
}
PRESETS.update(_REGULAR)


def get(name: str) -> Tuple[Flame, FireScene]:
    """Return copies of a preset's ``(Flame, FireScene)``."""
    if name not in PRESETS:
        raise KeyError(f"unknown fire preset {name!r}; choose from {sorted(PRESETS)}")
    f, s = PRESETS[name]
    return replace(f), replace(s)


@dataclass
class FireResult:
    out: str
    duration_s: float
    fps: float
    resolution: Tuple[int, int]
    puff_hz: float
    seed: int
    render_s: float
    notes: list = field(default_factory=list)


def _bind_score(score, flame: Flame, scene: FireScene):
    """Return copies of ``flame`` and ``scene`` with tracks bound to their fields."""
    flame_kw, scene_kw = {}, {}
    for tr in score.tracks:
        tgt = tr.target
        if tgt.startswith("image."):
            continue
        head, _, name = tgt.partition(".")
        if head == "time":
            raise ValueError(f"{tgt}: playback speed applies to footage "
                             "(HNA.generation.channels.modulate_video).")
        if head == "fire":
            if name in SCORABLE_FLAME:
                flame_kw[name] = tr
                continue
            if name in {f.name for f in dc_fields(Flame)}:
                raise ValueError(f"{tgt}: {name} sets the flame structure once per clip.")
            raise ValueError(f"{tgt}: Flame has no field {name!r} (scorable: {SCORABLE_FLAME})")
        if head == "scene":
            if name in SCORABLE_SCENE:
                scene_kw[name] = tr
                continue
            raise ValueError(f"{tgt}: scorable scene fields are {SCORABLE_SCENE}")
        raise ValueError(f"unknown fire target {tgt!r} (use fire.<field>, scene.<field>, image.<op>)")
    return replace(flame, **flame_kw), replace(scene, **scene_kw)


def render_frames(flame: Flame, scene: FireScene, duration_s: float, fps: float,
                  resolution: Tuple[int, int], seed: int = 0):
    """Yield ``(t, frame)`` for a clip, RGB uint8, without writing a file."""
    from .render import FireRenderer
    n = int(round(duration_s * fps))
    r = FireRenderer(flame, scene, resolution, fps, n, seed=seed)
    for k in range(n):
        yield k / fps, r.frame(k)


def synthesise(out, duration_s: float = 10.0, fps: float = 30.0,
               resolution: Tuple[int, int] = (640, 360), preset: str = "campfire",
               flame: Optional[Flame] = None, scene: Optional[FireScene] = None,
               seed: int = 0, score=None, regions: Optional[dict] = None,
               codec: str = "h264", crf: Optional[int] = None,
               progress: bool = False) -> FireResult:
    """Render a fire clip to ``out`` and return a ``FireResult``.

    ``flame`` and ``scene`` default to the preset's. With ``score``, tracks
    bind to ``fire.<field>`` and ``scene.<field>``, image tracks act on each
    frame (``regions`` gives their masks), and a ``.score.json`` sidecar is
    written next to the video. ``codec`` is a ``video_io`` preset
    (``"ffv1"`` writes lossless MKV).
    """
    from ..video_io import VideoWriter
    from .render import FireRenderer
    pf, ps = get(preset)
    flame = flame if flame is not None else pf
    scene = scene if scene is not None else ps
    notes = []
    post = None
    if score is not None:
        flame, scene = _bind_score(score, flame, scene)
        from ..channels import FrameModulator
        mod = FrameModulator(score, regions)
        if mod:
            post = mod.apply
        notes.extend(score.check(fps))
    out = Path(out)
    if codec == "ffv1" and out.suffix.lower() != ".mkv":
        notes.append("ffv1 is usually stored in .mkv")
    n = int(round(duration_s * fps))
    t0 = _time.perf_counter()
    r = FireRenderer(flame, scene, resolution, fps, n, seed=seed)
    with VideoWriter(out, fps, resolution, codec=codec, crf=crf) as wr:
        for k in range(n):
            fr = r.frame(k)
            if post is not None:
                fr = post(fr, k / fps)
            wr.write(fr)
            if progress and k % int(max(fps * 5, 1)) == 0:
                print(f"  frame {k}/{n}", flush=True)
    dt = _time.perf_counter() - t0
    puff = float(np.mean(r.S["puff_hz"]))
    if score is not None:
        from ..score import write_sidecar
        write_sidecar(out, score, generator="HNA.generation.fire", preset=preset,
                      duration_s=duration_s, fps=fps, resolution=list(resolution),
                      flame=flame, scene=scene, seed=seed, codec=codec, puff_hz=puff)
    return FireResult(out=str(out), duration_s=float(duration_s), fps=float(fps),
                      resolution=tuple(resolution), puff_hz=puff, seed=int(seed),
                      render_s=dt, notes=notes)
