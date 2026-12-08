"""
HNA.generation.trees: trees moving in wind, with sway rhythm and gust
structure set by drivers.

A scene holds one or several procedural trees (``structure``), a
background and, in open scenes, a grass field. The motion comes from a
physical model (``dynamics``): every branch is a damped oscillator loaded
by the wind force, with natural frequencies that rise from the trunk
(about 0.35 Hz for a 12 m tree) to the twigs (about 5 Hz), and leaves
flutter at a frequency that grows with wind speed. The sway spectrum of
the crown therefore peaks near the trunk frequency on top of the gust
spectrum, as measured on real trees.

``synthesise`` renders a clip. Its ``score`` moves any numeric field of
the scene dataclasses, addressed as ``<group>.<field>``:

=================  ===================================================
target             effect
=================  ===================================================
wind.speed_ms      mean wind speed (m/s)
wind.gust_ms       added wind speed (m/s), for a driver on top of the
                   mean
wind.turbulence    turbulence intensity of the natural gusts (0 calm
                   air with steady wind, 0.3 typical, 0.5 gusty)
wind.direction_deg 0 blows to the right, 180 to the left, 90 toward
                   the viewer (leaves flutter, branches barely sway)
trees.freq_scale   multiplies every natural frequency (stiffness)
trees.sway_gain    multiplies every branch's compliance
leaves.flutter     multiplies leaf flutter amplitude
sun.intensity      direct sunlight on leaves, bark and ground
sky.cloud_cover    fraction of the sky under cloud (meadow scenes)
sky.cloud_speed_ms drift speed of the clouds
image.*            image channels (``HNA.generation.channels``), with
                   regions ``trees``, ``sky`` and ``ground``
=================  ===================================================

``trees.macros`` builds tracks named by what a viewer sees (gusts, wind at
a breathing rhythm, 1/f gust structure).

Presets: ``single_tree`` (one broadleaf tree in a meadow), ``grove``
(trees at several distances, gusts crossing from left to right) and
``canopy_closeup`` (looking up into a crown against the sun, the scene
with the most moving area).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace, fields as dc_fields
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .structure import TreeShape, TreeStructure, grow_tree
from .dynamics import OscillatorBank, simulate, U_REF
from .render import Placement, Scene
from . import macros

__all__ = ["Wind", "Dynamics", "Leaves", "Sun", "Sky", "TreeShape", "TreeStructure",
           "grow_tree", "PRESETS", "preset", "build_scene", "synthesise", "TreeResult",
           "U_REF", "macros"]


@dataclass
class Wind:
    speed_ms: float = 3.5
    gust_ms: float = 0.0
    turbulence: float = 0.3
    direction_deg: float = 0.0
    corner_hz: float = 0.05          # Kaimal corner of the natural gusts (static)


@dataclass
class Dynamics:
    freq_scale: float = 1.0
    sway_gain: float = 1.0
    trunk_hz: float = 0.35           # natural frequency of a 12 m trunk (static)
    twig_hz: float = 5.0             # natural frequency of the twigs (static)
    damping: float = 0.10            # damping ratio of the trunk (static)


@dataclass
class Leaves:
    flutter: float = 1.0
    colors: Tuple[Tuple[float, float, float], ...] = (
        (0.20, 0.36, 0.11), (0.27, 0.40, 0.11), (0.15, 0.31, 0.15))
    bark_color: Tuple[float, float, float] = (0.36, 0.30, 0.24)
    grass_color: Tuple[float, float, float] = (0.31, 0.43, 0.15)


@dataclass
class Sun:
    intensity: float = 1.0
    direction: Tuple[float, float] = (-0.55, 0.83)   # toward the sun, x right, y up


@dataclass
class Sky:
    cloud_cover: float = 0.3
    cloud_speed_ms: float = 3.0
    zenith_color: Tuple[float, float, float] = (0.36, 0.56, 0.82)
    horizon_color: Tuple[float, float, float] = (0.80, 0.86, 0.91)
    sun_xy: Tuple[float, float] = (0.68, 0.22)      # canopy scenes, fraction of the frame


_STATIC = {"wind": {"corner_hz"}, "trees": {"trunk_hz", "twig_hz", "damping"}}


def _single_tree(seed):
    return dict(
        background="meadow",
        camera=dict(view_w_m=27.0, cx_m=0.0, ground_frac=0.86, horizon_frac=0.66),
        trees=[dict(shape=TreeShape(leaf_size_m=0.35, leaves_per_twig=20), x_m=0.0,
                    scale=1.0, fog=0.0, seed=seed + 6)],
        wind=Wind(speed_ms=3.5, turbulence=0.3), sky=Sky())


def _grove(seed):
    rng = np.random.default_rng(seed + 5)
    trees = []
    # base_frac places the root on the frame (fraction of height from the top):
    # distant trees stand near the horizon, smaller and paler
    for i, x in enumerate(np.linspace(-19, 19, 7)):
        trees.append(dict(shape=TreeShape(height_m=rng.uniform(10, 13), orders=3,
                                          leaf_size_m=1.25, leaves_per_twig=11),
                          x_m=float(x + rng.normal(0, 1.2)), base_frac=0.665, scale=0.36,
                          fog=0.30, seed=seed + 20 + i))
    for i, x in enumerate((-13.0, -2.5, 6.0)):
        trees.append(dict(shape=TreeShape(height_m=rng.uniform(10, 12.5), orders=4,
                                          leaf_size_m=0.8, leaves_per_twig=11),
                          x_m=float(x + rng.normal(0, 1.0)), base_frac=0.76, scale=0.62,
                          fog=0.12, seed=seed + 40 + i))
    trees.append(dict(shape=TreeShape(height_m=13.0, lean_deg=-3.0, leaf_size_m=0.55,
                                      leaves_per_twig=8),
                      x_m=-12.0, base_frac=0.94, scale=1.0, fog=0.0, seed=seed + 60))
    trees.append(dict(shape=TreeShape(height_m=11.0, lean_deg=2.0, leaf_size_m=0.55,
                                      leaves_per_twig=8),
                      x_m=12.5, base_frac=0.96, scale=1.0, fog=0.0, seed=seed + 61))
    return dict(background="meadow",
                camera=dict(view_w_m=40.0, cx_m=0.0, ground_frac=0.93, horizon_frac=0.64),
                trees=trees, wind=Wind(speed_ms=4.5, turbulence=0.32), sky=Sky())


def _canopy(seed):
    shape = TreeShape(height_m=15.0, orders=5, leaf_size_m=0.22, leaves_per_twig=44,
                      leaf_spread=0.85, inner_leaves=0.6, leaf_orders=4, spread_deg=40.0,
                      gnarl_deg=11.0, crown_radii=(0.5, 0.42), trunk_width_m=0.7, smooth=6)
    return dict(background="canopy",
                camera=dict(view_w_m=6.5, cx_m=1.6, cy_m=10.0, ground_frac=0.5),
                trees=[dict(shape=shape, x_m=0.0, scale=1.0, fog=0.0, seed=seed + 5)],
                wind=Wind(speed_ms=3.5, turbulence=0.3),
                sky=Sky(cloud_cover=0.0, zenith_color=(0.25, 0.48, 0.86),
                        horizon_color=(0.88, 0.93, 0.98), sun_xy=(0.64, 0.32)))


# Settings of v0.4 to v0.6: strong leaf flutter at 1.5 to 9 Hz, 5 Hz twigs and
# steady wind. The picture then moves mostly at 4 to 13 Hz.
_FLUTTERING = dict(wind_turbulence=None, leaves=Leaves(flutter=1.0), dynamics=Dynamics(twig_hz=5.0))
# Settings matched to filmed foliage: gusty wind, slower twigs, light flutter.
_FILMED = dict(wind_turbulence=0.7, leaves=Leaves(flutter=0.2), dynamics=Dynamics(twig_hz=3.0))


def _tuned(base, tuning):
    def make(seed):
        pr = base(seed)
        if tuning["wind_turbulence"] is not None:
            pr["wind"] = replace(pr["wind"], turbulence=tuning["wind_turbulence"])
        pr["leaves"] = replace(tuning["leaves"])
        pr["dynamics"] = replace(tuning["dynamics"])
        return pr
    return make


PRESETS = {"single_tree": _tuned(_single_tree, _FILMED), "grove": _tuned(_grove, _FILMED),
           # the close-up measures closest to filmed foliage with the earlier settings
           "canopy_closeup": _tuned(_canopy, _FLUTTERING),
           "single_tree_fluttering": _tuned(_single_tree, _FLUTTERING),
           "grove_fluttering": _tuned(_grove, _FLUTTERING)}


def preset(name: str, seed: int = 0) -> dict:
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r} (have {sorted(PRESETS)})")
    return PRESETS[name](seed)


def _bind_score(score, specs: Dict[str, object]) -> Dict[str, object]:
    """Copies of the dataclasses with score tracks bound to their fields."""
    specs = dict(specs)
    for tr in score.tracks:
        tgt = tr.target
        if tgt.startswith("image."):
            continue
        if tgt.startswith("time."):
            raise ValueError(f"{tgt}: time tracks apply to footage "
                             "(HNA.generation.channels.modulate_video).")
        head, _, name = tgt.partition(".")
        if head not in specs:
            raise ValueError(f"unknown tree target {tgt!r} (groups: {sorted(specs)})")
        names = {f.name for f in dc_fields(specs[head])}
        if name not in names:
            raise ValueError(f"{tgt}: {head} has no field {name!r} (fields: {sorted(names)})")
        if name in _STATIC.get(head, set()):
            hint = " Use trees.freq_scale." if head == "trees" else ""
            raise ValueError(f"{tgt}: set once per clip, a track cannot move it.{hint}")
        cur = getattr(specs[head], name)
        if isinstance(cur, (tuple, list, str)) or cur is None:
            raise ValueError(f"{tgt}: only numeric fields can follow a track.")
        specs[head] = replace(specs[head], **{name: tr})
    return specs


def _series(v, t):
    if callable(v):
        return np.broadcast_to(np.asarray(v(t), np.float64), t.shape).astype(np.float64)
    return np.full(t.shape, float(v))


def build_scene(preset_name: str = "single_tree", resolution=(640, 360), supersample: int = 2,
                seed: int = 0, wind: Optional[Wind] = None, dynamics: Optional[Dynamics] = None,
                leaves: Optional[Leaves] = None, sun: Optional[Sun] = None,
                sky: Optional[Sky] = None, grass: bool = True) -> Tuple[Scene, dict]:
    """Grow the trees of a preset and build its background. Returns ``(scene, specs)``."""
    pr = preset(preset_name, seed)
    specs = dict(wind=wind or pr["wind"], trees=dynamics or pr.get("dynamics") or Dynamics(),
                 leaves=leaves or pr.get("leaves") or Leaves(), sun=sun or Sun(), sky=sky or pr["sky"])
    light = tuple(specs["sun"].direction)
    cam = pr["camera"]
    W2, H2 = resolution[0] * supersample, resolution[1] * supersample
    px_m = W2 / cam["view_w_m"]
    cy = (cam.get("ground_frac", 0.88) - 0.5) * H2 / px_m + cam.get("cy_m", 0.0)
    pls = []
    for t in pr["trees"]:
        st = grow_tree(t["shape"], seed=t["seed"], n_hues=len(specs["leaves"].colors),
                       light_dir=light)
        y_m = t.get("y_m", 0.0)
        if "base_frac" in t:
            y_m = cy - (t["base_frac"] * H2 - H2 / 2) / px_m
        pls.append(Placement(st, x_m=t["x_m"], y_m=y_m, scale=t["scale"], fog=t["fog"]))
    scene = Scene(pls, pr["camera"], pr["background"], resolution, supersample,
                  sky=specs["sky"], leaves=specs["leaves"], sun=specs["sun"],
                  dynamics=specs["trees"], seed=seed, grass=grass)
    return scene, specs


@dataclass
class TreeResult:
    out: str
    duration_s: float
    fps: float
    resolution: Tuple[int, int]
    preset: str
    seed: int
    n_trees: int
    n_branches: int
    n_leaves: int
    natural_hz: dict
    masks: Dict[str, np.ndarray] = field(repr=False, default_factory=dict)
    notes: list = field(default_factory=list)
    render_s: float = 0.0
    sim: Optional[dict] = field(repr=False, default=None)


def synthesise(out: str, preset_name: str = "single_tree", duration_s: float = 10.0,
               fps: float = 30.0, resolution: Tuple[int, int] = (640, 360),
               wind: Optional[Wind] = None, dynamics: Optional[Dynamics] = None,
               leaves: Optional[Leaves] = None, sun: Optional[Sun] = None,
               sky: Optional[Sky] = None, seed: int = 0, score=None,
               regions: Optional[dict] = None, codec: str = "h264",
               supersample: int = 2, grass: bool = True, progress: bool = False,
               keep_sim: bool = False) -> TreeResult:
    """Render trees in wind to ``out``.

    ``score`` binds drivers to the fields listed in the module docstring.
    ``regions`` adds masks for image tracks, on top of the scene's own
    ``trees``, ``sky`` and ``ground``. Every render with a score writes
    ``<out>.score.json``. The result carries the scene masks, the natural
    frequencies and, with ``keep_sim=True``, the simulated branch angles.
    """
    from ..video_io import VideoWriter, ffmpeg_path
    t0 = time.time()
    notes: list = []
    if codec == "h264" and ffmpeg_path() is None:
        codec = "mp4v"
        notes.append("ffmpeg not found: wrote mp4v (keyframe every 12 frames) "
                     "in place of all-intra H.264.")
    scene, specs = build_scene(preset_name, resolution, supersample, seed, wind, dynamics,
                               leaves, sun, sky, grass)
    masks = scene.masks()
    post_frame = None
    if score is not None:
        specs = _bind_score(score, specs)
        scene.sky, scene.leaves, scene.sun = specs["sky"], specs["leaves"], specs["sun"]
        from ..channels import FrameModulator
        mod = FrameModulator(score, {**masks, **(regions or {})})
        if mod:
            post_frame = mod.apply
        notes.extend(score.check(fps))
    bank = scene.oscillator_bank()
    sim = simulate(bank, duration_s, fps, specs["wind"], specs["trees"], specs["leaves"],
                   seed=seed)
    t = sim["t"]
    sun_i = _series(specs["sun"].intensity, t)
    cover = np.clip(_series(specs["sky"].cloud_cover, t), 0, 1)
    px_per_m = 0.9 * scene.ss          # canvas pixels of cloud drift per metre of wind run
    cloud_off = np.cumsum(_series(specs["sky"].cloud_speed_ms, t)) / fps * px_per_m
    outp = Path(out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    W, H = scene.W, scene.H
    with VideoWriter(outp, fps, (W, H), codec=codec) as wr:
        for k in range(t.size):
            img = scene.frame(k, sim, float(sun_i[k]), float(cover[k]), float(cloud_off[k]))
            if post_frame is not None:
                img = post_frame(img, float(t[k]))
            wr.write(np.ascontiguousarray(img))
            if progress and k % max(1, int(fps * 5)) == 0:
                print(f"  frame {k}/{t.size}", flush=True)
    dyn = specs["trees"]
    nat = dict(trunk_hz_12m=dyn.trunk_hz, twig_hz=dyn.twig_hz,
               trunk_hz_per_tree=[round(dyn.trunk_hz * (12.0 / p.structure.shape.height_m) ** 0.7, 3)
                                  for p in scene.pl])
    if score is not None:
        from ..score import write_sidecar
        write_sidecar(outp, score, generator="HNA.generation.trees", preset=preset_name,
                      duration_s=duration_s, fps=fps, resolution=list(resolution),
                      wind=specs["wind"], dynamics=specs["trees"], leaves=specs["leaves"],
                      sun=specs["sun"], sky=specs["sky"], seed=seed, codec=codec,
                      supersample=supersample, natural_hz=nat)
    res = TreeResult(out=str(outp), duration_s=float(duration_s), fps=float(fps),
                     resolution=(W, H), preset=preset_name, seed=seed, n_trees=len(scene.pl),
                     n_branches=sum(p.structure.n_branches for p in scene.pl),
                     n_leaves=sum(p.structure.n_leaves for p in scene.pl), natural_hz=nat,
                     masks=masks, notes=notes, render_s=time.time() - t0)
    if keep_sim:
        trunk_idx = [p.osc.start for p in scene.pl]
        res.sim = dict(t=t, speed=sim["speed"], trunk_theta=sim["theta"][:, trunk_idx],
                       theta=sim["theta"], osc=[p.osc for p in scene.pl],
                       branch_order=[p.structure.branch_order for p in scene.pl])
    return res
