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
sun.intensity      direct sunlight on leaves, bark and ground, and on the
                   sun flecks and light shafts of the forest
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

Eight further presets combine species, season and setting.

=================  ===================================================
preset             look
=================  ===================================================
leaf_closeup       one leafy bough near the lens, every leaf with its
                   midrib, in front of blurred foliage (close-up)
golden_canopy      looking up through a dense golden crown at a low
                   sun (close-up)
birch_grove        seven birches with white marked bark and small
                   hanging leaves that tremble
weeping_willow     one willow whose strands swing as pendulums
autumn_maple       one maple in red, orange and gold, shedding leaves
                   in the gusts onto a littered meadow
conifer_stand      spruces at three distances in drifting mist
forest_interior    trunks at depth in green haze, light shafts and
                   sun flecks on the forest floor
winter_oak         a bare oak on snow under a pale sky, in light
                   snowfall
=================  ===================================================

A preset is a combination of parameters. ``TreeShape`` holds the form of
a tree (``habit``, ``crown_shape``, ``leaf_shape``, ``leaf_arrangement``,
``leaf_hang``, ``leaf_stalk`` and the sizes), and ``species(name)``
returns the shapes of ``SPECIES`` (oak, birch, willow, maple, spruce,
pine, bare, bough). ``LEAF_PALETTES`` and ``BARK_COLORS`` hold colours by
species and season for ``Leaves``. ``Leaves.fall_rate``, ``Leaves.litter``
and ``Leaves.bark_marks``, ``Sun.warmth``, ``Sky.mist`` and
``Sky.snowfall`` set the season and the air. These six are fixed for a
clip.

The forest flecks, the light shafts and the blurred background of the
close-up follow a few oscillators that stand for boughs outside the frame
(0.4 to 0.9 Hz at the default ``trunk_hz``), driven by the same wind.
Willow strands swing at the pendulum frequency of their length (0.19 to
0.29 Hz for strands of 3 to 7 m). Flecks, shafts, blur discs and mist stay
free of repeats for any clip length. The cloud layer of the meadow wraps
after two frame widths of drift (237 s at 320 pixels of width and the
default cloud speed).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace, fields as dc_fields
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .structure import TreeShape, TreeStructure, grow_tree, SPECIES, species
from .dynamics import OscillatorBank, simulate, U_REF
from .render import Placement, Scene
from . import macros

__all__ = ["Wind", "Dynamics", "Leaves", "Sun", "Sky", "TreeShape", "TreeStructure",
           "grow_tree", "PRESETS", "preset", "build_scene", "synthesise", "TreeResult",
           "U_REF", "macros", "SPECIES", "species", "LEAF_PALETTES", "BARK_COLORS"]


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
    glint_color: Optional[Tuple[float, float, float]] = None   # sunlit highlight (pale green when None)
    bark_marks: float = 0.0          # density of dark marks across the bark, 1 for birch (static)
    fall_rate: float = 0.0           # leaves shed per second and tree in the strongest wind (static)
    litter: float = 0.0              # fallen leaves on the ground under the crowns, 0 to 1 (static)


@dataclass
class Sun:
    intensity: float = 1.0
    direction: Tuple[float, float] = (-0.55, 0.83)   # toward the sun, x right, y up
    warmth: float = 0.0              # colour of the direct light, 0 midday white to 1 golden hour (static)


@dataclass
class Sky:
    cloud_cover: float = 0.3
    cloud_speed_ms: float = 3.0
    zenith_color: Tuple[float, float, float] = (0.36, 0.56, 0.82)
    horizon_color: Tuple[float, float, float] = (0.80, 0.86, 0.91)
    sun_xy: Tuple[float, float] = (0.68, 0.22)      # canopy and forest scenes, fraction of the frame
    mist: float = 0.0                # haze between the depth layers, 0 clear to 1 dense (static)
    snowfall: float = 0.0            # falling snow, 0 none to 1 steady snowfall (static)


_STATIC = {"wind": {"corner_hz"}, "trees": {"trunk_hz", "twig_hz", "damping"},
           "leaves": {"bark_marks", "fall_rate", "litter"}, "sun": {"warmth"}, "sky": {"mist", "snowfall"}}

# Leaf colours by species and season (three or four variants per palette).
LEAF_PALETTES = {
    "summer": ((0.20, 0.36, 0.11), (0.27, 0.40, 0.11), (0.15, 0.31, 0.15)),
    "spring": ((0.36, 0.50, 0.14), (0.44, 0.56, 0.16), (0.29, 0.45, 0.15)),
    "birch": ((0.34, 0.47, 0.13), (0.42, 0.52, 0.14), (0.27, 0.42, 0.14)),
    "willow": ((0.33, 0.44, 0.17), (0.40, 0.49, 0.19), (0.27, 0.39, 0.17)),
    "conifer": ((0.09, 0.20, 0.13), (0.12, 0.24, 0.14), (0.07, 0.16, 0.12)),
    "autumn": ((0.72, 0.22, 0.07), (0.85, 0.42, 0.08), (0.88, 0.62, 0.12), (0.58, 0.14, 0.08)),
    "golden": ((0.80, 0.58, 0.10), (0.86, 0.68, 0.16), (0.70, 0.46, 0.08)),
}
BARK_COLORS = {"oak": (0.36, 0.30, 0.24), "birch": (0.88, 0.87, 0.82), "willow": (0.34, 0.30, 0.22),
               "conifer": (0.33, 0.25, 0.20), "maple": (0.30, 0.26, 0.23), "winter": (0.25, 0.22, 0.20)}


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


def _leaf_closeup(seed):
    # one leafy bough close to the lens, in front of blurred foliage
    return dict(
        background="bokeh",
        camera=dict(view_w_m=1.5, cx_m=0.72, cy_m=0.30, ground_frac=0.5, dof_frac=0.004),
        trees=[dict(shape=species("bough"), x_m=0.0, scale=1.0, fog=0.0, seed=seed + 12)],
        wind=Wind(speed_ms=3.0, turbulence=0.45),
        # with these values the 1.6 m bough sways at 0.9 Hz and its twigs at 3 Hz
        dynamics=Dynamics(trunk_hz=0.22, twig_hz=0.75, sway_gain=2.4),
        leaves=Leaves(flutter=0.7, colors=LEAF_PALETTES["spring"], bark_color=(0.30, 0.25, 0.18)),
        sky=Sky(cloud_cover=0.0))


def _golden_canopy(seed):
    # looking up through a dense crown at a low, warm sun
    shape = TreeShape(height_m=15.0, orders=5, leaf_size_m=0.24, leaves_per_twig=60,
                      leaf_spread=1.0, inner_leaves=0.7, leaf_orders=4, spread_deg=42.0,
                      gnarl_deg=11.0, crown_radii=(0.5, 0.42), trunk_width_m=0.7, smooth=6)
    return dict(background="canopy",
                camera=dict(view_w_m=8.5, cx_m=-0.6, cy_m=8.6, ground_frac=0.5),
                trees=[dict(shape=shape, x_m=0.0, scale=1.0, fog=0.0, seed=seed + 10)],
                wind=Wind(speed_ms=3.5, turbulence=0.5),
                leaves=Leaves(flutter=0.6, colors=LEAF_PALETTES["golden"]),
                dynamics=Dynamics(twig_hz=3.5),
                sun=Sun(warmth=0.55),
                sky=Sky(cloud_cover=0.0, zenith_color=(0.42, 0.55, 0.78),
                        horizon_color=(1.0, 0.86, 0.62), sun_xy=(0.36, 0.60)))


def _birch_grove(seed):
    rng = np.random.default_rng(seed + 31)
    trees = []
    for i, x in enumerate((-9.5, -3.0, 4.5, 10.5)):
        trees.append(dict(shape=species("birch", height_m=rng.uniform(11, 13), leaf_size_m=0.34,
                                        leaves_per_twig=10, orders=4),
                          x_m=float(x + rng.normal(0, 0.8)), base_frac=0.74, scale=0.6, fog=0.16,
                          seed=seed + 70 + i))
    for i, (x, lean) in enumerate(((-6.2, -2.0), (0.6, 1.0), (6.6, 3.0))):
        trees.append(dict(shape=species("birch", height_m=rng.uniform(12, 14), lean_deg=lean),
                          x_m=float(x + rng.normal(0, 0.4)), base_frac=0.90 + 0.02 * i, scale=1.0,
                          fog=0.0, seed=seed + 80 + i))
    return dict(background="meadow",
                camera=dict(view_w_m=23.0, cx_m=0.0, ground_frac=0.90, horizon_frac=0.66),
                trees=trees, wind=Wind(speed_ms=3.0, turbulence=0.5),
                leaves=Leaves(flutter=1.2, colors=LEAF_PALETTES["birch"],
                              bark_color=BARK_COLORS["birch"], bark_marks=1.0),
                dynamics=Dynamics(twig_hz=3.5), sky=Sky(cloud_cover=0.25))


def _weeping_willow(seed):
    return dict(background="meadow",
                camera=dict(view_w_m=24.0, cx_m=0.0, ground_frac=0.88, horizon_frac=0.66),
                trees=[dict(shape=species("willow"), x_m=0.0, scale=1.0, fog=0.0, seed=seed + 4)],
                wind=Wind(speed_ms=3.2, turbulence=0.55),
                leaves=Leaves(flutter=0.5, colors=LEAF_PALETTES["willow"],
                              bark_color=BARK_COLORS["willow"]),
                dynamics=Dynamics(twig_hz=3.0), sky=Sky(cloud_cover=0.35))


def _autumn_maple(seed):
    return dict(background="meadow",
                camera=dict(view_w_m=25.0, cx_m=0.0, ground_frac=0.86, horizon_frac=0.66),
                trees=[dict(shape=species("maple"), x_m=0.0, scale=1.0, fog=0.0, seed=seed + 7)],
                wind=Wind(speed_ms=3.8, turbulence=0.6),
                leaves=Leaves(flutter=0.4, colors=LEAF_PALETTES["autumn"],
                              bark_color=BARK_COLORS["maple"], grass_color=(0.40, 0.41, 0.17),
                              glint_color=(0.98, 0.74, 0.30), fall_rate=5.0, litter=1.0),
                dynamics=Dynamics(twig_hz=3.0), sun=Sun(warmth=0.35),
                sky=Sky(cloud_cover=0.2, zenith_color=(0.36, 0.52, 0.78),
                        horizon_color=(0.88, 0.86, 0.80)))


def _conifer_stand(seed):
    rng = np.random.default_rng(seed + 41)
    trees = []
    for i, x in enumerate(np.linspace(-21, 21, 9)):
        trees.append(dict(shape=species("spruce", height_m=rng.uniform(17, 23), whorls=11,
                                        leaves_per_twig=7, leaf_size_m=1.0, orders=1),
                          x_m=float(x + rng.normal(0, 1.2)), base_frac=0.675, scale=0.40, fog=0.72,
                          seed=seed + 100 + i))
    for i, x in enumerate((-15.5, -8.0, 1.5, 9.5, 16.5)):
        trees.append(dict(shape=species("spruce", height_m=rng.uniform(17, 22), whorls=13,
                                        leaves_per_twig=9, leaf_size_m=0.7),
                          x_m=float(x + rng.normal(0, 1.0)), base_frac=0.76, scale=0.62, fog=0.42,
                          seed=seed + 120 + i))
    for i, x in enumerate((-11.0, 5.0, 13.5)):
        trees.append(dict(shape=species("spruce", height_m=rng.uniform(17, 21)),
                          x_m=float(x + rng.normal(0, 0.8)), base_frac=0.93 + 0.015 * i, scale=1.0,
                          fog=0.0, seed=seed + 140 + i))
    return dict(background="meadow",
                camera=dict(view_w_m=36.0, cx_m=0.0, ground_frac=0.93, horizon_frac=0.66),
                trees=trees, wind=Wind(speed_ms=3.5, turbulence=0.5),
                leaves=Leaves(flutter=0.25, colors=LEAF_PALETTES["conifer"],
                              bark_color=BARK_COLORS["conifer"], grass_color=(0.27, 0.34, 0.19),
                              glint_color=(0.42, 0.55, 0.40)),
                dynamics=Dynamics(twig_hz=2.5),
                sky=Sky(cloud_cover=0.0, zenith_color=(0.60, 0.66, 0.70),
                        horizon_color=(0.83, 0.86, 0.87), mist=0.8))


def _forest_interior(seed):
    rng = np.random.default_rng(seed + 51)
    trees = []
    for i, x in enumerate((-7.5, -1.5, 5.5)):
        trees.append(dict(shape=TreeShape(height_m=rng.uniform(13, 15), trunk_frac=0.42,
                                          trunk_width_m=0.55, orders=4, leaf_size_m=0.6,
                                          leaves_per_twig=10, crown_radii=(0.36, 0.34),
                                          crown_center=(0.0, 0.70), trunk_laterals=0.0),
                          x_m=float(x + rng.normal(0, 0.6)), base_frac=0.75, scale=0.55, fog=0.34,
                          seed=seed + 160 + i))
    for i, (x, lean) in enumerate(((-5.2, -2.0), (3.4, 1.5), (8.3, -1.0))):
        trees.append(dict(shape=TreeShape(height_m=rng.uniform(15, 17), trunk_frac=0.46,
                                          trunk_width_m=0.8, lean_deg=lean, leaf_size_m=0.36,
                                          leaves_per_twig=18, crown_radii=(0.44, 0.34),
                                          crown_center=(0.0, 0.72), trunk_laterals=0.0),
                          x_m=float(x + rng.normal(0, 0.4)), base_frac=0.86 + 0.05 * i, scale=1.0,
                          fog=0.0, seed=seed + 170 + i))
    for i, x in enumerate((-8.0, -0.8, 6.2)):
        trees.append(dict(shape=TreeShape(height_m=rng.uniform(2.6, 3.6), trunk_frac=0.3,
                                          trunk_width_m=0.07, orders=3, leaf_size_m=0.26,
                                          leaves_per_twig=14, crown_radii=(0.42, 0.42)),
                          x_m=float(x + rng.normal(0, 0.5)), base_frac=0.90 + 0.03 * i, scale=1.0,
                          fog=0.0, seed=seed + 180 + i))
    return dict(background="forest",
                camera=dict(view_w_m=17.0, cx_m=0.0, ground_frac=0.82, horizon_frac=0.72),
                trees=trees, wind=Wind(speed_ms=3.0, turbulence=0.6),
                leaves=Leaves(flutter=0.4, colors=LEAF_PALETTES["summer"],
                              bark_color=(0.30, 0.26, 0.21), grass_color=(0.36, 0.30, 0.18)),
                dynamics=Dynamics(twig_hz=3.0),
                sky=Sky(cloud_cover=0.0, zenith_color=(0.30, 0.40, 0.22),
                        horizon_color=(0.84, 0.90, 0.66), sun_xy=(0.30, -0.35), mist=0.8))


def _winter_oak(seed):
    return dict(background="meadow", grass=False,
                camera=dict(view_w_m=27.0, cx_m=0.0, ground_frac=0.86, horizon_frac=0.66),
                trees=[dict(shape=species("bare"), x_m=0.0, scale=1.0, fog=0.0, seed=seed + 15)],
                wind=Wind(speed_ms=5.0, turbulence=0.6),
                leaves=Leaves(flutter=0.2, bark_color=BARK_COLORS["winter"],
                              grass_color=(0.90, 0.92, 0.96)),
                dynamics=Dynamics(twig_hz=3.0),
                sky=Sky(cloud_cover=0.55, zenith_color=(0.62, 0.69, 0.78),
                        horizon_color=(0.90, 0.91, 0.92), mist=0.35, snowfall=0.6))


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
           "grove_fluttering": _tuned(_grove, _FLUTTERING),
           "leaf_closeup": _leaf_closeup, "golden_canopy": _golden_canopy,
           "birch_grove": _birch_grove, "weeping_willow": _weeping_willow,
           "autumn_maple": _autumn_maple, "conifer_stand": _conifer_stand,
           "forest_interior": _forest_interior, "winter_oak": _winter_oak}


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
                 leaves=leaves or pr.get("leaves") or Leaves(), sun=sun or pr.get("sun") or Sun(),
                 sky=sky or pr["sky"])
    light = tuple(specs["sun"].direction)
    cam = pr["camera"]
    W2, H2 = resolution[0] * supersample, resolution[1] * supersample
    px_m = W2 / cam["view_w_m"]
    cy = (cam.get("ground_frac", 0.88) - 0.5) * H2 / px_m + cam.get("cy_m", 0.0)
    pls = []
    for t in pr["trees"]:
        st = grow_tree(t["shape"], seed=t["seed"],
                       n_hues=len(t.get("colors") or specs["leaves"].colors), light_dir=light)
        y_m = t.get("y_m", 0.0)
        if "base_frac" in t:
            y_m = cy - (t["base_frac"] * H2 - H2 / 2) / px_m
        pls.append(Placement(st, x_m=t["x_m"], y_m=y_m, scale=t["scale"], fog=t["fog"],
                             colors=t.get("colors"), bark_color=t.get("bark_color")))
    scene = Scene(pls, pr["camera"], pr["background"], resolution, supersample,
                  sky=specs["sky"], leaves=specs["leaves"], sun=specs["sun"],
                  dynamics=specs["trees"], seed=seed, grass=grass and pr.get("grass", True))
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
