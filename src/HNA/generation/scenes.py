"""One interface for every rendered scene.

    from HNA.generation.scenes import render_scene, list_scenes

    render_scene("fire", "fire.mp4", duration_s=20, score=score)
    render_scene("sea", "sea.mp4", duration_s=20, f_p_hz=0.12)
    render_scene("trees", "trees.mp4", preset_name="grove")

The shared arguments are the output path, duration, frame rate, resolution,
score, image regions, seed and codec. Anything else goes to the scene as
keyword arguments. The result has the same fields for every scene, with the
scene's own result in ``native``.

Shared parameters
-----------------
Some properties exist in every scene, and a score can address them by one
name. A shared target is a multiplier of the scene's own setting, so 1 leaves
the scene as its preset defines it and the same track gives the same relative
modulation in any scene::

    score = Score(20, 30).add("light.intensity", Sine(0.2), base=1.0, depth=0.3)
    render_scene("sea", "sea.mp4", score=score)      # sun.intensity   1.0 +/- 0.3
    render_scene("fire", "fire.mp4", score=score)    # fire.brightness 1.0 +/- 0.3

==================== ================================================ =====================
shared target        meaning                                          scenes
==================== ================================================ =====================
``light.intensity``  amount of light from the main source             sea, fire, trees, water, sky, grass, rain
``motion.turbulence`` irregular, small-scale movement                 fire, trees, water, sky, grass, rain
``wind.strength``    wind acting on the scene                         fire, trees, water, sky, grass, rain
``image.<op>``       gain, warmth, contrast, saturation of the frame  all (absolute values)
==================== ================================================ =====================

``scene_info(name).shared`` lists what a scene supports and the scene's own
parameter each shared target moves. ``render_scene`` raises for a shared
target the scene lacks, and names the alternatives.

A scene keeps every parameter of its own (``fire.puff_hz``,
``trees.freq_scale``, ``components[1].amplitude_m``, ``sky.cloud_cover``).
Those targets are used as before, in absolute units, and a score can mix
shared and scene-specific targets.

A new scene registers a function with the shared arguments, the prefixes of
its own targets, and the shared targets it supports::

    from HNA.generation.scenes import register_scene, SceneResult

    @register_scene("rain", targets=("rain.", "image."), description="...",
                    shared={"light.intensity": "rain.sky_light",
                            "motion.turbulence": "rain.gustiness"},
                    defaults=lambda **kw: {"rain.sky_light": 1.0, "rain.gustiness": 0.4})
    def _rain(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
        ...
        return SceneResult("rain", str(out), duration_s, fps, resolution, seed)

``defaults(**scene_params)`` returns the value each mapped parameter has in
the scene as it will be rendered, which the multiplier scales.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

__all__ = ["SceneResult", "SceneSpec", "register_scene", "list_scenes", "scene_info",
           "render_scene", "SHARED_TARGETS", "resolve_score"]

#: shared score targets and what they mean (multipliers of the scene's own setting)
SHARED_TARGETS = {
    "light.intensity": "amount of light from the main source",
    "motion.turbulence": "irregular, small-scale movement",
    "wind.strength": "wind acting on the scene",
}


@dataclass
class SceneResult:
    scene: str
    out: str
    duration_s: float
    fps: float
    resolution: Tuple[int, int]
    seed: int
    native: object = field(default=None, repr=False)
    notes: list = field(default_factory=list)


@dataclass(frozen=True)
class SceneSpec:
    name: str
    render: Callable
    targets: Tuple[str, ...]       # prefixes of the score targets the scene accepts
    description: str = ""
    shared: Dict[str, str] = field(default_factory=dict)   # shared target -> the scene's own target
    defaults: Optional[Callable] = None                    # (**scene_params) -> {own target: value}


_SCENES: Dict[str, SceneSpec] = {}


def register_scene(name: str, targets: Tuple[str, ...] = ("image.",), description: str = "",
                   shared: Optional[Dict[str, str]] = None, defaults: Optional[Callable] = None):
    shared = dict(shared or {})
    unknown = set(shared) - set(SHARED_TARGETS)
    if unknown:
        raise ValueError(f"unknown shared targets {sorted(unknown)}, known: {sorted(SHARED_TARGETS)}")
    if shared and defaults is None:
        raise ValueError("a scene with shared targets needs defaults(**scene_params)")

    def deco(fn):
        _SCENES[name] = SceneSpec(name, fn, tuple(targets), description, shared, defaults)
        return fn
    return deco


def resolve_score(name: str, score, **scene_params):
    """The score with shared targets replaced by the scene's own.

    A shared track ``base + depth * driver`` becomes a track on the mapped
    parameter with ``base``, ``depth``, ``lo`` and ``hi`` multiplied by the
    scene's value of that parameter. Its ``label`` keeps the shared name.
    Scene-specific tracks pass through. Returns ``(score, notes)``.
    """
    from .score import Score, Track
    spec = scene_info(name)
    if score is None or not any(tr.target in SHARED_TARGETS for tr in score.tracks):
        return score, []
    native = spec.defaults(**scene_params) if spec.defaults else {}
    tracks, notes = [], []
    taken = {tr.target for tr in score.tracks}
    for tr in score.tracks:
        if tr.target not in SHARED_TARGETS:
            tracks.append(tr)
            continue
        if tr.target not in spec.shared:
            raise ValueError(f"scene {name!r} has no shared target {tr.target!r} "
                             f"(it supports {sorted(spec.shared)}, and its own targets start with {spec.targets})")
        own = spec.shared[tr.target]
        if own in taken:
            raise ValueError(f"{tr.target} and {own} address the same parameter of scene {name!r}")
        ref = float(native[own])
        if ref == 0:
            raise ValueError(f"{tr.target}: {own} is 0 in this scene, so a multiplier has no effect. "
                             f"Set {own} directly.")
        tracks.append(Track(own, tr.driver, tr.base * ref, tr.depth * ref,
                            None if tr.lo is None else tr.lo * ref,
                            None if tr.hi is None else tr.hi * ref, tr.label or tr.target))
        notes.append(f"{tr.target} -> {own} (scene value {ref:g})")
    return Score(score.duration_s, score.fps, tracks, dict(score.meta, shared=notes)), notes


def list_scenes() -> List[str]:
    return list(_SCENES)


def scene_info(name: str) -> SceneSpec:
    try:
        return _SCENES[name]
    except KeyError:
        raise KeyError(f"unknown scene {name!r}, known: {sorted(_SCENES)}") from None


def render_scene(name: str, out, duration_s: float = 10.0, fps: float = 30.0,
                 resolution: Tuple[int, int] = (640, 360), score=None,
                 regions: Optional[dict] = None, seed: int = 0, codec: str = "h264",
                 **scene_params) -> SceneResult:
    """Render the scene ``name`` to ``out``.

    Score targets are checked against the prefixes the scene accepts before
    rendering starts.
    """
    spec = scene_info(name)
    notes: list = []
    if score is not None:
        score, notes = resolve_score(name, score, seed=seed, **scene_params)
        bad = [t.target for t in score.tracks if not t.target.startswith(spec.targets)]
        if bad:
            raise ValueError(f"scene {name!r} accepts targets starting with {spec.targets} "
                             f"and the shared targets {sorted(spec.shared)}, got {bad}")
    res = spec.render(out, duration_s=duration_s, fps=fps, resolution=tuple(resolution),
                      score=score, regions=regions, seed=seed, codec=codec, **scene_params)
    res.notes = list(res.notes) + notes
    return res


def _sea_defaults(sun=None, water=None, **kw):
    from . import sea
    return {"sun.intensity": (sun or sea.Sun()).intensity}


def _fire_defaults(preset="campfire", flame=None, **kw):
    from . import fire
    fl = flame if flame is not None else fire.get(preset)[0]
    return {"fire.brightness": fl.brightness, "fire.turbulence": fl.turbulence, "fire.sway": fl.sway}


def _trees_defaults(preset_name="single_tree", wind=None, sun=None, seed=0, **kw):
    from . import trees
    w = wind or trees.preset(preset_name, seed)["wind"]
    return {"sun.intensity": (sun or trees.Sun()).intensity,
            "wind.turbulence": w.turbulence, "wind.speed_ms": w.speed_ms}


@register_scene("sea", targets=("water.", "sun.", "sky.", "camera.", "components[", "image.", "time."),
                description="FFT ocean with a set peak wave frequency (f_p_hz), optional audio",
                shared={"light.intensity": "sun.intensity"},
                defaults=_sea_defaults)
def _sea(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
    from . import sea
    kw.setdefault("progress", False)
    r = sea.synthesise(str(out), duration_s=duration_s, fps=fps, resolution=resolution,
                       score=score, regions=regions, seed=seed, codec=codec, **kw)
    return SceneResult("sea", r.out_mp4, r.duration_s, r.fps, tuple(r.resolution), r.seed, r, list(r.notes))


@register_scene("fire", targets=("fire.", "scene.", "image."),
                description="Procedural fire (presets woodfire, hearth, log_closeup, flame_curtain, bonfire, "
                            "glowing_embers, campfire, fireplace, candle, blue_burner, spirit_bowl)",
                shared={"light.intensity": "fire.brightness", "motion.turbulence": "fire.turbulence",
                        "wind.strength": "fire.sway"},
                defaults=_fire_defaults)
def _fire(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
    from . import fire
    r = fire.synthesise(str(out), duration_s=duration_s, fps=fps, resolution=resolution,
                        score=score, regions=regions, seed=seed, codec=codec, **kw)
    return SceneResult("fire", r.out, r.duration_s, r.fps, tuple(r.resolution), r.seed, r, list(r.notes))


@register_scene("trees", targets=("wind.", "trees.", "leaves.", "sun.", "sky.", "image."),
                description="Procedural trees in wind (presets single_tree, grove, canopy_closeup, leaf_closeup, "
                            "golden_canopy, birch_grove, weeping_willow, autumn_maple, conifer_stand, "
                            "forest_interior, winter_oak)",
                shared={"light.intensity": "sun.intensity", "motion.turbulence": "wind.turbulence",
                        "wind.strength": "wind.speed_ms"},
                defaults=_trees_defaults)
def _trees(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
    from . import trees
    r = trees.synthesise(str(out), duration_s=duration_s, fps=fps, resolution=resolution,
                         score=score, regions=regions, seed=seed, codec=codec, **kw)
    return SceneResult("trees", r.out, r.duration_s, r.fps, tuple(r.resolution), r.seed, r, list(r.notes))


def _water_defaults(preset="pebble_pool", water=None, light=None, **kw):
    from . import water as _w
    pw, pl, _, _ = _w.get(preset)
    wt, lt = water or pw, light or pl
    return {"light.sun_intensity": lt.sun_intensity, "water.steepness": wt.steepness,
            "water.flow_ms": wt.flow_ms}


@register_scene("water", targets=("water.", "light.sun", "light.sky", "light.caustics", "light.reflection",
                                  "light.canopy", "light.clouds", "light.glints", "light.exposure", "image."),
                description="Clear shallow water from above (presets granite_ripples, golden_sand, "
                            "pebble_pool, slate_film, blue_rapids, murky_shallow)",
                shared={"light.intensity": "light.sun_intensity", "motion.turbulence": "water.steepness",
                        "wind.strength": "water.flow_ms"},
                defaults=_water_defaults)
def _water(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
    from . import water
    r = water.synthesise(str(out), duration_s=duration_s, fps=fps, resolution=resolution,
                         score=score, regions=regions, seed=seed, codec=codec, **kw)
    return SceneResult("water", r.out, r.duration_s, r.fps, tuple(r.resolution), r.seed, r, list(r.notes))


def _sky_defaults(preset="cumulus", clouds=None, sun=None, **kw):
    from . import sky as _s
    pc, ps, _, _ = _s.get(preset)
    c, s = clouds or pc, sun or ps
    return {"sun.intensity": s.intensity, "clouds.evolution": c.evolution, "clouds.wind_ms": c.wind_ms}


@register_scene("sky", targets=("clouds.", "sun.", "air.", "image."),
                description="Clouds that drift and change, and the sun behind them (presets cumulus, "
                            "overcast_breaking, sunset, cirrus, overhead_closeup)",
                shared={"light.intensity": "sun.intensity", "motion.turbulence": "clouds.evolution",
                        "wind.strength": "clouds.wind_ms"},
                defaults=_sky_defaults)
def _sky(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
    from . import sky
    r = sky.synthesise(str(out), duration_s=duration_s, fps=fps, resolution=resolution,
                       score=score, regions=regions, seed=seed, codec=codec, **kw)
    return SceneResult("sky", r.out, r.duration_s, r.fps, tuple(r.resolution), r.seed, r, list(r.notes))


def _grass_defaults(preset="meadow", wind=None, sun=None, **kw):
    from . import grass as _g
    pw, _, ps, _ = _g.get(preset)
    w, s = wind or pw, sun or ps
    return {"sun.intensity": s.intensity, "wind.gustiness": w.gustiness, "wind.speed_ms": w.speed_ms}


@register_scene("grass", targets=("wind.", "grass.", "sun.", "image."),
                description="Grass in wind with gust waves (presets meadow, wheat_field, flower_meadow, "
                            "blades_closeup, wheat_ears_closeup)",
                shared={"light.intensity": "sun.intensity", "motion.turbulence": "wind.gustiness",
                        "wind.strength": "wind.speed_ms"},
                defaults=_grass_defaults)
def _grass(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
    from . import grass
    r = grass.synthesise(str(out), duration_s=duration_s, fps=fps, resolution=resolution,
                         score=score, regions=regions, seed=seed, codec=codec, **kw)
    return SceneResult("grass", r.out, r.duration_s, r.fps, tuple(r.resolution), r.seed, r, list(r.notes))


def _rain_defaults(preset="pond", rain=None, sky=None, **kw):
    from . import rain as _r
    pr, _, ps, _ = _r.get(preset)
    rn, sk = rain or pr, sky or ps
    return {"sky.intensity": sk.intensity, "rain.rate": rn.rate, "rain.slant_deg": rn.slant_deg}


@register_scene("rain", targets=("rain.", "pond.", "sky.", "image."),
                description="Rain as rings on water, falling streaks or drops on a pane (presets pond, "
                            "puddle, downpour, dark_streaks, window_pane)",
                shared={"light.intensity": "sky.intensity", "motion.turbulence": "rain.rate",
                        "wind.strength": "rain.slant_deg"},
                defaults=_rain_defaults)
def _rain(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
    from . import rain
    r = rain.synthesise(str(out), duration_s=duration_s, fps=fps, resolution=resolution,
                        score=score, regions=regions, seed=seed, codec=codec, **kw)
    return SceneResult("rain", r.out, r.duration_s, r.fps, tuple(r.resolution), r.seed, r, list(r.notes))


def _plants3d_defaults(preset="birch_grove", wind=None, sun=None, **kw):
    from . import blender3d as _b
    w = wind or _b.PRESETS[preset]["wind"]
    s = sun or _b.Sun()
    return {"sun.intensity": s.intensity, "wind.speed_ms": w.speed_ms, "wind.turbulence": w.turbulence}


@register_scene("plants3d", targets=("wind.", "leaves.", "sun.", "image."),
                description="Birches and a meadow in 3D, wind from the toolbox's physics, rendered by Blender "
                            "(presets birch_grove, meadow)",
                shared={"light.intensity": "sun.intensity", "motion.turbulence": "wind.turbulence",
                        "wind.strength": "wind.speed_ms"},
                defaults=_plants3d_defaults)
def _plants3d(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
    from . import blender3d
    r = blender3d.synthesise(str(out), duration_s=duration_s, fps=fps, resolution=resolution,
                             score=score, regions=regions, seed=seed, codec=codec, **kw)
    return SceneResult("plants3d", r.out, r.duration_s, r.fps, tuple(r.resolution), r.seed, r, list(r.notes))
