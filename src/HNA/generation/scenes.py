"""One interface for every rendered scene.

    from HNA.generation.scenes import render_scene, list_scenes

    render_scene("fire", "fire.mp4", duration_s=20, score=score)
    render_scene("sea", "sea.mp4", duration_s=20, f_p_hz=0.12)
    render_scene("trees", "trees.mp4", preset_name="grove")

The shared arguments are the output path, duration, frame rate, resolution,
score, image regions, seed and codec. Anything else goes to the scene as
keyword arguments. The result has the same fields for every scene, with the
scene's own result in ``native``.

A new scene registers a function with those shared arguments::

    from HNA.generation.scenes import register_scene, SceneResult

    @register_scene("rain", targets=("rain.", "image."), description="...")
    def _rain(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
        ...
        return SceneResult("rain", str(out), duration_s, fps, resolution, seed)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

__all__ = ["SceneResult", "SceneSpec", "register_scene", "list_scenes", "scene_info",
           "render_scene"]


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


_SCENES: Dict[str, SceneSpec] = {}


def register_scene(name: str, targets: Tuple[str, ...] = ("image.",), description: str = ""):
    def deco(fn):
        _SCENES[name] = SceneSpec(name, fn, tuple(targets), description)
        return fn
    return deco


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
    if score is not None:
        bad = [t.target for t in score.tracks if not t.target.startswith(spec.targets)]
        if bad:
            raise ValueError(f"scene {name!r} accepts targets starting with {spec.targets}, got {bad}")
    return spec.render(out, duration_s=duration_s, fps=fps, resolution=tuple(resolution),
                       score=score, regions=regions, seed=seed, codec=codec, **scene_params)


@register_scene("sea", targets=("water.", "sun.", "sky.", "camera.", "components[", "image.", "time."),
                description="FFT ocean with a set peak wave frequency (f_p_hz), optional audio")
def _sea(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
    from . import sea
    kw.setdefault("progress", False)
    r = sea.synthesise(str(out), duration_s=duration_s, fps=fps, resolution=resolution,
                       score=score, regions=regions, seed=seed, codec=codec, **kw)
    return SceneResult("sea", r.out_mp4, r.duration_s, r.fps, tuple(r.resolution), r.seed, r, list(r.notes))


@register_scene("fire", targets=("fire.", "scene.", "image."),
                description="Procedural fire (presets campfire, fireplace, candle)")
def _fire(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
    from . import fire
    r = fire.synthesise(str(out), duration_s=duration_s, fps=fps, resolution=resolution,
                        score=score, regions=regions, seed=seed, codec=codec, **kw)
    return SceneResult("fire", r.out, r.duration_s, r.fps, tuple(r.resolution), r.seed, r, list(r.notes))


@register_scene("trees", targets=("wind.", "trees.", "leaves.", "sun.", "sky.", "image."),
                description="Procedural trees in wind (presets single_tree, grove, canopy_closeup)")
def _trees(out, duration_s, fps, resolution, score, regions, seed, codec, **kw):
    from . import trees
    r = trees.synthesise(str(out), duration_s=duration_s, fps=fps, resolution=resolution,
                         score=score, regions=regions, seed=seed, codec=codec, **kw)
    return SceneResult("trees", r.out, r.duration_s, r.fps, tuple(r.resolution), r.seed, r, list(r.notes))
