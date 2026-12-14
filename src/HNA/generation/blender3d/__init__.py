"""
HNA.generation.blender3d: plants in 3D, rendered by Blender from the toolbox's own wind physics.

The toolbox builds every plant as a mesh in numpy (``geom``): birches with a
leader, ascending branches, hanging twigs and single leaves, and a meadow of
grass blades. It computes the wind for every frame (``drive``): damped
oscillators for trunk, branches and twigs, each loaded by the drag of the
wind at its own place, with gusts that arrive later downwind, and a gust
field over the grass that travels with the wind. Blender only places the
vertices of each frame and renders the picture with Cycles on the GPU
(``blender_job.py``), so the statistics of the motion are set here and the
look comes from physically based light.

Score targets, per frame:

=================  ==================================================
wind.speed_ms      mean wind speed (m/s)
wind.gust_ms       added wind speed (m/s), for a driver on top of the mean
wind.turbulence    turbulence intensity of the natural gusts
leaves.flutter     multiplies the flutter of leaves and grass
sun.intensity      direct sunlight (the sky light stays)
image.*            frame operations (``HNA.generation.channels``)
=================  ==================================================

Presets: ``birch_grove`` (birches at several distances on a meadow, a tree
line behind) and ``meadow`` (grass to a distant tree line, gust waves).

Blender is found through ``HNA_BLENDER`` or the folder
``~/tools/blender/blender-*``. A frame takes 5 to 9 s at 960 by 540 with 48
samples on an RTX 4090 laptop GPU.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time as _time
from dataclasses import dataclass, field, replace, fields as dc_fields
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from . import drive, geom

__all__ = ["Wind", "Leaves", "Sun", "PRESETS", "find_blender", "build_job", "synthesise", "Blender3DResult"]


@dataclass
class Wind:
    speed_ms: float = 4.0
    gust_ms: float = 0.0
    turbulence: float = 0.35


@dataclass
class Leaves:
    flutter: float = 1.0


@dataclass
class Sun:
    intensity: float = 1.0


PRESETS = {
    "birch_grove": dict(wind=Wind(4.0, 0.0, 0.35)),
    "meadow": dict(wind=Wind(4.5, 0.0, 0.4)),
}


@dataclass
class Blender3DResult:
    out: str
    duration_s: float
    fps: float
    resolution: Tuple[int, int]
    seed: int
    seconds: float
    notes: list = field(default_factory=list)


def find_blender() -> str:
    """Path of the Blender executable: ``HNA_BLENDER`` or the newest ``~/tools/blender/blender-*``."""
    env = os.environ.get("HNA_BLENDER")
    if env and Path(env).exists():
        return env
    base = Path.home() / "tools" / "blender"
    exes = sorted(base.glob("blender-*/blender.exe")) + sorted(base.glob("blender-*/blender"))
    if exes:
        return str(exes[-1])
    found = shutil.which("blender")
    if found:
        return found
    raise FileNotFoundError("Blender not found. Set HNA_BLENDER to blender.exe.")


def _tracks(score, n: int, fps: float, wind: Wind, leaves: Leaves, sun: Sun) -> Dict[str, np.ndarray]:
    t = np.arange(n) / fps
    specs = dict(wind=wind, leaves=leaves, sun=sun)
    out = {f"{g}.{f.name}": np.full(n, float(getattr(specs[g], f.name)))
           for g in specs for f in dc_fields(specs[g])}
    if score is not None:
        for tr in score.tracks:
            if tr.target.startswith("image."):
                continue
            if tr.target not in out:
                raise ValueError(f"unknown target {tr.target!r} for blender3d (targets: {sorted(out)})")
            out[tr.target] = np.asarray(tr(t), float)
    return out


def build_job(preset: str, out, duration_s: float, fps: float, score=None, seed: int = 0,
              wind: Optional[Wind] = None, leaves: Optional[Leaves] = None, sun: Optional[Sun] = None) -> Path:
    """Geometry and per-frame drive of a clip, written to ``out`` (.npz)."""
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}, known: {sorted(PRESETS)}")
    n = int(round(duration_s * fps))
    tr = _tracks(score, n, fps, wind or PRESETS[preset]["wind"], leaves or Leaves(), sun or Sun())
    U = np.maximum(tr["wind.speed_ms"] + tr["wind.gust_ms"], 0.0)
    T = np.maximum(tr["wind.turbulence"], 0.0)
    F = np.maximum(tr["leaves.flutter"], 0.0)
    S = np.maximum(tr["sun.intensity"], 0.0)
    arrays, trees = {}, []
    if preset == "birch_grove":
        cam = dict(loc=(0.0, -6.0, 1.5), rot_deg=(95.0, 0.0, 0.0), lens=24.0)
        spots = [(-7.5, 9.0, 15.5), (3.0, 27.0, 16.5), (13.0, 19.0, 14.0), (-19.0, 35.0, 15.5), (9.5, 44.0, 15.0),
                 (25.0, 31.0, 14.5), (-4.0, 58.0, 16.0)]
        grass = geom.grass_field(380000, None, (0.0, -6.0), seed, near=0.8, far=140.0, fov_deg=80,
                                 heading_deg=90.0, length=(0.25, 0.55))
    else:
        cam = dict(loc=(0.0, -2.0, 1.75), rot_deg=(81.0, 0.0, 0.0), lens=30.0)
        spots = [(-24.0, 95.0, 13.0), (-14.0, 100.0, 12.0), (30.0, 110.0, 14.0)]
        grass = geom.grass_field(460000, None, (0.0, -2.0), seed, near=1.2, far=140.0, fov_deg=72,
                                 heading_deg=90.0, length=(0.22, 0.48))
    for i, (x, y, h) in enumerate(spots):
        g = geom.grow_birch(seed + 11 * i, height=h, leaf_density=2.2, leaf_len=0.10)
        d = drive.tree_drive(g, x, U, T, F, fps, seed + 101 * i)
        for part in ("bark", "leaves"):
            for k, v in g[part].items():
                arrays[f"t{i}_{part}_{k}"] = v
        for k in ("pivot", "axis"):
            arrays[f"t{i}_{k}"] = g[k]
        for k, v in d.items():
            arrays[f"t{i}_d_{k}"] = v
        trees.append(dict(x=x, y=y, h=h, rot=float(np.random.default_rng(i).uniform(0, 360))))
    rngc = np.random.default_rng(seed + 999)
    copies = [dict(src=int(rngc.integers(0, min(3, len(spots)))), x=float(x), y=float(rngc.uniform(120, 175)),
                   rot=float(rngc.uniform(0, 360)), scale=float(rngc.uniform(0.85, 1.25)))
              for x in np.linspace(-170, 170, 70) + rngc.normal(0, 2.5, 70)]
    for k, v in grass.items():
        if isinstance(v, np.ndarray):
            arrays[f"g_{k}"] = v
    arrays["g_phase"] = (np.cumsum(U) / fps).astype(np.float32)
    arrays["g_amp"] = (0.55 * (U / drive.U_REF) ** 2).astype(np.float32)
    arrays["g_flutter"] = (0.12 * (U / drive.U_REF) * F).astype(np.float32)
    arrays["sun"] = S.astype(np.float32)
    arrays["leaf_amp"] = (0.35 * (U / drive.U_REF) ** 2 * F).astype(np.float32)
    meta = dict(copies=copies, look=preset, fps=fps, n=n, cam=cam, trees=trees, segs=int(grass["segs"]), seed=seed)
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    out = Path(out)
    np.savez(out, **arrays)
    return out


def synthesise(out, preset: str = "birch_grove", duration_s: float = 10.0, fps: float = 30.0,
               resolution: Tuple[int, int] = (960, 540), score=None, regions: Optional[dict] = None,
               seed: int = 0, codec: str = "h264", samples: int = 48, workdir=None, keep_frames: bool = False,
               progress: bool = False, **kw) -> Blender3DResult:
    """Render a clip with Blender. Frames go to a work folder, then into ``out``."""
    from ..video_io import VideoWriter
    t0 = _time.perf_counter()
    out = Path(out)
    work = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="hna_b3d_"))
    work.mkdir(parents=True, exist_ok=True)
    job = build_job(preset, work / "job.npz", duration_s, fps, score, seed, **kw)
    frames = work / "frames"
    script = Path(__file__).with_name("blender_job.py")
    cmd = [find_blender(), "--background", "--factory-startup", "--python", str(script), "--",
           str(job), str(frames), "0", "-1", str(samples), f"{resolution[0]}x{resolution[1]}"]
    proc = subprocess.run(cmd, capture_output=not progress, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Blender failed ({proc.returncode}): {(proc.stderr or '')[-2000:]}")
    post = None
    notes = []
    if score is not None:
        from ..channels import FrameModulator
        mod = FrameModulator(score, regions)
        if mod:
            post = mod.apply
        notes.extend(score.check(fps))
    import cv2
    n = int(round(duration_s * fps))
    with VideoWriter(out, fps, resolution, codec=codec) as wr:
        for k in range(n):
            fr = cv2.imread(str(frames / f"f{k:05d}.png"))[..., ::-1]
            if post is not None:
                fr = post(fr, k / fps)
            wr.write(np.ascontiguousarray(fr))
    if score is not None:
        from ..score import write_sidecar
        write_sidecar(out, score, generator="HNA.generation.blender3d", preset=preset, duration_s=duration_s,
                      fps=fps, resolution=list(resolution), seed=seed, samples=samples, codec=codec)
    if not keep_frames and not workdir:
        shutil.rmtree(work, ignore_errors=True)
    return Blender3DResult(str(out), float(duration_s), float(fps), tuple(resolution), int(seed),
                           _time.perf_counter() - t0, notes)
