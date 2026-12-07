"""
Scores: which driver moves which stimulus parameter.

A ``Track`` binds one driver to one parameter, ``value(t) = base + depth *
driver(t)``, optionally clipped to ``[lo, hi]``. A ``Score`` holds the tracks
of one stimulus with its duration and frame rate. It is the contract between
the generators and every way of presenting a stimulus.

- The NumPy sea renderer binds tracks whose targets name its parameters
  (``sun.intensity``, ``water.foam_coverage``, ``components[1].amplitude_m``,
  ``camera.yaw_deg``).
- ``HNA.generation.channels`` applies image tracks (``image.gain``,
  ``image.sky.contrast``, ...) and the playback-speed track ``time.speed`` to
  any video, offline or one frame at a time during presentation.
- ``Score.save_csv`` writes every track sampled at the frame rate, the form a
  game engine, TouchDesigner or PsychoPy reads directly.

``Track.label`` carries a renderer-independent name (``wind.gust``,
``light.intensity``) that adapters for other renderers map to their own
parameters.

Every render made from a score writes a JSON sidecar (``write_sidecar``) with
the score, the render settings and the toolbox version, so the driver that
produced a clip can be coupled with physiology directly.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np

from .drivers import Driver, Square, driver_from_dict, is_frame_locked

__all__ = ["Track", "Score", "write_sidecar", "read_sidecar"]


@dataclass
class Track:
    target: str
    driver: Driver
    base: float = 0.0
    depth: float = 1.0
    lo: Optional[float] = None
    hi: Optional[float] = None
    label: str = ""

    def __call__(self, t):
        v = self.base + self.depth * np.asarray(self.driver(t), dtype=np.float64)
        if self.lo is not None or self.hi is not None:
            v = np.clip(v, -np.inf if self.lo is None else self.lo,
                        np.inf if self.hi is None else self.hi)
        return float(v) if np.ndim(v) == 0 else v

    def to_dict(self) -> dict:
        return dict(target=self.target, driver=self.driver.to_dict(),
                    base=self.base, depth=self.depth, lo=self.lo, hi=self.hi,
                    label=self.label)

    @classmethod
    def from_dict(cls, d: dict) -> "Track":
        d = dict(d)
        d["driver"] = driver_from_dict(d["driver"])
        return cls(**d)


@dataclass
class Score:
    duration_s: float
    fps: float
    tracks: List[Track] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # --- building --------------------------------------------------------
    def add(self, target: str, driver: Driver, base: float = 0.0,
            depth: float = 1.0, lo: Optional[float] = None,
            hi: Optional[float] = None, label: str = "") -> "Score":
        """Add a track and return the score, so calls can be chained."""
        if any(tr.target == target for tr in self.tracks):
            raise ValueError(f"Score already has a track for {target!r}.")
        self.tracks.append(Track(target, driver, base, depth, lo, hi, label))
        return self

    def extend(self, tracks: Iterable[Track]) -> "Score":
        for tr in tracks:
            self.add(tr.target, tr.driver, tr.base, tr.depth, tr.lo, tr.hi, tr.label)
        return self

    # --- access ----------------------------------------------------------
    def __getitem__(self, target: str) -> Track:
        for tr in self.tracks:
            if tr.target == target:
                return tr
        raise KeyError(target)

    def __contains__(self, target: str) -> bool:
        return any(tr.target == target for tr in self.tracks)

    def targets(self, prefix: str = "") -> List[str]:
        return [tr.target for tr in self.tracks if tr.target.startswith(prefix)]

    def frame_times(self, fps: Optional[float] = None) -> np.ndarray:
        fps = float(fps or self.fps)
        return np.arange(int(round(self.duration_s * fps))) / fps

    def sample(self, fps: Optional[float] = None):
        """Every track at every frame, as a DataFrame (``t_s``, ``frame``, targets)."""
        import pandas as pd
        t = self.frame_times(fps)
        cols = {"t_s": t, "frame": np.arange(t.size)}
        for tr in self.tracks:
            cols[tr.target] = np.asarray(tr(t), dtype=np.float64)
        return pd.DataFrame(cols)

    def check(self, fps: Optional[float] = None) -> List[str]:
        """Warnings about aliasing and clipping at the given frame rate."""
        fps = float(fps or self.fps)
        out = []
        t = self.frame_times(fps)
        for tr in self.tracks:
            fmax = tr.driver.max_freq_hz()
            if fmax >= fps / 2:
                kind = "is discontinuous" if math.isinf(fmax) else f"reaches {fmax:.3g} Hz"
                out.append(f"{tr.target}: driver {kind}, at or above the Nyquist "
                           f"frequency of {fps:g} fps ({fps / 2:g} Hz).")
            for sq in (d for d in tr.driver.walk() if isinstance(d, Square)):
                if not is_frame_locked(sq.freq_hz, fps):
                    out.append(f"{tr.target}: square wave at {sq.freq_hz:g} Hz is not "
                               f"frame-locked at {fps:g} fps, so cycles differ in length "
                               f"(frame-locked choices: ssvep_frequencies({fps:g})).")
            if tr.lo is not None or tr.hi is not None:
                raw = tr.base + tr.depth * np.asarray(tr.driver(t))
                lo = -np.inf if tr.lo is None else tr.lo
                hi = np.inf if tr.hi is None else tr.hi
                frac = float(np.mean((raw < lo) | (raw > hi)))
                if frac > 0.01:
                    out.append(f"{tr.target}: {100 * frac:.1f}% of frames clipped to "
                               f"[{tr.lo}, {tr.hi}].")
        return out

    # --- persistence -----------------------------------------------------
    def to_dict(self) -> dict:
        return dict(duration_s=self.duration_s, fps=self.fps,
                    tracks=[tr.to_dict() for tr in self.tracks], meta=self.meta)

    @classmethod
    def from_dict(cls, d: dict) -> "Score":
        return cls(duration_s=d["duration_s"], fps=d["fps"],
                   tracks=[Track.from_dict(x) for x in d.get("tracks", [])],
                   meta=d.get("meta", {}))

    def save(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path) -> "Score":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(d.get("score", d))

    def save_csv(self, path, fps: Optional[float] = None) -> Path:
        """Per-frame values of every track, for engines and presentation software."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.sample(fps).to_csv(p, index=False, float_format="%.6g")
        return p


def _toolbox_version() -> str:
    try:
        from importlib.metadata import version
        return version("humannatureattunement")
    except Exception:
        return "unknown"


def write_sidecar(media_path, score: Optional[Score], **render) -> Path:
    """Write ``<media>.score.json`` with the score and the render settings."""
    media = Path(media_path)
    side = media.with_name(media.name + ".score.json")
    payload = dict(media=media.name, toolbox_version=_toolbox_version(),
                   score=score.to_dict() if score is not None else None,
                   render=_jsonable(render))
    side.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return side


def read_sidecar(media_path) -> dict:
    media = Path(media_path)
    side = media if media.name.endswith(".score.json") else media.with_name(media.name + ".score.json")
    return json.loads(side.read_text(encoding="utf-8"))


def _jsonable(v):
    from dataclasses import is_dataclass, fields as dc_fields
    if isinstance(v, Driver):
        return v.to_dict()
    if isinstance(v, Track):
        return v.to_dict()
    if is_dataclass(v) and not isinstance(v, type):
        out = {}
        for f in dc_fields(v):
            x = getattr(v, f.name)
            if isinstance(x, (Track, Driver)) or not callable(x):
                out[f.name] = _jsonable(x)
            else:
                out[f.name] = "callable"
        return out
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return repr(v)
