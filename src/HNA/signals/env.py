"""Environmental signals: a sound or video file as named Signals.

    from HNA.signals import describe

    sea = describe("sea.wav")        # {"env_broad": Signal, "env_swell_0p1": Signal, ...}
    clip = describe("sea.mp4")       # {"luminance": Signal, "frame_diff": Signal, ...}

``describe`` picks the describer from the file extension. A describer is a
function ``fn(path, **params) -> {name: Signal}``. To add a modality::

    from HNA.signals import register_describer

    @register_describer("thermal", extensions=(".csv",))
    def describe_thermal(path, **params):
        ...
        return {"temperature": Signal(values, fs, name="temperature", modality="thermal")}

``from_score`` returns the driver of each track of a generated stimulus as a
Signal, which is the ground truth a recording or a read-back is compared with.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from ..core.signal import Signal

__all__ = ["describe", "register_describer", "list_describers", "describe_audio",
           "describe_video", "from_score"]

_DESCRIBERS: Dict[str, Tuple[Callable, Tuple[str, ...]]] = {}


def register_describer(modality: str, extensions: Tuple[str, ...] = ()):
    def deco(fn):
        _DESCRIBERS[modality] = (fn, tuple(e.lower() for e in extensions))
        return fn
    return deco


def list_describers() -> Dict[str, Tuple[str, ...]]:
    return {m: ext for m, (_, ext) in _DESCRIBERS.items()}


def describe(path, modality: Optional[str] = None, **params) -> Dict[str, Signal]:
    """Named Signals of an environmental file."""
    if modality is None:
        ext = Path(path).suffix.lower()
        hits = [m for m, (_, exts) in _DESCRIBERS.items() if ext in exts]
        if len(hits) != 1:
            raise ValueError(f"no single describer for {ext!r}, pass modality= (known: {sorted(_DESCRIBERS)})")
        modality = hits[0]
    return _DESCRIBERS[modality][0](path, **params)


@register_describer("audio", extensions=(".wav", ".flac", ".ogg", ".aiff", ".aif"))
def describe_audio(path, **params) -> Dict[str, Signal]:
    """Envelope of a sound file in bands (``HNA.modalities.audio.decompose_envelope``)."""
    from ..modalities.audio import decompose_envelope
    df, fs = decompose_envelope(path, **params)
    return {c: Signal(df[c].to_numpy(float), fs, name=c, modality="audio", meta={"path": str(path)})
            for c in df.columns if c != "time_s"}


@register_describer("video", extensions=(".mp4", ".mov", ".mkv", ".avi", ".webm"))
def describe_video(path, **params) -> Dict[str, Signal]:
    """Light, motion and texture signals of a video (``HNA.modalities.video.quantify_video``)."""
    from ..modalities.video import quantify_video
    vf = quantify_video(str(path), **params)
    return {k: Signal(np.asarray(v, float), vf.fs, name=k, modality="video", meta={"path": str(path)})
            for k, v in vf.signals.items()}


def from_score(score, fps: Optional[float] = None) -> Dict[str, Signal]:
    """The value of each track of a ``Score`` at every frame, as Signals."""
    df = score.sample(fps)
    t = df["t_s"].to_numpy(float)
    fs = float(fps or score.fps)
    return {k: Signal(df[k].to_numpy(float), fs, name=k, modality="driver", t0=float(t[0]))
            for k in df.columns if k not in ("t_s", "frame")}
