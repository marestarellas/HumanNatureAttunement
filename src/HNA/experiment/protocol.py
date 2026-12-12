"""The session protocol as objects.

A protocol is a JSON file with ``name``, ``refresh_hz``, ``iti_s`` and a list
of blocks. A block has a ``label``, a ``part`` (the group it belongs to), a
``duration_s``, ``repeats``, and what it presents: a ``paradigm`` (a tagging
paradigm of ``HNA.generation.tagging``, a ``frames`` file, a ``series`` or a
tagged movie), an ``audio`` file, or neither (rest). ``cond`` holds the
condition of each repeat, and ``tags`` the frequencies the stimulus contains
when the paradigm alone does not tell.

``Block.expected()`` gives what the response should show, which is what the
analysis compares the recording with. A new kind of block needs a paradigm
kind in the session runner and, when its frequencies follow from its
parameters, an entry in ``TAGS_OF``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

__all__ = ["Block", "Protocol", "TAGS_OF"]

# paradigm kind -> tagged frequencies, from the paradigm parameters
TAGS_OF: Dict[str, Callable[[dict], List[float]]] = {
    "flicker": lambda P: [P["target"]["freq_hz"]],
    "checkerboard": lambda P: [P["reversal_hz"]],
    "multitarget": lambda P: list(P["freqs_hz"]),
    "hemifield": lambda P: [P["f_left"], P["f_right"]],
    "intermodulation": lambda P: [P["f1"], P["f2"]],
    "radial_motion": lambda P: [P["freq_hz"]],
    "oddball": lambda P: [P["base_hz"], P["base_hz"] / P["every"]],
    "movie_tag": lambda P: [P["freq_hz"]],
    "drift": lambda P: [P["freq_hz"]],
    "clip": lambda P: [P["overlay"]["freq_hz"]] if P.get("overlay") else [],
}


@dataclass
class Block:
    label: str
    part: str = ""
    duration_s: float = 0.0
    repeats: int = 1
    raw: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, d: dict) -> "Block":
        return cls(label=d["label"], part=d.get("part", d["label"].split("_")[0]),
                   duration_s=float(d.get("duration_s", 0.0)), repeats=int(d.get("repeats", 1)), raw=d)

    @property
    def kind(self) -> str:
        """Paradigm kind, ``"audio"`` for sound alone, ``"rest"`` for neither."""
        P = self.raw.get("paradigm")
        if P:
            return P["kind"]
        return "audio" if self.raw.get("audio") else "rest"

    def cond(self, rep: int = 0) -> dict:
        c = self.raw.get("cond") or {}
        return dict(c[rep % len(c)]) if isinstance(c, list) else dict(c)

    def files(self) -> List[str]:
        """Stimulus files the block reads, relative to the protocol folder."""
        out = []
        P = self.raw.get("paradigm") or {}
        for k in ("file", "movie"):
            if P.get(k):
                out.append(P[k])
        for k in ("audio", "end_audio"):
            v = self.raw.get(k)
            out += list(v) if isinstance(v, list) else ([v] if v else [])
        return out

    def expected(self, rep: int = 0) -> dict:
        """What the stimulus of one repeat contains.

        ``freqs_hz`` are tagged visual frequencies, ``audio_hz`` tagged sound
        frequencies, ``im_hz`` intermodulation terms (absent from the stimulus,
        produced by nonlinear integration), and ``cond`` the condition, which
        carries stimulus exponents (``beta_visual``, ``beta_auditory``,
        ``beta_motion``) where the block has them.
        """
        tags = self.raw.get("tags") or {}
        P = self.raw.get("paradigm") or {}
        freqs = tags.get("freqs_hz")
        if freqs is None:
            freqs = TAGS_OF[P["kind"]](P) if P.get("kind") in TAGS_OF else []
        return dict(freqs_hz=[float(f) for f in freqs],
                    audio_hz=[float(f) for f in tags.get("audio_hz", [])],
                    im_hz=[float(f) for f in tags.get("im_hz", [])],
                    cond=self.cond(rep))


@dataclass
class Protocol:
    name: str
    refresh_hz: float
    blocks: List[Block]
    iti_s: float = 0.0
    root: Optional[Path] = None
    raw: dict = field(default_factory=dict, repr=False)

    @classmethod
    def load(cls, path) -> "Protocol":
        path = Path(path)
        d = json.loads(path.read_text(encoding="utf8"))
        return cls(name=d.get("name", path.stem), refresh_hz=float(d["refresh_hz"]),
                   blocks=[Block.from_dict(b) for b in d["blocks"]], iti_s=float(d.get("iti_s", 0.0)),
                   root=path.parent, raw=d)

    @property
    def n_trials(self) -> int:
        return sum(b.repeats for b in self.blocks)

    @property
    def duration_s(self) -> float:
        """Stimulation time plus the pauses between trials."""
        return sum(b.repeats * (b.duration_s + self.iti_s) for b in self.blocks)

    def parts(self) -> Dict[str, List[Block]]:
        out: Dict[str, List[Block]] = {}
        for b in self.blocks:
            out.setdefault(b.part, []).append(b)
        return out

    def check(self) -> List[str]:
        """Problems that would spoil a session: missing stimulus files, and
        tagged visual frequencies that the refresh rate cannot show with a
        whole number of frames per cycle."""
        from ..generation.drivers import is_frame_locked
        out = []
        for b in self.blocks:
            if self.root is not None:
                for f in b.files():
                    p = Path(f)
                    if not (p if p.is_absolute() else self.root / p).exists():
                        out.append(f"{b.label}: missing file {f}")
            if b.kind in TAGS_OF:
                for f in b.expected()["freqs_hz"]:
                    if not is_frame_locked(f, self.refresh_hz):
                        out.append(f"{b.label}: {f:g} Hz has no whole number of frames at {self.refresh_hz:g} Hz")
        return out

    def summary(self) -> List[dict]:
        """One row per part: blocks, trials, minutes."""
        return [dict(part=p, blocks=len(bs), trials=sum(b.repeats for b in bs),
                     minutes=round(sum(b.repeats * (b.duration_s + self.iti_s) for b in bs) / 60, 2))
                for p, bs in self.parts().items()]
