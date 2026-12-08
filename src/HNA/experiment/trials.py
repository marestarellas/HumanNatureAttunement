"""A recording as an EEG Signal and a list of trials.

``load_session`` reads a recording made during ``tagging_session.py``,
rebuilds the EEG times from the packet counter when the counter stream is
present, and returns one ``Trial`` per ``trial_start`` marker. A Trial knows
its time span on the recording clock, its condition, the answer given, and
what the stimulus contained, so an analysis needs nothing else to compare the
response with the stimulus.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..acquisition import sync
from ..core.signal import Signal

__all__ = ["Trial", "Session", "load_session"]


@dataclass
class Trial:
    index: int
    label: str
    part: str
    t_start: float                 # first flip, s on the recording clock
    t_end: float                   # last flip
    refresh_hz: float              # nominal
    rate: float                    # frame rate shown over the nominal one
    freqs_hz: List[float] = field(default_factory=list)
    audio_hz: List[float] = field(default_factory=list)
    im_hz: List[float] = field(default_factory=list)
    cond: dict = field(default_factory=dict)
    answer: Optional[str] = None
    response: dict = field(default_factory=dict, repr=False)
    event: dict = field(default_factory=dict, repr=False)

    @property
    def duration_s(self) -> float:
        return self.t_end - self.t_start

    def shown(self, freq_hz: float) -> float:
        """The frequency the display really showed for a nominal one."""
        return freq_hz * self.rate

    def epoch(self, sig: Signal, skip_s: float = 0.0) -> Signal:
        """The samples of ``sig`` during the trial, without the first ``skip_s`` seconds."""
        return sig.crop(self.t_start + skip_s, self.t_end)


@dataclass
class Session:
    eeg: Signal
    trials: List[Trial]
    clock: dict = field(default_factory=dict)
    lost_samples: int = 0
    streams: dict = field(default_factory=dict, repr=False)

    def by_part(self, part: str) -> List[Trial]:
        return [t for t in self.trials if t.part == part]


def load_session(path) -> Session:
    """Read a recording and return its EEG and trials."""
    rec = sync.load_recording(path)
    eeg_name = sync.find_stream(rec, "EEG")
    aux_name = sync.find_stream(rec, "Misc", "_AUX")
    e = sync.rebuild_eeg(rec[eeg_name], rec.get(aux_name) if aux_name else None)
    t = np.asarray(e["t"], float)
    eeg = Signal(e["data"], e["srate"], name=eeg_name, modality="eeg", t0=float(t[0]),
                 channels=tuple(e["labels"]), units="uV")

    events = []
    for m, tm in zip(rec["HNA_markers"]["data"], rec["HNA_markers"]["t"]):
        try:
            events.append((json.loads(m), float(tm)))
        except (ValueError, TypeError):
            pass
    F = np.asarray(rec["HNA_frames"]["data"], float)
    Ft = np.asarray(rec["HNA_frames"]["t"], float)
    answers = {ev["trial"]: ev for ev, _ in events if ev.get("ev") == "response"}

    trials = []
    for ev, _ in events:
        if ev.get("ev") != "trial_start":
            continue
        ti = ev["trial"]
        sel = F[:, 0] == ti
        ft, fk = Ft[sel], F[sel, 1]
        if ft.size < 20:
            continue
        R = float(ev["refresh_hz"])
        rate = (fk[-1] - fk[0]) / (ft[-1] - ft[0]) / R
        ans = answers.get(ti, {})
        trials.append(Trial(index=ti, label=ev["label"], part=ev.get("part") or ev["label"].split("_")[0],
                            t_start=float(ft[0]), t_end=float(ft[-1]), refresh_hz=R, rate=float(rate),
                            freqs_hz=list(ev.get("freqs_hz", [])), audio_hz=list(ev.get("audio_hz", [])),
                            im_hz=list(ev.get("im_hz", [])), cond=ev.get("cond") or {},
                            answer=ans.get("answer"), response=ans, event=ev))
    eeg = eeg.with_data(eeg.data, events=tuple(dict(ev, t=tm) for ev, tm in events))
    return Session(eeg=eeg, trials=trials, clock=e["clock"], lost_samples=int(e["lost_samples"]),
                   streams=rec)
