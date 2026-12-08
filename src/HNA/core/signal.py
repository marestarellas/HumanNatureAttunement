"""Signal: samples with the metadata needed to compare them with other signals.

A Signal holds one channel, shape ``(n,)``, or several, shape
``(n, n_channels)``, on a regular time grid that starts at ``t0`` seconds on
the clock of the recording. It is immutable, and every method returns a new
Signal. ``data`` and ``fs`` are a plain array and a float, so any function of
the toolbox still takes ``sig.data, sig.fs``.

``align`` puts two signals on one grid (the lower of the two rates, the
overlapping time span). ``as_pair`` does the same for anything a coupling
method may receive, Signals or bare arrays.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = ["Signal", "align", "as_pair"]


def _resample(x: np.ndarray, fs_from: float, fs_to: float) -> np.ndarray:
    """Resample along axis 0. Polyphase with an anti-alias filter for integer
    rates, linear interpolation otherwise."""
    if abs(fs_from - fs_to) < 1e-9:
        return x
    a, b = round(fs_from), round(fs_to)
    if abs(a - fs_from) < 1e-6 and abs(b - fs_to) < 1e-6 and a > 0 and b > 0:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(a, b)
        return resample_poly(x, b // g, a // g, axis=0)
    n_new = int(np.floor((x.shape[0] - 1) * fs_to / fs_from)) + 1
    t_old = np.arange(x.shape[0]) / fs_from
    t_new = np.arange(n_new) / fs_to
    if x.ndim == 1:
        return np.interp(t_new, t_old, x)
    return np.stack([np.interp(t_new, t_old, x[:, j]) for j in range(x.shape[1])], axis=1)


@dataclass(frozen=True)
class Signal:
    """Samples on a regular grid, with rate, start time, labels and events.

    Parameters
    ----------
    data : array, shape (n,) or (n, n_channels)
    fs : sampling rate in Hz
    name : label of the signal (``"luminance"``, ``"EEG"``, ``"respiration"``)
    modality : free tag, for example ``"video"``, ``"audio"``, ``"eeg"``,
        ``"ecg"``, ``"respiration"``, ``"emg"``, ``"driver"``
    t0 : time of the first sample in seconds, on the clock of the recording
    units : free text
    channels : one name per column of ``data``
    events : dicts with a key ``"t"`` in seconds on the same clock
    meta : anything else worth keeping (file path, parameters, ground truth)
    """

    data: np.ndarray
    fs: float
    name: str = ""
    modality: str = ""
    t0: float = 0.0
    units: str = ""
    channels: Tuple[str, ...] = ()
    events: Tuple[dict, ...] = ()
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        arr = np.asarray(self.data, dtype=float)
        if arr.ndim == 0 or arr.ndim > 2:
            raise ValueError("data must have shape (n,) or (n, n_channels)")
        if not self.fs or self.fs <= 0:
            raise ValueError("fs must be positive")
        ch = tuple(str(c) for c in self.channels)
        if arr.ndim == 2 and not ch:
            ch = tuple(f"ch{j + 1}" for j in range(arr.shape[1]))
        if arr.ndim == 2 and len(ch) != arr.shape[1]:
            raise ValueError(f"{len(ch)} channel names for {arr.shape[1]} columns")
        if arr.ndim == 1 and len(ch) > 1:
            raise ValueError("several channel names for one column")
        object.__setattr__(self, "data", arr)
        object.__setattr__(self, "fs", float(self.fs))
        object.__setattr__(self, "t0", float(self.t0))
        object.__setattr__(self, "channels", ch)
        object.__setattr__(self, "events", tuple(self.events))

    # -- shape and time ------------------------------------------------
    @property
    def n_samples(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_channels(self) -> int:
        return 1 if self.data.ndim == 1 else int(self.data.shape[1])

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs

    @property
    def t_end(self) -> float:
        return self.t0 + self.duration_s

    @property
    def times_s(self) -> np.ndarray:
        return self.t0 + np.arange(self.n_samples) / self.fs

    # -- constructors --------------------------------------------------
    @classmethod
    def from_dataframe(cls, df, columns: Union[str, Sequence[str]], fs: float, **kw) -> "Signal":
        """One column gives a 1-D Signal, a list of columns a multi-channel one."""
        if isinstance(columns, str):
            return cls(df[columns].to_numpy(dtype=float), fs, name=kw.pop("name", columns), **kw)
        cols = list(columns)
        return cls(df[cols].to_numpy(dtype=float), fs, channels=tuple(cols), **kw)

    @classmethod
    def from_trace(cls, trace) -> "Signal":
        """From an ``HNA.io.Trace``."""
        return cls(trace.data, trace.fs, name=trace.name, modality=trace.modality,
                   t0=trace.t0, units=trace.units)

    def to_trace(self):
        """To an ``HNA.io.Trace`` (one channel only)."""
        from ..io import Trace
        if self.data.ndim != 1:
            raise ValueError("a Trace holds one channel, take .channel(...) first")
        return Trace(self.data, self.fs, self.name, self.modality, t0=self.t0, units=self.units)

    # -- transformations -----------------------------------------------
    def with_data(self, data, **changes) -> "Signal":
        """Same metadata, new samples (and any other field given by name)."""
        data = np.asarray(data, dtype=float)
        if data.ndim == 1 and self.data.ndim == 2 and "channels" not in changes:
            changes["channels"] = ()
        return replace(self, data=data, **changes)

    def channel(self, which: Union[int, str]) -> "Signal":
        """One channel as a 1-D Signal, by name or column index."""
        if self.data.ndim == 1:
            return self
        j = self.channels.index(which) if isinstance(which, str) else int(which)
        return replace(self, data=self.data[:, j], channels=(self.channels[j],),
                       name=f"{self.name}:{self.channels[j]}" if self.name else self.channels[j])

    def pick(self, which: Iterable[Union[int, str]]) -> "Signal":
        """A subset of the channels, kept as columns."""
        idx = [self.channels.index(w) if isinstance(w, str) else int(w) for w in which]
        return replace(self, data=self.data[:, idx], channels=tuple(self.channels[j] for j in idx))

    def mean(self, which: Optional[Iterable[Union[int, str]]] = None, name: Optional[str] = None) -> "Signal":
        """Average of the given channels (all of them by default), as a 1-D Signal."""
        if self.data.ndim == 1:
            return self
        s = self if which is None else self.pick(which)
        return replace(s, data=np.nanmean(s.data, axis=1), channels=(),
                       name=name or (f"{self.name}:mean" if self.name else "mean"))

    def iter_channels(self):
        for j in range(self.n_channels):
            yield self.channel(j)

    def crop(self, t_start: Optional[float] = None, t_end: Optional[float] = None) -> "Signal":
        """Samples with ``t_start <= t < t_end`` on the clock of the recording."""
        a = self.t0 if t_start is None else max(t_start, self.t0)
        b = self.t_end if t_end is None else min(t_end, self.t_end)
        i0 = int(np.ceil((a - self.t0) * self.fs - 1e-9))
        i1 = int(np.ceil((b - self.t0) * self.fs - 1e-9))
        i0, i1 = max(i0, 0), max(min(i1, self.n_samples), 0)
        ev = tuple(e for e in self.events if a <= e.get("t", a) < b)
        return replace(self, data=self.data[i0:i1], t0=self.t0 + i0 / self.fs, events=ev)

    def resample_to(self, fs_new: float) -> "Signal":
        """New sampling rate, same start time."""
        return replace(self, data=_resample(self.data, self.fs, float(fs_new)), fs=float(fs_new))

    def on_grid(self, t0: float, fs: float, n: int) -> "Signal":
        """Samples at ``t0 + k / fs`` for ``k < n``, by resampling then linear
        interpolation. Times outside the signal give NaN."""
        s = self.resample_to(fs)
        t = t0 + np.arange(n) / fs
        ts = s.times_s
        if s.data.ndim == 1:
            y = np.interp(t, ts, s.data, left=np.nan, right=np.nan)
        else:
            y = np.stack([np.interp(t, ts, s.data[:, j], left=np.nan, right=np.nan)
                          for j in range(s.data.shape[1])], axis=1)
        return replace(s, data=y, t0=float(t0))

    def events_named(self, key: str, value) -> Tuple[dict, ...]:
        return tuple(e for e in self.events if e.get(key) == value)

    def __repr__(self) -> str:
        ch = f", {self.n_channels} ch" if self.data.ndim == 2 else ""
        return (f"Signal({self.name or '?'}, {self.modality or '?'}, {self.n_samples} samples{ch}, "
                f"{self.fs:g} Hz, t0={self.t0:g} s)")


def align(a: Signal, b: Signal, fs: Optional[float] = None) -> Tuple[Signal, Signal]:
    """Both signals on one grid: rate ``fs`` (default the lower of the two),
    over the time span they share."""
    fs = float(fs or min(a.fs, b.fs))
    t0, t1 = max(a.t0, b.t0), min(a.t_end, b.t_end)
    n = int(np.floor((t1 - t0) * fs + 1e-9))
    if n < 2:
        raise ValueError(f"{a!r} and {b!r} share no time span")
    same = lambda s: abs(s.fs - fs) < 1e-9 and abs((t0 - s.t0) * fs - round((t0 - s.t0) * fs)) < 1e-6
    out = []
    for s in (a, b):
        if same(s):
            i0 = int(round((t0 - s.t0) * fs))
            out.append(replace(s, data=s.data[i0:i0 + n], t0=t0))
        else:
            out.append(s.on_grid(t0, fs, n))
    m = min(out[0].n_samples, out[1].n_samples)
    return replace(out[0], data=out[0].data[:m]), replace(out[1], data=out[1].data[:m])


def as_pair(x, y, fs: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
    """Two 1-D arrays of equal length and their sampling rate.

    Signals are aligned first. Bare arrays must already share one grid, and
    ``fs`` is then the rate the caller gives.
    """
    sx, sy = isinstance(x, Signal), isinstance(y, Signal)
    if sx and sy:
        a, b = align(x, y, fs)
        x, y, fs = a.data, b.data, a.fs
    elif sx or sy:
        s = x if sx else y
        fs = fs or s.fs
        if abs(fs - s.fs) > 1e-9:
            s = s.resample_to(fs)
        x, y = (s.data, np.asarray(y, float)) if sx else (np.asarray(x, float), s.data)
    else:
        x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("coupling takes one channel per side, use .channel(...) or .mean(...)")
    if x.size != y.size:
        raise ValueError(f"lengths differ ({x.size} and {y.size}), pass Signals to align them")
    return x, y, (float(fs) if fs else None)
