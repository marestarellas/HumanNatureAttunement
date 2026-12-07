"""
Drivers: deterministic time series that carry a manipulated stimulus property.

A driver is a function of time in seconds. ``d(t)`` accepts a float (returns
a float) or an array (returns an array of the same shape), and gives the same
values on every call, so a stimulus can be rendered offline, drawn at
presentation time or streamed to a 3-D engine from one description.

Periodic drivers
    ``Sine``, ``Square``, ``Tones``, ``Chirp``, ``Pacer``.
Scale-free and turbulent drivers
    ``PowerLawNoise`` (spectrum 1/f^beta with a chosen exponent) and
    ``WindTurbulence`` (Kaimal-type gust spectrum, f^-5/3 above a corner).
Data drivers
    ``Keyframes`` (piecewise curves) and ``Recorded`` (any sampled signal,
    for example a rhythm measured in a natural video or a physiological
    recording).
Combinators
    ``Sum``, ``Product``, ``Affine``, ``Clip``, ``Delay``. Drivers also
    support ``+``, ``-`` and ``*`` with numbers and other drivers.

Every driver serialises to a plain dict (``to_dict``) and back
(``driver_from_dict``). Noise drivers store their seed, so a saved driver
rebuilds the identical series.

``Driver.max_freq_hz()`` gives the highest frequency the driver contains
(``inf`` for square waves and other discontinuous drivers). A driver sampled
at a frame rate below twice this frequency aliases, and ``Score.check``
reports it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import List, Optional, Sequence

import numpy as np

__all__ = [
    "Driver", "Constant", "Sine", "Square", "Tones", "Chirp", "Pacer",
    "PowerLawNoise", "WindTurbulence", "Keyframes", "Recorded",
    "Sum", "Product", "Affine", "Clip", "Delay",
    "as_driver", "driver_from_dict", "ssvep_frequencies", "is_frame_locked",
]

_REGISTRY: dict = {}


def _register(cls):
    _REGISTRY[cls.__name__] = cls
    return cls


class Driver:
    """Base class. Subclasses implement ``_eval(t)`` on a 1-D float array."""

    def __call__(self, t):
        arr = np.asarray(t, dtype=np.float64)
        y = np.asarray(self._eval(np.atleast_1d(arr).ravel()), dtype=np.float64)
        if arr.ndim == 0:
            return float(y[0])
        return y.reshape(arr.shape)

    def _eval(self, t: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def max_freq_hz(self) -> float:
        return math.inf

    def walk(self):
        """Yield this driver and every driver nested in it."""
        yield self
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, Driver):
                yield from v.walk()
            elif isinstance(v, list):
                for x in v:
                    if isinstance(x, Driver):
                        yield from x.walk()

    def sample(self, fs: float, duration_s: float):
        """Return ``(t, y)`` sampled at ``fs`` over ``duration_s`` seconds."""
        t = np.arange(int(round(duration_s * fs))) / float(fs)
        return t, self(t)

    # --- serialisation -------------------------------------------------
    def to_dict(self) -> dict:
        out = {"kind": type(self).__name__}
        for f in fields(self):
            if f.name.startswith("_"):
                continue
            out[f.name] = _to_jsonable(getattr(self, f.name))
        return out

    # --- arithmetic ----------------------------------------------------
    def __add__(self, other):
        return Sum([self, as_driver(other)])

    def __radd__(self, other):
        return Sum([as_driver(other), self])

    def __sub__(self, other):
        return Sum([self, Affine(as_driver(other), scale=-1.0)])

    def __rsub__(self, other):
        return Sum([as_driver(other), Affine(self, scale=-1.0)])

    def __mul__(self, other):
        if isinstance(other, (int, float, np.floating, np.integer)):
            return Affine(self, scale=float(other))
        return Product([self, as_driver(other)])

    def __rmul__(self, other):
        return self.__mul__(other)

    def __neg__(self):
        return Affine(self, scale=-1.0)


def _to_jsonable(v):
    if isinstance(v, Driver):
        return v.to_dict()
    if isinstance(v, (list, tuple)):
        return [_to_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def _from_jsonable(v):
    if isinstance(v, dict) and v.get("kind") in _REGISTRY:
        return driver_from_dict(v)
    if isinstance(v, list):
        return [_from_jsonable(x) for x in v]
    return v


def driver_from_dict(d: dict) -> Driver:
    """Rebuild a driver from ``Driver.to_dict()`` output."""
    cls = _REGISTRY[d["kind"]]
    kwargs = {k: _from_jsonable(v) for k, v in d.items() if k != "kind"}
    return cls(**kwargs)


def as_driver(x) -> Driver:
    """Numbers become ``Constant``; drivers pass through."""
    if isinstance(x, Driver):
        return x
    if isinstance(x, (int, float, np.floating, np.integer)):
        return Constant(float(x))
    raise TypeError(f"Cannot use {type(x).__name__} as a driver.")


# ---------------------------------------------------------------------------
# Periodic drivers
# ---------------------------------------------------------------------------

@_register
@dataclass
class Constant(Driver):
    value: float = 0.0

    def _eval(self, t):
        return np.full(t.shape, float(self.value))

    def max_freq_hz(self):
        return 0.0


@_register
@dataclass
class Sine(Driver):
    """``amplitude * sin(2 pi freq_hz t + phase_rad)``, zero mean."""
    freq_hz: float = 0.1
    amplitude: float = 1.0
    phase_rad: float = 0.0

    def _eval(self, t):
        return self.amplitude * np.sin(2 * np.pi * self.freq_hz * t + self.phase_rad)

    def max_freq_hz(self):
        return float(self.freq_hz)


@_register
@dataclass
class Square(Driver):
    """On/off wave between ``low`` and ``high``, on for ``duty`` of each cycle.

    For frame-exact flicker choose ``freq_hz`` from ``ssvep_frequencies``.
    """
    freq_hz: float = 7.5
    duty: float = 0.5
    phase_rad: float = 0.0
    low: float = 0.0
    high: float = 1.0

    def _eval(self, t):
        frac = np.mod(self.freq_hz * t + self.phase_rad / (2 * np.pi), 1.0)
        # tolerance keeps frame-locked samples on the intended side of the edge
        return np.where(frac < self.duty - 1e-9, self.high, self.low)

    def max_freq_hz(self):
        # Sampled on the frame clock; Score.check flags tags that are not frame-locked.
        return float(self.freq_hz)


@_register
@dataclass
class Tones(Driver):
    """Sum of sines, for multi-frequency tagging."""
    freqs_hz: List[float] = field(default_factory=lambda: [7.5, 10.0])
    amplitudes: Optional[List[float]] = None
    phases_rad: Optional[List[float]] = None

    def _eval(self, t):
        n = len(self.freqs_hz)
        amps = self.amplitudes or [1.0] * n
        phs = self.phases_rad or [0.0] * n
        y = np.zeros_like(t)
        for f, a, p in zip(self.freqs_hz, amps, phs):
            y += a * np.sin(2 * np.pi * f * t + p)
        return y

    def max_freq_hz(self):
        return float(max(self.freqs_hz))


@_register
@dataclass
class Chirp(Driver):
    """Linear frequency sweep from ``f0_hz`` to ``f1_hz`` over ``duration_s``."""
    f0_hz: float = 0.05
    f1_hz: float = 0.5
    duration_s: float = 120.0
    amplitude: float = 1.0

    def _eval(self, t):
        k = (self.f1_hz - self.f0_hz) / self.duration_s
        tc = np.clip(t, 0, self.duration_s)
        phase = 2 * np.pi * (self.f0_hz * tc + 0.5 * k * tc ** 2)
        extra = 2 * np.pi * self.f1_hz * np.maximum(t - self.duration_s, 0)
        return self.amplitude * np.sin(phase + extra)

    def max_freq_hz(self):
        return float(max(self.f0_hz, self.f1_hz))


@_register
@dataclass
class Pacer(Driver):
    """Breathing-pacer waveform in [0, 1].

    Rises from 0 to 1 over ``inhale_fraction`` of each cycle (half-cosine)
    and falls back to 0 over the rest. ``freq_hz`` 0.1 gives six breaths per
    minute.
    """
    freq_hz: float = 0.1
    inhale_fraction: float = 0.4
    phase_rad: float = 0.0

    def _eval(self, t):
        r = float(np.clip(self.inhale_fraction, 0.05, 0.95))
        ph = np.mod(self.freq_hz * t + self.phase_rad / (2 * np.pi), 1.0)
        up = 0.5 - 0.5 * np.cos(np.pi * ph / r)
        down = 0.5 + 0.5 * np.cos(np.pi * (ph - r) / (1 - r))
        return np.where(ph < r, up, down)

    def max_freq_hz(self):
        # smooth at the turning points, harmonics fall off quickly
        return 8.0 * float(self.freq_hz)


# ---------------------------------------------------------------------------
# Spectral noise drivers
# ---------------------------------------------------------------------------

class _SpectralNoise(Driver):
    """Periodic noise built by inverse FFT, normalised to zero mean, unit SD.

    The series repeats every ``n / fs_hz`` seconds (about ``duration_s``)
    without a seam, and linear interpolation evaluates it at any time.
    """

    def _amplitude(self, f: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _build(self, duration_s, fs_hz, seed, f_lo_hz, f_hi_hz, exact_spectrum):
        n = int(math.ceil(duration_s * fs_hz))
        n += n % 2
        f = np.fft.rfftfreq(n, 1.0 / fs_hz)
        lo = f_lo_hz if f_lo_hz is not None else fs_hz / n
        hi = f_hi_hz if f_hi_hz is not None else fs_hz / 2
        sel = (f > 0) & (f >= lo - 1e-12) & (f <= hi + 1e-12)
        if not sel.any():
            raise ValueError("Noise band [f_lo_hz, f_hi_hz] holds no frequency; "
                             "lengthen duration_s or widen the band.")
        amp = np.zeros_like(f)
        amp[sel] = self._amplitude(f[sel])
        rng = np.random.default_rng(seed)
        phase = rng.uniform(0, 2 * np.pi, f.size)
        if not exact_spectrum:
            amp = amp * rng.rayleigh(scale=1.0, size=f.size)
        spec = amp * np.exp(1j * phase)
        spec[0] = 0.0
        spec[-1] = spec[-1].real
        x = np.fft.irfft(spec, n)
        x = x - x.mean()
        sd = x.std()
        self._grid = x / sd if sd > 0 else x
        self._fs = float(fs_hz)

    def _eval(self, t):
        g = self._grid
        n = g.size
        pos = np.mod(t * self._fs, n)
        i0 = np.floor(pos).astype(np.int64)
        frac = pos - i0
        i1 = (i0 + 1) % n
        return g[i0 % n] * (1 - frac) + g[i1] * frac


@_register
@dataclass
class PowerLawNoise(_SpectralNoise):
    """Noise with power spectrum proportional to 1/f^beta.

    beta = 0 gives white noise, 1 pink, 2 brown (random walk). Content is
    limited to ``[f_lo_hz, f_hi_hz]``. With ``exact_spectrum=True`` every
    frequency carries exactly the power-law amplitude and only the phases
    are random, so a clip of any length delivers the requested exponent.
    Keep ``f_hi_hz`` below half the frame rate of the output.
    """
    beta: float = 1.0
    duration_s: float = 600.0
    seed: int = 0
    f_lo_hz: Optional[float] = None
    f_hi_hz: Optional[float] = 5.0
    fs_hz: float = 40.0
    exact_spectrum: bool = True
    _grid: np.ndarray = field(default=None, init=False, repr=False, compare=False)
    _fs: float = field(default=0.0, init=False, repr=False, compare=False)

    def __post_init__(self):
        self._build(self.duration_s, self.fs_hz, self.seed, self.f_lo_hz,
                    self.f_hi_hz, self.exact_spectrum)

    def _amplitude(self, f):
        return f ** (-self.beta / 2.0)

    def max_freq_hz(self):
        return float(self.f_hi_hz if self.f_hi_hz is not None else self.fs_hz / 2)


@_register
@dataclass
class WindTurbulence(_SpectralNoise):
    """Gust signal with a Kaimal-type spectrum, S(f) ~ (1 + f / corner_hz)^(-5/3).

    Flat below ``corner_hz`` and falling as f^-5/3 (the inertial range of
    atmospheric turbulence) above it. Zero mean, unit SD. Map it to a wind
    speed with ``mean * (1 + turbulence_intensity * gusts)``.
    """
    corner_hz: float = 0.05
    duration_s: float = 600.0
    seed: int = 0
    f_lo_hz: Optional[float] = None
    f_hi_hz: Optional[float] = 3.0
    fs_hz: float = 30.0
    exact_spectrum: bool = False
    _grid: np.ndarray = field(default=None, init=False, repr=False, compare=False)
    _fs: float = field(default=0.0, init=False, repr=False, compare=False)

    def __post_init__(self):
        self._build(self.duration_s, self.fs_hz, self.seed, self.f_lo_hz,
                    self.f_hi_hz, self.exact_spectrum)

    def _amplitude(self, f):
        return (1.0 + f / self.corner_hz) ** (-5.0 / 6.0)

    def max_freq_hz(self):
        return float(self.f_hi_hz if self.f_hi_hz is not None else self.fs_hz / 2)


# ---------------------------------------------------------------------------
# Data drivers
# ---------------------------------------------------------------------------

@_register
@dataclass
class Keyframes(Driver):
    """Piecewise curve through ``(t, y)``.

    ``kind`` is 'linear', 'step' or 'smoothstep'; ``extrapolate`` is 'clip'
    (hold the end values) or 'wrap' (loop).
    """
    t: List[float] = field(default_factory=lambda: [0.0, 1.0])
    y: List[float] = field(default_factory=lambda: [0.0, 0.0])
    kind: str = "linear"
    extrapolate: str = "clip"

    def __post_init__(self):
        ts = np.asarray(self.t, float)
        if ts.ndim != 1 or ts.size != len(self.y) or ts.size < 1:
            raise ValueError("Keyframes.t and .y must be 1-D and of equal length.")
        if ts.size > 1 and not np.all(np.diff(ts) > 0):
            raise ValueError("Keyframes.t must be strictly increasing.")

    def _eval(self, t):
        ts = np.asarray(self.t, float)
        ys = np.asarray(self.y, float)
        if ts.size == 1:
            return np.full(t.shape, ys[0])
        if self.extrapolate == "wrap":
            t = ts[0] + np.mod(t - ts[0], ts[-1] - ts[0])
        else:
            t = np.clip(t, ts[0], ts[-1])
        if self.kind == "linear":
            return np.interp(t, ts, ys)
        i = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, ts.size - 2)
        if self.kind == "step":
            return np.where(t >= ts[-1], ys[-1], ys[i])
        if self.kind == "smoothstep":
            u = (t - ts[i]) / np.maximum(ts[i + 1] - ts[i], 1e-12)
            u = u * u * (3 - 2 * u)
            return (1 - u) * ys[i] + u * ys[i + 1]
        raise ValueError(f"Keyframes.kind={self.kind!r} not recognised.")

    def max_freq_hz(self):
        # steps are discontinuous; ramps change at most once per keyframe gap
        ts = np.asarray(self.t, float)
        if self.kind == "step":
            return math.inf
        return 1.0 / float(np.min(np.diff(ts))) if ts.size > 1 else 0.0


@_register
@dataclass
class Recorded(Driver):
    """A sampled signal used as a driver (linear interpolation).

    Use ``Recorded.from_signal(y, fs)`` for a regularly sampled series, for
    example a breathing-band rhythm measured in a natural video.
    """
    t: List[float] = field(default_factory=lambda: [0.0, 1.0])
    y: List[float] = field(default_factory=lambda: [0.0, 0.0])
    extrapolate: str = "clip"

    @classmethod
    def from_signal(cls, y, fs: float, extrapolate: str = "clip") -> "Recorded":
        y = np.asarray(y, float)
        return cls(t=(np.arange(y.size) / fs).tolist(), y=y.tolist(),
                   extrapolate=extrapolate)

    def _eval(self, t):
        ts = np.asarray(self.t, float)
        ys = np.asarray(self.y, float)
        if self.extrapolate == "wrap" and ts.size > 1:
            t = ts[0] + np.mod(t - ts[0], ts[-1] - ts[0])
        return np.interp(t, ts, ys)

    def max_freq_hz(self):
        ts = np.asarray(self.t, float)
        return 0.5 / float(np.median(np.diff(ts))) if ts.size > 1 else 0.0


# ---------------------------------------------------------------------------
# Combinators
# ---------------------------------------------------------------------------

@_register
@dataclass
class Sum(Driver):
    drivers: List[Driver] = field(default_factory=list)

    def _eval(self, t):
        y = np.zeros_like(t)
        for d in self.drivers:
            y = y + d._eval(t)
        return y

    def max_freq_hz(self):
        return max((d.max_freq_hz() for d in self.drivers), default=0.0)


@_register
@dataclass
class Product(Driver):
    """Pointwise product, for amplitude modulation (carrier times envelope)."""
    drivers: List[Driver] = field(default_factory=list)

    def _eval(self, t):
        y = np.ones_like(t)
        for d in self.drivers:
            y = y * d._eval(t)
        return y

    def max_freq_hz(self):
        return sum(d.max_freq_hz() for d in self.drivers)


@_register
@dataclass
class Affine(Driver):
    """``scale * driver(t) + offset``."""
    driver: Driver = field(default_factory=Constant)
    scale: float = 1.0
    offset: float = 0.0

    def _eval(self, t):
        return self.scale * self.driver._eval(t) + self.offset

    def max_freq_hz(self):
        return self.driver.max_freq_hz()


@_register
@dataclass
class Clip(Driver):
    """Limit a driver to ``[lo, hi]`` (None leaves that side open)."""
    driver: Driver = field(default_factory=Constant)
    lo: Optional[float] = None
    hi: Optional[float] = None

    def _eval(self, t):
        y = self.driver._eval(t)
        lo = -np.inf if self.lo is None else self.lo
        hi = np.inf if self.hi is None else self.hi
        return np.clip(y, lo, hi)

    def max_freq_hz(self):
        return self.driver.max_freq_hz()


@_register
@dataclass
class Delay(Driver):
    """``driver(t - lag_s)``, for set phase offsets between channels."""
    driver: Driver = field(default_factory=Constant)
    lag_s: float = 0.0

    def _eval(self, t):
        return self.driver._eval(t - self.lag_s)

    def max_freq_hz(self):
        return self.driver.max_freq_hz()


# ---------------------------------------------------------------------------
# Frame-rate helpers
# ---------------------------------------------------------------------------

def ssvep_frequencies(refresh_hz: float, f_min: float = 4.0,
                      f_max: Optional[float] = None,
                      min_frames: int = 2) -> List[float]:
    """Flicker frequencies with an integer number of frames per cycle.

    ``ssvep_frequencies(60)`` gives 30, 20, 15, 12, 10, 8.57, 7.5, 6.67, 6,
    5.45, 5, 4.62, 4.29 Hz. A square-wave tag at one of these frequencies
    looks the same on every cycle.
    """
    f_max = f_max if f_max is not None else refresh_hz / min_frames
    out = []
    n = min_frames
    while refresh_hz / n >= f_min:
        f = refresh_hz / n
        if f <= f_max + 1e-12:
            out.append(round(f, 6))
        n += 1
    return out


def is_frame_locked(freq_hz: float, refresh_hz: float, tol: float = 1e-6) -> bool:
    """True when ``refresh_hz / freq_hz`` is an integer."""
    r = refresh_hz / freq_hz
    return abs(r - round(r)) < tol
