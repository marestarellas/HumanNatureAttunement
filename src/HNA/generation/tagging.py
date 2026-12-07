"""
Standard steady-state (SSVEP) and frequency-tagging stimuli.

Each paradigm is a dataclass that draws frame ``k`` of a display refreshing at
``refresh_hz`` (``frame(k)``, RGB uint8), describes the tagged parts for
read-back (``targets()``), and serialises to a dict (``to_dict()``) that the
PsychoPy runner ``scripts/presentation/psychopy_tagging.py`` draws live.

==================  ==========================================================
paradigm            tagged signal
==================  ==========================================================
``Flicker``         luminance of a disk or the full field, sine or on/off
``Checkerboard``    pattern reversal at ``reversal_hz`` (response at that rate)
``MultiTarget``     N boxes with their own frequency and phase (SSVEP-BCI,
                    joint frequency-phase modulation)
``Hemifield``       two textured patches, left and right, at ``f_left`` and
                    ``f_right`` (attention tagging)
``Intermodulation`` the two halves of an image, contrast at ``f1`` and ``f2``;
                    intermodulation terms (f1 + f2, 2 f1 - f2) arise in the
                    brain, and the stimulus carries f1 and f2 only
``RadialMotion``    radial checkerboard that expands and contracts at
                    ``freq_hz`` (SSMVEP), constant luminance and contrast
``Oddball``         fast periodic visual stimulation, images at ``base_hz``
                    with an oddball image every ``every``-th cycle
==================  ==========================================================

Sine modulation is sampled at the refresh rate, so any frequency below half
the refresh rate is available. On/off flicker and pattern reversal need a
whole number of frames per cycle (``drivers.ssvep_frequencies``). With
``linear=True`` the drawn values are pre-corrected for the sRGB display curve,
so luminance on a calibrated sRGB display follows the sine.

Flicker between about 3 and 60 Hz can trigger seizures in people with
photosensitive epilepsy. Screen participants before presenting these stimuli.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .channels import linear_to_srgb, srgb_to_linear
from .drivers import is_frame_locked

__all__ = ["Target", "Flicker", "Checkerboard", "MultiTarget", "Hemifield",
           "Intermodulation", "RadialMotion", "Oddball", "render", "validate",
           "PARADIGMS", "from_dict"]


@dataclass
class Target:
    """One tagged signal: ``value(t)`` runs between ``mean - depth/2`` and ``mean + depth/2``."""
    freq_hz: float
    phase_rad: float = 0.0
    waveform: str = "sine"       # 'sine' | 'square'
    mean: float = 0.5
    depth: float = 1.0
    duty: float = 0.5

    def value(self, t: np.ndarray | float) -> np.ndarray | float:
        ph = 2 * np.pi * self.freq_hz * np.asarray(t) + self.phase_rad
        if self.waveform == "square":
            w = np.where((ph / (2 * np.pi)) % 1.0 < self.duty, 1.0, -1.0)
        else:
            w = np.sin(ph)
        return np.clip(self.mean + 0.5 * self.depth * w, 0.0, 1.0)


def _disp(v, linear: bool):
    v = np.clip(v, 0.0, 1.0)
    return linear_to_srgb(v) if linear else v


def _to_u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _grid(size):
    W, H = size
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    return x - (W - 1) / 2.0, y - (H - 1) / 2.0


def _fixation(img: np.ndarray, colour=(1.0, 0.1, 0.1), arm: int = 6) -> np.ndarray:
    H, W = img.shape[:2]
    cy, cx = H // 2, W // 2
    img[cy - 1:cy + 1, cx - arm:cx + arm] = colour
    img[cy - arm:cy + arm, cx - 1:cx + 1] = colour
    return img


@dataclass
class _Paradigm:
    size: Tuple[int, int] = (480, 270)
    refresh_hz: float = 60.0
    background: float = 0.0
    linear: bool = True
    fixation: bool = True

    kind = "base"

    def frame(self, k: int) -> np.ndarray:
        raise NotImplementedError

    def targets(self) -> List[dict]:
        """Tagged parts: name, freq_hz, mask (H, W bool), measure, expected_hz."""
        raise NotImplementedError

    def check(self) -> List[str]:
        return []

    def to_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if not isinstance(v, np.ndarray)}
        d["kind"] = self.kind
        return d

    def _canvas(self) -> np.ndarray:
        W, H = self.size
        return np.full((H, W, 3), _disp(self.background, self.linear), np.float64)

    def _done(self, img):
        return _to_u8(_fixation(img) if self.fixation else img)


@dataclass
class Flicker(_Paradigm):
    target: Target = field(default_factory=lambda: Target(10.0))
    shape: str = "disk"            # 'disk' | 'full'
    radius_frac: float = 0.4       # of image height

    kind = "flicker"

    def _mask(self):
        X, Y = _grid(self.size)
        if self.shape == "full":
            return np.ones(X.shape, bool)
        return np.hypot(X, Y) <= self.radius_frac * self.size[1]

    def frame(self, k):
        img = self._canvas()
        img[self._mask()] = _disp(self.target.value(k / self.refresh_hz), self.linear)
        return self._done(img)

    def targets(self):
        return [dict(name="field", freq_hz=self.target.freq_hz, expected_hz=self.target.freq_hz,
                     mask=self._mask(), measure="luminance")]

    def check(self):
        if self.target.waveform == "square" and not is_frame_locked(self.target.freq_hz, self.refresh_hz):
            return [f"on/off flicker at {self.target.freq_hz} Hz is not frame-locked at {self.refresh_hz} Hz"]
        return []


@dataclass
class Checkerboard(_Paradigm):
    reversal_hz: float = 7.5       # reversals per second (the response frequency)
    check_px: int = 30
    contrast: float = 1.0
    mean: float = 0.5
    radius_frac: Optional[float] = None   # None = full field

    kind = "checkerboard"

    def _pattern(self):
        X, Y = _grid(self.size)
        sign = np.where(((np.floor(X / self.check_px) + np.floor(Y / self.check_px)) % 2) == 0, 1.0, -1.0)
        mask = np.ones(X.shape, bool) if self.radius_frac is None else np.hypot(X, Y) <= self.radius_frac * self.size[1]
        return sign, mask

    def frame(self, k):
        sign, mask = self._pattern()
        pol = 1.0 if int(np.floor(k * self.reversal_hz / self.refresh_hz)) % 2 == 0 else -1.0
        img = self._canvas()
        v = self.mean * (1.0 + self.contrast * pol * sign)
        img[mask] = _disp(v[mask], self.linear)[:, None]
        return self._done(img)

    def targets(self):
        _, mask = self._pattern()
        return [dict(name="reversal", freq_hz=self.reversal_hz, expected_hz=self.reversal_hz,
                     mask=mask, measure="frame_diff")]

    def check(self):
        if not is_frame_locked(self.reversal_hz, self.refresh_hz):
            return [f"reversal at {self.reversal_hz} Hz is not frame-locked at {self.refresh_hz} Hz"]
        return []


@dataclass
class MultiTarget(_Paradigm):
    freqs_hz: Sequence[float] = (7.5, 8.57, 10.0, 12.0)
    phases_rad: Optional[Sequence[float]] = None
    rows: int = 2
    cols: int = 2
    box_frac: float = 0.55         # box side as a fraction of the cell height

    kind = "multitarget"

    @classmethod
    def jfpm(cls, rows: int = 5, cols: int = 8, f0: float = 8.0, df: float = 0.2,
             dphi: float = 0.35 * np.pi, **kw) -> "MultiTarget":
        """Joint frequency-phase layout of the 40-target SSVEP benchmark (8-15.8 Hz)."""
        n = rows * cols
        idx = np.arange(n)
        return cls(freqs_hz=tuple(np.round(f0 + df * idx, 4)),
                   phases_rad=tuple(np.round((dphi * idx) % (2 * np.pi), 4)),
                   rows=rows, cols=cols, **kw)

    def _boxes(self):
        W, H = self.size
        ch, cw = H / self.rows, W / self.cols
        side = self.box_frac * min(ch, cw)
        out = []
        for i in range(self.rows):
            for j in range(self.cols):
                cy, cx = (i + 0.5) * ch, (j + 0.5) * cw
                y0, y1 = int(round(cy - side / 2)), int(round(cy + side / 2))
                x0, x1 = int(round(cx - side / 2)), int(round(cx + side / 2))
                out.append((y0, y1, x0, x1))
        return out

    def _targets(self):
        ph = self.phases_rad if self.phases_rad is not None else [0.0] * len(self.freqs_hz)
        return [Target(f, p) for f, p in zip(self.freqs_hz, ph)]

    def frame(self, k):
        img = self._canvas()
        t = k / self.refresh_hz
        for (y0, y1, x0, x1), tg in zip(self._boxes(), self._targets()):
            img[y0:y1, x0:x1] = _disp(tg.value(t), self.linear)
        return self._done(img)

    def targets(self):
        W, H = self.size
        out = []
        for n, ((y0, y1, x0, x1), tg) in enumerate(zip(self._boxes(), self._targets())):
            m = np.zeros((H, W), bool)
            m[y0 + 2:y1 - 2, x0 + 2:x1 - 2] = True
            out.append(dict(name=f"box{n}", freq_hz=tg.freq_hz, expected_hz=tg.freq_hz,
                            mask=m, measure="luminance"))
        return out


@dataclass
class Hemifield(_Paradigm):
    f_left: float = 7.5
    f_right: float = 12.0
    radius_frac: float = 0.28
    offset_frac: float = 0.27      # patch centre from screen centre, fraction of width
    texture_cpp: float = 0.06      # grating cycles per pixel inside each patch
    cue: Optional[str] = None      # 'left' | 'right' | None, a static arrow at fixation

    kind = "hemifield"

    def _masks(self):
        X, Y = _grid(self.size)
        r = self.radius_frac * self.size[1]
        dx = self.offset_frac * self.size[0]
        return np.hypot(X + dx, Y) <= r, np.hypot(X - dx, Y) <= r

    def frame(self, k):
        X, Y = _grid(self.size)
        tex = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * self.texture_cpp * (X + Y) / np.sqrt(2)))
        img = self._canvas()
        t = k / self.refresh_hz
        for m, f in zip(self._masks(), (self.f_left, self.f_right)):
            v = Target(f).value(t)
            img[m] = _disp(tex[m] * v, self.linear)[:, None]
        if self.cue in ("left", "right"):
            H, W = img.shape[:2]
            cy, cx = H // 2, W // 2
            s = -1 if self.cue == "left" else 1
            for i in range(10):
                img[cy - 10 + i: cy + 10 - i, cx + s * (8 + i)] = (1.0, 1.0, 1.0)
        return self._done(img)

    def targets(self):
        ml, mr = self._masks()
        return [dict(name="left", freq_hz=self.f_left, expected_hz=self.f_left, mask=ml, measure="luminance"),
                dict(name="right", freq_hz=self.f_right, expected_hz=self.f_right, mask=mr, measure="luminance")]


def _natural_texture(size, seed=0, beta=2.0) -> np.ndarray:
    """Grey 1/f^beta image (natural-scene amplitude spectrum), values in [0, 1]."""
    W, H = size
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    f = np.hypot(fx, fy)
    f[0, 0] = 1.0
    spec = (rng.standard_normal(f.shape) + 1j * rng.standard_normal(f.shape)) * f ** (-beta / 2)
    spec[0, 0] = 0
    img = np.fft.irfft2(spec, s=(H, W))
    img = (img - img.mean()) / (img.std() + 1e-12)
    return np.clip(0.5 + 0.18 * img, 0, 1)[..., None].repeat(3, axis=2)


@dataclass
class Intermodulation(_Paradigm):
    f1: float = 5.88
    f2: float = 7.14
    image: Optional[np.ndarray] = None   # (H, W, 3) floats in [0, 1] or uint8, None = 1/f texture
    seed: int = 0
    fixation: bool = True

    kind = "intermodulation"

    def _img(self):
        if self.image is None:
            return _natural_texture(self.size, self.seed)
        im = np.asarray(self.image)
        im = im / 255.0 if im.dtype == np.uint8 else im.astype(np.float64)
        return srgb_to_linear(im) if self.linear else im

    def frame(self, k):
        im = self._img()
        mean = im.mean(axis=(0, 1), keepdims=True)
        W = self.size[0]
        t = k / self.refresh_hz
        out = np.empty_like(im)
        for sl, f in ((slice(0, W // 2), self.f1), (slice(W // 2, W), self.f2)):
            c = Target(f).value(t)
            out[:, sl] = mean + (im[:, sl] - mean) * c
        return self._done(_disp(out, self.linear))

    def targets(self):
        W, H = self.size
        l = np.zeros((H, W), bool); l[:, 4:W // 2 - 4] = True
        r = np.zeros((H, W), bool); r[:, W // 2 + 4:W - 4] = True
        return [dict(name="left half", freq_hz=self.f1, expected_hz=self.f1, mask=l, measure="contrast"),
                dict(name="right half", freq_hz=self.f2, expected_hz=self.f2, mask=r, measure="contrast")]

    def intermodulation_hz(self, order: int = 3) -> List[float]:
        out = set()
        for a in range(1, order + 1):
            for b in range(1, order + 1):
                for s in (1, -1):
                    f = abs(a * self.f1 + s * b * self.f2)
                    if 0 < f < self.refresh_hz / 2 and a + b <= order:
                        out.add(round(f, 4))
        return sorted(out)


@dataclass
class RadialMotion(_Paradigm):
    freq_hz: float = 6.0           # expansion-contraction cycles per second
    rings: float = 8.0             # radial cycles across the radius
    spokes: int = 24               # angular cycles
    amplitude_cycles: float = 0.5  # peak radial shift, in ring cycles
    radius_frac: float = 0.48

    kind = "radial_motion"

    def frame(self, k):
        X, Y = _grid(self.size)
        R = self.radius_frac * self.size[1]
        r = np.hypot(X, Y) / R
        th = np.arctan2(Y, X)
        shift = self.amplitude_cycles * np.sin(2 * np.pi * self.freq_hz * k / self.refresh_hz)
        rad = np.sign(np.sin(2 * np.pi * (self.rings * r - shift)))
        ang = np.sign(np.sin(self.spokes * th))
        v = 0.5 + 0.5 * rad * ang
        img = self._canvas()
        m = r <= 1.0
        img[m] = _disp(v[m], self.linear)[:, None]
        return self._done(img)

    def targets(self):
        X, Y = _grid(self.size)
        m = np.hypot(X, Y) <= self.radius_frac * self.size[1]
        return [dict(name="motion", freq_hz=self.freq_hz, expected_hz=2 * self.freq_hz,
                     mask=m, measure="frame_diff")]


@dataclass
class Oddball(_Paradigm):
    base_hz: float = 6.0
    every: int = 5                 # oddball rate = base_hz / every
    base_images: Sequence[np.ndarray] = ()
    oddball_images: Sequence[np.ndarray] = ()
    seed: int = 0

    kind = "oddball"

    def _pick(self, cycle: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed * 100003 + cycle)
        pool = self.oddball_images if (cycle + 1) % self.every == 0 else self.base_images
        im = np.asarray(pool[rng.integers(len(pool))])
        im = im / 255.0 if im.dtype == np.uint8 else im.astype(np.float64)
        return srgb_to_linear(im) if self.linear else im

    def frame(self, k):
        t = k / self.refresh_hz
        cycle = int(np.floor(t * self.base_hz))
        c = 0.5 - 0.5 * np.cos(2 * np.pi * self.base_hz * t)      # 0 -> 1 -> 0 within a cycle
        im = self._pick(cycle)
        bg = float(self.background)
        out = bg + (im - bg) * c
        return self._done(_disp(out, self.linear))

    def targets(self):
        W, H = self.size
        m = np.ones((H, W), bool)
        return [dict(name="base", freq_hz=self.base_hz, expected_hz=self.base_hz, mask=m, measure="contrast"),
                dict(name="oddball (warmth)", freq_hz=self.base_hz / self.every,
                     expected_hz=self.base_hz / self.every, mask=m, measure="warmth")]

    def to_dict(self):
        d = super().to_dict()
        d.pop("base_images", None); d.pop("oddball_images", None)
        d["n_base_images"], d["n_oddball_images"] = len(self.base_images), len(self.oddball_images)
        return d


PARADIGMS = {c.kind: c for c in (Flicker, Checkerboard, MultiTarget, Hemifield,
                                  Intermodulation, RadialMotion, Oddball)}


def from_dict(d: dict) -> _Paradigm:
    d = dict(d)
    cls = PARADIGMS[d.pop("kind")]
    if "target" in d and isinstance(d["target"], dict):
        d["target"] = Target(**d["target"])
    d.pop("n_base_images", None); d.pop("n_oddball_images", None)
    return cls(**d)


def render(stim: _Paradigm, path, duration_s: float, codec: str = "ffv1") -> Path:
    """Write ``duration_s`` of the stimulus at its refresh rate, with a JSON sidecar."""
    from .video_io import VideoWriter
    path = Path(path)
    for w in stim.check():
        import warnings
        warnings.warn(w)
    n = int(round(duration_s * stim.refresh_hz))
    with VideoWriter(path, stim.refresh_hz, stim.size, codec=codec) as wr:
        for k in range(n):
            wr.write(stim.frame(k))
    side = dict(paradigm=stim.to_dict(), duration_s=duration_s, n_frames=n, codec=codec,
                generator="HNA.generation.tagging")
    if isinstance(stim, Intermodulation):
        side["intermodulation_hz"] = stim.intermodulation_hz()
    Path(str(path) + ".tagging.json").write_text(json.dumps(side, indent=1, default=float))
    return path


def validate(stim: _Paradigm, path, min_snr_db: float = 10.0) -> List[dict]:
    """Read the video back and find each tagged frequency in its region.

    ``luminance`` is mean linear luminance in the region, ``contrast`` its
    standard deviation, ``frame_diff`` the mean absolute change from the
    previous frame, ``warmth`` red minus blue. For ``Intermodulation`` the
    rows also give the stimulus power at the intermodulation frequencies,
    which stays at the noise level when the halves are tagged cleanly.
    """
    from .video_io import iter_frames_rgb, probe
    from .validate import peak_snr
    fs = probe(path)["fps"]
    tg = stim.targets()
    series = {i: [] for i in range(len(tg))}
    prev = None
    for fr in iter_frames_rgb(path):
        lin = srgb_to_linear(fr / 255.0) if stim.linear else fr / 255.0
        lum = lin @ np.array([0.2126, 0.7152, 0.0722])
        for i, t in enumerate(tg):
            m = t["mask"]
            if t["measure"] == "luminance":
                series[i].append(lum[m].mean())
            elif t["measure"] == "contrast":
                series[i].append(lum[m].std())
            elif t["measure"] == "warmth":
                series[i].append((lin[..., 0] - lin[..., 2])[m].mean())
            elif t["measure"] == "frame_diff":
                series[i].append(np.nan if prev is None else np.abs(lum - prev)[m].mean())
        prev = lum
    rows = []
    n_frames = max(len(v) for v in series.values())
    tol = max(0.05, 1.01 * fs / n_frames)     # at least one frequency bin
    for i, t in enumerate(tg):
        y = np.asarray(series[i], float)
        y = y[np.isfinite(y)]
        p = peak_snr(y, fs, t["expected_hz"], tol_hz=tol, min_snr_db=min_snr_db)
        row = dict(paradigm=stim.kind, target=t["name"], measure=t["measure"],
                   freq_hz=t["freq_hz"], expected_hz=t["expected_hz"],
                   peak_hz=round(p["peak_hz"], 3), snr_db=round(p["snr_db"], 1), passed=p["passed"])
        rows.append(row)
    if isinstance(stim, Intermodulation):
        ys = [np.asarray(series[i], float) for i in range(2)]
        im = []
        for f in stim.intermodulation_hz():
            if any(abs(f - x) < 0.05 for x in (stim.f1, stim.f2, 2 * stim.f1, 2 * stim.f2)):
                continue
            im.append(max(peak_snr(y, fs, f, tol_hz=tol)["snr_db"] for y in ys))
        for r in rows:
            r["max_im_snr_db"] = round(float(np.nanmax(im)), 1) if im else float("nan")
    return rows
