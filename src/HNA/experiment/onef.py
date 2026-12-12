"""The spectral-exponent tracking task: design and stimuli.

The task follows Waschke et al. (2021, eLife 10:e70068). A light and a sound
run together for 4 to 4.5 s. The amplitude of each follows its own 1/f^x
noise, with x drawn from 0, 1, 2 and 3 independently for light and sound. The
participant attends one of the two for a block of 36 trials and presses space
when its modulation turns sinusoidal for 400 ms. The depth of that target
follows a staircase that holds detection near 70%.

Visual conditions (``cond_v`` of a trial)

``disk``          a disk whose luminance follows the series, between 0.5 and 1
                  (the stimulus of the paper)
``scene_light``   a rendered fire or shallow water with nothing driven, under
                  a gain that holds the mean brightness of every frame on the
                  series. The light signal equals that of the disk and the
                  picture is a moving natural scene.
``water_motion``  rendered shallow water whose wave speed follows the series,
                  so the frame-to-frame change carries it. A gain holds the
                  mean brightness level.

In both scene conditions the gain of a frame is its target brightness over
the brightness measured in the clip (``clips.npz``), so the brightness a trial
delivers equals its target wherever the gain stays below 1.

Sound carriers (``carrier_a``): ``white`` (noise above 200 Hz, as in the
paper), ``fire`` and ``water`` (synthetic textures), all multiplied by a
series between 0.1 and 1.

Everything a trial presents is a function of the protocol and the stimulus
bank, so ``trial_visual`` and ``trial_audio`` return the same values in the
session runner, in the simulator and in the analysis. This module needs numpy
and scipy only, so the PsychoPy standalone Python imports it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

__all__ = ["clip_name", "clip_reference", "trial_series", "trial_modulator_a", "annotate", "all_trials",
           "save_protocol", "BETAS", "FPS_V", "FS_MOD_A", "FS_A", "SERIES_S", "powerlaw_series", "make_bank", "load_bank",
           "texture", "design", "trial_frames", "trial_visual", "trial_audio", "trial_measure",
           "apply_target", "Staircase", "SimObserver", "analysis_window", "series_exponent",
           "VISUAL_CONDS", "MEASURE_OF", "SCENES_OF", "DESIGNS"]

BETAS = (0, 1, 2, 3)
FPS_V = 60.0                 # visual series and clips, frames per second
FS_MOD_A = 1000.0            # sound modulator, samples per second
FS_A = 48000                 # sound
SERIES_S = 30.0              # length of every series, carrier and clip (trials are cut from them)
V_LO, V_HI = 0.5, 1.0        # range of the light
A_LO, A_HI = 0.1, 1.0        # range of the sound modulator
TARGET_S = 0.4
VISUAL_CONDS = ("disk", "scene_light", "water_motion")
#: the whole-frame measure that carries the series in each visual condition
MEASURE_OF = {"disk": "luminance", "scene_light": "brightness", "water_motion": "frame_change"}
#: scenes of each condition (a condition with two alternates between them)
SCENES_OF = {"scene_light": ("fire", "water"), "water_motion": ("water",)}
#: blocks of noise and of scenes in each named design
DESIGNS = {"replication": (12, 0), "generalisation": (0, 12), "combined": (6, 6), "rehearsal": (1, 1)}


# --------------------------------------------------------------------------- series
def powerlaw_series(n: int, fs: float, beta: float, seed: int, f_hi: Optional[float] = None) -> np.ndarray:
    """``n`` samples of 1/f^beta noise by inverse Fourier transform, scaled to span [0, 1].

    The amplitude spectrum is exact and the phases are random, as in the
    paper. ``f_hi`` removes everything above it.
    """
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    amp = np.zeros(f.size)
    amp[1:] = f[1:] ** (-beta / 2.0)
    if f_hi is not None:
        amp[f > f_hi] = 0.0
    x = np.fft.irfft(amp * np.exp(2j * np.pi * rng.random(f.size)), n)
    return (x - x.min()) / (x.max() - x.min())


def series_exponent(x, fs: float, band=(1.0, 25.0)) -> float:
    """Exponent of a 1/f^x fit to the spectrum of a short series over ``band``."""
    from ..core.rhythm import aperiodic, spectrum
    x = np.asarray(x, float)
    if x.size < 16 or np.ptp(x) == 0:
        return float("nan")
    hi = min(band[1], 0.45 * fs)
    return float(aperiodic(spectrum(x - x.mean(), fs, "multitaper"), (band[0], hi), "linear")["beta"])


# --------------------------------------------------------------------------- sound carriers
def texture(kind: str, duration_s: float = SERIES_S, fs: int = FS_A, seed: int = 0) -> np.ndarray:
    """A steady sound carrier with unit RMS (mono float32).

    ``white`` is noise above 200 Hz. ``fire`` is a low roar with a hiss and
    crackles, about 14 per second. ``water`` is noise shaped like a running
    stream with short rising chirps, about 30 per second.
    """
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))

    def band(x, lo, hi, order=2):
        if lo and hi:
            sos = butter(order, [lo, hi], "bandpass", fs=fs, output="sos")
        elif lo:
            sos = butter(order, lo, "highpass", fs=fs, output="sos")
        else:
            sos = butter(order, hi, "lowpass", fs=fs, output="sos")
        return sosfilt(sos, x)

    def norm(x):
        return x / np.sqrt(np.mean(x ** 2))

    if kind == "white":
        x = band(rng.normal(size=n), 200.0, None, 4)
    elif kind == "fire":
        roar = norm(band(rng.normal(size=n), 40.0, 350.0))
        hiss = norm(band(rng.normal(size=n), 2500.0, 9000.0))
        crack = np.zeros(n)
        for i0 in rng.integers(0, n - 800, int(14 * duration_s)):
            m = int(rng.integers(60, 500))
            crack[i0:i0 + m] += rng.lognormal(0.0, 0.7) * rng.normal(size=m) * np.exp(-np.arange(m) / (0.18 * m))
        crack = norm(band(crack, 1200.0, 7000.0))
        x = 1.0 * roar + 0.22 * hiss + 0.55 * crack
    elif kind == "water":
        wash = norm(band(rng.normal(size=n), 350.0, 5000.0, 1))
        fine = norm(band(rng.normal(size=n), 3000.0, 11000.0, 1))
        chirp = np.zeros(n)
        for i0 in rng.integers(0, n - 4000, int(30 * duration_s)):
            m = int(rng.integers(900, 3400))
            t = np.arange(m) / fs
            f0, f1 = rng.uniform(500, 1800), rng.uniform(1.2, 2.2)
            ph = 2 * np.pi * f0 * (t + (f1 - 1) * t ** 2 / (2 * t[-1]))
            chirp[i0:i0 + m] += rng.lognormal(0.0, 0.5) * np.sin(ph) * np.hanning(m)
        x = 1.0 * wash + 0.3 * fine + 0.5 * norm(chirp)
    else:
        raise ValueError(f"unknown texture {kind!r}; choose white, fire or water")
    x = norm(x)
    x = norm(3.0 * np.tanh(x / 3.0))                           # crackles and chirps stay within 3 RMS
    return x.astype(np.float32)


# --------------------------------------------------------------------------- bank
def make_bank(path, seed: int = 0) -> dict:
    """Write the series and sound carriers every protocol draws from.

    ``mod_v_<cond>[beta]`` holds one series per visual condition and exponent
    at ``FPS_V``, ``mod_a[beta]`` the sound series at ``FS_MOD_A``, and
    ``carrier_<kind>`` the sound carriers. All span [0, 1] and last ``SERIES_S``.
    """
    nv, na = int(SERIES_S * FPS_V), int(SERIES_S * FS_MOD_A)
    out = {}
    for ci, c in enumerate(VISUAL_CONDS):
        out[f"mod_v_{c}"] = np.stack([powerlaw_series(nv, FPS_V, b, seed + 100 * ci + b) for b in BETAS])
    out["mod_a"] = np.stack([powerlaw_series(na, FS_MOD_A, b, seed + 900 + b, f_hi=100.0) for b in BETAS])
    for ki, k in enumerate(("white", "fire", "water")):
        out[f"carrier_{k}"] = texture(k, seed=seed + 950 + ki)
    np.savez(path, seed=seed, **out)
    return out


def load_bank(path) -> Dict[str, np.ndarray]:
    """The bank as a dict, with the per-frame measures of the clips when present."""
    path = Path(path)
    with np.load(path) as z:
        bank = {k: z[k] for k in z.files}
    clips = path.with_name("clips.npz")
    if clips.exists():
        with np.load(clips) as z:
            bank.update({k: z[k] for k in z.files})
    return bank


# --------------------------------------------------------------------------- target
def apply_target(v: np.ndarray, fs: float, onset_s: float, freq_hz: float, depth: float,
                 lo: float, hi: float, dur_s: float = TARGET_S) -> np.ndarray:
    """Replace ``dur_s`` of a series by a sine, the target of the task.

    The sine has amplitude ``depth * (hi - lo) / 2`` around the mean of the
    span it replaces, moved inside ``[lo, hi]`` where needed. The series
    cross-fades into it over 10 ms where the sampling rate resolves that.
    """
    out = np.array(v, float)
    i0, n = int(round(onset_s * fs)), int(round(dur_s * fs))
    n = min(n, out.size - i0)
    if n <= 1 or depth <= 0:
        return out
    amp = depth * (hi - lo) / 2.0
    c = float(np.clip(out[i0:i0 + n].mean(), lo + amp, hi - amp))
    tone = c + amp * np.sin(2 * np.pi * freq_hz * np.arange(n) / fs)
    m = int(0.010 * fs)
    if m >= 2 and n > 2 * m:
        w = np.ones(n)
        w[:m] = np.linspace(0.0, 1.0, m)
        w[-m:] = w[:m][::-1]
        tone = w * tone + (1.0 - w) * out[i0:i0 + n]
    out[i0:i0 + n] = tone
    return out


def _dim_target(n: int, fs: float, onset_s: float, freq_hz: float, depth: float, dur_s: float = TARGET_S):
    """Gain of 1 with a sinusoidal dimming of ``depth / 2`` at the target."""
    g = np.ones(n)
    i0, m = int(round(onset_s * fs)), int(round(dur_s * fs))
    m = min(m, n - i0)
    if m > 1 and depth > 0:
        g[i0:i0 + m] = 1.0 - 0.25 * depth * (1.0 - np.cos(2 * np.pi * freq_hz * np.arange(m) / fs))
    return g


# --------------------------------------------------------------------------- what a trial presents
def trial_frames(tr: dict) -> int:
    """Number of frames of a trial at ``FPS_V``."""
    return int(round(tr["dur_s"] * FPS_V))


def clip_name(tr: dict) -> str:
    """The clip a scene trial shows."""
    return f"plain_{tr['scene']}" if tr["cond_v"] == "scene_light" else f"water_motion_b{tr['beta_v']}"


def clip_reference(bank: dict, name: str) -> float:
    """Brightness that a series value of 1 maps to in a clip: the 2nd
    percentile of the clip's brightness, so the gain stays below 1 in nearly
    every frame."""
    key = f"_ref_{name}"
    if key not in bank:
        bank[key] = float(np.percentile(np.asarray(bank[f"clip_{name}_brightness"], float), 2.0))
    return bank[key]


def trial_series(bank: dict, tr: dict, depth: Optional[float] = None) -> np.ndarray:
    """The light series a trial aims at, one value per frame, 1 being full light.

    ``depth`` is the depth of the visual target (None or 0 leaves it out). In
    ``water_motion`` the light is level and the target is a sinusoidal dimming.
    """
    n = trial_frames(tr)
    tg = tr.get("target") or {}
    on = bool(depth) and tg.get("modality") == "visual"
    c = tr["cond_v"]
    if c == "water_motion":
        return 0.9 * _dim_target(n, FPS_V, tg["onset_s"], tg["freq_hz"], depth) if on else np.full(n, 0.9)
    m = bank[f"mod_v_{c}"][BETAS.index(tr["beta_v"]), tr["start_m"]:tr["start_m"] + n]
    v = V_LO + (V_HI - V_LO) * m
    return apply_target(v, FPS_V, tg["onset_s"], tg["freq_hz"], depth, V_LO, V_HI) if on else v


def trial_visual(bank: dict, tr: dict, depth: Optional[float] = None) -> np.ndarray:
    """What the runner draws, one value per frame at ``FPS_V``: the luminance
    of the disk, or the gain over the frame of the clip."""
    v = trial_series(bank, tr, depth)
    if tr["cond_v"] == "disk":
        return v
    name = clip_name(tr)
    b = np.asarray(bank[f"clip_{name}_brightness"][tr["start_v"]:tr["start_v"] + v.size], float)
    return np.clip(clip_reference(bank, name) * v / b, 0.0, 1.0)


def trial_measure(bank: dict, tr: dict, depth: Optional[float] = None, measure: Optional[str] = None) -> np.ndarray:
    """A whole-frame series the light of a trial delivered, one value per frame.

    The default is the measure that carries the series in the trial's
    condition (``MEASURE_OF``): luminance of the disk, mean brightness of the
    frame, or frame-to-frame change.
    """
    g = trial_visual(bank, tr, depth)
    c = tr["cond_v"]
    if c == "disk":
        return g
    what = measure or MEASURE_OF[c]
    m = np.asarray(bank[f"clip_{clip_name(tr)}_{what}"][tr["start_v"]:tr["start_v"] + g.size], float)
    return m * g


def trial_modulator_a(bank: dict, tr: dict, depth: Optional[float] = None) -> np.ndarray:
    """The sound modulator of a trial at ``FS_MOD_A``, between ``A_LO`` and ``A_HI``."""
    n = int(round(tr["dur_s"] * FS_MOD_A))
    m = A_LO + (A_HI - A_LO) * bank["mod_a"][BETAS.index(tr["beta_a"]), tr["start_a"]:tr["start_a"] + n]
    tg = tr.get("target") or {}
    if depth and tg.get("modality") == "auditory":
        m = apply_target(m, FS_MOD_A, tg["onset_s"], tg["freq_hz"], depth, A_LO, A_HI)
    return m


def trial_audio(bank: dict, tr: dict, depth: Optional[float] = None, level: float = 0.2) -> np.ndarray:
    """The sound of a trial: carrier times modulator, mono float32 at ``FS_A``."""
    m = trial_modulator_a(bank, tr, depth)
    n = int(round(tr["dur_s"] * FS_A))
    car = bank[f"carrier_{tr['carrier_a']}"][tr["start_c"]:tr["start_c"] + n]
    x = car * np.interp(np.arange(n) / FS_A, np.arange(m.size) / FS_MOD_A, m)
    r = int(0.010 * FS_A)
    x[:r] *= np.linspace(0, 1, r)
    x[-r:] *= np.linspace(1, 0, r)
    return np.clip(x * level, -1.0, 1.0).astype(np.float32)


def analysis_window(tr: dict, start_s: float = 0.6) -> tuple:
    """Span of a trial used for the EEG spectrum: from ``start_s`` to the target."""
    tg = tr.get("target") or {}
    return start_s, float(tg.get("onset_s", tr["dur_s"]))


# --------------------------------------------------------------------------- design
def _balanced(rng, groups: Sequence, n_rep: int):
    return list(rng.permutation(np.repeat(np.arange(len(groups)), n_rep)))


def _block(rng, kind: str, attend: str, n: int = 36) -> list:
    """The trials of one block, in presentation order."""
    if kind == "noise":
        conds = ["disk"] * n
    else:
        conds = ["scene_light", "water_motion"] * (n // 2)
    conds = sorted(conds)
    bv = np.zeros(n, int)
    for c in set(conds):                                   # every exponent equally often in every condition
        idx = [i for i, x in enumerate(conds) if x == c]
        bv[idx] = rng.permutation(np.resize(BETAS, len(idx)))
    for _ in range(2000):                                  # sound exponents balanced and unrelated to the light
        ba = rng.permutation(np.resize(BETAS, n))
        if abs(np.corrcoef(bv, ba)[0, 1]) < 0.05:
            break
    trials, seen = [], {}
    for i in range(n):
        c = conds[i]
        scene = None
        if c in SCENES_OF:                                 # a condition with two scenes alternates between them
            scene = SCENES_OF[c][seen.get(c, 0) % len(SCENES_OF[c])]
            seen[c] = seen.get(c, 0) + 1
        dur = round(float(rng.uniform(4.0, 4.5)) * FPS_V) / FPS_V
        nv, na, nc = int(round(dur * FPS_V)), int(round(dur * FS_MOD_A)), int(round(dur * FS_A))
        trials.append(dict(
            cond_v=c, scene=scene, carrier_a="white" if kind == "noise" else scene,
            beta_v=int(bv[i]), beta_a=int(ba[i]), attend=attend, dur_s=dur,
            iti_s=round(float(rng.uniform(2.0, 3.25)), 3),
            start_v=int(rng.integers(0, int(SERIES_S * FPS_V) - nv)),      # first frame of the clip
            start_m=int(rng.integers(0, int(SERIES_S * FPS_V) - nv)),      # first sample of the light series
            start_a=int(rng.integers(0, int(SERIES_S * FS_MOD_A) - na)),
            start_c=int(rng.integers(0, int(SERIES_S * FS_A) - nc)),
            target=dict(modality=attend, onset_s=round(float(rng.uniform(1.6, dur - 0.6)) * FPS_V) / FPS_V,
                        freq_hz=round(float(rng.uniform(6.0, 7.5)), 2))))
    return [trials[i] for i in rng.permutation(n)]


def design(participant: str = "00", n_noise: int = 6, n_scene: int = 6, refresh_hz: float = 60.0,
           trials_per_block: int = 36, seed: Optional[int] = None, bank: Optional[dict] = None) -> dict:
    """The protocol of one participant.

    Blocks come in pairs of the same kind, one with attention to the light and
    one to the sound, and the attended modality alternates from block to
    block. The first modality and the first kind follow from the seed, which
    defaults to a number derived from ``participant``. With ``bank`` every
    trial gets the exponent of the series it presents (``exp_v``, ``exp_a``).
    """
    if refresh_hz % FPS_V:
        raise ValueError(f"the refresh rate must be a multiple of {FPS_V:g} Hz")
    if seed is None:
        seed = int.from_bytes(str(participant).encode(), "little") % (2 ** 31)
    rng = np.random.default_rng(seed)
    first_att = int(rng.integers(0, 2))
    kinds = []
    pairs = ["noise"] * (n_noise // 2) + ["scene"] * (n_scene // 2)
    if n_noise and n_scene:                               # alternate pairs, the first kind at random
        a, b = ("noise", "scene") if rng.integers(0, 2) else ("scene", "noise")
        pairs = []
        na_, nb_ = (n_noise if a == "noise" else n_scene) // 2, (n_noise if b == "noise" else n_scene) // 2
        for i in range(max(na_, nb_)):
            pairs += [a] * (i < na_) + [b] * (i < nb_)
    for p in pairs:
        kinds += [p, p]
    kinds += ["noise"] * (n_noise % 2) + ["scene"] * (n_scene % 2)
    att = ("visual", "auditory")
    blocks = [dict(index=i, kind=k, attend=att[(i + first_att) % 2],
                   trials=_block(rng, k, att[(i + first_att) % 2], trials_per_block))
              for i, k in enumerate(kinds)]
    practice = []
    present = sorted({b["kind"] for b in blocks})
    for a_ in att:                                        # four clear targets per modality
        for k in present:
            practice += _block(rng, k, a_, trials_per_block)[:4 // len(present)]
    ti = 0
    for b in blocks:
        for tr in b["trials"]:
            tr.update(index=ti, block=b["index"], kind=b["kind"])
            ti += 1
    for i, tr in enumerate(practice):
        tr.update(index=-1 - i, block=-1, kind="practice")
    proto = dict(name="onef", version=1, participant=str(participant), seed=int(seed), refresh_hz=float(refresh_hz),
                 fps_v=FPS_V, bank="stimuli/bank.npz",
                 clips={**{f"water_motion_b{b}": f"stimuli/water_motion_b{b}.mp4" for b in BETAS},
                        **{f"plain_{s}": f"stimuli/plain_{s}.mp4" for s in ("fire", "water")}},
                 timing=dict(cue_s=0.25, cue_to_onset_s=0.5, target_s=TARGET_S, response_window_s=[0.15, 1.5],
                             rest_s=0.5, break_s=60.0),
                 staircase=dict(start=0.8, step_db=1.0, target=0.70, lo=0.02, hi=1.0),
                 practice=practice, blocks=blocks)
    if bank is not None:
        annotate(proto, bank)
    return proto


def annotate(proto: dict, bank: dict) -> dict:
    """Add ``exp_v`` and ``exp_a`` to every trial: the exponent of the series it presents.

    Both are fitted over 1 to 25 Hz on the whole trial without its target, as
    the single-trial stimulus exponents of the paper.
    """
    for tr in proto["practice"] + [t for b in proto["blocks"] for t in b["trials"]]:
        try:
            tr["exp_v"] = round(series_exponent(trial_measure(bank, tr), FPS_V), 3)
        except KeyError:
            tr["exp_v"] = None                                # clip measures are not in the bank yet
        tr["exp_a"] = round(series_exponent(trial_modulator_a(bank, tr), FS_MOD_A), 3)
    return proto


def all_trials(proto: dict, practice: bool = False) -> list:
    out = [t for b in proto["blocks"] for t in b["trials"]]
    return (list(proto["practice"]) + out) if practice else out


def save_protocol(proto: dict, path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(proto, indent=1))
    return path


# --------------------------------------------------------------------------- staircase and a simulated observer
class Staircase:
    """Weighted up-down rule on the target depth (Kaernbach 1991).

    A hit lowers the depth by ``step_db`` and a miss raises it by
    ``step_db * target / (1 - target)``, which settles where the hit rate
    equals ``target``.
    """

    def __init__(self, start: float = 0.8, step_db: float = 1.0, target: float = 0.70,
                 lo: float = 0.02, hi: float = 1.0):
        self.depth, self.step_db, self.target, self.lo, self.hi = float(start), step_db, target, lo, hi
        self.history = []

    def update(self, hit: bool) -> float:
        self.history.append((self.depth, bool(hit)))
        db = -self.step_db if hit else self.step_db * self.target / (1.0 - self.target)
        self.depth = float(np.clip(self.depth * 10 ** (db / 20.0), self.lo, self.hi))
        return self.depth


class SimObserver:
    """A simulated participant for rehearsals: detects a target with a
    probability that grows with its depth, and answers after about 0.5 s."""

    def __init__(self, seed: int = 0, d50: Optional[dict] = None, slope: float = 0.12, lapse: float = 0.04,
                 false_alarm: float = 0.03):
        self.rng = np.random.default_rng(seed)
        self.d50 = d50 or dict(visual=0.25, auditory=0.4)
        self.slope, self.lapse, self.fa = slope, lapse, false_alarm

    def p_hit(self, modality: str, depth: float) -> float:
        z = (np.log10(max(depth, 1e-4)) - np.log10(self.d50[modality])) / self.slope
        return float(self.lapse + (1 - 2 * self.lapse) / (1 + np.exp(-z)))

    def respond(self, modality: str, depth: float, onset_s: float) -> Optional[float]:
        """Time of the key press within the trial, or None."""
        if self.rng.random() < self.fa:
            return float(self.rng.uniform(0.3, max(onset_s, 0.4)))
        if self.rng.random() < self.p_hit(modality, depth):
            return float(onset_s + np.clip(self.rng.normal(0.52, 0.09), 0.25, 1.3))
        return None
