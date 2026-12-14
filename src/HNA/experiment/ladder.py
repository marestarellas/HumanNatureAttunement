"""A frequency ladder: the same tags in controlled and in natural stimuli.

Two tiers, each a protocol for ``HNA.experiment.runner``.

**Fast tier** (steady-state responses, 3 to 30 Hz, 40 Hz on a 120 Hz display).
Each frequency appears in four forms, three trials of 12 s each.

==================  ====================================================
``light_disk``      a disk whose luminance follows a sine
``light_scene``     a natural scene (fire, water, trees or grass) under a
                    gain with the same sine, so the light of the whole
                    picture rises and falls
``motion_texture``  a grey 1/f texture drifting sideways, its speed
                    following ``1 + 0.8 sin``, so the amount of motion
                    carries the tag and the luminance stays level
``motion_scene``    a natural scene whose playback speed follows the same
                    law
==================  ====================================================

Light and its controlled form share one modulation, a gain between 0.6 and 1.
Motion and its controlled form share one modulation, a speed between 0.2 and
1.8 times the mean. The scene of a trial rotates over the four scenes with the
frequency and the repeat, from an offset set by the participant code.

**Slow tier** (0.1 to 4 Hz, the band of breathing, of the slow rhythms of
the heart, and of sway, waves and flames). Each frequency appears once in
four forms, for 60 s each (30 s at 2 and 4 Hz): the
disk, the drifting texture, a scene whose sunlight follows the sine, and a
scene whose wind follows it. The scene physics carries the slow drive, since
wind, waves and clouds look natural at these rates. Paced breathing is an
option of the protocol (``paced=True``). Its trials at 0.1 and 0.25 Hz then
ask the participant to breathe with the stimulus.

``build_stimuli`` renders the clips once for every participant.
``design`` writes the two protocols of one participant.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["FAST_LIGHT_HZ", "FAST_MOTION_HZ", "GAMMA_HZ", "SLOW_HZ", "FAST_SCENES", "SLOW_SCENES",
           "design", "build_stimuli", "check_stimuli", "clip_name", "drift_position"]

FAST_LIGHT_HZ = (3.0, 4.0, 5.0, 6.0, 7.5, 10.0, 12.0, 15.0, 20.0, 30.0)
FAST_MOTION_HZ = (3.0, 4.0, 5.0, 6.0, 7.5, 10.0, 12.0, 15.0)
GAMMA_HZ = (40.0,)                       # light only, on a display of 120 Hz or more
SLOW_HZ = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
PACED_HZ = (0.1, 0.25)                   # breathing rates a participant can follow
FAST_SCENES: Dict[str, Tuple[str, str]] = {"fire": ("fire", "log_closeup"), "water": ("water", "turquoise_lagoon"),
                                           "trees": ("trees", "leaf_closeup"), "grass": ("grass", "meadow")}
SLOW_SCENES: Dict[str, Tuple[str, str]] = {"grass": ("grass", "meadow"), "trees": ("trees", "birch_grove"),
                                           "sky": ("sky", "cumulus")}
PHASE = np.pi / 2                        # every tag is a cosine from trial onset (a sine sampled at
                                         # two frames per cycle would stay at its mean)
LIGHT_DEPTH = 0.4                        # gain between 1 - depth and 1
DISK_MAX = 0.8                           # luminance of the disk at gain 1
SPEED_DEPTH = 0.8                        # speed between 1 - depth and 1 + depth
DRIFT_SPEED = 0.1                        # texture drift, window widths per second
SLOW_LIGHT_DEPTH, SLOW_WIND_DEPTH = 0.3, 0.6
FAST_S, SLOW_S, PLAIN_S = 12.0, 60.0, 30.0
SLOW_SHORT_S = 30.0                      # slow-tier trials at 2 Hz and above (60 cycles or more)
FPS_FAST, FPS_SLOW = 60.0, 30.0
REPEATS = 3


def clip_name(kind: str, scene: str, freq_hz: Optional[float] = None, prop: Optional[str] = None) -> str:
    """File stem of a clip: ``plain_<scene>``, ``motion_<scene>_<f>Hz`` or ``slow_<scene>_<prop>_<f>Hz``."""
    if kind == "plain":
        return f"plain_{scene}"
    if kind == "motion":
        return f"motion_{scene}_{freq_hz:g}Hz"
    return f"slow_{scene}_{prop}_{freq_hz:g}Hz"


def drift_position(t, speed: float, freq_hz: float, depth: float, phase_rad: float = 0.0):
    """Distance drifted after ``t`` s at speed ``speed (1 + depth sin(2 pi f t + phase))``."""
    w = 2 * np.pi * freq_hz
    t = np.asarray(t, float)
    return speed * (t + depth * (np.cos(phase_rad) - np.cos(w * t + phase_rad)) / w)


# --------------------------------------------------------------------------- protocols
def _seed(participant: str) -> int:
    return int.from_bytes(str(participant).encode(), "little") % (2 ** 31)


def _disk(f: float, R: float, size) -> dict:
    from ..generation import tagging as tg
    return tg.Flicker(target=tg.Target(f, phase_rad=PHASE, mean=DISK_MAX * (1 - LIGHT_DEPTH / 2),
                                       depth=DISK_MAX * LIGHT_DEPTH),
                      radius_frac=0.45, size=size, refresh_hz=R, linear=False).to_dict()


def _drift(f: float, depth: float, seed: int) -> dict:
    return dict(kind="drift", freq_hz=f, speed=DRIFT_SPEED, depth=depth, phase_rad=PHASE, seed=seed,
                beta=2.0, contrast=0.36)


def design(participant: str = "00", refresh_hz: float = 60.0, paced: bool = False,
           seed: Optional[int] = None, size=(960, 540)) -> Tuple[dict, dict]:
    """The fast and the slow protocol of one participant."""
    R = float(refresh_hz)
    if R % FPS_FAST:
        raise ValueError(f"the refresh rate must be a multiple of {FPS_FAST:g} Hz")
    seed = _seed(participant) if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    hold = int(R // FPS_FAST)
    light_hz = list(FAST_LIGHT_HZ) + (list(GAMMA_HZ) if R >= 120 else [])
    fast_scenes = list(FAST_SCENES)
    off = int(rng.integers(0, len(fast_scenes)))
    n_plain = int(PLAIN_S * FPS_FAST)
    n_trial = int(FAST_S * FPS_FAST)
    blocks = []

    def cond(**kw):
        return dict(tier="fast", **kw)

    for i, f in enumerate(light_hz):
        blocks.append(dict(label=f"light_disk_{f:g}Hz", part="ladder_fast", duration_s=FAST_S, repeats=REPEATS,
                           prompt=False, tags=dict(freqs_hz=[f], phases_rad=[PHASE]),
                           cond=[cond(prop="light", source="disk", freq_hz=f, scene=None)] * REPEATS,
                           paradigm=_disk(f, R, list(size))))
        sc = [fast_scenes[(i + r + off) % len(fast_scenes)] for r in range(REPEATS)]
        starts = [int(rng.integers(0, n_plain - n_trial - 30)) for _ in range(REPEATS)]
        blocks.append(dict(label=f"light_scene_{f:g}Hz", part="ladder_fast", duration_s=FAST_S, repeats=REPEATS,
                           prompt=False, tags=dict(freqs_hz=[f], phases_rad=[PHASE]),
                           cond=[cond(prop="light", source="scene", freq_hz=f, scene=s) for s in sc],
                           paradigm=dict(kind="clip", files=[f"stimuli/{clip_name('plain', s)}.mp4" for s in sc],
                                         starts=starts, hold=hold,
                                         overlay=dict(freq_hz=f, depth=LIGHT_DEPTH, color="black",
                                                      phase_rad=PHASE))))
    for i, f in enumerate(FAST_MOTION_HZ):
        blocks.append(dict(label=f"motion_texture_{f:g}Hz", part="ladder_fast", duration_s=FAST_S,
                           repeats=REPEATS, prompt=False, tags=dict(freqs_hz=[f], phases_rad=[PHASE]),
                           cond=[cond(prop="motion", source="texture", freq_hz=f, scene=None)] * REPEATS,
                           paradigm=_drift(f, SPEED_DEPTH, seed % 1000)))
        sc = [fast_scenes[(i + r + off + 1) % len(fast_scenes)] for r in range(REPEATS)]
        blocks.append(dict(label=f"motion_scene_{f:g}Hz", part="ladder_fast", duration_s=FAST_S, repeats=REPEATS,
                           prompt=False, tags=dict(freqs_hz=[f], phases_rad=[PHASE]),
                           cond=[cond(prop="motion", source="scene", freq_hz=f, scene=s) for s in sc],
                           paradigm=dict(kind="clip", files=[f"stimuli/{clip_name('motion', s, f)}.mp4" for s in sc],
                                         starts=[0] * REPEATS, hold=hold)))
    n_fast = sum(b["repeats"] for b in blocks)
    fast = dict(name="ladder_fast", participant=str(participant), seed=seed, refresh_hz=R, size=list(size),
                iti_s=2.5, shuffle=True, break_every=18,
                break_text="{done} of {total} trials done. Take a short break.",
                intro="Images will appear for a few seconds at a time: a disk, a moving pattern, or a natural "
                      "scene. Some flicker or move quickly." + chr(10) + chr(10)
                      + "Keep your eyes on the red cross in the centre the whole time. Blink between trials.",
                blocks=blocks, notes=dict(n_trials=n_fast, scenes=FAST_SCENES, light_depth=LIGHT_DEPTH,
                                          speed_depth=SPEED_DEPTH, drift_speed=DRIFT_SPEED))

    slow_scenes = list(SLOW_SCENES)
    off = int(rng.integers(0, len(slow_scenes)))
    hold_slow = int(R // FPS_SLOW)
    sblocks = []
    look = "Keep your eyes on the red cross."
    for i, f in enumerate(SLOW_HZ):
        period = 1.0 / f
        pace = paced and f in PACED_HZ
        forms = [("light", "disk", None), ("motion", "texture", None),
                 ("light", "scene", slow_scenes[(i + off) % len(slow_scenes)]),
                 ("motion", "scene", slow_scenes[(i + off + 1) % len(slow_scenes)])]
        for prop, source, scene in forms:
            what = {"disk": "the disk", "texture": "the pattern", "scene": "the scene"}[source]
            if pace:
                rise = "the light grows" if prop == "light" else ("the pattern speeds up" if source == "texture"
                                                                  else "the wind rises")
                text = (f"Watch {what} for one minute. {look}" + chr(10) + chr(10)
                        + f"Breathe in as {rise} and out as it falls back. One breath takes {period:g} seconds.")
            else:
                text = f"Watch {what} for {'one minute' if f < 2.0 else 'half a minute'}. {look} Breathe as you like."
            label = f"slow_{prop}_{source}_{f:g}Hz"
            dur = SLOW_S if f < 2.0 else SLOW_SHORT_S
            if source == "disk":
                P = _disk(f, R, list(size))
            elif source == "texture":
                P = _drift(f, SPEED_DEPTH, seed % 1000)
            else:
                P = dict(kind="clip", file=f"stimuli/{clip_name('slow', scene, f, prop)}.mp4", start=0,
                         hold=hold_slow)
            sblocks.append(dict(label=label, part="ladder_slow", duration_s=dur, repeats=1, text=text,
                                tags=dict(freqs_hz=[f], phases_rad=[PHASE]), paradigm=P,
                                cond=dict(tier="slow", prop=prop, source=source, freq_hz=f, scene=scene,
                                          paced=bool(pace))))
    slow = dict(name="ladder_slow_paced" if paced else "ladder_slow", participant=str(participant), seed=seed,
                refresh_hz=R, size=list(size), iti_s=2.5, shuffle=True,
                intro="Each trial lasts half a minute to one minute. Press space when you are ready for the next one.",
                blocks=sblocks, notes=dict(n_trials=len(sblocks), scenes=SLOW_SCENES, paced=bool(paced),
                                           light_depth=SLOW_LIGHT_DEPTH, wind_depth=SLOW_WIND_DEPTH))
    return fast, slow


def minutes(proto: dict) -> float:
    return sum((b["duration_s"] + proto.get("iti_s", 2.5)) * b.get("repeats", 1) for b in proto["blocks"]) / 60


# --------------------------------------------------------------------------- stimuli
def _render_plain(scene: str, out: Path, resolution, seed: int) -> None:
    from ..generation.scenes import render_scene
    name, preset = FAST_SCENES[scene]
    kw = dict(preset_name=preset) if name == "trees" else dict(preset=preset)
    render_scene(name, out, duration_s=PLAIN_S, fps=FPS_FAST, resolution=tuple(resolution), seed=seed, **kw)


def _render_slow(scene: str, prop: str, f: float, out: Path, resolution, seed: int) -> None:
    from ..generation import Score, Sine
    from ..generation.scenes import render_scene
    name, preset = SLOW_SCENES[scene]
    kw = dict(preset_name=preset) if name == "trees" else dict(preset=preset)
    dur = SLOW_S + 2.0
    target, depth = ("light.intensity", SLOW_LIGHT_DEPTH) if prop == "light" else ("wind.strength", SLOW_WIND_DEPTH)
    score = Score(dur, FPS_SLOW).add(target, Sine(freq_hz=f, phase_rad=PHASE), base=1.0, depth=depth,
                                     label=f"{prop} {f:g} Hz")
    render_scene(name, out, duration_s=dur, fps=FPS_SLOW, resolution=tuple(resolution), seed=seed, score=score, **kw)


def _retime(src: Path, f: float, out: Path) -> None:
    from ..generation import Score, Sine
    from ..generation.channels import modulate_video
    sc = Score(FAST_S, FPS_FAST).add("time.speed", Sine(freq_hz=f, phase_rad=PHASE), base=1.0, depth=SPEED_DEPTH,
                                     lo=0.0, label=f"speed {f:g} Hz")
    modulate_video(src, out, sc, codec="h264", duration_s=FAST_S, start_s=2.0)


def _job(args):
    kind, a, folder, resolution, seed = args
    folder = Path(folder)
    if kind == "plain":
        out = folder / f"{clip_name('plain', a)}.mp4"
        if not out.exists():
            tmp = out.with_name(out.stem + ".part.mp4")
            _render_plain(a, tmp, resolution, seed)
            tmp.replace(out)
    elif kind == "slow":
        scene, prop, f = a
        out = folder / f"{clip_name('slow', scene, f, prop)}.mp4"
        if not out.exists():
            tmp = out.with_name(out.stem + ".part.mp4")
            _render_slow(scene, prop, f, tmp, resolution, seed)
            tmp.replace(out)
    else:
        scene, f = a
        out = folder / f"{clip_name('motion', scene, f)}.mp4"
        if not out.exists():
            tmp = out.with_name(out.stem + ".part.mp4")
            _retime(folder / f"{clip_name('plain', scene)}.mp4", f, tmp)
            tmp.replace(out)
    for side in folder.glob("*.part.mp4.score.json"):
        side.replace(side.with_name(side.name.replace(".part.mp4", ".mp4")))
    return str(out)


def build_stimuli(folder, resolution=(640, 360), seed: int = 0, workers: int = 4,
                  reuse: Optional[Dict[str, Path]] = None, slow: bool = True, fast: bool = True) -> List[str]:
    """Render every missing clip into ``folder``.

    ``reuse`` maps a scene to an existing plain clip of the same preset, frame
    rate and length (the fire and water clips of the 1/f task), which is copied.
    """
    from concurrent.futures import ProcessPoolExecutor
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for scene, src in (reuse or {}).items():
        dst = folder / f"{clip_name('plain', scene)}.mp4"
        if Path(src).exists() and not dst.exists():
            shutil.copyfile(src, dst)
    done = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        jobs = []
        if fast:
            jobs += [("plain", s, str(folder), tuple(resolution), seed) for s in FAST_SCENES]
        if slow:
            jobs += [("slow", (s, p, f), str(folder), tuple(resolution), seed)
                     for s in SLOW_SCENES for p in ("light", "motion") for f in SLOW_HZ]
        for out in ex.map(_job, jobs):
            done.append(out)
            print("  " + Path(out).name, flush=True)
        if fast:
            jobs = [("motion", (s, f), str(folder), tuple(resolution), seed) for s in FAST_SCENES
                    for f in FAST_MOTION_HZ]
            for out in ex.map(_job, jobs):
                done.append(out)
    return done


def _measures(path) -> Dict[str, np.ndarray]:
    """Brightness, contrast, frame change and frame change of the brightness-normalised frames."""
    from ..generation.video_io import iter_frames_rgb
    br, ct, fc, fn, prev, prevn = [], [], [], [], None, None
    for fr in iter_frames_rgb(path):
        y = (0.2126 * fr[..., 0] + 0.7152 * fr[..., 1] + 0.0722 * fr[..., 2]).astype(np.float32) / 255.0
        m = float(y.mean())
        yn = y / max(m, 1e-6)
        br.append(m)
        ct.append(float(y.std()))
        fc.append(float(np.abs(y - prev).mean()) if prev is not None else np.nan)
        fn.append(float(np.abs(yn - prevn).mean()) if prevn is not None else np.nan)
        prev, prevn = y, yn
    out = dict(brightness=np.array(br), contrast=np.array(ct), frame_change=np.array(fc),
               frame_change_norm=np.array(fn))
    for k in ("frame_change", "frame_change_norm"):
        out[k][0] = out[k][1]
    return out


def check_stimuli(folder, fast: bool = True, slow: bool = True) -> dict:
    """What each driven clip carries at its frequency: SNR in dB (amplitude at the
    frequency over 10 neighbouring bins per side) of every whole-frame measure."""
    from ..core.spectral import tag_snr
    folder = Path(folder)
    out = {}
    items = []
    if fast:
        items += [(clip_name("motion", s, f), f, FPS_FAST) for s in FAST_SCENES for f in FAST_MOTION_HZ]
    if slow:
        items += [(clip_name("slow", s, f, p), f, FPS_SLOW) for s in SLOW_SCENES for p in ("light", "motion")
                  for f in SLOW_HZ]
    for stem, f, fps in items:
        p = folder / f"{stem}.mp4"
        if not p.exists():
            continue
        m = _measures(p)
        skip = int(fps)                                   # the first second
        out[stem] = {k: round(tag_snr(v[skip:], fps, f)["snr_db"], 1) for k, v in m.items()}
    for s in FAST_SCENES:
        p = folder / f"{clip_name('plain', s)}.mp4"
        if p.exists():
            m = _measures(p)
            out[clip_name("plain", s)] = dict(brightness=round(float(m["brightness"].mean()), 3),
                                             brightness_cv=round(float(m["brightness"].std() / m["brightness"].mean()), 3),
                                             frame_change=round(float(m["frame_change"].mean()), 4))
    (folder / "check.json").write_text(json.dumps(out, indent=1))
    return out


def save(proto: dict, path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(proto, indent=1, default=float))
    return path
