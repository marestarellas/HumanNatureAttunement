"""Rendered clips of the spectral-exponent tracking task and their measures.

``render_clip`` renders one clip of ``SERIES_S`` seconds at ``FPS_V``:

``plain_fire``, ``plain_water``  a wood fire seen close and shallow clear
                       water with nothing driven. The ``scene_light``
                       condition shows them under a gain.
``water_motion_b<x>``  the same water with its wave speed and current
                       following ``mod_v_water_motion[x]``, between 0.2 and
                       1.8 times their nominal values

``measure_clip`` returns the whole-frame series of a clip (brightness,
contrast, frame change), which ``onef.trial_visual`` and ``onef.trial_measure``
read from ``clips.npz``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .onef import BETAS, FPS_V, SERIES_S

__all__ = ["CLIPS", "render_clip", "measure_clip", "build_clips"]

FIRE_PRESET, WATER_PRESET = "log_closeup", "turquoise_lagoon"
CLIPS = ["plain_fire", "plain_water"] + [f"water_motion_b{b}" for b in BETAS]


def _smooth(x, n=5):
    from scipy.ndimage import median_filter
    return median_filter(np.asarray(x, float), n, mode="nearest")


def water_speed_track(series: np.ndarray, plain_change: np.ndarray) -> np.ndarray:
    """Wave-speed factor per frame that puts ``series`` (mean 1) into the frame change.

    The plain clip gives the frame change of the water at each point of its
    own motion, at speed 1. The factor is the wanted change over the change
    the water shows where the clip has got to.
    """
    e = _smooth(plain_change) / np.mean(plain_change)
    u = np.empty(series.size)
    pos = 0.0
    for k in range(series.size):
        own = float(np.interp(pos, np.arange(e.size), e)) if pos < e.size - 1 else 1.0
        u[k] = np.clip(series[k] / max(own, 0.25), 0.05, 3.0)
        pos += u[k]
    return u


def render_clip(name: str, out, bank: Dict[str, np.ndarray], resolution: Tuple[int, int] = (640, 360),
                seed: int = 0, duration_s: float = SERIES_S, plain: Dict[str, np.ndarray] = None) -> Path:
    """Render one clip. A driven clip needs ``plain``, the measures of the
    plain water clip (``measure_clip``)."""
    from ..generation import Score
    from ..generation.drivers import Recorded
    out = Path(out)
    n = int(round(duration_s * FPS_V))
    score = None
    if name == "plain_fire":
        from ..generation import fire
        fire.synthesise(out, duration_s=duration_s, fps=FPS_V, resolution=resolution, preset=FIRE_PRESET, seed=seed)
    else:
        from ..generation import water
        w, _, _, _ = water.get(WATER_PRESET)
        if name != "plain_water":
            m = bank["mod_v_water_motion"][BETAS.index(int(name[-1]))][:n]
            u = water_speed_track(0.2 + 1.6 * m, plain["frame_change"][:n])
            score = Score(duration_s, FPS_V)
            score.add("water.tempo", Recorded.from_signal(u * w.tempo, FPS_V), base=0.0, depth=1.0,
                      label="1/f wave speed")
            score.add("water.flow_ms", Recorded.from_signal(u * w.flow_ms, FPS_V), base=0.0, depth=1.0,
                      label="1/f current")
        water.synthesise(out, duration_s=duration_s, fps=FPS_V, resolution=resolution, preset=WATER_PRESET,
                         seed=seed, score=score)
    return out


def measure_clip(path) -> Dict[str, np.ndarray]:
    """Brightness, contrast and frame change of every frame (luma in [0, 1])."""
    from ..generation.video_io import iter_frames_rgb
    br, ct, fc, prev = [], [], [], None
    for fr in iter_frames_rgb(path):
        y = (0.2126 * fr[..., 0] + 0.7152 * fr[..., 1] + 0.0722 * fr[..., 2]).astype(np.float32) / 255.0
        br.append(float(y.mean()))
        ct.append(float(y.std()))
        fc.append(float(np.abs(y - prev).mean()) if prev is not None else np.nan)
        prev = y
    fc[0] = fc[1]
    return dict(brightness=np.array(br), contrast=np.array(ct), frame_change=np.array(fc))


def _one(args):
    name, folder, bank_path, resolution, seed, plain = args
    from .onef import load_bank
    out = Path(folder) / f"{name}.mp4"
    if not out.exists():
        tmp = out.with_name(out.stem + ".part.mp4")
        render_clip(name, tmp, load_bank(bank_path), resolution, seed, plain=plain)
        tmp.replace(out)
        side = tmp.with_name(tmp.name + ".score.json")
        if side.exists():
            side.replace(out.with_name(out.name + ".score.json"))
    return name, measure_clip(out)


def build_clips(folder, bank_path, resolution: Tuple[int, int] = (640, 360), seed: int = 0, workers: int = 4) -> Path:
    """Render every missing clip into ``folder`` and write ``clips.npz`` with their measures.

    The two plain clips come first, since the driven clips are built on their measures.
    """
    from concurrent.futures import ProcessPoolExecutor
    folder = Path(folder)
    out, plain = {}, {}

    def keep(name, m):
        for k, v in m.items():
            out[f"clip_{name}_{k}"] = v.astype(np.float32)
        print(f"  {name}: {len(v)} frames", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        first = [(n, str(folder), str(bank_path), tuple(resolution), seed, None) for n in CLIPS[:2]]
        for name, m in ex.map(_one, first):
            plain[name.split("_")[1]] = m
            keep(name, m)
        rest = [(n, str(folder), str(bank_path), tuple(resolution), seed, plain["water"])
                for n in CLIPS[2:]]
        for name, m in ex.map(_one, rest):
            keep(name, m)
    np.savez(folder / "clips.npz", **out)
    return folder / "clips.npz"


def export_trial(proto: dict, bank: Dict[str, np.ndarray], tr: dict, out, root=None, depth: float = 0.6,
                 size: Tuple[int, int] = (640, 360), level: float = 0.2) -> Path:
    """Write one trial as a video with sound, as the runner presents it.

    The file shows the disk or the clip under its gain, the cross, and the
    target of the attended modality at ``depth``. It serves to look at and
    listen to a trial without PsychoPy. ``root`` is the folder of the
    protocol, where the clips are.
    """
    import subprocess
    import cv2
    import soundfile as sf
    from ..generation.video_io import VideoWriter, ffmpeg_path
    from . import onef
    out = Path(out)
    mod = tr["target"]["modality"]
    vis = onef.trial_visual(bank, tr, depth if mod == "visual" else None)
    w, h = size
    cap = None
    if tr["cond_v"] != "disk":
        cap = cv2.VideoCapture(str(Path(root or ".") / proto["clips"][onef.clip_name(tr)]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, tr["start_v"])
    yy, xx = np.mgrid[:h, :w]
    disk = (xx - w / 2) ** 2 + (yy - h / 2) ** 2 <= (0.4 * h) ** 2
    cross = (np.abs(xx - w / 2) < 2) & (np.abs(yy - h / 2) < 7) | (np.abs(yy - h / 2) < 2) & (np.abs(xx - w / 2) < 7)
    silent = out.with_name(out.stem + ".silent.mp4")
    with VideoWriter(silent, onef.FPS_V, size, codec="h264_gop") as wr:
        for g in vis:
            if cap is None:
                fr = np.zeros((h, w, 3), np.float32)
                fr[disk] = 255.0 * g
            else:
                ok, bgr = cap.read()
                fr = cv2.resize(bgr[..., ::-1], size).astype(np.float32) * g if ok else np.zeros((h, w, 3), np.float32)
            fr[cross] = 255.0
            wr.write(np.clip(fr, 0, 255).astype(np.uint8))
    wav = out.with_suffix(".wav")
    a = onef.trial_audio(bank, tr, depth if mod == "auditory" else None, level=level)
    sf.write(str(wav), np.c_[a, a], onef.FS_A, subtype="PCM_16")
    subprocess.run([ffmpeg_path(), "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav), "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", str(out)], check=True)
    silent.unlink()
    wav.unlink()
    return out
