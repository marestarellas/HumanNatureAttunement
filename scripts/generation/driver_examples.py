#!/usr/bin/env python3
"""Render clips whose light, wind, waves or playback speed follow drivers, and check them.

Synthetic clips come from the NumPy sea renderer. Footage clips apply the
same kind of score to a filmed sea video (``--footage``). Every clip is read
back with ``HNA.generation.validate.validate_track``. The script writes, in
``--out``:

- one video per example, with its ``.score.json`` sidecar and the score
  sampled per frame (``.score.csv``, the file an engine or PsychoPy reads),
- ``validation.csv``, one row per checked track,
- ``driver_gallery.mp4``, all clips tiled with their labels.

    python scripts/generation/driver_examples.py --out <folder> --footage <sea.mp4>
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DUR = 60.0
FPS = 30.0
RES = (480, 270)
HORIZON = 0.40        # fraction of image height above the horizon (camera below)


def examples(footage: str | None) -> dict:
    from HNA.generation import (Score, Sine, Pacer, PowerLawNoise, WindTurbulence,
                                Affine)
    from HNA.generation.sea import macros

    def noise(beta, seed=11, dur=DUR):
        return PowerLawNoise(beta=beta, duration_s=dur, seed=seed, f_lo_hz=0.02, f_hi_hz=3.0)

    ex = {}
    ex["light_0.10Hz"] = dict(
        label="light, sine 0.10 Hz",
        score=Score(DUR, FPS).extend(macros.light(Sine(0.10), depth=0.25)),
        checks=[("image.gain", None)])
    ex["light_pink"] = dict(
        label="light, 1/f (beta 1)",
        score=Score(DUR, FPS).extend(macros.light(noise(1.0, seed=5), depth=0.2, lo=0.4)),
        checks=[("image.gain", None)])
    ex["wind_gusts"] = dict(
        label="wind gusts (Kaimal)",
        score=Score(DUR, FPS).extend(macros.wind_gusts(
            WindTurbulence(corner_hz=0.05, duration_s=DUR, seed=2), chop_mean_m=0.45,
            chop_depth_m=0.3, foam_mean=0.35, foam_depth=0.3)),
        checks=[("components[1].amplitude_m", "sea")])
    ex["wave_groups_0.10Hz"] = dict(
        label="wave groups, pacer 0.10 Hz",
        components=[(0.25, 0.0, 0.6)],
        score=Score(DUR, FPS).extend(macros.wave_groups(
            Affine(Pacer(0.10, inhale_fraction=0.4), scale=2.0, offset=-1.0),
            component_index=0, mean_m=0.6, depth_m=0.5)),
        checks=[("components[0].amplitude_m", "sea")])
    for b in (0.0, 1.0, 2.0):
        ex[f"chop_beta{b:.0f}"] = dict(
            label=f"wind-sea height, beta {b:.0f}",
            score=Score(DUR, FPS).add("components[1].amplitude_m", noise(b), base=0.45,
                                      depth=0.25, lo=0.0, label="wind.gust"),
            checks=[("components[1].amplitude_m", "sea")])
    ex["tags_sky7.5_sea10"] = dict(
        label="tags: sky 7.5 Hz, sea 10 Hz",
        codec="ffv1",
        score=Score(DUR, FPS).add("image.sky.gain", Sine(7.5), base=1.0, depth=0.12)
                              .add("image.sea.gain", Sine(10.0), base=1.0, depth=0.12),
        checks=[("image.sky.gain", None), ("image.sea.gain", None)])
    if footage:
        fdur = 45.0
        ex["real_speed_0.10Hz"] = dict(
            label="real sea, speed sine 0.10 Hz", footage=footage,
            score=Score(fdur, FPS).add("time.speed", Sine(0.10), base=1.0, depth=0.35,
                                       label="time.speed"),
            checks=[("time.speed", None)])
        ex["real_speed_pink"] = dict(
            label="real sea, speed 1/f", footage=footage,
            score=Score(fdur, FPS).add("time.speed", noise(1.0, seed=8, dur=fdur), base=1.0,
                                       depth=0.25, lo=0.3, label="time.speed"),
            checks=[("time.speed", None)])
        ex["real_light_pink"] = dict(
            label="real sea, light 1/f", footage=footage,
            score=Score(fdur, FPS).extend(macros.light(noise(1.0, seed=5, dur=fdur), depth=0.2, lo=0.4)),
            checks=[("image.gain", None)])
        ex["real_warmth_0.05Hz"] = dict(
            label="real sea, warmth 0.05 Hz", footage=footage,
            score=Score(fdur, FPS).add("image.warmth", Sine(0.05), depth=0.2,
                                       label="light.warmth"),
            checks=[("image.warmth", None)])
    return ex


def run_one(name: str, spec: dict, out: Path) -> list:
    from HNA.generation.sea import synthesise, Camera, WaveComponent as WC
    from HNA.generation.sea.presets import get as preset
    from HNA.generation.channels import horizon_masks, modulate_video
    from HNA.generation.validate import validate_track

    score = spec["score"]
    codec = spec.get("codec", "h264")
    ext = ".mkv" if codec == "ffv1" else ".mp4"
    path = out / f"{name}{ext}"
    regions = horizon_masks(RES[0], RES[1], horizon_frac=HORIZON)
    if spec.get("footage"):
        modulate_video(spec["footage"], path, score, size=(640, 338), codec=codec)
        regions = None
    else:
        wind, water, sun, sky = preset("light_swell")
        comps = [WC(f_p_hz=f, direction_deg=d, amplitude_m=a)
                 for f, d, a in spec.get("components", [(0.12, 0.0, 0.7), (0.5, 50.0, 0.45)])]
        synthesise(str(path), duration_s=score.duration_s, fps=FPS, resolution=RES,
                   wind=wind, water=water, sun=sun, sky=sky,
                   camera=Camera(height_m=3.0, pitch_deg=-8.0), components=comps,
                   seed=7, grid_N=128, progress=False, score=score, regions=regions,
                   codec=codec)
    score.save_csv(out / f"{name}.score.csv")
    rows = []
    for target, region in spec["checks"]:
        v = validate_track(path, score, target, region=region, regions=regions)
        peaks = v.get("peaks", [])
        rows.append(dict(
            clip=name, label=spec["label"], target=target, measure=v["measure"],
            region=v["region"], r=round(v["r"], 3), lag_s=round(v["lag_s"], 2),
            peak_target_hz="; ".join(f"{p['target_hz']:g}" for p in peaks),
            peak_hz="; ".join(f"{p['peak_hz']:.3f}" for p in peaks),
            peak_snr_db="; ".join(f"{p['snr_db']:.1f}" for p in peaks),
            beta_requested=v.get("beta_requested"),
            beta_driver=round(v["beta_driver"], 2) if "beta_driver" in v else None,
            beta_measured=round(v["beta_measured"], 2) if "beta_measured" in v else None,
            passed=v["passed"]))
    return rows


def gallery(out: Path, names: list, labels: dict, table) -> Path:
    import cv2
    import subprocess
    from HNA.generation.video_io import VideoWriter

    tw, th = 400, 225
    cols = 4
    caps = []
    for n in names:
        p = out / f"{n}.mp4" if (out / f"{n}.mp4").exists() else out / f"{n}.mkv"
        caps.append(cv2.VideoCapture(str(p)))
    n_fr = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps)
    rows_n = int(np.ceil(len(names) / cols))
    summ = {}
    for n in names:
        sub = table[table["clip"] == n]
        bits = []
        for _, r in sub.iterrows():
            s = f"r {r.r:.2f}"
            if r.beta_measured is not None and np.isfinite(r.beta_measured):
                s += f", beta {r.beta_measured:.2f}"
            if r.peak_hz:
                s += f", peak {r.peak_hz} Hz"
            bits.append(s)
        summ[n] = " | ".join(bits)
    with VideoWriter(out / "driver_gallery.mp4", FPS, (cols * tw, rows_n * th), codec="h264_gop") as wr:
        for _ in range(n_fr):
            tiles = []
            for n, c in zip(names, caps):
                ok, fr = c.read()
                h, w = fr.shape[:2]
                # crop to 16:9, then resize
                tw_src = min(w, int(h * 16 / 9))
                x0 = (w - tw_src) // 2
                fr = cv2.resize(fr[:, x0:x0 + tw_src], (tw, th), interpolation=cv2.INTER_AREA)
                for txt, y in ((labels[n], 18), (summ[n], 38)):
                    cv2.putText(fr, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(fr, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            while len(tiles) < rows_n * cols:
                tiles.append(np.zeros((th, tw, 3), np.uint8))
            grid = np.vstack([np.hstack(tiles[i * cols:(i + 1) * cols]) for i in range(rows_n)])
            wr.write(grid)
    for c in caps:
        c.release()
    return out / "driver_gallery.mp4"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--footage", type=str, default=None, help="filmed sea clip, at least 50 s")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ex = examples(args.footage)
    names = args.only or list(ex)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for rs in pool.map(run_one, names, [ex[n] for n in names],
                                     [args.out] * len(names)) for r in rs]
    import pandas as pd
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "validation.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(table.drop(columns=["label"]).to_string(index=False))
    gallery(args.out, names, {n: ex[n]["label"] for n in names}, table)


if __name__ == "__main__":
    main()
