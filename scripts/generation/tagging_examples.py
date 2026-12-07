#!/usr/bin/env python3
"""Render the standard SSVEP and frequency-tagging paradigms and check every tag.

Each paradigm is written losslessly (FFV1, 60 Hz) with a ``.tagging.json``
sidecar, read back with ``HNA.generation.tagging.validate``, and tiled into
``tagging_gallery.mp4`` (all-intra H.264 at 60 fps, for viewing). The
intermodulation image is a frame of ``--filmed``, and the oddball sequence
shows frames of ``--rendered`` clips with a frame of ``--filmed`` every fifth
cycle.

    python scripts/generation/tagging_examples.py --out <folder> \
        --filmed <filmed sea clip> --rendered <folder of rendered sea clips>

Flicker between about 3 and 60 Hz can trigger seizures in people with
photosensitive epilepsy.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DUR = 20.0
REFRESH = 60.0
SIZE = (480, 270)


def _frames(path, n, size, start_s=2.0):
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.linspace(int(start_s * fps), max(int(start_s * fps) + 1, total - 2), n).astype(int)
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, bgr = cap.read()
        if not ok:
            continue
        h, w = bgr.shape[:2]
        tw = min(w, int(h * size[0] / size[1]))
        x0 = (w - tw) // 2
        bgr = cv2.resize(bgr[:, x0:x0 + tw], size, interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def paradigms(filmed: str | None, rendered: list) -> dict:
    from HNA.generation import tagging as tg
    base = dict(size=SIZE, refresh_hz=REFRESH)
    p = {}
    p["flicker_disk_10Hz"] = dict(label="flicker, disk, sine 10 Hz",
                                  stim=tg.Flicker(target=tg.Target(10.0), **base))
    p["checkerboard_7.5Hz"] = dict(label="pattern reversal 7.5 rev/s",
                                   stim=tg.Checkerboard(reversal_hz=7.5, check_px=27, **base))
    p["multitarget_4"] = dict(label="SSVEP targets 7.5, 8.57, 10, 12 Hz",
                              stim=tg.MultiTarget(**base))
    p["multitarget_jfpm40"] = dict(label="40 targets, 8-15.8 Hz, JFPM",
                                   stim=tg.MultiTarget.jfpm(box_frac=0.7, fixation=False, **base))
    p["hemifield_7.5_12Hz"] = dict(label="hemifields 7.5 | 12 Hz, attend left",
                                   stim=tg.Hemifield(f_left=7.5, f_right=12.0, cue="left", **base))
    image = _frames(filmed, 1, SIZE, start_s=10.0)[0] if filmed else None
    p["intermod_5.88_7.14Hz"] = dict(label="halves 5.88 | 7.14 Hz (IM in brain)",
                                     stim=tg.Intermodulation(f1=5.88, f2=7.14, image=image, **base))
    p["radial_motion_6Hz"] = dict(label="radial motion 6 Hz (SSMVEP)",
                                  stim=tg.RadialMotion(freq_hz=6.0, **base))
    if filmed and rendered:
        rend = [f for r in rendered for f in _frames(r, 6, SIZE)]
        film = _frames(filmed, 12, SIZE)
        p["oddball_6_1.2Hz"] = dict(
            label="FPVS 6 Hz rendered sea, filmed every 5th",
            stim=tg.Oddball(base_hz=6.0, every=5, base_images=rend, oddball_images=film,
                            background=0.2, fixation=True, **base))
    return p


def run_one(name: str, spec: dict, out: Path) -> list:
    from HNA.generation import tagging as tg
    path = tg.render(spec["stim"], out / f"{name}.mkv", DUR, codec="ffv1")
    rows = tg.validate(spec["stim"], path)
    for r in rows:
        r["clip"] = name
        r["label"] = spec["label"]
    return rows


def gallery(out: Path, names: list, labels: dict, table) -> Path:
    import cv2
    from HNA.generation.video_io import VideoWriter
    tw, th, cols = 400, 225, 4
    caps = [cv2.VideoCapture(str(out / f"{n}.mkv")) for n in names]
    n_fr = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps)
    rows_n = int(np.ceil(len(names) / cols))
    summ = {}
    for n in names:
        sub = table[table["clip"] == n]
        bits = [f"{r.peak_hz:g} Hz {r.snr_db:.0f} dB" for _, r in sub.iterrows()]
        if len(bits) > 4:
            bits = [f"{int(sub['passed'].sum())}/{len(sub)} tags found"]
        summ[n] = ", ".join(bits)
    with VideoWriter(out / "tagging_gallery.mp4", REFRESH, (cols * tw, rows_n * th),
                     codec="h264", crf=24) as wr:
        for _ in range(n_fr):
            tiles = []
            for n, c in zip(names, caps):
                ok, fr = c.read()
                fr = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
                for txt, y in ((labels[n], 18), (summ[n], 38)):
                    cv2.putText(fr, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(fr, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            while len(tiles) < rows_n * cols:
                tiles.append(np.zeros((th, tw, 3), np.uint8))
            wr.write(np.vstack([np.hstack(tiles[i * cols:(i + 1) * cols]) for i in range(rows_n)]))
    for c in caps:
        c.release()
    return out / "tagging_gallery.mp4"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--filmed", type=str, default=None, help="filmed sea clip (intermodulation image, oddballs)")
    ap.add_argument("--rendered", nargs="*", default=[], help="rendered sea clips (oddball base images)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    p = paradigms(args.filmed, args.rendered)
    names = args.only or list(p)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for rs in pool.map(run_one, names, [p[n] for n in names],
                                     [args.out] * len(names)) for r in rs]
    import pandas as pd
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "validation.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(table.drop(columns=["label"]).to_string(index=False))
    gallery(args.out, names, {n: p[n]["label"] for n in names}, table)


if __name__ == "__main__":
    main()
