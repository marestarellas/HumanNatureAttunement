#!/usr/bin/env python3
"""Render trees in wind, natural and driven, check them, and fingerprint them.

Natural clips use the scene's own gusts (Kaimal turbulence). Driven clips
set the wind speed with a driver (``HNA.generation.trees.macros``) and are
read back with ``HNA.generation.validate.validate_track`` (motion energy
against the wind speed). The script writes, in ``--out``:

- one video per example, with its ``.score.json`` sidecar and the score
  sampled per frame (``.score.csv``),
- ``validation.csv``, one row per driven clip,
- ``fingerprints.csv``, the video fingerprint of every clip, with the sway
  peak measured from optical flow and from the simulation, next to the set
  natural frequency of the trunk,
- ``tree_gallery.mp4``, all clips tiled with their labels, and
  ``contact_sheet.png``, one frame per clip.

    python scripts/generation/tree_examples.py --out <folder>
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DUR = 60.0
FPS = 30.0
RES = (480, 270)


def examples() -> dict:
    from HNA.generation import Score, Sine, PowerLawNoise, WindTurbulence
    from HNA.generation.trees import macros, Wind

    ex = {}
    ex["single_tree_breeze"] = dict(
        label="single tree, natural breeze", preset="single_tree",
        wind=Wind(speed_ms=3.5, turbulence=0.3), score=Score(DUR, FPS))
    ex["grove_natural"] = dict(
        label="grove, natural wind", preset="grove",
        wind=Wind(speed_ms=4.5, turbulence=0.32), score=Score(DUR, FPS))
    ex["canopy_natural"] = dict(
        label="canopy close-up, natural", preset="canopy_closeup",
        wind=Wind(speed_ms=3.5, turbulence=0.3), score=Score(DUR, FPS))
    ex["wind_0.10Hz"] = dict(
        label="wind, sine 0.10 Hz", preset="single_tree",
        score=Score(DUR, FPS).extend(macros.breathing_sway(Sine(0.10), mean_ms=4.0, depth_ms=3.0)),
        check="wind.speed_ms")
    ex["gusts_pink"] = dict(
        label="wind, 1/f (beta 1)", preset="canopy_closeup",
        score=Score(DUR, FPS).extend(macros.gust_complexity(
            PowerLawNoise(beta=1.0, duration_s=DUR, seed=5, f_lo_hz=0.02, f_hi_hz=3.0),
            mean_ms=4.5, depth_ms=2.0)),
        check="wind.speed_ms")
    ex["gusts_kaimal_strong"] = dict(
        label="strong gusts (Kaimal)", preset="grove",
        score=Score(DUR, FPS).extend(macros.wind_gusts(
            WindTurbulence(corner_hz=0.05, duration_s=DUR, seed=2), mean_ms=7.5, depth_ms=3.5)),
        check="wind.speed_ms")
    return ex


def sway_peak_flow(video, mask, f_lo=0.12, f_hi=1.5):
    """Peak of the horizontal displacement spectrum of the masked region (optical flow)."""
    import cv2
    from scipy.signal import welch, detrend
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    m = None
    prev = None
    u = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(bgr, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if m is None:
            m = cv2.resize(np.asarray(mask, np.float32), (240, 135)) > 0.5
        if prev is not None:
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 2, 9, 3, 5, 1.1, 0)
            u.append(float(fl[..., 0][m].mean()))
        prev = g
    cap.release()
    x = detrend(np.cumsum(np.asarray(u)))
    f, P = welch(x, fs=fps, nperseg=min(len(x), int(30 * fps)))
    band = (f >= f_lo) & (f <= f_hi)
    return float(f[band][np.argmax(P[band])])


def sway_peak_sim(sim, f_lo=0.12, f_hi=1.5):
    from scipy.signal import welch
    th = sim["trunk_theta"]
    f, P = welch(th - th.mean(0), fs=FPS, nperseg=min(th.shape[0], int(30 * FPS)), axis=0)
    Pm = P.mean(axis=1)
    band = (f >= f_lo) & (f <= f_hi)
    return float(f[band][np.argmax(Pm[band])])


def run_one(name: str, spec: dict, out: Path) -> dict:
    from HNA.generation.trees import synthesise
    from HNA.generation.validate import validate_track
    path = out / f"{name}.mp4"
    t0 = time.time()
    r = synthesise(str(path), spec["preset"], duration_s=DUR, fps=FPS, resolution=RES,
                   wind=spec.get("wind"), seed=spec.get("seed", 0), score=spec["score"],
                   keep_sim=True)
    render_s = time.time() - t0
    spec["score"].save_csv(out / f"{name}.score.csv")
    np.save(out / f"{name}.trees_mask.npy", r.masks["trees"])
    row = dict(clip=name, label=spec["label"], preset=spec["preset"], render_s=round(render_s, 1),
               n_trees=r.n_trees, n_branches=r.n_branches, n_leaves=r.n_leaves,
               trunk_hz_set=round(float(np.mean(r.natural_hz["trunk_hz_per_tree"])), 3))
    if "check" in spec:
        v = validate_track(path, spec["score"], spec["check"])
        peaks = v.get("peaks", [])
        row.update(target=spec["check"], measure=v["measure"], r=round(v["r"], 3),
                   lag_s=round(v["lag_s"], 2),
                   peak_target_hz="; ".join(f"{p['target_hz']:g}" for p in peaks),
                   peak_hz="; ".join(f"{p['peak_hz']:.3f}" for p in peaks),
                   peak_snr_db="; ".join(f"{p['snr_db']:.1f}" for p in peaks),
                   beta_driver=round(v["beta_driver"], 2) if "beta_driver" in v else None,
                   beta_measured=round(v["beta_measured"], 2) if "beta_measured" in v else None,
                   passed=v["passed"])
    if r.preset != "canopy_closeup":
        row["sway_peak_flow_hz"] = round(sway_peak_flow(path, r.masks["trees"]), 3)
    else:
        row["sway_peak_flow_hz"] = round(sway_peak_flow(path, np.ones_like(r.masks["trees"])), 3)
    row["sway_peak_sim_hz"] = round(sway_peak_sim(r.sim), 3)
    return row


def fingerprint_one(path: str) -> dict:
    from HNA.modalities.video import fingerprint
    fp = fingerprint(path)
    keep = ["frame_diff.beta", "frame_diff.breathing_peak_hz", "frame_diff.power_breathing",
            "frame_diff.power_cardiac", "luminance.beta", "flow_mag_mean.beta",
            "pixel.breathing_peak_hz", "codec_peaks_hz", "mean.flow_mag_mean"]
    return {k: fp.get(k) for k in keep}


def gallery(out: Path, names: list, labels: dict, summ: dict) -> Path:
    import cv2
    from HNA.generation.video_io import VideoWriter
    tw, th = 400, 225
    cols = 3
    caps = [cv2.VideoCapture(str(out / f"{n}.mp4")) for n in names]
    n_fr = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps)
    rows_n = int(np.ceil(len(names) / cols))
    sheet = []
    with VideoWriter(out / "tree_gallery.mp4", FPS, (cols * tw, rows_n * th), codec="h264_gop") as wr:
        for k in range(n_fr):
            tiles = []
            for n, c in zip(names, caps):
                ok, fr = c.read()
                fr = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
                for txt, y in ((labels[n], 18), (summ.get(n, ""), 38)):
                    cv2.putText(fr, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(fr, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            while len(tiles) < rows_n * cols:
                tiles.append(np.zeros((th, tw, 3), np.uint8))
            grid = np.vstack([np.hstack(tiles[i * cols:(i + 1) * cols]) for i in range(rows_n)])
            wr.write(grid)
            if k == int(10 * FPS):
                sheet = grid
    for c in caps:
        c.release()
    cv2.imwrite(str(out / "contact_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return out / "tree_gallery.mp4"


def summaries(table) -> dict:
    """Second label line per clip: read-back result, or the simulated sway peak."""
    import pandas as pd
    summ = {}
    for _, r in table.iterrows():
        name = r["clip"]
        if isinstance(r.get("target"), str):
            s = f"r {r['r']:.2f}"
            if pd.notna(r.get("beta_measured")):
                s += f", beta {r['beta_driver']:.2f} -> {r['beta_measured']:.2f}"
            if pd.notna(r.get("peak_hz")) and str(r["peak_hz"]):
                s += f", peak {float(r['peak_hz']):.3f} Hz"
            summ[name] = s
        else:
            summ[name] = (f"sway peak {r['sway_peak_sim_hz']:.2f} Hz, "
                          f"trunk set {r['trunk_hz_set']:.2f} Hz")
    return summ


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-render", action="store_true", help="reuse clips already in --out")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ex = examples()
    names = args.only or list(ex)
    import pandas as pd
    if not args.no_render:
        with ProcessPoolExecutor(min(args.workers, 6)) as pool:
            rows = list(pool.map(run_one, names, [ex[n] for n in names], [args.out] * len(names)))
        table = pd.DataFrame(rows)
        table.to_csv(args.out / "validation.csv", index=False)
    else:
        table = pd.read_csv(args.out / "validation.csv")
    with ProcessPoolExecutor(min(args.workers, 6)) as pool:
        fps_ = list(pool.map(fingerprint_one, [str(args.out / f"{n}.mp4") for n in names]))
    fpt = pd.DataFrame([dict(clip=n, **f) for n, f in zip(names, fps_)])
    fpt = table[["clip", "trunk_hz_set", "sway_peak_sim_hz", "sway_peak_flow_hz"]].merge(fpt, on="clip")
    fpt.to_csv(args.out / "fingerprints.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(table.drop(columns=["label"]).to_string(index=False))
        print(fpt.to_string(index=False))
    gallery(args.out, names, {n: ex[n]["label"] for n in names}, summaries(table))
    (args.out / "settings.json").write_text(json.dumps(dict(duration_s=DUR, fps=FPS, resolution=RES)))


if __name__ == "__main__":
    main()
