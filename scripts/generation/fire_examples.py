#!/usr/bin/env python3
"""Render fire clips (natural and driven), check them, and fingerprint the natural ones.

Three presets play without a score (campfire, fireplace, candle). Three
campfire clips follow drivers: intensity at 0.10 Hz, intensity with a 1/f
profile, and Kaimal wind gusts on the lean. Every driven clip is read back
with ``HNA.generation.validate.validate_track``. The script writes, in
``--out``:

- one video per example with its ``.score.json`` sidecar and the score
  sampled per frame (``.score.csv``),
- ``validation.csv``, one row per checked track,
- ``puffing.csv``, the dominant luminance flicker of each natural clip
  against the puffing frequency the renderer was given,
- ``fingerprints.csv``, ``HNA.modalities.video.fingerprint`` of the natural
  clips,
- ``fire_gallery.mp4`` (all clips tiled with their labels) and
  ``fire_contact_sheet.png`` (frames of each preset).

    python scripts/generation/fire_examples.py --out <folder>
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DUR = 60.0
FPS = 30.0
RES = (480, 270)
LEAN_BOX = (0.54, 0.0, 0.86, 0.62)   # image fractions, right of the campfire, above its base


def examples(dur: float) -> dict:
    from HNA.generation import Score, Sine, PowerLawNoise, WindTurbulence
    from HNA.generation.fire import macros

    ex = {}
    for p in ("campfire", "fireplace", "candle"):
        ex[f"{p}_natural"] = dict(label=f"{p}, natural", preset=p, score=Score(dur, FPS), checks=[])
    ex["campfire_glow_0.10Hz"] = dict(
        label="campfire, glow sine 0.10 Hz", preset="campfire",
        score=Score(dur, FPS).extend(macros.breathing_glow(Sine(0.10), depth=0.35)),
        checks=[("fire.intensity", "luminance", None)])
    ex["campfire_flicker_pink"] = dict(
        label="campfire, intensity 1/f", preset="campfire",
        score=Score(dur, FPS).extend(macros.flicker_complexity(
            PowerLawNoise(beta=1.0, duration_s=dur, seed=5, f_lo_hz=0.02, f_hi_hz=1.0),
            depth=0.25)),
        checks=[("fire.intensity", "luminance", None)])
    ex["campfire_gusts"] = dict(
        label="campfire, wind gusts on lean", preset="campfire",
        score=Score(dur, FPS).extend(macros.gusts(
            WindTurbulence(corner_hz=0.05, duration_s=dur, seed=2, f_hi_hz=1.0),
            lean_mean=0.3, lean_depth=0.3)),
        checks=[("fire.lean", "luminance", "right")])
    return ex


def regions():
    from HNA.generation.channels import rect_mask
    return {"right": rect_mask(RES[0], RES[1], LEAN_BOX, feather_frac=0.02)}


def run_one(name: str, spec: dict, out: Path, dur: float) -> dict:
    from HNA.generation.fire import synthesise
    from HNA.generation.validate import validate_track
    path = out / f"{name}.mp4"
    res = synthesise(path, duration_s=dur, fps=FPS, resolution=RES, preset=spec["preset"],
                     seed=3, score=spec["score"], codec="h264")
    spec["score"].save_csv(out / f"{name}.score.csv")
    rows = []
    for target, measure, region in spec["checks"]:
        v = validate_track(path, spec["score"], target, measure=measure, region=region,
                           regions=regions() if region else None)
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
    return dict(name=name, rows=rows, puff_hz=res.puff_hz, render_s=res.render_s)


def flicker_peak(path, f_puff: float, f_lo=0.5) -> tuple:
    """Dominant frequency of whole-frame luminance above ``f_lo``, its width,
    and the power-weighted mean frequency within 0.6 to 1.5 times ``f_puff``."""
    from scipy.signal import welch
    from HNA.generation.validate import measure_video
    m = measure_video(path)
    fs = float(m["fs"])
    y = m["luminance"] - np.mean(m["luminance"])
    f, P = welch(y, fs=fs, nperseg=int(min(len(y), 8 * fs)))
    sel = f >= f_lo
    i = np.flatnonzero(sel)[np.argmax(P[sel])]
    half = P[i] / 2
    lo = i
    while lo > 0 and P[lo] > half:
        lo -= 1
    hi = i
    while hi < len(P) - 1 and P[hi] > half:
        hi += 1
    band = (f >= 0.6 * f_puff) & (f <= min(1.5 * f_puff, fs / 2))
    centroid = float((f[band] * P[band]).sum() / max(P[band].sum(), 1e-20))
    return float(f[i]), float(f[hi] - f[lo]), centroid


def fingerprint_one(path: str) -> dict:
    from HNA.modalities.video import fingerprint
    return fingerprint(path)


def gallery(out: Path, names: list, labels: dict, summ: dict) -> Path:
    import cv2
    from HNA.generation.video_io import VideoWriter
    tw, th, cols = 400, 225, 3
    caps = [cv2.VideoCapture(str(out / f"{n}.mp4")) for n in names]
    n_fr = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps)
    rows_n = int(np.ceil(len(names) / cols))
    with VideoWriter(out / "fire_gallery.mp4", FPS, (cols * tw, rows_n * th), codec="h264_gop") as wr:
        for _ in range(n_fr):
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
            wr.write(np.vstack([np.hstack(tiles[i * cols:(i + 1) * cols]) for i in range(rows_n)]))
    for c in caps:
        c.release()
    return out / "fire_gallery.mp4"


def contact_sheet(out: Path, names: list, times=(5.0, 17.0, 31.0, 44.0)) -> Path:
    import cv2
    rows = []
    for n in names:
        cap = cv2.VideoCapture(str(out / f"{n}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frs = []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(int(t * fps), nf - 1))
            ok, fr = cap.read()
            frs.append(fr)
        cap.release()
        rows.append(np.hstack(frs))
    p = out / "fire_contact_sheet.png"
    cv2.imwrite(str(p), np.vstack(rows))
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--duration", type=float, default=DUR)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-fingerprint", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    ex = examples(args.duration)
    names = args.only or list(ex)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(min(args.workers, 6)) as pool:
        results = list(pool.map(run_one, names, [ex[n] for n in names],
                                [args.out] * len(names), [args.duration] * len(names)))
    print(f"rendered {len(names)} clips in {time.perf_counter() - t0:.0f} s")
    rows = [r for res in results for r in res["rows"]]
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "validation.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(table.drop(columns=["label"]).to_string(index=False))
    natural = [n for n in names if n.endswith("_natural")]
    puff_rows = []
    by_name = {r["name"]: r for r in results}
    for n in names:
        f_pk, width, cen = flicker_peak(args.out / f"{n}.mp4", by_name[n]["puff_hz"])
        puff_rows.append(dict(clip=n, puff_hz_set=round(by_name[n]["puff_hz"], 3),
                              luminance_peak_hz=round(f_pk, 3), peak_fwhm_hz=round(width, 3),
                              band_mean_hz=round(cen, 3),
                              render_s=round(by_name[n]["render_s"], 1)))
    puff = pd.DataFrame(puff_rows)
    puff.to_csv(args.out / "puffing.csv", index=False)
    print(puff.to_string(index=False))
    if natural and not args.no_fingerprint:
        with ProcessPoolExecutor(min(args.workers, 3)) as pool:
            fps_ = list(pool.map(fingerprint_one, [str(args.out / f"{n}.mp4") for n in natural]))
        fp = pd.DataFrame([dict(clip=n, **f) for n, f in zip(natural, fps_)])
        fp.to_csv(args.out / "fingerprints.csv", index=False)
        keep = ["clip", "frame_diff.beta", "luminance.beta", "luminance.breathing_peak_hz",
                "frame_diff.breathing_peak_hz", "pixel.breathing_peak_hz", "codec_peaks_hz"]
        print(fp[[c for c in keep if c in fp.columns]].to_string(index=False))
    summ = {}
    for n in names:
        sub = table[table["clip"] == n] if len(table) else table
        bits = []
        for _, r in sub.iterrows():
            s = f"r {r.r:.2f}"
            if r.beta_measured is not None and np.isfinite(r.beta_measured):
                s += f", beta {r.beta_measured:.2f}"
            if r.peak_hz:
                s += f", peak {r.peak_hz} Hz"
            bits.append(s)
        pr = puff[puff["clip"] == n].iloc[0]
        if not bits:
            bits.append(f"puff {pr.puff_hz_set:.2f} Hz, flicker peak {pr.luminance_peak_hz:.2f} Hz")
        summ[n] = " | ".join(bits)
    gallery(args.out, names, {n: ex[n]["label"] for n in names}, summ)
    if natural:
        contact_sheet(args.out, natural, times=tuple(np.linspace(0.08, 0.75, 4) * args.duration))


if __name__ == "__main__":
    main()
