#!/usr/bin/env python3
"""Render the sea from several viewpoints, with and without drivers, and check the driven clips.

Viewpoints: eye level, cliff, drone (oblique), top-down, low sun ahead
(glitter path) and storm. Two driven clips show that a score keeps working
from the top-down and low-sun views. The script writes, in ``--out``, one
video per view with its sidecar and per-frame score, ``validation.csv`` and
``views_gallery.mp4``.

    python scripts/generation/sea_views.py --out <folder>
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DUR = 60.0
FPS = 30.0
RES = (480, 270)


def views() -> dict:
    from HNA.generation import Score, Sine, Pacer, Affine, WindTurbulence
    from HNA.generation.sea import Camera, Sun, WaveComponent as WC, macros

    swell_chop = [(0.12, 0.0, 0.7), (0.5, 50.0, 0.45)]
    top_cam = Camera(height_m=40.0, pitch_deg=-90.0, fov_deg=60.0)
    top_sun = Sun(azimuth_deg=150.0, elevation_deg=50.0, intensity=1.0)
    low_sun = Sun(azimuth_deg=0.0, elevation_deg=5.0, color=(1.0, 0.72, 0.45), intensity=1.2)
    v = {}
    v["eye_level"] = dict(label="eye level, 1.7 m", preset="light_swell",
                          camera=Camera(height_m=1.7, pitch_deg=-2.0, fov_deg=50.0))
    v["cliff"] = dict(label="cliff, 40 m", preset="light_swell",
                      camera=Camera(height_m=40.0, pitch_deg=-15.0, fov_deg=55.0))
    v["drone"] = dict(label="drone, 50 m, 40 deg down", preset="light_swell",
                      camera=Camera(height_m=50.0, pitch_deg=-40.0, fov_deg=60.0))
    v["top_down"] = dict(label="top-down, 40 m", preset="light_swell", camera=top_cam,
                         sun=top_sun, grid_N=512, regions=False)
    v["low_sun"] = dict(label="low sun ahead, glitter path", preset="calm_morning",
                        camera=Camera(height_m=4.0, pitch_deg=-4.0, fov_deg=55.0), sun=low_sun)
    v["storm"] = dict(label="storm, 20 m", preset="stormy",
                      camera=Camera(height_m=20.0, pitch_deg=-8.0, fov_deg=55.0),
                      components=[(0.09, 0.0, 2.5), (0.3, 30.0, 0.8)])
    v["top_groups_0.10Hz"] = dict(
        label="top-down, wave groups 0.10 Hz", preset="light_swell", camera=top_cam,
        sun=top_sun, grid_N=512, regions=False, components=[(0.25, 0.0, 0.6), (0.6, 50.0, 0.2)],
        score=Score(DUR, FPS).extend(macros.wave_groups(
            Affine(Pacer(0.10, inhale_fraction=0.4), scale=2.0, offset=-1.0),
            component_index=0, mean_m=0.6, depth_m=0.5)),
        checks=[("components[0].amplitude_m", None)])
    v["low_sun_0.10Hz"] = dict(
        label="low sun, sun intensity 0.10 Hz", preset="calm_morning",
        camera=Camera(height_m=4.0, pitch_deg=-4.0, fov_deg=55.0), sun=low_sun,
        score=Score(DUR, FPS).extend(macros.sun(Sine(0.10), mean=1.1, depth=0.4)),
        checks=[("sun.intensity", "sea")])
    for spec in v.values():
        spec["components"] = [WC(f_p_hz=f, direction_deg=d, amplitude_m=a)
                              for f, d, a in spec.get("components", swell_chop)]
    return v


def run_one(name: str, spec: dict, out: Path) -> list:
    from HNA.generation import Score
    from HNA.generation.sea import synthesise
    from HNA.generation.sea.presets import get as preset
    from HNA.generation.channels import horizon_masks
    from HNA.generation.validate import validate_track

    path = out / f"{name}.mp4"
    wind, water, sun, sky = preset(spec["preset"])
    sun = spec.get("sun", sun)
    regions = None if spec.get("regions") is False else horizon_masks(
        RES[0], RES[1], horizon_frac=_horizon_frac(spec["camera"]))
    score = spec.get("score")
    synthesise(str(path), duration_s=DUR, fps=FPS, resolution=RES, wind=wind, water=water,
               sun=sun, sky=sky, camera=spec["camera"], components=spec["components"],
               seed=7, grid_N=spec.get("grid_N", 256), progress=False, score=score,
               regions=regions, codec="h264")
    rows = []
    if score is None:
        return rows
    score.save_csv(out / f"{name}.score.csv")
    for target, region in spec.get("checks", []):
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


def _horizon_frac(camera) -> float:
    """Fraction of the image height above the horizon for a level-rolled camera."""
    import numpy as np
    half = np.deg2rad(camera.fov_deg) / 2.0
    y = np.tan(np.deg2rad(-camera.pitch_deg)) / np.tan(half)   # horizon height in NDC
    return float(np.clip(0.5 - 0.5 * y, 0.0, 1.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    v = views()
    names = args.only or list(v)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for rs in pool.map(run_one, names, [v[n] for n in names],
                                     [args.out] * len(names)) for r in rs]
    import pandas as pd
    cols = ["clip", "label", "target", "measure", "region", "r", "lag_s", "peak_target_hz",
            "peak_hz", "peak_snr_db", "beta_requested", "beta_driver", "beta_measured", "passed"]
    table = pd.DataFrame(rows, columns=cols)
    table.to_csv(args.out / "validation.csv", index=False)
    print(table.drop(columns=["label"]).to_string(index=False))
    sys.path.insert(0, str(Path(__file__).parent))
    from driver_examples import gallery
    g = gallery(args.out, names, {n: v[n]["label"] for n in names}, table)
    g.replace(args.out / "views_gallery.mp4")


if __name__ == "__main__":
    main()
