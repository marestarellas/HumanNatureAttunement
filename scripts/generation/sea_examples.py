#!/usr/bin/env python3
"""Render a gallery of sea clips and measure what each one delivers.

Every clip is read back with HNA.modalities.video. For each clip the script
saves a contact sheet (three frames, the timestack, the mean pixel spectrum
with the requested and measured peaks) and one row of `measured.csv`:
requested f_p, the peak of the simulated height field at fixed points, and
the visual peaks (mean pixel spectrum, timestack).

    python scripts/generation/sea_examples.py --out <folder> [--only fp_0.20 ...]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DURATION_S = 40.0
FPS = 15.0
RES = (400, 225)
GRID_N = 128
PATCH_L = 200.0


def examples() -> dict:
    from HNA.generation.sea import mix_components
    from HNA.generation.sea.schedule import Schedule
    from HNA.generation.sea import WaveComponent as WC

    pulses = Schedule(t=[0, 5, 10, 15, 20, 25, 30, 35, 40],
                      y=[0, 1, 0, 1, 0, 1, 0, 1, 0], kind="smoothstep")
    return {
        # Presets at their own wind speed
        "calm_morning": dict(preset="calm_morning"),
        "light_swell": dict(preset="light_swell"),
        "stormy": dict(preset="stormy"),
        "small_chop": dict(preset="small_chop"),
        # f_p sweep with one look (light_swell water, sun and sky)
        "fp_0.10": dict(preset="light_swell", f_p_hz=0.10),
        "fp_0.20": dict(preset="light_swell", f_p_hz=0.20),
        "fp_0.40": dict(preset="light_swell", f_p_hz=0.40),
        # Two wave systems, equal height: long swell + cross chop
        "swell_plus_chop": dict(preset="light_swell",
                                components=mix_components([(0.10, 0.0), (0.45, 60.0)],
                                                          mode="equal_height", Hs_m=0.8)),
        # Same two systems, the chop switched on and off every 10 s
        "chop_pulses": dict(preset="light_swell",
                            components=[WC(f_p_hz=0.10, direction_deg=0.0, amplitude_m=0.8),
                                        WC(f_p_hz=0.45, direction_deg=60.0, amplitude_m=0.8,
                                           weight=pulses)]),
    }


def height_peak(U10: float, seed: int) -> float:
    """Peak frequency of the simulated height field at a grid of points."""
    from scipy.signal import welch
    from HNA.generation.sea import FFTOcean

    oc = FFTOcean(N=GRID_N, L=PATCH_L, U10=U10, seed=seed)
    fs = 8.0
    t = np.arange(0, 240, 1 / fs)
    h = np.array([oc.state_at(tt).h[::16, ::16].ravel() for tt in t])
    f, p = welch(h, fs=fs, nperseg=int(fs * 60), axis=0)
    return float(f[1:][np.argmax(p.mean(1)[1:])])


def run_one(name: str, spec: dict, out: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cv2
    from HNA.generation.sea import synthesise, Camera
    from HNA.generation.sea.presets import get as preset
    from HNA.modalities.video import quantify_video

    wind, water, sun, sky = preset(spec["preset"])
    mp4 = out / f"{name}.mp4"
    res = synthesise(str(mp4), f_p_hz=spec.get("f_p_hz"), duration_s=DURATION_S, fps=FPS,
                     resolution=RES, wind=wind, water=water, sun=sun, sky=sky,
                     camera=Camera(height_m=3.0, pitch_deg=-8.0), components=spec.get("components"),
                     seed=7, grid_N=GRID_N, patch_L_m=PATCH_L, progress=False)
    feats = quantify_video(str(mp4), target_long=192, include_flow=False, include_spatial=False,
                           include_spatial_fft=False, include_pixel_spectrum=True,
                           pixel_spectrum_target_long=64, include_modal=False,
                           include_complexity=False)
    ps = feats.pixel_spectrum
    f, P = np.asarray(ps.freqs, float), np.asarray(ps.mean_spectrum, float)
    band = (f > 0.03) & (f < 2.0)
    vis_peak = float(f[band][np.argmax(P[band])])
    ts_peak = float(feats.timestack.dominant_freq_hz)
    hpk = height_peak(res.U10_used, 7) if spec.get("components") is None else float("nan")

    # Contact sheet
    cap = cv2.VideoCapture(str(mp4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for k in (0, n // 3, 2 * n // 3):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, fr = cap.read()
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    fig = plt.figure(figsize=(12, 5.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.35, wspace=0.18)
    for i, fr in enumerate(frames):
        ax = fig.add_subplot(gs[0, i]); ax.imshow(fr); ax.axis("off")
        ax.set_title(f"t = {i * DURATION_S / 3:.0f} s", fontsize=9)
    ax = fig.add_subplot(gs[1, :2])
    ts = np.asarray(feats.timestack.timestack_image, float)
    ax.imshow(ts.T, aspect="auto", cmap="gray", origin="upper",
              extent=[0, ts.shape[0] / FPS, ts.shape[1], 0])
    ax.set_xlabel("time (s)"); ax.set_ylabel("image row")
    ax.set_title(f"timestack (one image column over time), peak {ts_peak:.2f} Hz", fontsize=9)
    ax = fig.add_subplot(gs[1, 2])
    ax.semilogy(f[band], P[band], color="#1f4e79")
    if spec.get("f_p_hz"):
        ax.axvline(spec["f_p_hz"], color="#c0392b", ls="--", lw=1, label=f"requested f_p {spec['f_p_hz']:.2f}")
    if np.isfinite(hpk):
        ax.axvline(hpk, color="#7f8c8d", ls=":", lw=1.2, label=f"height peak {hpk:.2f}")
    ax.axvline(vis_peak, color="#e67e22", lw=1, label=f"visual peak {vis_peak:.2f}")
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("mean pixel power")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(out / f"{name}_sheet.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    cv2.imwrite(str(out / f"{name}_frame.png"), cv2.cvtColor(frames[1], cv2.COLOR_RGB2BGR))

    return dict(name=name, preset=spec["preset"], f_p_requested=spec.get("f_p_hz"),
                f_p_resolved=res.f_p_hz_resolved, U10=round(res.U10_used, 2),
                height_peak_hz=hpk, visual_peak_hz=vis_peak, timestack_peak_hz=ts_peak,
                pixel_coherence=float(ps.coherence_index))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ex = examples()
    names = args.only or list(ex)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_one, names, [ex[n] for n in names], [args.out] * len(names)))
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "measured.csv", index=False)
    print(df.to_string(index=False))
    (args.out / "settings.json").write_text(json.dumps(
        dict(duration_s=DURATION_S, fps=FPS, resolution=RES, grid_N=GRID_N, patch_L_m=PATCH_L), indent=1))


if __name__ == "__main__":
    main()
