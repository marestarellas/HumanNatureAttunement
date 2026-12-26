"""Run the full video method family on every clip of the filmed-versus-rendered corpus.

uv run python -I family_analysis.py [workers]

For each clip (first 60 s, the length of the renders): global signals,
optical flow (magnitude, curl, divergence, direction entropy), spatial
complexity, spatial FFT, per-patch field, per-pixel spectrum, DMD modes,
timestack and temporal complexity, via HNA.modalities.video.quantify_video.
Writes scratchpad/corpus4/<n>.npz (signals and maps) and family.csv
(one row per clip: band shares and 1/f exponent of every motion signal,
modal frequencies, timestack peak, pixel-spectrum indices).
"""
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

S = (Path(__file__).resolve().parents[2] / "sources/media")
OUT = S / "corpus4"
SECONDS = 60.0
TARGET_LONG = 160
SIGS = ["frame_diff", "luminance", "flow_mag_mean", "flow_curl_abs_mean", "flow_div_mean", "flow_dir_entropy",
        "modal_1", "patch_entropy", "spatial_psd_slope", "edge_density", "fractal_dim_grad", "glcm_contrast"]


def one(i, row):
    import cv2
    from HNA.modalities.video import quantify_video
    from HNA.modalities.video.fingerprint import band_profile, spectral_exponent
    from HNA.modalities.video.temporal_complexity import complexity_summary
    t0 = time.time()
    cap = cv2.VideoCapture(row["path"])
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    f = quantify_video(row["path"], target_long=TARGET_LONG, max_frames=int(round(SECONDS * fps)),
                       include_pixel_spectrum=True, include_spatial_field=True, include_complexity=True)
    fs = f.fs
    rec = dict(i=i, clip=row["clip"], category=row["category"], kind=row["kind"], fps=fs,
               n_frames=len(f.signals["luminance"]), seconds=len(f.signals["luminance"]) / fs)
    for s in SIGS:
        x = np.asarray(f.signals.get(s, []), float)
        if x.size < 64 or not np.isfinite(x).all() or x.std() == 0:
            continue
        bp = band_profile(x, fs, window_s=min(30.0, x.size / fs / 2))
        for b, v in bp.items():
            rec[f"{s}.{b}"] = v
        rec[f"{s}.beta"] = spectral_exponent(x, fs, 0.05, min(5.0, 0.45 * fs))
    for s, d in (f.complexity or {}).items():
        if s in SIGS:
            for k, v in d.items():
                rec[f"{s}.cx_{k}"] = v
    if f.modal is not None:
        rec["modal.method"] = f.modal.method
        for k in range(min(4, len(f.modal.frequencies_hz))):
            rec[f"modal.f{k+1}"] = float(f.modal.frequencies_hz[k])
            rec[f"modal.e{k+1}"] = float(f.modal.energies[k])
    if f.timestack is not None:
        rec["timestack.peak_hz"] = float(f.timestack.dominant_freq_hz)
    arrays = {f"sig_{k}": np.asarray(v, np.float32) for k, v in f.signals.items()}
    ps = f.pixel_spectrum
    if ps is not None:
        rec["pixel.sync_index"] = float(ps.sync_index)
        rec["pixel.coherence_index"] = float(ps.coherence_index)
        rec["pixel.median_peak_hz"] = float(np.nanmedian(ps.peak_freq_map))
        tot = sum(float(np.nanmean(m)) for m in ps.band_power_maps.values())
        for b, m in ps.band_power_maps.items():
            rec[f"pixel.share_{b}"] = float(np.nanmean(m)) / tot if tot > 0 else float("nan")
            arrays[f"pixband_{b}"] = np.asarray(m, np.float32)
        arrays["pix_peak_freq"] = np.asarray(ps.peak_freq_map, np.float32)
        arrays["pix_entropy"] = np.asarray(ps.spectral_entropy_map, np.float32)
        arrays["pix_freqs"] = np.asarray(ps.freqs, np.float32)
        arrays["pix_mean_spectrum"] = np.asarray(ps.mean_spectrum, np.float32)
    if f.spatial_field is not None:
        for k, m in f.spatial_field.maps.items():
            arrays[f"field_{k}"] = np.asarray(m, np.float32)
    if f.timestack is not None:
        arrays["timestack"] = np.asarray(f.timestack.timestack_image, np.float32)
    if f.modal is not None:
        arrays["modal_freqs"] = np.asarray(f.modal.frequencies_hz, np.float32)
        arrays["modal_energies"] = np.asarray(f.modal.energies, np.float32)
    np.savez_compressed(OUT / f"{i:02d}.npz", **arrays)
    rec["notes"] = "; ".join(f.notes)
    rec["runtime_s"] = round(time.time() - t0, 1)
    return rec


def main():
    OUT.mkdir(exist_ok=True)
    man = pd.read_csv(S / "corpus3" / "manifest.csv")
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    done = {}
    part = OUT / "family_partial.jsonl"
    if part.exists():
        for line in part.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["i"]] = r
    todo = [(i, r) for i, r in enumerate(man.to_dict("records")) if i not in done]
    print(f"{len(done)} done, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futs = {pool.submit(one, i, r): (i, r["clip"]) for i, r in todo}
        for fut in as_completed(futs):
            i, clip = futs[fut]
            try:
                rec = fut.result()
            except Exception:
                print(f"FAILED {i} {clip}\n{traceback.format_exc()[-1500:]}", flush=True)
                continue
            done[i] = rec
            with part.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=float) + "\n")
            print(f"{len(done):2d}/{len(man)} {clip} {rec['runtime_s']} s", flush=True)
    df = pd.DataFrame([done[i] for i in sorted(done)])
    df.to_csv(OUT / "family.csv", index=False)
    print("wrote", OUT / "family.csv", df.shape)


if __name__ == "__main__":
    main()
