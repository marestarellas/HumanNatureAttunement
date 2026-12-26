"""Fingerprint the filmed footage excerpts against the rendered scenes.

uv run python -I footage_analysis.py [--segments]

Writes in scratchpad/corpus3:
- manifest.csv, fingerprints.csv (one row per clip), spectra.npz
- segments.csv: fingerprints of 60 s parts of every filmed excerpt, so the
  filmed clips can be compared with the 60 s rendered clips at equal length
- puffing.csv: luminance spectral peak between 0.5 and 15 Hz for every fire
"""
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

S = (Path(__file__).resolve().parents[2] / "sources/media")
PREP = S / "footage_prep"
OUT = S / "corpus3"
TARGET_LONG = 160

NEW = [  # slug, category, label, source (Internet Archive item), licence
    ("sea_waves01_wolf", "sea filmed", "open sea, Vincent Wolf", "SeaWaves001", "CC BY 4.0"),
    ("sea_foamy_whitaker", "sea filmed", "foamy shallow beach, Don Whitaker", "FoamyWavesShallowBeach", "CC BY 3.0 US"),
    ("sea_choppy_whitaker", "sea filmed", "choppy waves, Don Whitaker", "ChoppyWaves21080", "CC BY 3.0"),
    ("sea_backlit_whitaker", "sea filmed", "backlit waves, Don Whitaker", "GreenishWavesBacklit", "CC BY 3.0 US"),
    ("fire_fireplace_wolf", "fire filmed", "fireplace, Vincent Wolf", "FireplaceStockFootage", "CC BY 3.0"),
    ("fire_flames_natureclip", "fire filmed", "fire and flames, NatureClip", "FireFlamesCCBYNatureClip2013", "CC BY 3.0"),
    ("fire_fireplace_glenlake", "fire filmed", "fireplace, Glen Lake", "fireplace", "public domain"),
    ("candle_hosey", "fire filmed", "candle, Peter Hosey", "SmallCandle", "public domain mark"),
    ("candle_chroma_bridgewater", "fire filmed", "candle on green, Ivan Bridgewater", "IMB_SF_R24_C1", "CC BY 3.0"),
    ("rain_puddle_argall", "rain and snow filmed", "rain into puddle, Matthew Paul Argall", "RainFallingIntoPuddleInOlindaVictoriaAustralia", "CC BY 3.0"),
    ("rain_leaf_beach", "rain and snow filmed", "rain on a leaf, Jeffrey Beach", "RainOnALeaf", "CC BY 3.0"),
    ("snow_camera_beach", "rain and snow filmed", "snow toward camera, Jeffrey Beach", "SnowFallingTowardsCameraFreeStockFootage", "CC BY 3.0"),
    ("rain_garden_anderson", "rain and snow filmed", "rainstorm in a garden, Thomas Anderson", "Flickr-6861467470", "CC BY 2.0"),
    ("rain_window_mutti", "rain and snow filmed", "rain on a window, Mark Mutti", "Flickr-24652601711", "CC BY 2.0"),
    ("snow_wonderland_mills", "rain and snow filmed", "winter wonderland, Rachel Mills", "WinterWonderland-SnowSequence", "CC0"),
    ("water_smallfall", "flowing water filmed", "small waterfall", "SmallWaterfall", "CC BY 3.0, uploader's claim"),
    ("water_sarasota_falls", "flowing water filmed", "garden waterfall, Ivan Bridgewater", "IMB_SF_R10_C1", "CC BY 2.5, credit Sarasota Jungle Gardens"),
    ("water_stream_whitaker", "flowing water filmed", "stream over mossy rocks, Don Whitaker", "CrystalBlueStreamMossyRocks", "CC BY 3.0 US"),
    ("stream_snow_woodland", "flowing water filmed", "woodland stream in snow", "SnowAndStream", "CC0, uploader's claim"),
    ("grass_wind", "foliage filmed", "grass in wind", "GRassInTheWind720", "CC BY 3.0, uploader's claim"),
    ("foliage_cattail_beach", "foliage filmed", "cattail leaves, Jeffrey Beach", "CattailLeaves", "CC BY 3.0"),
    ("foliage_sunlight_trees", "foliage filmed", "sunlight in trees, Ivan Bridgewater", "IMB_WSSF_R40_C8", "CC BY 3.0 US"),
    ("foliage_wind_rain_leaves", "foliage filmed", "wind and rain on leaves", "WindRainLeaves", "CC BY 3.0"),
    ("foliage_magnolia", "foliage filmed", "magnolia tree, Ivan Bridgewater", "IMB_SF_R21_C10", "CC BY 3.0"),
]


def _one(row):
    from HNA.modalities.video import fingerprint
    fp = fingerprint(row["path"], target_long=TARGET_LONG, return_spectra=True)
    spectra = fp.pop("_spectra")
    fp.update({k: row[k] for k in ("clip", "category", "source", "licence", "kind", "parent") if k in row})
    return fp, {k: (np.asarray(v[0]), np.asarray(v[1])) for k, v in spectra.items()}


def manifest():
    old = pd.read_csv(S / "corpus2" / "manifest.csv")
    old["kind"] = np.where(old["category"].str.endswith("filmed"), "filmed", "rendered")
    old["parent"] = old["clip"]
    rows = [r for r in old.to_dict("records")]
    for slug, cat, label, src, lic in NEW:
        p = PREP / f"{slug}.mp4"
        if p.exists():
            rows.append(dict(clip=label, path=str(p), category=cat, source=f"archive.org/details/{src}", licence=lic,
                             kind="filmed", parent=label))
    return pd.DataFrame(rows)


def segments(man, seg_s=60.0):
    seg_dir = OUT / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for slug, cat, label, src, lic in NEW:
        p = PREP / f"{slug}.mp4"
        if not p.exists():
            continue
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                    "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip())
        if dur < seg_s:
            rows.append(dict(clip=f"{label} [0]", path=str(p), category=cat, source=src, licence=lic,
                             kind="filmed", parent=label))
            continue
        for k in range(int(dur // seg_s)):
            q = seg_dir / f"{slug}_{k}.mp4"
            if not q.exists():
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{k * seg_s}", "-i", str(p), "-t",
                                f"{seg_s}", "-c", "copy", str(q)], check=True)
            rows.append(dict(clip=f"{label} [{k}]", path=str(q), category=cat, source=src, licence=lic,
                             kind="filmed", parent=label))
    return pd.DataFrame(rows)


def puffing(df, spectra):
    out = []
    for _, r in df[df["category"].str.startswith("fire")].iterrows():
        f, P = spectra[r["clip"]]["luminance"]
        sel = (f >= 0.5) & (f <= min(15.0, 0.45 * r["fps"]))
        i = np.argmax(P[sel])
        fk, Pk = f[sel][i], P[sel][i]
        flank = (np.abs(f - fk) > 0.4) & (np.abs(f - fk) < 1.5) & (f > 0.3)
        snr = 10 * np.log10(Pk / np.median(P[flank]))
        near = sel & (np.abs(f - fk) <= 0.6)
        centroid = float(np.sum(f[near] * P[near]) / np.sum(P[near]))
        out.append(dict(clip=r["clip"], category=r["category"], fps=r["fps"], peak_hz=float(fk),
                        centroid_hz=centroid, peak_over_flanks_db=float(snr),
                        lum_alpha_share=r["luminance.power_alpha"], lum_theta_share=r["luminance.power_theta"],
                        lum_delta_share=r["luminance.power_delta"]))
    return pd.DataFrame(out)


def run(man, workers):
    with ProcessPoolExecutor(workers) as pool:
        res = list(pool.map(_one, man.to_dict("records")))
    df = pd.DataFrame([r[0] for r in res])
    spectra = {r[0]["clip"]: r[1] for r in res}
    return df, spectra


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = manifest()
    man.to_csv(OUT / "manifest.csv", index=False)
    df, spectra = run(man, 4)
    df.to_csv(OUT / "fingerprints.csv", index=False)
    np.savez_compressed(OUT / "spectra.npz", **{f"{c}|{s}|{w}": spectra[c][s][j]
                                                 for c in spectra for s in spectra[c]
                                                 for j, w in enumerate(("f", "P"))})
    puffing(df, spectra).to_csv(OUT / "puffing.csv", index=False)
    if "--segments" in sys.argv:
        seg = segments(man)
        sdf, _ = run(seg, 4)
        sdf.to_csv(OUT / "segments.csv", index=False)
    cols = ["clip", "category", "duration_s", "fps", "frame_diff.beta", "luminance.beta",
            "frame_diff.dfa_alpha", "frame_diff.power_breathing", "frame_diff.power_theta",
            "frame_diff.power_alpha", "codec_peaks_hz"]
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.precision", 3):
        print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
