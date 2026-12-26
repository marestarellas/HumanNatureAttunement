"""Probe downloaded footage, find cuts, and cut a 5-minute analysis excerpt per clip.

python -I prepare_footage.py <footage dir> <out dir> [slug ...]

For each clip: codec, size, frame rate, keyframe spacing (the rhythm an
inter-frame codec can add to frame-difference energy), scene cuts, and the
longest cut-free stretch. The excerpt starts 10 s into that stretch, lasts up
to 300 s, is scaled to 320 px on the long side and written all-intra H.264
(CRF 10, every frame a keyframe), so it adds no keyframe rhythm of its own.
A contact sheet of six frames goes next to it.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

EXCERPT_S = 300.0
LEAD_S = 10.0
# clips that open with a title card (Ivan Bridgewater releases count down 10 s first)
START_OVERRIDE = {"water_sarasota_falls": 12.0, "candle_chroma_bridgewater": 12.0,
                  "foliage_sunlight_trees": 12.0, "foliage_magnolia": 12.0}


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def probe(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,bit_rate,field_order:format=duration,bit_rate",
             "-of", "json", str(path)])
    j = json.loads(r.stdout)
    s, f = j["streams"][0], j["format"]
    num, den = (int(x) for x in s["avg_frame_rate"].split("/"))
    rn, rd = (int(x) for x in s["r_frame_rate"].split("/"))
    return dict(codec=s["codec_name"], width=int(s["width"]), height=int(s["height"]),
                fps=num / den if den else float("nan"), r_fps=rn / rd if rd else float("nan"),
                duration_s=float(f.get("duration", "nan")),
                mbps=float(f.get("bit_rate", 0)) / 1e6,
                field_order=s.get("field_order", "unknown"))


def keyframe_gop(path, span_s=120.0):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
             "-read_intervals", f"%+{span_s}", "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path)])
    t = np.array([float(x.strip(",")) for x in r.stdout.split() if x.strip(",").strip() not in ("", "N/A")])
    if t.size < 3:
        return float("nan"), int(t.size)
    return float(np.median(np.diff(np.sort(t)))), int(t.size)


def scene_cuts(path, thr=0.3):
    r = run(["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf",
             f"scale=160:-2,select='gt(scene,{thr})',metadata=print:file=-", "-f", "null", "-"])
    cuts = []
    for line in r.stdout.splitlines():
        if "pts_time:" in line:
            cuts.append(float(line.split("pts_time:")[1].split()[0]))
    return cuts


def longest_stretch(cuts, dur):
    edges = [0.0] + sorted(cuts) + [dur]
    segs = [(a, b) for a, b in zip(edges[:-1], edges[1:])]
    return max(segs, key=lambda ab: ab[1] - ab[0])


def excerpt(src, dst, start, length, w, h, interlaced=False):
    vf = ("yadif=0," if interlaced else "") + ("scale=320:-2" if w >= h else "scale=-2:320")
    r = run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{length:.3f}",
             "-an", "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", "10", "-g", "1",
             "-keyint_min", "1", "-sc_threshold", "0", "-pix_fmt", "yuv420p", str(dst)])
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])


def contact_sheet(src, dst, length):
    ts = np.linspace(0.05, 0.95, 6) * length
    # one frame per time stamp, tiled 3x2
    inputs = []
    for t in ts:
        inputs += ["-ss", f"{t:.2f}", "-i", str(src)]
    filt = "".join(f"[{i}:v]trim=end_frame=1,setpts=PTS-STARTPTS[v{i}];" for i in range(6))
    filt += "".join(f"[v{i}]" for i in range(6)) + "xstack=inputs=6:layout=0_0|w0_0|w0+w1_0|0_h0|w0_h0|w0+w1_h0[o]"
    run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", filt, "-map", "[o]", "-frames:v", "1", str(dst)])


def main():
    src_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    only = set(sys.argv[3:])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted(p for p in src_dir.iterdir() if p.is_dir()):
        if only and d.name not in only:
            continue
        files = [f for f in d.iterdir() if f.suffix.lower() in (".webm", ".mp4", ".mpg", ".mkv", ".mts", ".wmv", ".mov", ".m4v", ".avi")]
        if not files:
            continue
        f = files[0]
        info = probe(f)
        dur = info["duration_s"]
        if not np.isfinite(dur):
            r = run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
                     "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(f)])
            dur = int(r.stdout.strip()) / info["fps"]
            info["duration_s"] = dur
        gop, nkey = keyframe_gop(f)
        cuts = scene_cuts(f)
        a, b = longest_stretch(cuts, dur)
        start = a + (LEAD_S if b - a > EXCERPT_S + 2 * LEAD_S else min(LEAD_S, (b - a) * 0.05))
        if d.name in START_OVERRIDE and start < START_OVERRIDE[d.name]:
            start = START_OVERRIDE[d.name]
            b = max(b, dur)
            later = [c for c in cuts if c > start]
            b = min(later) if later else dur
        length = min(EXCERPT_S, b - start - 1.0)
        dst = out_dir / f"{d.name}.mp4"
        excerpt(f, dst, start, length, info["width"], info["height"], info["field_order"] in ("tt", "bb", "tb", "bt"))
        contact_sheet(dst, out_dir / f"{d.name}_sheet.jpg", length)
        row = dict(slug=d.name, file=f.name, **info, gop_s=gop, keyframes_in_120s=nkey,
                   codec_pulse_hz=(1.0 / gop if gop and np.isfinite(gop) else float("nan")),
                   n_cuts=len(cuts), cuts_s=";".join(f"{c:.1f}" for c in cuts[:30]),
                   excerpt_start_s=round(start, 2), excerpt_s=round(length, 2), excerpt=str(dst))
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "cuts_s"}), flush=True)
    import pandas as pd
    p = out_dir / "probe.csv"
    old = pd.read_csv(p) if p.exists() else pd.DataFrame()
    new = pd.DataFrame(rows)
    if not old.empty:
        old = old[~old["slug"].isin(new["slug"])]
    pd.concat([old, new], ignore_index=True).to_csv(p, index=False)


if __name__ == "__main__":
    main()
