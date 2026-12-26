"""Tile the filmed excerpts into one preview video with labels (6 columns x 4 rows, 20 s).

python -I footage_mosaic.py <out.mp4> slug:label [slug:label ...]
"""
import subprocess
import sys
from pathlib import Path

PREP = (Path(__file__).resolve().parents[2] / "sources/media/footage_prep")
COLS, TW, TH, DUR, FPS = 6, 266, 150, 20, 25
FONT = "C\\:/Windows/Fonts/arial.ttf"


def main():
    out = Path(sys.argv[1])
    items = [a.split(":", 1) for a in sys.argv[2:]]
    inputs, filt, labels = [], [], []
    for i, (slug, label) in enumerate(items):
        inputs += ["-ss", "5", "-t", str(DUR), "-i", str(PREP / f"{slug}.mp4")]
        lab = label.replace("'", "").replace(":", " ").replace(",", " ")
        filt.append(f"[{i}:v]fps={FPS},scale={TW}:{TH}:force_original_aspect_ratio=increase,crop={TW}:{TH},"
                    f"drawbox=x=0:y=ih-20:w=iw:h=20:color=black@0.55:t=fill,"
                    f"drawtext=fontfile='{FONT}':text='{lab}':x=6:y=h-16:fontsize=12:fontcolor=white,"
                    f"setpts=PTS-STARTPTS[v{i}]")
        labels.append(f"[v{i}]")
    n = len(items)
    layout = "|".join(f"{(k % COLS) * TW}_{(k // COLS) * TH}" for k in range(n))
    filt.append("".join(labels) + f"xstack=inputs={n}:layout={layout}:fill=black[o]")
    cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(filt), "-map", "[o]",
           "-t", str(DUR), "-c:v", "libx264", "-crf", "27", "-preset", "slow", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[:3000])
        sys.exit(1)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "8", "-i", str(out), "-frames:v", "1", "-q:v", "3",
                    str(out.with_suffix(".jpg"))])
    print(out, out.stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main()
