"""Bake the chosen scene x method pairs into 120 Hz trial clips at 7.5, 10, 12 and 15 Hz.

Content runs at 60 fps (each content frame shown on two refreshes); the tag updates on every refresh:
frame(k) = x_j + cos(2 pi f k / 120) * D(x_j), j = k // 2, with D the method's modulation component
(tag_methods.Tagger at s = 1 minus the frame). The cosine starts at its peak at trial onset (phase pi/2
of a sine, as in the ladder). Each repeat is its own file starting at frame 0, so no seeking is needed.
Written all-intra H.264 (CRF 12). After writing, each file is decoded and its 10 Hz-style tag is measured.
"""
import json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sources"))
import tag_methods as T

HERE = Path(__file__).parent
SRC = Path(__file__).resolve().parents[2] / "sources" / "media" / "src32"
OUT = Path(__file__).resolve().parents[1] / "stimuli" / "nat"
R, CONTENT_FPS, TRIAL_S, REPEATS = 120.0, 60.0, 14.0, 2
FREQS = (7.5, 10.0, 12.0, 15.0)
PAIRS = {"granite_shimmer": ("water__granite_ripples.mp4", "shimmer"),
         "slate_glints": ("water__slate_film.mp4", "glints"),
         "woodfire_pulse": ("fire__woodfire.mp4", "pulse"),
         "leaf_light": ("trees__leaf_closeup.mp4", "light")}


def bake(args):
    name, f = args
    src, method = PAIRS[name]
    n_content = int(TRIAL_S * CONTENT_FPS)
    fr, _ = T.read(SRC / src, 1)
    tg = T.Tagger(fr, method)
    outs = []
    for r in range(REPEATS):
        out = OUT / f"{name}_{f:g}Hz_r{r}.mp4"
        start = r * 15 * int(CONTENT_FPS)              # repeats use different stretches of the scene
        p = subprocess.Popen([T.FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{T.W}x{T.H}",
                              "-r", str(R), "-i", "-", "-c:v", "libx264", "-crf", "12", "-preset", "fast",
                              "-g", "1", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
        tg.mask_prev = None
        for j in range(n_content):
            x = fr[(start + j) % len(fr)].astype(np.float32) / 255
            D = tg(x, 1.0) - x
            for k in (2 * j, 2 * j + 1):
                y = np.clip(x + np.cos(2 * np.pi * f * k / R) * D, 0, 1)
                p.stdin.write((y * 255 + 0.5).astype(np.uint8).tobytes())
        p.stdin.close(); p.wait()
        outs.append(out)
    return name, f, [str(o) for o in outs], measure(outs[0], f)


def measure(path, f):
    """Decode a baked clip and return its per-pixel and mean-luminance amplitude at f and at an off frequency."""
    raw = subprocess.run([T.FF, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, T.H, T.W, 3)
    n = int(12.0 * R)                                    # whole cycles for every frequency
    k = np.arange(n)
    acc, acc_off, g, g_off = 0, 0, 0j, 0j
    off = f + 0.75
    for i in range(n):
        L = T.lum(v[i].astype(np.float32) / 255)
        e, eo = np.exp(-2j * np.pi * f * i / R), np.exp(-2j * np.pi * off * i / R)
        acc = acc + L * e; acc_off = acc_off + L * eo; g += L.mean() * e; g_off += L.mean() * eo
    return dict(frames=len(v), pixel_amp=float((2 * np.abs(acc) / n).mean()),
                pixel_amp_off=float((2 * np.abs(acc_off) / n).mean()),
                global_amp=float(2 * abs(g) / n), global_amp_off=float(2 * abs(g_off) / n),
                phase_deg=float(np.degrees(np.angle(g))))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, f) for n in PAIRS for f in FREQS]
    res = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for name, f, outs, m in ex.map(bake, jobs):
            res[f"{name}_{f:g}Hz"] = dict(files=outs, **m)
            print(name, f, {k: round(v, 4) for k, v in m.items()}, flush=True)
    (OUT / "bake.json").write_text(json.dumps(res, indent=1))
