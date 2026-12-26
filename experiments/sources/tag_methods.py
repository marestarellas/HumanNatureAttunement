"""Ways to carry a target frequency inside a natural scene, applied per displayed frame.

Every method multiplies one part of the image by s(t) = sin(2 pi f t). The part comes from the frame
itself, so the rhythm sits where the scene already has light, sparkle, detail or moving matter.
  light    the brightest regions (caustics, flames, sky gaps, sun flecks) brighten and dim
  glints   only small bright specks (sun glitter, sparkle) twinkle together
  shimmer  fine detail sharpens and softens; mean brightness is unchanged
  flutter  textured regions tremble by about a pixel, all in phase, in varied directions
  pulse    the whole frame brightens and dims by a few per cent (faint, for reference)
For each output the script reports how strongly the luminance at each pixel follows f.
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import cv2

FF = "ffmpeg"
FPS, F, DUR = 60.0, 10.0, 10.0
W, H = 640, 360
DEPTH = dict(light=0.35, glints=0.8, shimmer=0.7, flutter=1.6, pulse=0.08)


def read(path, n_out):
    """Frames as float32 RGB in [0, 1] at 60 fps (frames held when the source is slower), looped to n_out."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()
    num, den = map(float, probe.split("/"))
    src_fps = num / den
    raw = subprocess.run([FF, "-v", "error", "-i", str(path), "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    idx = (np.arange(n_out) / FPS * src_fps).astype(int) % len(fr)
    return fr, idx


def lum(x):
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def smoothstep(x, a, b):
    t = np.clip((x - a) / max(b - a, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


class Tagger:
    def __init__(self, frames, method, seed=0):
        self.method, self.d = method, DEPTH[method]
        sample = frames[:: max(1, len(frames) // 40)].astype(np.float32) / 255
        L = lum(sample)
        self.lo, self.hi = np.percentile(L, 75), np.percentile(L, 98)
        hp = L - np.stack([cv2.GaussianBlur(l, (0, 0), 3) for l in L])
        self.g_lo, self.g_hi = np.percentile(hp, 97), np.percentile(hp, 99.7)
        rng = np.random.default_rng(seed)
        def field():
            n = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 10)
            return n / n.std()
        self.nx, self.ny = field(), field()
        self.gx, self.gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        self.mask_prev = None

    def _smooth_mask(self, m):
        # masks follow the scene but must not flicker on their own: low-pass them over frames
        self.mask_prev = m if self.mask_prev is None else 0.85 * self.mask_prev + 0.15 * m
        return self.mask_prev

    def __call__(self, x, s):
        d = self.d
        if self.method == "light":
            m = self._smooth_mask(cv2.GaussianBlur(smoothstep(lum(x), self.lo, self.hi), (0, 0), 2))
            return x * (1 + d * s * m)[..., None]
        if self.method == "glints":
            L = lum(x)
            hp = L - cv2.GaussianBlur(L, (0, 0), 3)
            m = smoothstep(hp, self.g_lo, self.g_hi)
            return x + (d * s * m)[..., None] * np.maximum(x, 0.25)
        if self.method == "shimmer":
            low = cv2.GaussianBlur(x, (0, 0), 1.6)
            return low + (1 + d * s) * (x - low)
        if self.method == "flutter":
            L = lum(x)
            tex = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 2)), (0, 0), 6)
            m = self._smooth_mask(smoothstep(tex, np.percentile(tex, 40), np.percentile(tex, 90)))
            a = (d * s * m).astype(np.float32)
            return cv2.remap(x, (self.gx + a * self.nx).astype(np.float32), (self.gy + a * self.ny).astype(np.float32), cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
        if self.method == "pulse":
            return x * (1 + d * s)
        raise ValueError(self.method)


def make(src, method, out, f=F):
    n = int(DUR * FPS)
    fr, idx = read(src, n)
    tg = Tagger(fr, method) if method != "original" else None
    p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    acc = np.zeros((H, W), np.complex64)
    accL = np.zeros((H, W), np.float32)
    g_acc = 0j
    for k in range(n):
        x = fr[idx[k]].astype(np.float32) / 255
        t = k / FPS
        y = x if tg is None else np.clip(tg(x, np.sin(2 * np.pi * f * t)), 0, 1)
        L = lum(y)
        e = np.exp(-2j * np.pi * f * t)
        acc += L * e; accL += L; g_acc += L.mean() * e
        p.stdin.write((y * 255 + 0.5).astype(np.uint8).tobytes())
    p.stdin.close(); p.wait()
    amp = 2 * np.abs(acc) / n                          # per-pixel luminance amplitude at f (0..1 units)
    return dict(pixel_amp_mean=float(amp.mean()), pixel_amp_p95=float(np.percentile(amp, 95)),
                global_amp=float(2 * abs(g_acc) / n), mean_lum=float(accL.mean() / n))


if __name__ == "__main__":
    plan = json.loads(Path(sys.argv[1]).read_text())
    outdir = Path(sys.argv[2]); outdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for key, (src, methods) in plan.items():
        for m in ["original"] + methods:
            out = outdir / f"{key}__{m}.mp4"
            res[f"{key}__{m}"] = make(src, m, out)
            print(key, m, {k: round(v, 4) for k, v in res[f"{key}__{m}"].items()}, flush=True)
    (outdir / "measures.json").write_text(json.dumps(res, indent=1))
