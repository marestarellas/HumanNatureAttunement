"""Overlay the motion and oscillation extracted by each method on the moving image.

uv run python -I render_overlays.py <out_dir> <video> <label> [<video> <label> ...]

One grid video per clip, 20 s from the middle of its first 45 s, 5 x 2 tiles:

  source | frame difference | motion trail | optical flow | flow curl
  large-scale flow | slow band 0.1-0.5 Hz | fast band 4-13 Hz | DMD mode | timestack

The two band tiles show each pixel's luminance band-passed over the whole 45 s
(zero-phase Butterworth), signed, red brighter and blue darker than the pixel's
mean. The DMD tile reconstructs the oscillating mode (frequency of 0.1 Hz or more)
with the largest amplitude in an exact DMD of rank 12 on the mean-subtracted
luminance. Flow is dense Farneback at 192 px, arrows coloured by direction.
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfiltfilt

TW, TH, GAP = 352, 198, 2
COLS, ROWS = 5, 2
ANALYSE_S, SHOW_S = 45.0, 20.0
FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 14)
FONT_B = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 14)


def lut_from(stops):
    xs = np.linspace(0, 1, len(stops))
    t = np.linspace(0, 1, 256)
    rgb = np.array([[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in stops], float)
    lut = np.stack([np.interp(t, xs, rgb[:, c]) for c in range(3)], 1)
    return lut[:, ::-1].astype(np.float32)  # BGR


DIV = lut_from(["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"])
INF = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_INFERNO)[:, 0, :].astype(np.float32)


def crop_169(fr):
    h, w = fr.shape[:2]
    if w / h > 16 / 9:
        nw = int(round(h * 16 / 9)); x = (w - nw) // 2
        return fr[:, x:x + nw]
    nh = int(round(w * 9 / 16)); y = (h - nh) // 2
    return fr[y:y + nh]


def load(path):
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(round(ANALYSE_S * fps))
    frames = []
    while len(frames) < n:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(crop_169(fr), (TW, TH), interpolation=cv2.INTER_AREA))
    cap.release()
    return np.stack(frames), fps


def signed_overlay(base, v, gain=1.0):
    """base BGR float, v in [-1, 1] -> diverging colour blended by |v|."""
    a = np.clip(np.abs(v) * gain, 0, 1) ** 0.7 * 0.88
    col = DIV[np.clip(((v + 1) * 127.5).astype(int), 0, 255)]
    return base * (1 - a[..., None]) + col * a[..., None]


def heat_overlay(base, v):
    a = np.clip(v, 0, 1) ** 0.6 * 0.9
    col = INF[np.clip((v * 255).astype(int), 0, 255)]
    return base * (1 - a[..., None]) + col * a[..., None]


def arrows(img, u, v, grid_cols, scale_px, thick=1, min_frac=0.08, white=False):
    H, W = u.shape
    sx, sy = TW / W, TH / H
    step = max(1, W // grid_cols)
    mag = np.hypot(u, v)
    for j in range(step // 2, H, step):
        for i in range(step // 2, W, step):
            uu, vv = float(u[j, i]), float(v[j, i])
            m = (uu * uu + vv * vv) ** 0.5
            if m < min_frac:
                continue
            x0, y0 = int(i * sx), int(j * sy)
            dx, dy = int(round(uu * scale_px)), int(round(vv * scale_px))
            if white:
                col = (255, 255, 255)
            else:
                hue = int(((np.arctan2(vv, uu) + np.pi) / (2 * np.pi)) * 180) % 180
                col = cv2.cvtColor(np.uint8([[[hue, 230, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
            cv2.arrowedLine(img, (x0, y0), (x0 + dx, y0 + dy), col, thick, cv2.LINE_AA, tipLength=0.35)
    return img


def label_img(text, sub=None):
    h = 22 if sub is None else 38
    im = Image.new("RGBA", (TW, h), (0, 0, 0, 150))
    d = ImageDraw.Draw(im)
    d.text((7, 3), text, font=FONT_B, fill=(255, 255, 255, 255))
    if sub:
        d.text((7, 20), sub, font=FONT, fill=(225, 225, 225, 255))
    a = np.asarray(im).astype(np.float32)
    return a[..., :3][..., ::-1], a[..., 3:] / 255.0


def put_label(tile, lab):
    rgb, a = lab
    h = rgb.shape[0]
    tile[TH - h:] = tile[TH - h:] * (1 - a) + rgb * a
    return tile


def dmd_mode(G, fps, rank=12):
    """Exact DMD on mean-subtracted frames (T, h, w); returns the strongest oscillating mode."""
    T, h, w = G.shape
    X = (G.reshape(T, -1) - G.reshape(T, -1).mean(0)).T.astype(np.float64)
    X1, X2 = X[:, :-1], X[:, 1:]
    U, s, Vh = np.linalg.svd(X1, full_matrices=False)
    r = min(rank, int((s > s[0] * 1e-6).sum()))
    U, s, V = U[:, :r], s[:r], Vh[:r].conj().T
    At = U.conj().T @ X2 @ V / s
    lam, W = np.linalg.eig(At)
    Phi = X2 @ V / s @ W
    b = np.linalg.lstsq(Phi, X[:, 0], rcond=None)[0]
    f = np.abs(np.angle(lam)) * fps / (2 * np.pi)
    # amplitude averaged over the stretch, so quickly decaying modes rank low
    g = np.minimum(np.abs(lam), 1 / np.maximum(np.abs(lam), 1e-12))  # growth and decay penalised alike
    mean_gain = np.where(np.abs(g - 1) < 1e-9, 1.0, (1 - g ** T) / (T * (1 - g) + 1e-300))
    amp = np.abs(b) * np.linalg.norm(Phi, axis=0) * np.abs(mean_gain)
    ok = (f >= 0.1) & (f < fps / 2 * 0.95)  # at least 4.5 cycles in the 45 s analysed
    if not ok.any():
        return None
    k = int(np.argmax(np.where(ok, amp, -1)))
    return Phi[:, k].reshape(h, w), b[k], lam[k], float(f[k])


def render(video, label, out):
    F, fps = load(video)
    N = len(F)
    W = min(N - 2, int(round(SHOW_S * fps)))
    s0 = max(1, (N - W) // 2)
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in F]).astype(np.float32)

    # per-pixel band-pass at half resolution, signed
    small = gray[:, ::2, ::2]
    fast_hi = min(13.0, 0.45 * fps)
    bands = {}
    for name, lo, hi in (("slow", 0.1, 0.5), ("fast", 4.0, fast_hi)):
        sos = butter(2, [lo, hi], btype="band", fs=fps, output="sos")
        y = sosfiltfilt(sos, small, axis=0)[s0:s0 + W].astype(np.float32)
        sc = np.percentile(np.abs(y), 99.5) + 1e-6
        bands[name] = y / sc

    # DMD on 96 x 54 over the analysed stretch
    g96 = np.stack([cv2.resize(g, (96, 54), interpolation=cv2.INTER_AREA) for g in gray])
    dm = dmd_mode(g96, fps)
    if dm is not None:
        phi, bk, lk, fk = dm
        t = np.arange(s0, s0 + W)
        rec = np.real(phi[None] * bk * (lk / abs(lk)) ** t[:, None, None])  # the pattern at its frequency, growth removed
        rec = rec / (np.percentile(np.abs(rec), 99.5) + 1e-9)
    # optical flow over the shown window at 192 px wide
    fw, fh = 192, 108
    gs = [cv2.resize(gray[i].astype(np.uint8), (fw, fh), interpolation=cv2.INTER_AREA) for i in range(s0 - 1, s0 + W)]
    flow = np.stack([cv2.calcOpticalFlowFarneback(gs[i - 1], gs[i], None, 0.5, 4, 21, 5, 7, 1.5, 0)
                     for i in range(1, len(gs))])
    mag95 = float(np.percentile(np.hypot(flow[..., 0], flow[..., 1]), 95)) + 1e-6
    uS = gaussian_filter(flow[..., 0], (0, 2, 2)); vS = gaussian_filter(flow[..., 1], (0, 2, 2))
    curl = np.gradient(vS, axis=2) - np.gradient(uS, axis=1)
    curl = curl / (np.percentile(np.abs(curl), 99.5) + 1e-9)
    uL = gaussian_filter(flow[..., 0], (0, 6, 6)); vL = gaussian_filter(flow[..., 1], (0, 6, 6))
    magL95 = float(np.percentile(np.hypot(uL, vL), 95)) + 1e-6
    d = np.abs(np.diff(gray[s0 - 1:s0 + W], axis=0))
    dsc = np.percentile(d, 99.5) + 1e-6

    labs = [label_img(*x) for x in (
        (label, "source, line marks the timestack column"),
        ("Frame difference", "|I(t) − I(t−1)|, motion energy"),
        ("Motion trail", "frame difference, decaying over 0.2 s"),
        ("Optical flow", "Farneback, colour = direction"),
        ("Flow curl", "rotation, red and blue turn opposite ways"),
        ("Large-scale flow", "flow smoothed over 6 px, the bulk drift"),
        ("Slow band 0.1–0.5 Hz", "per-pixel luminance, red brighter"),
        (f"Fast band 4–{fast_hi:.0f} Hz", "per-pixel luminance, red brighter"),
        (("DMD mode " + (f"{fk:.2f} Hz" if dm else "none")), "strongest oscillating mode"),
        ("Timestack", "the marked column over the 20 s shown"))]

    Wd, Hd = COLS * TW + (COLS - 1) * GAP, ROWS * TH + (ROWS - 1) * GAP
    proc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{Wd}x{Hd}",
                             "-r", f"{fps:.5f}", "-i", "-", "-c:v", "libx264", "-crf", "28", "-preset", "medium",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    acc = np.zeros((TH, TW), np.float32)
    col_x = TW // 2
    stack = np.zeros((TH, TW, 3), np.float32)
    prev_x = 0
    poster = None
    for k in range(W):
        i = s0 + k
        src = F[i].astype(np.float32)
        base = np.repeat(gray[i][..., None], 3, 2) * 0.62
        tiles = []
        t0 = src.copy()
        cv2.line(t0, (col_x, 0), (col_x, TH - 1), (80, 220, 255), 1, cv2.LINE_AA)
        tiles.append(t0)
        dn = d[k] / dsc
        tiles.append(heat_overlay(base, dn))
        acc = acc * 0.8 + d[k]
        tiles.append(heat_overlay(base, acc / (dsc * 2.5)))
        u, v = flow[k, ..., 0], flow[k, ..., 1]
        tiles.append(arrows(base.copy() * 0.85, u, v, 22, 0.6 * (TW / 22) / mag95, 1, 0.12 * mag95))
        tiles.append(signed_overlay(base, cv2.resize(curl[k], (TW, TH))))
        tiles.append(arrows(base.copy() * 0.85, uL[k], vL[k], 12, 0.9 * (TW / 12) / magL95, 2, 0.1 * magL95))
        tiles.append(signed_overlay(base, cv2.resize(bands["slow"][k], (TW, TH), interpolation=cv2.INTER_LINEAR)))
        tiles.append(signed_overlay(base, cv2.resize(bands["fast"][k], (TW, TH), interpolation=cv2.INTER_LINEAR)))
        tiles.append(signed_overlay(base, cv2.resize(rec[k], (TW, TH), interpolation=cv2.INTER_LINEAR)) if dm else base)
        x = int(round((k + 1) / W * (TW - 1)))
        stack[:, prev_x:x + 1] = src[:, col_x][:, None, :]
        prev_x = x + 1
        ts = stack.copy()
        cv2.line(ts, (min(x, TW - 1), 0), (min(x, TW - 1), TH - 1), (80, 220, 255), 1, cv2.LINE_AA)
        tiles.append(ts)
        canvas = np.full((Hd, Wd, 3), 18, np.float32)
        for n, tl in enumerate(tiles):
            r, c = divmod(n, COLS)
            y0, x0 = r * (TH + GAP), c * (TW + GAP)
            canvas[y0:y0 + TH, x0:x0 + TW] = put_label(np.clip(tl, 0, 255), labs[n])
        frame = canvas.clip(0, 255).astype(np.uint8)
        proc.stdin.write(frame.tobytes())
        if k == int(W * 0.6):
            poster = frame
    proc.stdin.close()
    proc.wait()
    cv2.imwrite(str(Path(out).with_suffix(".jpg")), poster, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return dict(fps=fps, frames=W, dmd_hz=(fk if dm else None), size_mb=Path(out).stat().st_size / 1e6)


def main():
    out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
    args = sys.argv[2:]
    for video, label in zip(args[::2], args[1::2]):
        slug = "".join(ch if ch.isalnum() else "_" for ch in label.lower()).strip("_")
        info = render(video, label, out_dir / f"{slug}.mp4")
        print(slug, info, flush=True)


if __name__ == "__main__":
    main()
