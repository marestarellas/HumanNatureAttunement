"""Build the visual experiment (generated stimuli only) in a short and a long version.

    python build_visual.py <out folder> [--participant pilot01] [--workers 4] [--only render,protocols]

Design
  Every trial lasts 41 s and carries one frequency tag f (7.5, 10, 12 or 17.5 Hz, a cosine from trial onset)
  and one 1/f series with exponent x (1 or 3), notched around the tags and their second harmonics. Texture and
  scene series stop at 3.5 Hz, the disk series at 60 Hz.
  disk      controlled anchor: a disk whose brightness carries the tag (25 %) and the 1/f series (30 %)
  texture   controlled, non-natural: a drifting grey 1/f-noise texture
  scene     naturalistic, generated: six rendered scenes picked by eye (two water, sea, fire, two tree views);
            sea and the tree seen from below carry the motion tag only, since an image pulse flashes their sky
  Texture and scene trials carry the tag either in the image or in the motion, and the 1/f series in the other:
    image tag   the scene's own tag method (shimmer, glints, light or a 6 % brightness pulse), speed 1/f (80 %)
    motion tag  playback speed oscillates by 80 % around 1, brightness 1/f (30 %)
  Long version (48 trials): disk 4 f x 2 x, texture 2 tag kinds x 4 f x 2 x, scenes 6 x 2 tag kinds x 2 x with
  f rotated so that each scene meets all four frequencies. Short version (16 trials): a subset of the same clips.
Both versions open with 60 s of rest with eyes closed and 60 s with eyes open.
"""
import argparse, itertools, json, os, subprocess, sys
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

MEDIA = Path(__file__).resolve().parents[1] / "sources" / "media"   # source renders, kept out of git
SRC = MEDIA / "src42"            # 42 s, 60 fps, 640x360 renders, two seeds per scene
TREE = MEDIA / "tb84.mp4"            # Blender tree seen from below, 84 s at 30 fps (two 42 s halves)

R = 120.0                                     # display refresh
W, H = 640, 360
TRIAL_S = 41.0
PHASE = np.pi / 2                             # tags are cosines from trial onset
FREQS = (7.5, 10.0, 12.0, 17.5)
XS = (1, 3)
NOTCH = (4.0, 7.5, 9.25, 10.0, 12.0, 17.5, 40.0)
SIZE = [960, 540]
D_SPEED_TAG, D_SPEED_SLOPE, D_BRIGHT_SLOPE = 0.8, 0.8, 0.30
D_IMAGE = dict(shimmer=0.7, glints=0.8, light=0.35, pulse=0.06)
D_DISK_TAG, D_DISK_SLOPE = 0.25, 0.30
FMAX_DRIFT = 3.5                              # texture and scene drifts stop at 3.5 Hz: at x = 1 a broadband drift
                                              # flickers bright skies (about 4 % rms at 4-30 Hz); the disk keeps 60 Hz

# scene key: (label, source files for seeds 0 and 1 as (path, start_s), content fps, image tag method)
SCENES = {
    "granite": ("Water, granite ripples", [(SRC / "water__granite_ripples_s0.mp4", 0), (SRC / "water__granite_ripples_s1.mp4", 0)], 60, "shimmer"),
    "slate": ("Water, slate film", [(SRC / "water__slate_film_s0.mp4", 0), (SRC / "water__slate_film_s1.mp4", 0)], 60, "glints"),
    "sea": ("Sea, light swell", [(SRC / "sea__light_swell_s0.mp4", 0), (SRC / "sea__light_swell_s1.mp4", 0)], 60, None),
    "woodfire": ("Woodfire", [(SRC / "fire__woodfire_s0.mp4", 0), (SRC / "fire__woodfire_s1.mp4", 0)], 60, "pulse"),
    "tree_below": ("Tree seen from below", [(TREE, 0), (TREE, 42)], 30, None),
    "leaf": ("Leaf close-up", [(SRC / "trees__leaf_closeup_s0.mp4", 0), (SRC / "trees__leaf_closeup_s1.mp4", 0)], 60, "light"),
}
RATE_V = [dict(key="naturalness", question="How natural did the scene look?", low="Artificial", high="Fully natural"),
          dict(key="absorption", question="How absorbed were you in the scene?", low="Not at all", high="Completely"),
          dict(key="pleasantness", question="How pleasant was it to watch?", low="Unpleasant", high="Very pleasant"),
          dict(key="calm", question="How did you feel while watching?", low="Very calm", high="Very activated"),
          dict(key="mind_wandering", question="Where was your mind while watching?", low="On the scene", high="Elsewhere")]


# --------------------------------------------------------------------------- drives
def slope_series(n, fs, x, seed, fmax=60.0):
    """1/f^x noise between 0.05 Hz and fmax, notched at the tag set and second harmonics, zero mean, in [-1, 1]
    (std about 1/3)."""
    f = np.fft.rfftfreq(n, 1 / fs)
    rng = np.random.default_rng(seed)
    spec = rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))
    g = np.zeros_like(f); ok = (f >= 0.05) & (f <= fmax); g[ok] = f[ok] ** (-x / 2)
    for t in NOTCH:
        for h in (1, 2):
            g[np.abs(f - h * t) <= 0.5] = 0
    s = np.fft.irfft(spec * g, n)
    s = np.clip(s / (3 * s.std()), -1, 1)
    s = s - s.mean()
    return s / max(1.0, np.abs(s).max())


def tag(n, fs, f):
    return np.cos(2 * np.pi * f * np.arange(n) / fs)


# --------------------------------------------------------------------------- image tag methods
def lum(x):
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def smoothstep(x, a, b):
    t = np.clip((x - a) / max(b - a, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


class Tagger:
    """Carries s(t) inside the image: light (brightest regions), glints (small bright specks), shimmer (fine detail
    sharpens and softens at constant mean) or pulse (whole frame). Masks come from the frame and are low-passed
    over frames so they do not flicker on their own."""

    def __init__(self, frames, method):
        import cv2
        self.cv2, self.method, self.d = cv2, method, D_IMAGE[method]
        sample = frames[:: max(1, len(frames) // 40)].astype(np.float32) / 255
        L = lum(sample)
        self.lo, self.hi = np.percentile(L, 75), np.percentile(L, 98)
        hp = L - np.stack([cv2.GaussianBlur(l, (0, 0), 3) for l in L])
        self.g_lo, self.g_hi = np.percentile(hp, 97), np.percentile(hp, 99.7)
        self.mask_prev = None

    def __call__(self, x, s):
        cv2, d = self.cv2, self.d
        if self.method == "light":
            m = cv2.GaussianBlur(smoothstep(lum(x), self.lo, self.hi), (0, 0), 2)
            self.mask_prev = m if self.mask_prev is None else 0.85 * self.mask_prev + 0.15 * m
            return x * (1 + d * s * self.mask_prev)[..., None]
        if self.method == "glints":
            L = lum(x)
            m = smoothstep(L - cv2.GaussianBlur(L, (0, 0), 3), self.g_lo, self.g_hi)
            return x + (d * s * m)[..., None] * np.maximum(x, 0.25)
        if self.method == "shimmer":
            low = cv2.GaussianBlur(x, (0, 0), 1.6)
            return low + (1 + d * s) * (x - low)
        if self.method == "pulse":
            return x * (1 + d * s)
        raise ValueError(self.method)


# --------------------------------------------------------------------------- texture
def texture_tile(seed, n=1024):
    """Periodic grey noise with a 1/f amplitude spectrum, mean 0.33 and SD 0.12 (close to the scenes)."""
    rng = np.random.default_rng(seed)
    ky, kx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    kr = np.sqrt(kx ** 2 + ky ** 2); kr[0, 0] = 1
    amp = 1 / kr; amp[0, 0] = 0; amp[kr > 0.25] = 0
    t = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((n, n)))))
    return np.clip(0.33 + 0.12 * (t - t.mean()) / t.std(), 0, 1).astype(np.float32)


TEX_SPEED = 45.0                              # px/s at speed 1
TEX_DIR = np.deg2rad(30.0)


# --------------------------------------------------------------------------- render one trial clip
def render_job(a):
    import cv2
    out = Path(a["out"])
    if out.exists():
        return str(out)
    N = int(TRIAL_S * R)
    m_tag, m_slope = tag(N, R, a["f"]), slope_series(N, R, a["x"], a["seed"], fmax=FMAX_DRIFT)
    if a["tag_kind"] == "motion":
        speed, gain, s_img = 1 + D_SPEED_TAG * m_tag, 1 + D_BRIGHT_SLOPE * m_slope, None
    else:
        speed, gain, s_img = 1 + D_SPEED_SLOPE * m_slope, np.ones(N), m_tag
    t_src = np.concatenate([[0.0], np.cumsum(speed[:-1] / R)])          # source time in seconds
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(R), "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset", "fast", "-g", "1",
                            "-pix_fmt", "yuv420p", "-f", "mp4", str(out.with_suffix(".part.mp4"))], stdin=subprocess.PIPE)
    meanL = np.zeros(N)
    if a["kind"] == "texture":
        tile = texture_tile(a["src_seed"] + 7)
        n = tile.shape[0]
        big = np.tile(tile, (2, 2))
        GX, GY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        tg = Tagger(np.repeat((tile[:H, :W, None] * 255).astype(np.uint8)[None], 2, 0).repeat(3, -1), "pulse")
        for k in range(N):
            ox = (TEX_SPEED * t_src[k] * np.cos(TEX_DIR)) % n; oy = (TEX_SPEED * t_src[k] * np.sin(TEX_DIR)) % n
            g = cv2.remap(big, GX + np.float32(ox), GY + np.float32(oy), cv2.INTER_LINEAR)
            img = np.repeat(g[..., None], 3, -1)
            if s_img is not None:
                img = tg(img, s_img[k])
            img = np.clip(img * gain[k], 0, 1)
            meanL[k] = lum(img).mean()
            enc.stdin.write((img * 255 + 0.5).astype(np.uint8).tobytes())
    else:
        path, start, cf, method = a["src"], a["start"], a["cf"], a["method"]
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-t", "42", "-vf", f"scale={W}:{H}:flags=area",
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
        pos = t_src * cf
        assert pos[-1] + 2 < len(frames), (out.name, pos[-1], len(frames))
        tg = Tagger(frames, method) if s_img is not None else None
        GX, GY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flows = {}

        def flow(j):
            if j not in flows:
                a_ = cv2.resize(cv2.cvtColor(frames[j], cv2.COLOR_RGB2GRAY), (W // 2, H // 2))
                b_ = cv2.resize(cv2.cvtColor(frames[j + 1], cv2.COLOR_RGB2GRAY), (W // 2, H // 2))
                flows[j] = cv2.resize(dis.calc(a_, b_, None), (W, H)) * 2
                for k_ in [k_ for k_ in flows if k_ < j - 2]:
                    del flows[k_]
            return flows[j]

        def warp(img, dx, dy):
            return cv2.remap(img, GX + dx.astype(np.float32), GY + dy.astype(np.float32), cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)

        for k in range(N):
            pk = pos[k]; j = int(pk); fr = pk - j
            x0 = frames[j].astype(np.float32) / 255
            if fr > 1e-3:
                fl = flow(j); x1 = frames[j + 1].astype(np.float32) / 255
                img = (1 - fr) * warp(x0, -fr * fl[..., 0], -fr * fl[..., 1]) + fr * warp(x1, (1 - fr) * fl[..., 0], (1 - fr) * fl[..., 1])
            else:
                img = x0
            if tg is not None:
                img = tg(img, s_img[k])
            img = np.clip(img * gain[k], 0, 1)
            meanL[k] = lum(img).mean()
            enc.stdin.write((img * 255 + 0.5).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
    out.with_suffix(".part.mp4").replace(out)
    np.savez_compressed(out.with_suffix(".drive.npz"), tag=m_tag, slope=m_slope, speed=speed, gain=gain, luminance=meanL)
    return str(out)


# --------------------------------------------------------------------------- design
CELLS = [("image", 1), ("image", 3), ("motion", 1), ("motion", 3)]
OFFSET = (0, 1, 2, 3, 3, 2)                   # per-scene rotation of FREQS over CELLS; chosen so the short subset can
                                              # hold every cell and every frequency twice


def design():
    """All trials of the long version, as dicts. Scene frequencies follow a Latin rotation over the four cells."""
    trials = []
    for i, (f, x) in enumerate(itertools.product(FREQS, XS)):
        trials.append(dict(id=f"disk_{f:g}Hz_x{x}", kind="disk", tag_kind="light", f=f, x=x, seed=100 + i))
    for i, ((tk, x), f) in enumerate(itertools.product(CELLS, FREQS)):
        trials.append(dict(id=f"texture_{tk}Tag_{f:g}Hz_x{x}", kind="texture", tag_kind=tk, f=f, x=x, seed=200 + i,
                           src_seed=i % 2, method="pulse" if tk == "image" else None))
    for si, key in enumerate(SCENES):
        label, srcs, cf, method = SCENES[key]
        for c, (tk, x) in enumerate(CELLS):
            f = FREQS[(OFFSET[si] + c) % 4]; sd = (si + c) % 2
            if method is None:                # a pulse over the bright sky reads as flashing: motion tag only
                tk = "motion"
            trials.append(dict(id=f"{key}_{tk}Tag_{f:g}Hz_x{x}", kind="scene", scene=key, tag_kind=tk, f=f, x=x,
                               seed=300 + 10 * si + c, src_seed=sd, src=str(srcs[sd][0]), start=srcs[sd][1], cf=cf,
                               method=method if tk == "image" else None))
    return trials


SHORT_DISK = {(7.5, 1), (10.0, 3), (12.0, 3), (17.5, 1)}
SHORT_TEXTURE = {("image", 10.0, 1), ("image", 17.5, 3), ("motion", 12.0, 1), ("motion", 7.5, 3)}
SHORT_TWICE = ("woodfire", "leaf")             # strongest scenes in the first natural-scene recording


def short_scenes(trials):
    """Eight scene trials: every scene once and two scenes twice (once per tag kind), each cell (tag kind x x) twice,
    each f twice."""
    sc = [t for t in trials if t["kind"] == "scene"]
    best = None
    for combo in itertools.combinations(range(len(sc)), 8):
        ts = [sc[i] for i in combo]
        n_sc = {k: sum(t["scene"] == k for t in ts) for k in SCENES}
        if any(n_sc[k] != (2 if k in SHORT_TWICE else 1) for k in SCENES):
            continue
        if any({t["tag_kind"] for t in ts if t["scene"] == k} != {"image", "motion"} for k in SHORT_TWICE):
            continue
        if any(sum((t["tag_kind"], t["x"]) == c for t in ts) != 2 for c in CELLS):
            continue
        if any(sum(t["f"] == f for t in ts) != 2 for f in FREQS):
            continue
        best = ts
        break
    assert best is not None
    return best


def block(t, rate):
    b = dict(label=t["id"], part=t["kind"], duration_s=TRIAL_S, repeats=1, prompt=False,
             tags=dict(freqs_hz=[t["f"]], phases_rad=[PHASE]),
             cond={k: t[k] for k in ("kind", "tag_kind", "f", "x", "seed", "scene", "method", "src_seed") if k in t})
    if t["kind"] == "disk":
        b["paradigm"] = dict(kind="series", file=f"stimuli/{t['id']}.npy", hold=1, radius_frac=0.4)
        b["cond"].update(depth_tag=D_DISK_TAG, depth_slope=D_DISK_SLOPE, slope_prop="brightness")
    else:
        b["paradigm"] = dict(kind="clip", file=f"stimuli/{t['id']}.mp4", start=0, hold=1)
        if t["tag_kind"] == "motion":
            b["cond"].update(depth_tag=D_SPEED_TAG, slope_prop="brightness", depth_slope=D_BRIGHT_SLOPE)
        else:
            b["cond"].update(depth_tag=D_IMAGE[t["method"]], slope_prop="speed", depth_slope=D_SPEED_SLOPE)
    if rate:
        b["rate"] = RATE_V
    return b


TEXT = dict(disk="A disk will change in brightness for about forty seconds.\n\nKeep your eyes on the red cross.",
            texture="A grey pattern will drift for about forty seconds.\n\nKeep your eyes on the red cross.",
            scene="A nature scene will play for about forty seconds.\n\nKeep your eyes on the red cross.")


def order(trials, n_runs, rng):
    """Split into runs with the same mix of kinds, shuffled within each run, no kind three times in a row."""
    by = {k: [t for t in trials if t["kind"] == k] for k in ("disk", "texture", "scene")}
    for v in by.values():
        rng.shuffle(v)
    runs = [[] for _ in range(n_runs)]
    for v in by.values():
        for i, t in enumerate(v):
            runs[i % n_runs].append(t)
    out = []
    for run in runs:
        for _ in range(1000):
            rng.shuffle(run)
            if all(len({run[i]["kind"], run[i + 1]["kind"], run[i + 2]["kind"]}) > 1 for i in range(len(run) - 2)):
                break
        out.append(run)
    return out


def protocol(name, runs, participant, minutes, rate_texture_every=1):
    blocks = [dict(label="rest_closed", part="rest", duration_s=60.0, repeats=1, end_audio="stimuli/beep.wav",
                   text="Rest with your eyes closed for one minute.\n\nA tone will tell you when to open them."),
              dict(label="rest_open", part="rest", duration_s=60.0, repeats=1,
                   text="Rest with your eyes open on the red cross for one minute.")]
    seen, n_tex = set(), 0
    for r, run in enumerate(runs):
        for i, t in enumerate(run):
            rate = t["kind"] == "scene"
            if t["kind"] == "texture":
                rate = n_tex % rate_texture_every == 0; n_tex += 1
            b = block(t, rate)
            if t["kind"] not in seen:
                b["text"] = TEXT[t["kind"]] + ("\n\nAfter it, answer five short questions with the mouse." if rate else "")
                seen.add(t["kind"])
            elif i == 0:
                b["text"] = f"Part {r + 1} of {len(runs)}.\n\nTake a short break, then press space to go on."
            blocks.append(b)
    return dict(name=name, participant=participant, refresh_hz=R, size=SIZE, iti_s=2.5, shuffle=False, blocks=blocks,
                intro=f"Vision, about {minutes} minutes.\n\nKeep your eyes on the red cross throughout.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--participant", default="pilot01")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default="render,protocols")
    a = ap.parse_args()
    out = Path(a.out); st = out / "stimuli"; st.mkdir(parents=True, exist_ok=True)
    trials = design()
    short_ids = ({t["id"] for t in trials if t["kind"] == "disk" and (t["f"], t["x"]) in SHORT_DISK}
                 | {t["id"] for t in trials if t["kind"] == "texture" and (t["tag_kind"], t["f"], t["x"]) in SHORT_TEXTURE}
                 | {t["id"] for t in short_scenes(trials)})
    N = int(TRIAL_S * R)
    if "render" in a.only:
        from scipy.io import wavfile
        wavfile.write(st / "beep.wav", 48000, (0.2 * np.sin(2 * np.pi * 880 * np.arange(14400) / 48000)).astype(np.float32))
        for t in trials:
            if t["kind"] == "disk":
                L = 0.6 * (1 + D_DISK_TAG * tag(N, R, t["f"]) + D_DISK_SLOPE * slope_series(N, R, t["x"], t["seed"]))
                np.save(st / f"{t['id']}.npy", np.clip(L, 0, 1).astype(np.float32))
        jobs = [dict(t, out=str(st / f"{t['id']}.mp4")) for t in trials if t["kind"] != "disk"]
        missing = sorted({j["src"] for j in jobs if "src" in j and not Path(j["src"]).exists()})
        if missing:
            print("sources not ready, their trials are skipped this run:", missing)
            jobs = [j for j in jobs if j.get("src") not in missing]
        jobs.sort(key=lambda j: j["id"] not in short_ids)            # short-version clips first
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for o in ex.map(render_job, jobs):
                print(o, flush=True)
    if "protocols" in a.only:
        rng = np.random.default_rng(2027)
        long_runs = order(trials, 4, rng)
        short_runs = order([t for t in trials if t["id"] in short_ids], 1, rng)
        json.dump(protocol("visual_long", long_runs, a.participant, 45, rate_texture_every=2),
                  open(out / f"sub-{a.participant}_visual_long.json", "w"), indent=1)
        json.dump(protocol("visual_short", short_runs, a.participant, 15),
                  open(out / f"sub-{a.participant}_visual_short.json", "w"), indent=1)
        json.dump(dict(trials=trials, short=sorted(short_ids)), open(out / "design.json", "w"), indent=1, default=str)
        for nm, runs in (("long", long_runs), ("short", short_runs)):
            n = sum(len(r) for r in runs)
            print(nm, n, "trials,", f"{n * TRIAL_S / 60:.1f} min of stimulus")


if __name__ == "__main__":
    main()
