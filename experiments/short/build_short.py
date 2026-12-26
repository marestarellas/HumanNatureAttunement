"""Build the short experiment series (E0, E1, E2, E3a) for the tagging runner.

    python build_short.py <out folder> [--only e1scenes,...] [--workers 4]

Writes <out>/stimuli/... and one protocol per experiment, sub-<participant>_E0.json ... _E3a.json.
E3b is the 1/f task in its rehearsal design (make_onef.py --design rehearsal).

E0   rest eyes closed and open (60 s each), disk flicker at 7.5, 10, 12, 17.5 Hz (20 s each), 40 Hz AM tone (60 s)
E1   4 disk trials (brightness tag and brightness 1/f), 6 water-scene trials at 12 Hz with the tag on brightness
     (6 %) or playback speed and the 1/f series on another of brightness, speed or spatial slope, 2 filmed clips (fire, sea, 60 s)
E2   2 AM-noise trials at 40 Hz (loudness tag, loudness 1/f), 4 surf trials at 40 Hz with loudness and position
     swapping the tag and the 1/f series, one unmodified surf excerpt (180 s)
E3a  rendered fire with a 6 % 12 Hz brightness tag and a fire sound modulated by 15 % at 12 Hz (same) or 9.25 Hz (unrelated),
     attending the picture or the sound in blocks, with 3 brief targets per stream per trial, plus one
     picture-only and one sound-only trial
Every 1/f series is notched at +-0.5 Hz around 4, 7.5, 9.25, 10, 12, 17.5 and 40 Hz and their second harmonics,
has zero mean and spans [-1, 1].
"""
import argparse, json, os, subprocess, sys
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

MEDIA = Path(__file__).resolve().parents[1] / "sources" / "media"   # source renders and footage, kept out of git
SRC42 = MEDIA / "src42"
FOOTAGE = MEDIA / "footage"   # originals, CC or public domain
SURF = {"s03": (Path(__file__).resolve().parents[2].as_posix() + "/data/sub-03/audio/TASCAM_1105S12.wav"),
        "s05": (Path(__file__).resolve().parents[2].as_posix() + "/data/sub-05/audio/TASCAM_1107S12.wav"),
        "s07": (Path(__file__).resolve().parents[2].as_posix() + "/data/sub-07/audio/TASCAM_1109S12.wav")}

R, CF = 120.0, 60.0                     # display refresh, content frame rate of the rendered scenes
W, H = 640, 360
FS = 48000
TRIAL_S = 41.0
PHASE = np.pi / 2                       # tags are cosines from trial onset
NOTCH = (4.0, 7.5, 9.25, 10.0, 12.0, 17.5, 40.0)
LEVEL_RMS = 0.05                        # every sound at the same RMS (about -26 dBFS)
SIZE = [960, 540]
RATE_V = [dict(key="naturalness", question="How natural did the scene look?", low="Artificial", high="Fully natural"),
          dict(key="absorption", question="How absorbed were you in the scene?", low="Not at all", high="Completely"),
          dict(key="pleasantness", question="How pleasant was it to watch?", low="Unpleasant", high="Very pleasant"),
          dict(key="calm", question="How did you feel while watching?", low="Very calm", high="Very activated"),
          dict(key="mind_wandering", question="Where was your mind while watching?", low="On the scene", high="Elsewhere")]
RATE_A = [dict(key="naturalness", question="How natural did the sound seem?", low="Artificial", high="Fully natural"),
          dict(key="absorption", question="How absorbed were you in the sound?", low="Not at all", high="Completely"),
          dict(key="pleasantness", question="How pleasant was it to hear?", low="Unpleasant", high="Very pleasant"),
          dict(key="calm", question="How did you feel while listening?", low="Very calm", high="Very activated"),
          dict(key="mind_wandering", question="Where was your mind while listening?", low="On the sound", high="Elsewhere")]
# visual depths (tag, 1/f) from the property tests
DV = {"brightness": (0.06, 0.30), "speed": (0.8, 0.8), "sslope": (None, 0.5)}   # tuned by eye: brightness tag 6 %, spatial slope carries no tag
# sound depths
DA = {"loudness": (0.5, 0.5), "position": (0.8, 0.8)}
DA_SURF = {"loudness": (0.5, 0.9), "position": (0.8, 0.8)}   # surf varies in loudness on its own, so its 1/f loudness runs deeper


# --------------------------------------------------------------------------- series
def slope_series(n, fs, x, seed):
    """1/f^x noise, notched at the tag set and second harmonics, zero mean, in [-1, 1] (std about 1/3)."""
    f = np.fft.rfftfreq(n, 1 / fs)
    rng = np.random.default_rng(seed)
    spec = rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))
    g = np.zeros_like(f); ok = (f >= 0.05) & (f <= 60.0); g[ok] = f[ok] ** (-x / 2)
    for t in NOTCH:
        for h in (1, 2):
            g[np.abs(f - h * t) <= 0.5] = 0
    s = np.fft.irfft(spec * g, n)
    s = np.clip(s / (3 * s.std()), -1, 1)
    s = s - s.mean()
    return s / max(1.0, np.abs(s).max())


def tag(n, fs, f):
    return np.cos(2 * np.pi * f * np.arange(n) / fs)


# --------------------------------------------------------------------------- E1 scenes
def scene_job(a):
    import cv2
    name, src, tag_prop, slope_prop, x, seed, f, out = a
    out = Path(out)
    if out.exists():
        return str(out)
    N = int(TRIAL_S * R)
    m_tag = tag(N, R, f)
    m_slope = slope_series(N, R, x, seed)
    drive = {tag_prop: DV[tag_prop][0] * m_tag, slope_prop: DV[slope_prop][1] * m_slope}
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-"],
                         capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    if "speed" in drive:
        speed = np.clip(1 + drive["speed"], 0.05, None)
        pos = np.concatenate([[0.0], np.cumsum(speed[:-1] / R)]) * CF
    else:
        pos = np.arange(N) / R * CF
    assert pos[-1] + 2 < len(frames), (name, pos[-1], len(frames))
    GX, GY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    KY, KX = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
    KR = np.sqrt(KX ** 2 + KY ** 2); KR[0, 0] = 1.0

    def warp(img, dx, dy):
        return cv2.remap(img, (GX + dx).astype(np.float32), (GY + dy).astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)

    def lum(img):
        return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]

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

    tmp = out.with_suffix(".part.mp4")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(R), "-i", "-", "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-g", "1",
                          "-pix_fmt", "yuv420p", "-f", "mp4", str(tmp)], stdin=subprocess.PIPE)
    meas = np.zeros((N, 3))                       # luminance, spatial slope gain, speed
    for k in range(N):
        pk = pos[k]; j = int(pk); fr = pk - j
        x0 = frames[j].astype(np.float32) / 255
        if "speed" in drive and fr > 1e-3:
            fl = flow(j)
            x1 = frames[j + 1].astype(np.float32) / 255
            img = (1 - fr) * warp(x0, -fr * fl[..., 0], -fr * fl[..., 1]) + fr * warp(x1, (1 - fr) * fl[..., 0], (1 - fr) * fl[..., 1])
        else:
            img = x0
        if "sslope" in drive:
            v = drive["sslope"][k]
            L0 = lum(img); mu0, sd0 = L0.mean(), L0.std()
            gain = (KR / 0.05) ** (-v); gain[0, 0] = 1.0
            y = np.stack([np.real(np.fft.ifft2(np.fft.fft2(img[..., c]) * gain)) for c in range(3)], -1)
            L1 = lum(y)
            img = (y - L1.mean()) * (sd0 / max(L1.std(), 1e-6)) + mu0
        if "brightness" in drive:
            img = img * (1 + drive["brightness"][k])
        img = np.clip(img, 0, 1)
        meas[k] = (lum(img).mean(), drive.get("sslope", np.zeros(N))[k], drive.get("speed", np.zeros(N))[k])
        p.stdin.write((img * 255 + 0.5).astype(np.uint8).tobytes())
    p.stdin.close(); p.wait()
    tmp.replace(out)
    np.savez_compressed(out.with_suffix(".drive.npz"), tag=m_tag, slope=m_slope, luminance=meas[:, 0], pos=pos)
    return str(out)


def e1_design():
    """Six scene trials: brightness and wave speed each carry the 12 Hz tag in three trials, and brightness, speed
    and spatial slope each carry the 1/f series once at x = 1 and once at x = 3."""
    pairs = [("brightness", "speed", 1), ("brightness", "sslope", 3), ("speed", "brightness", 3),
             ("speed", "sslope", 1), ("speed", "brightness", 1), ("brightness", "speed", 3)]
    return pairs


# --------------------------------------------------------------------------- sounds
def norm(y):
    return (y * LEVEL_RMS / np.sqrt(np.mean(y ** 2))).astype(np.float32)


def ramp(y, ms=20.0):
    n = int(FS * ms / 1000); w = np.ones(len(y)); w[:n] = np.sin(0.5 * np.pi * np.arange(n) / n) ** 2; w[-n:] = w[:n][::-1]
    return y * (w if y.ndim == 1 else w[:, None])


def write_wav(path, y):
    from scipy.io import wavfile
    y = ramp(y)
    peak = np.abs(y).max()
    if peak > 0.99:
        y = y * 0.99 / peak
    wavfile.write(path, FS, y.astype(np.float32))


def pink(n, seed):
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, 1 / FS); g = np.zeros_like(f); ok = f >= 100; g[ok] = f[ok] ** -0.5; g[f > 16000] = 0
    return np.fft.irfft((rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * g, n)


def surf_excerpt(key, start_s, dur_s):
    """Mono excerpt at 48 kHz, read and resampled by ffmpeg (the recordings are 24-bit, 44.1 kHz)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start_s), "-t", str(dur_s + 0.1), "-i", SURF[key], "-ac", "1",
                          "-ar", str(FS), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)[: int(dur_s * FS)]


def stereo(mono, pan=None):
    if pan is None:
        return np.stack([mono, mono], 1) / np.sqrt(2)
    th = (0.5 + 0.5 * pan) * np.pi / 2
    return np.stack([mono * np.cos(th), mono * np.sin(th)], 1)


# --------------------------------------------------------------------------- build
def build(out, participant="pilot01", workers=4, only=None):
    out = Path(out); st = out / "stimuli"; st.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    want = lambda k: only is None or k in only
    common = dict(participant=participant, refresh_hz=R, size=SIZE, iti_s=2.5, shuffle=False)
    N = int(TRIAL_S * R); NA = int(TRIAL_S * FS)
    protos = {}

    # ---------------- E0
    from HNA.experiment.ladder import _disk
    from HNA.generation.battery import am_tone
    (st / "e0").mkdir(exist_ok=True)
    beep = 0.2 * np.sin(2 * np.pi * 880 * np.arange(int(0.3 * FS)) / FS)
    write_wav(st / "e0" / "beep.wav", beep)
    write_wav(st / "e0" / "assr40.wav", norm(am_tone(60.0, [40.0], carrier_hz=1000.0, depth=1.0)))
    blocks = [dict(label="e0_rest_closed", part="rest", duration_s=60.0, repeats=1, end_audio="stimuli/e0/beep.wav",
                   text="Rest with your eyes closed for one minute.\n\nA tone will tell you when to open them."),
              dict(label="e0_rest_open", part="rest", duration_s=60.0, repeats=1,
                   text="Rest with your eyes open on the red cross for one minute.")]
    for i, f in enumerate((7.5, 12.0, 10.0, 17.5)):
        b = dict(label=f"e0_disk_{f:g}Hz", part="disk_flicker", duration_s=20.0, repeats=1, prompt=False,
                 paradigm=_disk(f, R, SIZE), cond=dict(freq_hz=f))
        if i == 0:
            b["text"] = "A flickering disk will appear four times for twenty seconds.\n\nKeep your eyes on the red cross."
        blocks.append(b)
    blocks.append(dict(label="e0_assr40", part="assr", duration_s=60.0, repeats=1, audio="stimuli/e0/assr40.wav",
                       tags=dict(freqs_hz=[], audio_hz=[40.0]), cond=dict(audio_hz=40.0),
                       text="Listen to a buzzing tone for one minute.\n\nKeep your eyes on the red cross."))
    protos["E0"] = dict(common, name="short_E0", blocks=blocks,
                        intro="Short calibration, about five minutes.\n\nWear the headphones.")

    # ---------------- E1
    (st / "e1").mkdir(exist_ok=True)
    blocks = []
    for i, (f, x) in enumerate(((7.5, 1), (12.0, 3), (10.0, 3), (17.5, 1))):
        L = 0.6 * (1 + 0.25 * tag(N, R, f) + 0.30 * slope_series(N, R, x, seed=100 + i))
        fn = f"stimuli/e1/disk_{f:g}Hz_x{x}.npy"
        np.save(out / fn, np.clip(L, 0, 1).astype(np.float32))
        b = dict(label=f"e1_disk_{f:g}Hz_x{x}", part="disk", duration_s=TRIAL_S, repeats=1, prompt=False,
                 paradigm=dict(kind="series", file=fn, hold=1, radius_frac=0.4),
                 tags=dict(freqs_hz=[f], phases_rad=[PHASE]),
                 cond=dict(tag_prop="brightness", slope_prop="brightness", freq_hz=f, x=x, seed=100 + i))
        if i == 0:
            b["text"] = "A disk will change in brightness for about forty seconds, four times.\n\nKeep your eyes on the red cross."
        blocks.append(b)
    jobs, scene_blocks = [], []
    for i, (tp, sp, x) in enumerate(e1_design()):
        src = SRC42 / f"water__granite_ripples_s{i % 2}.mp4"
        fn = f"stimuli/e1/water_{tp}Tag_{sp}Slope_x{x}.mp4"
        jobs.append((fn, src, tp, sp, x, 200 + i, 12.0, str(out / fn)))
        scene_blocks.append(dict(label=f"e1_{tp}Tag_{sp}Slope_x{x}", part="scene", duration_s=TRIAL_S, repeats=1,
                                 prompt=False, rate=RATE_V, paradigm=dict(kind="clip", file=fn, start=0, hold=1),
                                 tags=dict(freqs_hz=[12.0], phases_rad=[PHASE]),
                                 cond=dict(tag_prop=tp, slope_prop=sp, freq_hz=12.0, x=x, seed=200 + i,
                                           scene="granite_ripples", source_seed=i % 2,
                                           depth_tag=DV[tp][0], depth_slope=DV[sp][1])))
    if want("e1scenes"):
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for o in ex.map(scene_job, jobs):
                print(o, flush=True)
    order = rng.permutation(len(scene_blocks))
    scene_blocks = [scene_blocks[i] for i in order]
    scene_blocks[0]["text"] = "Natural scenes will play for about forty seconds at a time.\n\nKeep your eyes on the red cross. After each one, answer five short questions with the mouse."
    films = []
    for slug, start in (("fire_flames_natureclip", 30.0), ("sea_foamy_whitaker", 20.0)):
        fn = f"stimuli/e1/film_{slug}.mp4"
        if want("films") and not (out / fn).exists():
            src = FOOTAGE / slug / f"{slug}.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(src), "-t", "61", "-an",
                            "-vf", "scale=960:540:flags=area,setpts=PTS*1000/1001", "-r", "30", "-c:v", "libx264", "-crf", "14", "-preset", "fast",
                            "-g", "1", "-pix_fmt", "yuv420p", str(out / fn)], check=True)
        films.append(dict(label=f"e1_film_{slug}", part="film", duration_s=60.0, repeats=1, prompt=False, rate=RATE_V,
                          paradigm=dict(kind="clip", file=fn, start=0, hold=4), cond=dict(source=slug, start_s=start)))
    blocks += scene_blocks[:3] + [films[0]] + scene_blocks[3:] + [films[1]]
    protos["E1"] = dict(common, name="short_E1", blocks=blocks,
                        intro="Vision, about fourteen minutes.\n\nKeep your eyes on the red cross throughout.")

    # ---------------- E2
    (st / "e2").mkdir(exist_ok=True)
    blocks = []
    for i, x in enumerate((1, 3)):
        g = np.clip(1 + DA["loudness"][0] * tag(NA, FS, 40.0) + DA["loudness"][1] * slope_series(NA, FS, x, 300 + i), 0, None)
        fn = f"stimuli/e2/noise_40Hz_x{x}.wav"
        if want("sounds"):
            write_wav(out / fn, stereo(norm(pink(NA, 310 + i)) * g))
        b = dict(label=f"e2_noise_40Hz_x{x}", part="am_noise", duration_s=TRIAL_S, repeats=1, prompt=False, audio=fn,
                 tags=dict(freqs_hz=[], audio_hz=[40.0]),
                 cond=dict(tag_prop="loudness", slope_prop="loudness", audio_hz=40.0, x=x, seed=300 + i))
        if i == 0:
            b["text"] = "Sounds will play for about forty seconds at a time.\n\nKeep your eyes on the red cross and listen."
        blocks.append(b)
    surf_trials = [("loudness", "position", 1, "s03", 600.0), ("position", "loudness", 3, "s05", 700.0),
                   ("loudness", "position", 3, "s07", 800.0), ("position", "loudness", 1, "s03", 1300.0)]
    sb = []
    for i, (tp, sp, x, key, start) in enumerate(surf_trials):
        fn = f"stimuli/e2/surf_{tp}Tag_{sp}Slope_x{x}.wav"
        if want("sounds"):
            y = norm(surf_excerpt(key, start, TRIAL_S))
            mt, ms = tag(NA, FS, 40.0), slope_series(NA, FS, x, 400 + i)
            d = {tp: DA_SURF[tp][0] * mt, sp: DA_SURF[sp][1] * ms}
            y = y * np.clip(1 + d["loudness"], 0, None)
            write_wav(out / fn, stereo(y, pan=np.clip(d["position"], -1, 1)))
        sb.append(dict(label=f"e2_surf_{tp}Tag_{sp}Slope_x{x}", part="surf", duration_s=TRIAL_S, repeats=1, prompt=False,
                       audio=fn, rate=RATE_A, tags=dict(freqs_hz=[], audio_hz=[40.0]),
                       cond=dict(tag_prop=tp, slope_prop=sp, audio_hz=40.0, x=x, seed=400 + i, source=key, start_s=start,
                                 depth_tag=DA_SURF[tp][0], depth_slope=DA_SURF[sp][1])))
    sb[0]["text"] = "Sea sounds will play for about forty seconds at a time.\n\nKeep your eyes on the red cross. After each one, answer five short questions with the mouse."
    fn = "stimuli/e2/surf_plain_180s.wav"
    if want("sounds"):
        write_wav(out / fn, stereo(norm(surf_excerpt("s05", 1500.0, 180.0))))
    plain = dict(label="e2_surf_plain", part="surf_plain", duration_s=180.0, repeats=1, audio=fn, rate=RATE_A,
                 tags=dict(freqs_hz=[], audio_hz=[]), cond=dict(source="s05", start_s=1500.0),
                 text="Three minutes of sea sound.\n\nKeep your eyes on the red cross and listen.")
    blocks += sb[:2] + [plain] + sb[2:]
    protos["E2"] = dict(common, name="short_E2", blocks=blocks,
                        intro="Sound, about ten minutes, with headphones.\n\nKeep your eyes on the red cross throughout.")

    # ---------------- E3a
    (st / "e3").mkdir(exist_ok=True)
    from HNA.experiment.onef import texture
    VT = dict(depth=0.06, freq=12.0)

    def target_times(n_each, rng_):
        while True:
            t = np.sort(rng_.uniform(3.0, TRIAL_S - 2.0, 2 * n_each))
            if np.all(np.diff(t) > 2.5):
                order_ = rng_.permutation(2 * n_each)
                return np.sort(t[order_[:n_each]]), np.sort(t[order_[n_each:]])

    def fire_sound(rate_hz, a_targets, seed):
        y = norm(texture("fire", TRIAL_S + 0.1, FS, seed)[:NA].astype(np.float64))
        g = 1 + 0.15 * tag(NA, FS, rate_hz) if rate_hz else np.ones(NA)
        tt = np.arange(NA) / FS
        for t0 in a_targets:                        # 200 ms dip to 35 % with 20 ms ramps
            w = np.clip(np.minimum((tt - t0) / 0.02, (t0 + 0.2 - tt) / 0.02), 0, 1)
            g = g * (1 - 0.65 * w)
        return stereo(y * g)

    def vis_targets(times, rng_):
        out_ = []
        for t0 in times:
            ang = rng_.uniform(0, 2 * np.pi); r = rng_.uniform(0.06, 0.16)
            out_.append([int(round(t0 * R)), round(r * np.cos(ang), 3), round(r * np.sin(ang), 3), 0.035, int(0.2 * R)])
        return out_

    plan = [("vision", ("same", "unrelated")), ("audition", ("unrelated", "same")),
            ("audition", ("same", "unrelated")), ("vision", ("unrelated", "same"))]
    texts = {"vision": "Attend to the picture.\n\nPress space each time a small dark spot appears in the picture. Ignore the sound.",
             "audition": "Attend to the sound.\n\nPress space each time the sound briefly drops. Ignore the picture."}
    blocks, ti = [], 0
    for bi, (attend, rels) in enumerate(plan):
        files, audios, tgs, conds = [], [], [], []
        for rel in rels:
            rate = 12.0 if rel == "same" else 9.25
            v_t, a_t = target_times(3, rng)
            fn = f"stimuli/e3/fire_{rel}_t{ti}.wav"
            if want("sounds"):
                write_wav(out / fn, fire_sound(rate, a_t, 500 + ti))
            audios.append(fn); tgs.append(vis_targets(v_t, rng))
            files.append(f"stimuli/e3/woodfire_s{ti % 2}.mp4")
            conds.append(dict(attend=attend, relation=rel, visual_hz=12.0, audio_hz=rate,
                              visual_targets_s=[round(float(t), 3) for t in v_t],
                              audio_targets_s=[round(float(t), 3) for t in a_t], seed=500 + ti))
            ti += 1
        blocks.append(dict(label=f"e3a_{attend}_{bi}", part="av", duration_s=TRIAL_S, repeats=2, text=texts[attend],
                           paradigm=dict(kind="clip", files=files, starts=[0, 0], hold=2,
                                         overlay=dict(freq_hz=12.0, depth=VT["depth"], color="black", phase_rad=PHASE)),
                           audio=audios, targets=tgs, tags=dict(freqs_hz=[12.0], phases_rad=[PHASE]), cond=conds))
    # unimodal
    v_t, a_t = target_times(3, rng)
    blocks.append(dict(label="e3a_vision_only", part="v_only", duration_s=TRIAL_S, repeats=1,
                       text="Picture only.\n\nPress space each time a small dark spot appears in the picture.",
                       paradigm=dict(kind="clip", file="stimuli/e3/woodfire_s0.mp4", start=0, hold=2,
                                     overlay=dict(freq_hz=12.0, depth=VT["depth"], color="black", phase_rad=PHASE)),
                       targets=[vis_targets(v_t, rng)], tags=dict(freqs_hz=[12.0], phases_rad=[PHASE]),
                       cond=dict(attend="vision", relation="none", visual_hz=12.0, audio_hz=None,
                                 visual_targets_s=[round(float(t), 3) for t in v_t])))
    fn = "stimuli/e3/fire_only.wav"
    if want("sounds"):
        write_wav(out / fn, fire_sound(12.0, a_t, 599))
    blocks.append(dict(label="e3a_audition_only", part="a_only", duration_s=TRIAL_S, repeats=1, audio=fn,
                       text="Sound only.\n\nKeep your eyes on the red cross and press space each time the sound briefly drops.",
                       tags=dict(freqs_hz=[], audio_hz=[12.0]),
                       cond=dict(attend="audition", relation="none", visual_hz=None, audio_hz=12.0,
                                 audio_targets_s=[round(float(t), 3) for t in a_t])))
    for s in (0, 1):
        dst = out / f"stimuli/e3/woodfire_s{s}.mp4"
        if want("e3video") and not dst.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(SRC42 / f"fire__woodfire_s{s}.mp4"), "-c:v", "libx264",
                            "-crf", "12", "-preset", "fast", "-g", "1", "-pix_fmt", "yuv420p", str(dst)], check=True)
    protos["E3a"] = dict(common, name="short_E3a", blocks=blocks,
                         intro="Picture and sound together, about nine minutes, with headphones.\n\n"
                               "Each part tells you whether to attend to the picture or to the sound.")

    for k, p in protos.items():
        path = out / f"sub-{participant}_{k}.json"
        json.dump(p, open(path, "w"), indent=1)
        n = sum(b.get("repeats", 1) for b in p["blocks"])
        secs = sum(b["duration_s"] * b.get("repeats", 1) for b in p["blocks"]) + n * p["iti_s"]
        n_rate = sum(b.get("repeats", 1) for b in p["blocks"] if b.get("rate"))
        print(f"{k}: {n} trials, {secs / 60:.1f} min of stimulus, {n_rate} rated, {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--participant", default="pilot01")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", default=None)
    a = ap.parse_args()
    build(a.out, a.participant, a.workers, None if a.only is None else set(a.only.split(",")))
