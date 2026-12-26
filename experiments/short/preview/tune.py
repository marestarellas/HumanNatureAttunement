"""Depth variants (10 s) of the properties flagged on the validation page, each inside a real trial pairing.

Groups
  bright_tag   brightness tag 12 Hz at 2, 4, 6 % (session used 8 %), with wave speed 1/f x = 1 (depth 0.8)
  sslope_tag   spatial-slope tag 12 Hz at 0.15, 0.3, 0.45 (session 0.6), with brightness 1/f x = 1 (0.30)
  sslope_drift spatial-slope 1/f x = 1 at 0.3, 0.5 (session 0.8), with wave speed tag 12 Hz (0.8)
  fire_sound   fire texture with 12 Hz loudness modulation at 15 and 25 % (session 50 %), and 40 % on the band
               above 2 kHz only
Outputs 120 Hz all-intra clips in <out>/full and 60 fps previews in <out>/v, mp3 in <out>/a.
"""
import json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = (Path(__file__).resolve().parents[2] / "short/preview/work")
sys.path.insert(0, str(HERE))
OUT = Path(sys.argv[1]); (OUT / "full").mkdir(parents=True, exist_ok=True); (OUT / "v").mkdir(exist_ok=True); (OUT / "a").mkdir(exist_ok=True)
SRC = (Path(__file__).resolve().parents[2] / "sources/media/src42/water__granite_ripples_s0.mp4")

VIS = [("bright_tag", d, "brightness", "speed", 1, {"brightness": (d, 0.30), "speed": (0.8, 0.8)}) for d in (0.02, 0.04, 0.06)]
VIS += [("sslope_tag", d, "sslope", "brightness", 1, {"sslope": (d, 0.8), "brightness": (0.08, 0.30)}) for d in (0.15, 0.30, 0.45)]
VIS += [("sslope_drift", d, "speed", "sslope", 1, {"speed": (0.8, 0.8), "sslope": (0.6, d)}) for d in (0.3, 0.5)]


def job(a):
    import build_short as B
    grp, d, tp, sp, x, dv = a
    B.TRIAL_S = 10.0
    B.DV = dv
    name = f"{grp}_{d:g}"
    out = OUT / "full" / f"{name}.mp4"
    B.scene_job((name, SRC, tp, sp, x, 900, 12.0, str(out)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), "-vf", "fps=60", "-c:v", "libx264", "-crf", "25",
                    "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(OUT / "v" / f"{name}.mp4")],
                   check=True)
    return name


def sounds():
    import build_short as B
    from HNA.experiment.onef import texture
    from scipy.signal import butter, sosfiltfilt
    FS, n = B.FS, int(10 * B.FS)
    y = B.norm(texture("fire", 10.1, FS, 777)[:n].astype(np.float64))
    t = np.arange(n) / FS
    m = np.cos(2 * np.pi * 12.0 * t)
    hi = sosfiltfilt(butter(4, 2000, "highpass", fs=FS, output="sos"), y); lo = y - hi
    res = {}
    for name, z in [("fire_sound_0", y), ("fire_sound_0.15", y * (1 + 0.15 * m)), ("fire_sound_0.25", y * (1 + 0.25 * m)),
                    ("fire_sound_0.5", y * (1 + 0.5 * m)), ("fire_sound_hi0.4", lo + hi * (1 + 0.4 * m))]:
        wav = OUT / "a" / f"{name}.wav"
        B.write_wav(wav, B.stereo(B.norm(z)))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "libmp3lame", "-b:a", "160k", str(wav.with_suffix(".mp3"))], check=True)
        wav.unlink()
        res[name] = str(wav.with_suffix(".mp3"))
    return res


if __name__ == "__main__":
    pass  # HNA comes from the installed toolbox
    print(sounds())
    with ProcessPoolExecutor(max_workers=4) as ex:
        for nme in ex.map(job, VIS):
            print(nme, flush=True)
