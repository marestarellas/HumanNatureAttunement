"""Oscillation or 1/f? Spectra of filmed nature clips, rendered scenes and recorded surf sound.

For each video: mean luminance and mean absolute frame difference (motion energy) per frame. For the surf audio:
the broadband amplitude envelope at 100 Hz. Welch spectra with 20 s windows (video) or 60 s windows (audio),
FOOOF fit (fixed aperiodic) over 0.1-12 Hz (video) or 0.03-8 Hz (audio). Reported per series:
aperiodic exponent, strongest peak (frequency, height in dB above the aperiodic fit), and the share of power
in 0.1-12 Hz that lies above the aperiodic fit. Peaks within 0.08 Hz of a multiple of the clip's codec pulse
are flagged and left out of the "strongest peak".
"""
import csv, json, os, subprocess, sys
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.signal import welch, butter, sosfiltfilt
from scipy.io import wavfile

FOOT = (Path(__file__).resolve().parents[1] / "sources/media/footage_prep")
REND = (Path(__file__).resolve().parents[1] / "sources/media/src42")
AUD = (Path(__file__).resolve().parents[2] / "data")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
MAX_S = 180.0


def probe(path):
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                         "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    w, h, r = [ln for ln in pr.splitlines() if ln.strip()][0].split(",")[:3]
    a, b = map(float, r.split("/"))
    return int(w), int(h), a / b


def video_series(path):
    w, h, fps = probe(path)
    sc = 160 / w
    W, H = 160, int(round(h * sc / 2) * 2)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-t", str(MAX_S), "-i", str(path), "-vf", f"scale={W}:{H}",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32) / 255
    lum = v.mean((1, 2))
    mot = np.r_[np.nan, np.abs(np.diff(v, axis=0)).mean((1, 2))]
    mot[0] = mot[1]
    return fps, {"luminance": lum, "motion": mot}


def fit(x, fs, nper_s, lo, hi, codec=None, fps=None):
    from fooof import FOOOF
    x = np.asarray(x, float); x = x - x.mean()
    f, p = welch(x, fs, nperseg=min(len(x), int(nper_s * fs)), noverlap=None)
    sel = (f >= lo) & (f <= hi)
    fm = FOOOF(peak_width_limits=(0.1, 3.0), max_n_peaks=6, min_peak_height=0.1, aperiodic_mode="fixed", verbose=False)
    fm.fit(f[sel], p[sel])
    ap = 10 ** fm._ap_fit
    peaks = [dict(f=float(c), db=float(10 * h), bw=float(b)) for c, h, b in fm.get_params("peak_params").reshape(-1, 3)
             if np.isfinite(c)]
    for pk in peaks:
        pk["codec"] = bool((codec and any(abs(pk["f"] - k * codec) < 0.08 for k in range(1, 40)))
                           or (fps and any(abs(pk["f"] - m * fps / n) < 0.08 for n in range(2, 13) for m in range(1, n))))
    real = [pk for pk in peaks if not pk["codec"]]
    top = max(real, key=lambda d: d["db"]) if real else None
    share = float(np.clip(p[sel] - ap, 0, None).sum() / p[sel].sum())
    return dict(exponent=float(fm.get_params("aperiodic_params")[-1]), r2=float(fm.r_squared_),
                top_f=top["f"] if top else None, top_db=top["db"] if top else 0.0, peaks=peaks,
                periodic_share=share, f=f[sel].tolist(), p=p[sel].tolist(), ap=ap.tolist())


def do_video(args):
    kind, path, codec = args
    fps, ser = video_series(path)
    hi = min(12.0, fps / 2 - 1)
    res = {k: fit(v, fps, 20.0, 0.1, hi, codec, fps) for k, v in ser.items()}
    return dict(name=Path(path).stem, kind=kind, category=Path(path).stem.split("_")[0], fps=fps,
                seconds=len(ser["luminance"]) / fps, codec_hz=codec, **res)


def do_audio(path):
    fs, a = wavfile.read(path)
    a = a.astype(np.float32)
    if a.ndim > 1: a = a.mean(1)
    a = a[: int(fs * 600)]                                         # first 10 min
    env = np.abs(a)
    env = sosfiltfilt(butter(4, 40, fs=fs, output="sos"), env)
    env = env[:: int(fs // 100)]
    res = fit(env, 100.0, 60.0, 0.03, 8.0)
    return dict(name=Path(path).parent.parent.name + "_" + Path(path).stem, kind="recorded", category="surf audio",
                seconds=len(env) / 100.0, envelope=res)


if __name__ == "__main__":
    codec = {r["slug"]: float(r["codec_pulse_hz"]) for r in csv.DictReader(open(FOOT / "probe.csv"))}
    jobs = [("filmed", str(p), codec.get(p.stem)) for p in sorted(FOOT.glob("*.mp4"))]
    jobs += [("rendered", str(p), None) for p in sorted(REND.glob("*_s0.mp4"))]
    out = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(do_video, jobs):
            print(r["name"], r["kind"], {k: (round(r[k]["exponent"], 2), r[k]["top_f"] and round(r[k]["top_f"], 2),
                                              round(r[k]["top_db"], 1), [(round(q["f"], 2), round(q["db"], 1), round(q["bw"], 2)) for q in r[k]["peaks"] if not q["codec"]])
                                         for k in ("luminance", "motion")}, flush=True)
            out.append(r)
    for p in ["sub-02/audio/TASCAM_1104S12_cut.wav", "sub-03/audio/TASCAM_1105S12.wav", "sub-05/audio/TASCAM_1107S12.wav",
              "sub-07/audio/TASCAM_1109S12.wav"]:
        r = do_audio(str(AUD / p))
        e = r["envelope"]
        print(r["name"], round(e["exponent"], 2), e["top_f"] and round(e["top_f"], 3), round(e["top_db"], 1),
              round(e["periodic_share"], 2), [(round(k["f"], 3), round(k["db"], 1)) for k in e["peaks"]], flush=True)
        out.append(r)
    json.dump(out, open(OUT / "rhythms.json", "w"))
