"""Check the E1 scenes and disk series: tag SNR at 12 Hz (or the disk's tag) and coherence with the 1/f driver,
in the measure that belongs to each property, measured on the decoded files."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
from verify_short import snr, transfer

ROOT = Path(sys.argv[1]); PART = sys.argv[2] if len(sys.argv) > 2 else "pilot01"
R = 120.0
MEAS = {"brightness": "luminance", "speed": "frame_change", "sslope": "spatial_slope"}


def measures(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=160:90:flags=area", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True).stdout
    g = np.frombuffer(raw, np.uint8).reshape(-1, 90, 160).astype(np.float32) / 255
    ky, kx = np.meshgrid(np.fft.fftfreq(90), np.fft.fftfreq(160), indexing="ij")
    kr = np.sqrt(kx ** 2 + ky ** 2); band = (kr > 0.02) & (kr < 0.3); lk = np.log10(kr[band])
    out = dict(luminance=g.mean((1, 2)), frame_change=np.r_[0, np.abs(np.diff(g, axis=0)).mean((1, 2))],
               spatial_slope=np.array([np.polyfit(lk, np.log10(np.abs(np.fft.fft2(L - L.mean()))[band] ** 2 + 1e-12), 1)[0]
                                       for L in g]))
    out["frame_change"][0] = out["frame_change"][1]
    return out


res = {}
e1 = json.load(open(ROOT / f"sub-{PART}_E1.json"))
for b in e1["blocks"]:
    c = b.get("cond", {})
    if b["part"] == "disk":
        v = np.load(ROOT / b["paradigm"]["file"])
        dr_tag = c["freq_hz"]
        import build_short as B
        m = B.slope_series(len(v), R, c["x"], c["seed"])
        coh, ex = transfer(v, m, R)
        res[b["label"]] = dict(tag_snr=snr(v, R, dr_tag), slope_coh=coh, slope_exp=ex, x=c["x"])
    elif b["part"] == "scene":
        f = ROOT / b["paradigm"]["file"]
        ms = measures(f)
        d = np.load(f.with_suffix(".drive.npz"))
        mt, msl = MEAS[c["tag_prop"]], MEAS[c["slope_prop"]]
        n = min(len(ms[msl]), len(d["slope"]))
        coh, ex = transfer(ms[msl][:n], d["slope"][:n], R)
        res[b["label"]] = dict(n_frames=len(ms["luminance"]), tag_measure=mt,
                               tag_snr=max(snr(ms[mt], R, 12.0), snr(ms[mt], R, 24.0)),
                               lum_snr12=snr(ms["luminance"], R, 12.0), slope_measure=msl, slope_coh=coh, slope_exp=ex,
                               x=c["x"], mean_lum=float(ms["luminance"].mean()))
json.dump(res, open(ROOT / "verify_scenes.json", "w"), indent=1)
for k, v in res.items():
    print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})
