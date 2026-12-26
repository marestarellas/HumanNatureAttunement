"""Web previews of the short-series stimuli for the validation page: 60 fps mp4 at 640x360, mp3 for sounds.

E1 scenes and films: first 15 s. Disks: 10 s, drawn as in the runner (grey ground, red cross).
E3a: 20 s of the fire clip with the 12 Hz brightness tag and the dark-spot targets drawn in, sound muxed in.
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]); (OUT / "v").mkdir(parents=True, exist_ok=True); (OUT / "a").mkdir(exist_ok=True)
PART = "pilot01"
items = []


def enc_video(src, dst, secs, extra=()):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), *extra, "-t", str(secs), "-vf", "fps=60,scale=640:-2",
                    "-c:v", "libx264", "-crf", "25", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    "-an", str(dst)], check=True)


def enc_audio(src, dst):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-c:a", "libmp3lame", "-b:a", "160k", str(dst)], check=True)


def pipe(dst, w, h, fps, audio=None, secs=None):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-t", str(secs), "-i", str(audio), "-c:a", "aac", "-b:a", "160k", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", "25", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def cross(img):
    h, w = img.shape[:2]; c = (w // 2, h // 2)
    cv2.line(img, (c[0] - 6, c[1]), (c[0] + 6, c[1]), (230, 30, 30), 3); cv2.line(img, (c[0], c[1] - 6), (c[0], c[1] + 6), (230, 30, 30), 3)
    return img


e1 = json.load(open(ROOT / f"sub-{PART}_E1.json"))
for b in e1["blocks"]:
    c = b.get("cond", {}); P = b["paradigm"]
    if b["part"] == "disk":
        v = np.load(ROOT / P["file"]); W_, H_ = 640, 360
        p = pipe(OUT / "v" / f"{b['label']}.mp4", W_, H_, 60)
        for k in range(0, 1200, 2):
            img = np.full((H_, W_, 3), 128, np.uint8)
            cv2.circle(img, (W_ // 2, H_ // 2), int(0.4 * H_), [int(v[k] * 255)] * 3, -1, cv2.LINE_AA)
            p.stdin.write(cross(img).tobytes())
        p.stdin.close(); p.wait()
        items.append(dict(id=b["label"], exp="E1", group="Disk", media=f"v/{b['label']}.mp4", kind="video",
                          tag=f"brightness, {c['freq_hz']:g} Hz", slope=f"brightness, 1/f with x = {c['x']}", secs=10))
    elif b["part"] == "scene":
        enc_video(ROOT / P["file"], OUT / "v" / f"{b['label']}.mp4", 15)
        items.append(dict(id=b["label"], exp="E1", group="Water scene", media=f"v/{b['label']}.mp4", kind="video",
                          tag=f"{c['tag_prop']}, 12 Hz", slope=f"{c['slope_prop']}, 1/f with x = {c['x']}", secs=15))
    elif b["part"] == "film":
        enc_video(ROOT / P["file"], OUT / "v" / f"{b['label']}.mp4", 15)
        items.append(dict(id=b["label"], exp="E1", group="Filmed nature", media=f"v/{b['label']}.mp4", kind="video",
                          tag="none", slope="the footage's own dynamics", secs=15))

e2 = json.load(open(ROOT / f"sub-{PART}_E2.json"))
for b in e2["blocks"]:
    c = b.get("cond", {})
    enc_audio(ROOT / b["audio"], OUT / "a" / f"{b['label']}.mp3")
    grp = {"am_noise": "Noise", "surf": "Surf", "surf_plain": "Recorded surf"}[b["part"]]
    tagtxt = f"{c['tag_prop']}, 40 Hz" if "tag_prop" in c else "none"
    sl = f"{c['slope_prop']}, 1/f with x = {c['x']}" if "slope_prop" in c else "the surf's own dynamics"
    items.append(dict(id=b["label"], exp="E2", group=grp, media=f"a/{b['label']}.mp3", kind="audio", tag=tagtxt,
                      slope=sl, secs=b["duration_s"]))

e3 = json.load(open(ROOT / f"sub-{PART}_E3a.json"))
R, SECS = 120.0, 20.0
done = set()
for b in e3["blocks"]:
    if b["part"] != "av":
        continue
    conds = b["cond"]
    for rep, c in enumerate(conds):
        if c["relation"] in done:
            continue
        done.add(c["relation"])
        src = ROOT / b["paradigm"]["files"][rep]; aud = ROOT / b["audio"][rep]; tg = b["targets"][rep]
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-t", str(SECS), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True).stdout
        fr = np.frombuffer(raw, np.uint8).reshape(-1, 360, 640, 3)
        lab = f"e3a_{c['relation']}"
        p = pipe(OUT / "v" / f"{lab}.mp4", 640, 360, 60, audio=aud, secs=SECS)
        for k in range(0, int(SECS * R), 2):
            img = fr[min(k // 2, len(fr) - 1)].astype(np.float32)
            op = 0.06 * (0.5 - 0.5 * np.sin(2 * np.pi * 12.0 * k / R + np.pi / 2))
            img = img * (1 - op)
            for t in tg:
                if t[0] <= k < t[0] + t[4]:
                    ov = img.copy()
                    cv2.circle(ov, (int(320 + t[1] * 360), int(180 - t[2] * 360)), int(t[3] * 360), (0, 0, 0), -1, cv2.LINE_AA)
                    img = 0.45 * img + 0.55 * ov
            p.stdin.write(cross(np.clip(img, 0, 255).astype(np.uint8)).tobytes())
        p.stdin.close(); p.wait()
        items.append(dict(id=lab, exp="E3a", group="Fire, picture and sound", media=f"v/{lab}.mp4", kind="video",
                          tag=f"picture brightness 12 Hz, sound loudness {c['audio_hz']:g} Hz",
                          slope="none", secs=SECS,
                          note=f"Targets in these 20 s: spots at {[round(x, 1) for x in c['visual_targets_s'] if x < SECS]} s, "
                               f"sound dips at {[round(x, 1) for x in c['audio_targets_s'] if x < SECS]} s"))
json.dump(items, open(OUT / "items.json", "w"), indent=1)
tot = sum(f.stat().st_size for f in OUT.rglob("*") if f.suffix in (".mp4", ".mp3"))
print(len(items), "items", round(tot / 1e6, 1), "MB")
