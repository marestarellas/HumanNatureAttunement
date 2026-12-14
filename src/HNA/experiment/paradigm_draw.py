"""Present an SSVEP or frequency-tagging paradigm live in PsychoPy, frame by frame.

The paradigm comes from ``HNA.generation.tagging``: the ``paradigm`` entry of a
``.tagging.json`` sidecar, or any dict from ``<paradigm>.to_dict()`` saved as
JSON. The script needs PsychoPy and numpy only, so it runs in the PsychoPy
standalone Python. Values at frame k use t = k / refresh, so the tags stay
locked to the display whatever the frame timing of the computer.

    python psychopy_tagging.py flicker.json --duration 20 --fullscreen
    python psychopy_tagging.py intermod.json --image sea.png
    python psychopy_tagging.py oddball.json --base rendered/ --oddball filmed/
    python psychopy_tagging.py flicker.json --lsl          # markers on an LSL outlet

Calibrate the monitor gamma in PsychoPy's Monitor Center and pass its name
with ``--monitor``. PsychoPy colour values are then linear in luminance, which
matches ``linear=True`` in the toolbox. The run log (frame index, flip time)
is written next to the JSON, with the count of dropped frames.

Flicker between about 3 and 60 Hz can trigger seizures in people with
photosensitive epilepsy. Screen participants before presenting these stimuli.

Status: every paradigm except oddball and intermodulation has run in PsychoPy
2025.1.1, in a window. Check the timing log on the first fullscreen run. For a
recorded session with LSL timing streams use ``HNA.experiment.runner``.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def sine01(f, t, phase=0.0, mean=0.5, depth=1.0):
    return float(np.clip(mean + 0.5 * depth * np.sin(2 * np.pi * f * t + phase), 0.0, 1.0))


def target_value(tg: dict, t: float) -> float:
    ph = 2 * np.pi * tg["freq_hz"] * t + tg.get("phase_rad", 0.0)
    if tg.get("waveform", "sine") == "square":
        w = 1.0 if (ph / (2 * np.pi)) % 1.0 < tg.get("duty", 0.5) else -1.0
    else:
        w = np.sin(ph)
    depth = tg.get("depth", 1.0)
    am = tg.get("am")
    if am:   # slow envelope on the flicker depth, between 1 - am.depth and 1; the mean luminance stays fixed
        depth *= 1.0 - am.get("depth", 1.0) * (0.5 - 0.5 * np.sin(2 * np.pi * am["freq_hz"] * t + am.get("phase_rad", 0.0)))
    return float(np.clip(tg.get("mean", 0.5) + 0.5 * depth * w, 0.0, 1.0))


def rgb(v: float):
    """[0, 1] value to PsychoPy rgb (-1..1) grey."""
    return [2.0 * v - 1.0] * 3


def load_images(folder, size):
    from PIL import Image
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not files:
        raise SystemExit(f"no images in {folder}")
    return [np.asarray(Image.open(f).convert("RGB").resize(size), np.float64) / 255.0 for f in files]


def build(win, P: dict, scale: float, args):
    """Return draw(k) for the paradigm."""
    from psychopy import visual
    W, H = [int(round(s * scale)) for s in P["size"]]
    R = args.refresh

    def fixation():
        if P.get("fixation", True):
            return visual.ShapeStim(win, vertices="cross", size=12 * scale, fillColor="red",
                                    lineColor=None, units="pix")
        return None

    fix = fixation()
    kind = P["kind"]

    if kind == "flicker":
        tg = P["target"]
        if P.get("shape", "disk") == "full":
            stim = visual.Rect(win, width=W, height=H, units="pix", lineColor=None)
        else:
            stim = visual.Circle(win, radius=P["radius_frac"] * H, units="pix", lineColor=None, edges=128)

        def draw(k):
            stim.fillColor = rgb(target_value(tg, k / R))
            stim.draw()

    elif kind == "checkerboard":
        cp = P["check_px"] * scale
        size = (W, H) if P.get("radius_frac") is None else (2 * P["radius_frac"] * H,) * 2
        mask = None if P.get("radius_frac") is None else "circle"
        stim = visual.GratingStim(win, tex="sqrXsqr", mask=mask, size=size, sf=1.0 / (2 * cp),
                                  units="pix", contrast=P.get("contrast", 1.0))

        def draw(k):
            pol = 1.0 if int(np.floor(k * P["reversal_hz"] / R)) % 2 == 0 else -1.0
            stim.contrast = pol * P.get("contrast", 1.0)
            stim.draw()

    elif kind == "multitarget":
        rows, cols = P["rows"], P["cols"]
        ch, cw = H / rows, W / cols
        side = P["box_frac"] * min(ch, cw)
        freqs = P["freqs_hz"]
        phases = P.get("phases_rad") or [0.0] * len(freqs)
        boxes = []
        for i in range(rows):
            for j in range(cols):
                x = (j + 0.5) * cw - W / 2
                y = H / 2 - (i + 0.5) * ch
                boxes.append(visual.Rect(win, width=side, height=side, pos=(x, y), units="pix",
                                         lineColor=None))

        def draw(k):
            t = k / R
            for b, f, p in zip(boxes, freqs, phases):
                b.fillColor = rgb(sine01(f, t, p))
                b.draw()

    elif kind == "hemifield":
        r = P["radius_frac"] * H
        dx = P["offset_frac"] * W
        cpp = P["texture_cpp"] / scale
        patches = [visual.GratingStim(win, tex="sqr", mask="circle", size=2 * r, sf=cpp, ori=45,
                                      pos=(s * dx, 0), units="pix") for s in (-1, 1)]
        freqs = (P["f_left"], P["f_right"])
        cue = None
        if P.get("cue") in ("left", "right"):
            s = -1 if P["cue"] == "left" else 1
            cue = visual.ShapeStim(win, vertices=[(s * 8 * scale, 10 * scale), (s * 18 * scale, 0),
                                                  (s * 8 * scale, -10 * scale)],
                                   fillColor="white", lineColor=None, units="pix")

        def draw(k):
            t = k / R
            for p, f in zip(patches, freqs):
                p.opacity = sine01(f, t)        # blends the grating with the black background
                p.draw()
            if cue is not None:
                cue.draw()

    elif kind == "intermodulation":
        if not args.image:
            raise SystemExit("intermodulation needs --image")
        from PIL import Image
        im = np.asarray(Image.open(args.image).convert("RGB").resize((W, H)), np.float64) / 255.0
        halves, means = [], []
        for sl, x in ((slice(0, W // 2), -W / 4), (slice(W // 2, W), W / 4)):
            part = im[:, sl]
            m = part.mean(axis=(0, 1))
            halves.append(visual.ImageStim(win, image=np.flipud(part) * 2 - 1, size=(part.shape[1], H),
                                           pos=(x, 0), units="pix"))
            means.append(visual.Rect(win, width=part.shape[1], height=H, pos=(x, 0), units="pix",
                                     fillColor=list(2 * m - 1), lineColor=None))
        freqs = (P["f1"], P["f2"])

        def draw(k):
            t = k / R
            for img, mrect, f in zip(halves, means, freqs):
                mrect.draw()                     # image mean, then the image at opacity c(t)
                img.opacity = sine01(f, t)
                img.draw()

    elif kind == "radial_motion":
        # 64 radial shifts drawn once as textures (RadialStim moved to a plugin in PsychoPy 2024)
        rad = P["radius_frac"] * H
        n_px, n_steps = 384, 64
        g = (np.arange(n_px) - (n_px - 1) / 2) / (n_px / 2)
        X, Y = np.meshgrid(g, g)
        r, th = np.hypot(X, Y), np.arctan2(Y, X)
        ang = np.sign(np.sin(P["spokes"] * th))
        shifts = np.linspace(-P["amplitude_cycles"], P["amplitude_cycles"], n_steps)
        stims = [visual.ImageStim(win, image=np.sign(np.sin(2 * np.pi * (P["rings"] * r - s))) * ang,
                                  mask="circle", size=2 * rad, units="pix") for s in shifts]

        def draw(k):
            s = np.sin(2 * np.pi * P["freq_hz"] * k / R)
            stims[int(round((s + 1) / 2 * (n_steps - 1)))].draw()

    elif kind == "oddball":
        if not (args.base and args.oddball):
            raise SystemExit("oddball needs --base and --oddball image folders")
        mk = lambda a: visual.ImageStim(win, image=np.flipud(a) * 2 - 1, size=(W, H), units="pix")
        base = [mk(a) for a in load_images(args.base, (W, H))]
        odd = [mk(a) for a in load_images(args.oddball, (W, H))]
        state = {"cycle": -1, "stim": None}

        def draw(k):
            t = k / R
            cyc = int(np.floor(t * P["base_hz"]))
            if cyc != state["cycle"]:
                rng = np.random.default_rng(P.get("seed", 0) * 100003 + cyc)
                pool = odd if (cyc + 1) % P["every"] == 0 else base
                state.update(cycle=cyc, stim=pool[rng.integers(len(pool))])
                if pool is odd and args.outlet is not None:
                    args.outlet.push_sample(["oddball"])
            s = state["stim"]
            s.opacity = 0.5 - 0.5 * np.cos(2 * np.pi * P["base_hz"] * t)
            s.draw()
    else:
        raise SystemExit(f"unknown paradigm kind {kind!r}")

    def draw_all(k):
        draw(k)
        if fix is not None:
            fix.draw()
    return draw_all


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paradigm", type=Path, help="JSON from tagging.to_dict() or a .tagging.json sidecar")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--screen", type=int, default=0)
    ap.add_argument("--monitor", default="testMonitor", help="Monitor Center name (gamma calibration)")
    ap.add_argument("--refresh", type=float, default=None, help="refresh rate (default: from JSON)")
    ap.add_argument("--image", help="image for intermodulation")
    ap.add_argument("--base", help="folder of base images for oddball")
    ap.add_argument("--oddball", help="folder of oddball images for oddball")
    ap.add_argument("--lsl", action="store_true", help="send start, end and oddball markers over LSL")
    args = ap.parse_args(argv)

    P = json.loads(args.paradigm.read_text())
    P = P.get("paradigm", P)
    args.refresh = args.refresh or float(P["refresh_hz"])
    args.outlet = None
    if args.lsl:
        from pylsl import StreamInfo, StreamOutlet
        args.outlet = StreamOutlet(StreamInfo("HNA_tagging", "Markers", 1, 0, "string", "hna-tagging"))

    from psychopy import core, event, visual
    bg = P.get("background", 0.0)
    if P["kind"] == "checkerboard":
        bg = P.get("mean", 0.5)
    win = visual.Window(size=P["size"], fullscr=args.fullscreen, screen=args.screen, units="pix",
                        color=rgb(bg), colorSpace="rgb", monitor=args.monitor, allowGUI=False,
                        waitBlanking=True)
    measured = win.getActualFrameRate(nIdentical=30, nMaxFrames=240, nWarmUpFrames=30)
    if measured and abs(measured - args.refresh) / args.refresh > 0.01:
        print(f"warning: display runs at {measured:.2f} Hz, paradigm expects {args.refresh:.2f} Hz")
    scale = win.size[1] / P["size"][1]
    draw = build(win, P, scale, args)

    n = int(round(args.duration * args.refresh))
    win.recordFrameIntervals = True
    flips = []
    if args.outlet is not None:
        args.outlet.push_sample([f"start:{P['kind']}"])
    for k in range(n):
        draw(k)
        flips.append(win.flip())
        if event.getKeys(["escape"]):
            break
    if args.outlet is not None:
        args.outlet.push_sample([f"end:{P['kind']}"])
    win.close()

    iv = np.diff(flips)
    dropped = int(np.sum(iv > 1.5 / args.refresh))
    log = args.paradigm.with_suffix(".runlog.csv")
    with open(log, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "flip_time_s"])
        w.writerows(enumerate(flips))
    print(f"{len(flips)} frames, {dropped} dropped, mean interval {1000 * iv.mean():.3f} ms; log {log}")
    core.quit()


if __name__ == "__main__":
    main()
