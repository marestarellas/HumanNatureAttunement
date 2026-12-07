#!/usr/bin/env python3
"""Run a frequency-tagging session in PsychoPy with LSL timing streams.

The session is a protocol JSON from ``scripts/acquisition/make_tagging_protocol.py``:
a list of blocks, each a paradigm from ``HNA.generation.tagging`` (or rest, or a
nature movie with a luminance tag), a duration and a number of repeats. The
script needs PsychoPy, numpy and pylsl, which the PsychoPy standalone ships.

    "C:\\Program Files\\PsychoPy\\python.exe" tagging_session.py protocol.json --fullscreen

Two LSL outlets carry the timing.

``HNA_markers`` (string)
    JSON events: ``session_start``, ``trial_start`` (label, kind, tagged
    frequencies and phases, refresh rate), ``trial_end``, ``session_end``.
    ``trial_start`` carries the LSL time of the first stimulus flip.
``HNA_frames`` (3 x float64, irregular rate)
    One sample per stimulus flip: trial number, frame number, photodiode patch
    state. The sample time is the LSL clock read as the flip returns.

Every stimulus value is a function of the frame number, so the frame stream
gives the stimulus phase at any LSL time, dropped frames included.

``--photodiode`` draws a square in the bottom-left corner that follows a
pseudo-random on/off sequence during each trial and stays black between
trials. A photodiode over it, wired to one EEG input, measures the delay from
flip to light inside the EEG recording.

Flicker between about 3 and 60 Hz can trigger seizures in people with
photosensitive epilepsy. Screen participants before presenting these stimuli.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from psychopy_tagging import build, rgb  # noqa: E402


def tags_of(P: dict):
    """Tagged frequencies and phases of a paradigm dict, for the trial marker."""
    k = P["kind"]
    if k == "flicker":
        return [P["target"]["freq_hz"]], [P["target"].get("phase_rad", 0.0)]
    if k == "checkerboard":
        return [P["reversal_hz"]], [0.0]
    if k == "multitarget":
        return list(P["freqs_hz"]), list(P.get("phases_rad") or [0.0] * len(P["freqs_hz"]))
    if k == "hemifield":
        return [P["f_left"], P["f_right"]], [0.0, 0.0]
    if k == "intermodulation":
        return [P["f1"], P["f2"]], [0.0, 0.0]
    if k == "radial_motion":
        return [P["freq_hz"]], [0.0]
    if k == "oddball":
        return [P["base_hz"], P["base_hz"] / P["every"]], [0.0, 0.0]
    if k == "movie_tag":
        return [P["freq_hz"]], [0.0]
    return [], []


def build_movie_tag(win, P, refresh, root):
    """A looping movie under a black layer whose opacity follows the tag.

    Screen luminance is the movie times ``1 - depth * (0.5 - 0.5 sin(2 pi f k / R))``,
    so the tag stays locked to the display frames whatever the movie decoder does.
    """
    from psychopy import visual
    path = Path(P["movie"])
    path = path if path.is_absolute() else root / path
    mov = visual.MovieStim(win, str(path), size=win.size, units="pix", loop=True, noAudio=True, autoStart=False)
    veil = visual.Rect(win, width=win.size[0], height=win.size[1], units="pix", fillColor=[-1, -1, -1],
                       lineColor=None)
    fix = visual.ShapeStim(win, vertices="cross", size=12, fillColor="red", lineColor=None, units="pix")
    f, depth = P["freq_hz"], P.get("depth", 0.5)

    def draw(k):
        if k == 0:
            mov.play()
        mov.draw()
        veil.opacity = depth * (0.5 - 0.5 * np.sin(2 * np.pi * f * k / refresh))
        veil.draw()
        if P.get("fixation", True):
            fix.draw()
    draw.stop = mov.pause
    return draw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("protocol", type=Path)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--screen", type=int, default=0)
    ap.add_argument("--size", type=int, nargs=2, default=None, help="window size when windowed")
    ap.add_argument("--monitor", default="testMonitor", help="Monitor Center name (gamma calibration)")
    ap.add_argument("--photodiode", action="store_true", help="draw the photodiode patch")
    ap.add_argument("--patch-px", type=int, default=90)
    ap.add_argument("--auto", action="store_true", help="start blocks without waiting for a key")
    ap.add_argument("--wait-recorder", type=float, default=0.0,
                    help="wait up to this many seconds for an LSL consumer before starting")
    ap.add_argument("--use-display-refresh", action="store_true",
                    help="take the measured refresh rate when it differs from the protocol (sine tags only)")
    ap.add_argument("--settle", type=float, default=3.0, help="seconds between recorder connection and start")
    ap.add_argument("--out", type=Path, default=None, help="folder for the run log (default: next to protocol)")
    args = ap.parse_args()

    proto = json.loads(args.protocol.read_text())
    R = float(proto["refresh_hz"])
    root = args.protocol.resolve().parent

    from pylsl import IRREGULAR_RATE, StreamInfo, StreamOutlet, local_clock
    from psychopy import core, event, visual

    uid = f"hna-{int(time.time())}"
    mk = StreamOutlet(StreamInfo("HNA_markers", "Markers", 1, IRREGULAR_RATE, "string", uid + "-m"))
    finfo = StreamInfo("HNA_frames", "Frames", 3, IRREGULAR_RATE, "double64", uid + "-f")
    chans = finfo.desc().append_child("channels")
    for lab in ("trial", "frame", "patch"):
        chans.append_child("channel").append_child_value("label", lab)
    fr = StreamOutlet(finfo)

    def send(ev, t=None, **kw):
        mk.push_sample([json.dumps(dict(ev=ev, **kw))], t if t is not None else local_clock())

    size = args.size or proto.get("size", [960, 540])
    win = visual.Window(size=size, fullscr=args.fullscreen, screen=args.screen, units="pix", color=rgb(0.0),
                        colorSpace="rgb", monitor=args.monitor, allowGUI=False, waitBlanking=True)
    win.mouseVisible = False
    for _ in range(60):
        win.flip()
    stamps = np.array([win.flip() for _ in range(300)])
    iv = np.diff(stamps)
    measured = float(1.0 / np.median(iv))
    spread = float(iv.std() / np.median(iv))
    print(f"display refresh {measured:.3f} Hz (flip interval SD {100 * spread:.1f}% of a frame), "
          f"protocol {R:.3f} Hz")
    if spread > 0.10:
        print("warning: the flip intervals vary. The window is not locked to the display refresh "
              "(windowed mode, variable refresh rate or hybrid graphics). Use --fullscreen on a "
              "display with a fixed refresh rate.")
    if not (abs(measured - R) / R < 0.01):
        msg = f"display runs at {measured:.2f} Hz and the protocol was made for {R:.2f} Hz"
        if not args.use_display_refresh:
            win.close()
            raise SystemExit(msg + ". Remake the protocol with --refresh, or pass --use-display-refresh.")
        R = float(round(measured))
        print(f"warning: {msg}. Running at {R:g} Hz, with sine tags sampled at that rate.")

    # expand blocks to trials, build every stimulus before the first trial
    trials = []
    for bi, b in enumerate(proto["blocks"]):
        for r in range(int(b.get("repeats", 1))):
            trials.append((bi, r))
    if proto.get("shuffle"):
        rng = np.random.default_rng(proto.get("seed", 0))
        trials = [trials[i] for i in rng.permutation(len(trials))]
    draws = {}
    for bi, b in enumerate(proto["blocks"]):
        P = b.get("paradigm")
        if P is None:
            draws[bi] = None
        elif P["kind"] == "movie_tag":
            draws[bi] = build_movie_tag(win, P, R, root)
        else:
            P = dict(P, refresh_hz=R)
            ns = SimpleNamespace(refresh=R, outlet=None, image=b.get("image"), base=b.get("base"),
                                 oddball=b.get("oddball"))
            for key in ("image", "base", "oddball"):
                v = getattr(ns, key)
                if v and not Path(v).is_absolute():
                    setattr(ns, key, str(root / v))
            draws[bi] = build(win, P, win.size[1] / P["size"][1], ns)

    fix = visual.ShapeStim(win, vertices="cross", size=12, fillColor="red", lineColor=None, units="pix")
    text = visual.TextStim(win, text="", color="white", height=24, wrapWidth=0.8 * win.size[0], units="pix")
    px = args.patch_px
    patch = visual.Rect(win, width=px, height=px, units="pix", lineColor=None,
                        pos=(-win.size[0] / 2 + px / 2, -win.size[1] / 2 + px / 2))

    def draw_patch(on):
        if args.photodiode:
            patch.fillColor = [1, 1, 1] if on else [-1, -1, -1]
            patch.draw()

    def wait_key(message):
        text.text = message
        while True:
            text.draw()
            draw_patch(False)
            win.flip()
            keys = event.getKeys(["space", "escape"])
            if "escape" in keys:
                return False
            if "space" in keys or args.auto:
                return True

    t_end = time.time() + args.wait_recorder
    while args.wait_recorder and not (mk.have_consumers() and fr.have_consumers()) and time.time() < t_end:
        text.text = "Waiting for the recorder"
        text.draw()
        win.flip()
    recording = mk.have_consumers() and fr.have_consumers()
    if not args.auto:
        ok = wait_key("The marker and frame streams are live.\n\nStart the recording now.\n\n"
                      + ("A recorder is connected." if recording else "No recorder is connected yet."))
        if not ok:
            win.close()
            core.quit()
        recording = mk.have_consumers() and fr.have_consumers()
    t_end = time.time() + args.settle
    while time.time() < t_end:
        win.flip()
    print("recorder connected" if recording else "warning: no LSL consumer on the marker and frame streams")

    stamp = {"t": 0.0}

    def on_flip():
        stamp["t"] = local_clock()

    log = []
    send("session_start", protocol=proto.get("name", args.protocol.stem), refresh_hz=R,
         measured_refresh_hz=measured, photodiode=bool(args.photodiode), n_trials=len(trials),
         fullscreen=bool(args.fullscreen))
    aborted = False
    last_block = None
    for ti, (bi, rep) in enumerate(trials):
        b = proto["blocks"][bi]
        P = b.get("paradigm") or dict(kind="rest")
        if bi != last_block and (b.get("text") or not args.auto):
            if not wait_key((b.get("text") or b["label"]) + "\n\nPress space to start."):
                aborted = True
                break
        last_block = bi
        for _ in range(int(round(proto.get("iti_s", 2.0) * R))):       # blank, fixation, patch black
            fix.draw()
            draw_patch(False)
            win.flip()
        n = int(round(b["duration_s"] * R))
        rng = np.random.default_rng(1000 + ti)
        seq = np.repeat(rng.integers(0, 2, n // 3 + 1), 3)[:n]         # patch holds each state for 3 frames
        seq[:3] = 1
        freqs, phases = tags_of(P)
        draw = draws[bi]
        for k in range(n):
            if draw is None:
                fix.draw()
            else:
                draw(k)
            draw_patch(bool(seq[k]))
            win.callOnFlip(on_flip)
            win.flip()
            t = stamp["t"]
            fr.push_sample([float(ti), float(k), float(seq[k])], t)
            log.append((ti, k, int(seq[k]), t))
            if k == 0:
                send("trial_start", t, trial=ti, block=bi, rep=rep, label=b["label"], kind=P["kind"],
                     freqs_hz=freqs, phases_rad=phases, refresh_hz=R, n_frames=n,
                     waveform=(P.get("target") or {}).get("waveform", "sine"))
            if event.getKeys(["escape"]):
                aborted = True
                break
        if draw is not None and hasattr(draw, "stop"):
            draw.stop()
        fix.draw()
        draw_patch(False)
        win.callOnFlip(on_flip)
        win.flip()
        send("trial_end", stamp["t"], trial=ti, frames_shown=k + 1)
        if aborted:
            break
    send("session_end", aborted=aborted)
    for _ in range(int(R * 0.5)):                                      # let the recorder take the last samples
        win.flip()
    win.close()

    out = args.out or root
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.protocol.stem}.{time.strftime('%Y%m%d-%H%M%S')}.frames.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["trial", "frame", "patch", "flip_lsl_s"])
        w.writerows(log)
    a = np.array(log)
    drops = 0
    if a.size:
        for ti in np.unique(a[:, 0]):
            iv = np.diff(a[a[:, 0] == ti, 3])
            drops += int(np.sum(iv > 1.5 / R))
    print(f"{len(log)} stimulus frames, {drops} dropped; frame log {path}")
    core.quit()


if __name__ == "__main__":
    main()
