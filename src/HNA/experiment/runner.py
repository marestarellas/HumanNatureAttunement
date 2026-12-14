"""Run a frequency-tagging session in PsychoPy with LSL timing streams.

The session is a protocol JSON from ``scripts/acquisition/make_tagging_protocol.py``
or ``make_battery.py``: a list of blocks, each with a duration, a number of
repeats and one stimulus. The runner needs PsychoPy, numpy and pylsl, which
the PsychoPy standalone ships. It runs as a module where the toolbox is
installed, and through the launcher ``scripts/presentation/tagging_session.py``
from a source checkout (the launcher adds ``src`` to the path).

    "C:\\Program Files\\PsychoPy\\python.exe" scripts/presentation/tagging_session.py protocol.json --fullscreen
    python -m HNA.experiment.runner protocol.json --fullscreen

Stimulus of a block (``paradigm.kind``)
    a paradigm of ``HNA.generation.tagging`` (flicker, checkerboard, hemifield, ...)
    ``frames``     frames from a ``.npy`` file (N x H x W x 3 uint8), one every ``hold``
                   refreshes, in file order or in the order of ``index``. ``overlay``
                   adds a sine modulation of contrast (grey layer) or luminance
                   (black layer) drawn live.
    ``series``     a disk whose luminance follows one value per frame from a ``.npy`` file
    ``clip``       a video file (``file``, or one per repeat in ``files``) from frame
                   ``start`` (or ``starts``), one frame every ``hold`` refreshes, with
                   the same ``overlay`` as ``frames``
    ``drift``      a grey 1/f texture that drifts sideways with speed
                   ``speed (1 + depth sin(2 pi freq_hz t + phase_rad))``, so the
                   amount of motion carries the tag and the luminance stays level
    ``movie_tag``  a looping movie under a luminance tag (the movie runs on its own clock)
    none           fixation only (rest, or sound alone)
A block can add ``audio`` (a wav file that starts on the first flip, or one
file per repeat), ``targets`` (brief dimmings per repeat, each
``[frame, x, y, radius, n_frames]`` in fractions of the window height from
the centre), ``ask`` (a question answered with one digit key after each
trial) and ``rate`` (ratings after each trial, a list of ``{key, question,
low, high}``, each answered on a mouse slider from 0 to 100 and sent as a
``rating`` marker). A block with ``prompt: false`` starts without a key press.

The protocol may hold ``intro`` (text shown once before the first trial) and
``break_every`` with ``break_text`` (a pause after every so many trials).

Two LSL outlets carry the timing.

``HNA_markers`` (string)
    JSON events: ``session_start``, ``trial_start`` (label, kind, tagged
    frequencies, condition), ``target``, ``key``, ``response``, ``trial_end``,
    ``session_end``. ``trial_start`` carries the LSL time of the first flip.
``HNA_frames`` (3 x float64, irregular rate)
    One sample per stimulus flip: trial number, frame number, photodiode patch
    state. The sample time is the LSL clock read as the flip returns.

Every visual value is a function of the frame number, so the frame stream
gives the stimulus phase at any LSL time, dropped frames included. Sound runs
on the clock of the sound card from the first flip of its trial.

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
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .gl_frames import ClipReader, FrameImage, as_rgb_u8
from .ladder import drift_position
from .paradigm_draw import build, rgb
from .protocol import TAGS_OF

NL = chr(10)


def tags_of(P: dict):
    """Tagged frequencies and phases of a paradigm dict, for the trial marker."""
    k = P["kind"]
    freqs = list(TAGS_OF[k](P)) if k in TAGS_OF else []
    if k == "flicker":
        return freqs, [P["target"].get("phase_rad", 0.0)]
    if k == "multitarget":
        return freqs, list(P.get("phases_rad") or [0.0] * len(freqs))
    return freqs, [0.0] * len(freqs)


def resolve(root: Path, p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else root / p


def make_overlay(win, ov, refresh):
    """Sine layer over the stimulus: grey lowers contrast, black lowers luminance."""
    from psychopy import visual
    if not ov:
        return lambda k: None
    col = [0, 0, 0] if ov.get("color", "grey") == "grey" else [-1, -1, -1]
    veil = visual.Rect(win, width=win.size[0], height=win.size[1], units="pix", fillColor=col, lineColor=None)
    f, depth, ph = ov["freq_hz"], ov.get("depth", 0.5), ov.get("phase_rad", 0.0)

    def draw(k):
        veil.opacity = depth * (0.5 - 0.5 * np.sin(2 * np.pi * f * k / refresh + ph))
        veil.draw()
    return draw


def build_frames(win, P, refresh, root):
    """Frames from a ``.npy`` file, each held for ``hold`` refreshes."""
    from psychopy import visual
    frames = np.load(resolve(root, P["file"]), mmap_mode="r")
    index = np.load(resolve(root, P["index"])) if P.get("index") else None
    hold = int(P.get("hold", 1))
    h, w = frames.shape[1:3]
    s = min(win.size[0] / w, win.size[1] / h) * P.get("scale", 1.0)
    stim = FrameImage(win, np.asarray(frames[0]), (w * s, h * s))
    overlay = make_overlay(win, P.get("overlay"), refresh)
    fix = visual.ShapeStim(win, vertices="cross", size=12, fillColor="red", lineColor=None, units="pix")
    state = {"i": -1, "rep": 0}

    def draw(k):
        idx = index if index is None or index.ndim == 1 else index[state["rep"] % index.shape[0]]
        n = len(idx) if idx is not None else frames.shape[0]
        j = (k // hold) % n if P.get("loop", True) else min(k // hold, n - 1)
        i = int(idx[j]) if idx is not None else j
        if i != state["i"]:
            stim.put(as_rgb_u8(frames[i]))
            state["i"] = i
        stim.draw()
        overlay(k)
        if P.get("fixation", True):
            fix.draw()
    draw.set_rep = lambda r: state.update(rep=r, i=-1)
    return draw


def build_clip(win, P, refresh, root):
    """A video file from a start frame, one frame every ``hold`` refreshes."""
    from psychopy import visual
    files = P.get("files") or [P["file"]]
    starts = P.get("starts") or [P.get("start", 0)]
    readers = {}
    for f in dict.fromkeys(files):
        readers[f] = ClipReader(resolve(root, f))
    first = readers[files[0]].first()
    h, w = first.shape[:2]
    s = min(win.size[0] / w, win.size[1] / h) * P.get("scale", 1.0)
    stim = FrameImage(win, first, (w * s, h * s))
    hold = int(P.get("hold", 1))
    overlay = make_overlay(win, P.get("overlay"), refresh)
    fix = visual.ShapeStim(win, vertices="cross", size=12, fillColor="red", lineColor=None, units="pix")
    state = {"rd": readers[files[0]], "j": -1}

    def set_rep(r):
        rd = readers[files[r % len(files)]]
        rd.seek(starts[r % len(starts)])
        state.update(rd=rd, j=-1)

    def draw(k):
        j = k // hold
        if j != state["j"]:
            stim.put(state["rd"].next())
            state["j"] = j
        stim.draw()
        overlay(k)
        if P.get("fixation", True):
            fix.draw()
    draw.set_rep = set_rep
    set_rep(0)
    return draw


def build_drift(win, P, refresh, root):
    """A grey 1/f texture drifting sideways, its speed modulated at ``freq_hz``.

    ``speed`` is in texture widths per second, and the texture is as wide as
    the window. The texture tiles without seams, so it can drift any distance.
    """
    from psychopy import visual
    n = int(P.get("tex_px", 1024))
    rng = np.random.default_rng(P.get("seed", 0))
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :]
    f = np.hypot(fx, fy)
    f[0, 0] = 1.0
    spec = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * f ** (-P.get("beta", 2.0) / 2)
    spec[0, 0] = 0
    img = np.real(np.fft.ifft2(spec))
    img = np.clip(img / img.std() * P.get("contrast", 0.36), -1, 1)
    W = max(win.size)
    stim = visual.GratingStim(win, tex=img, size=(win.size[0], win.size[1]), sf=1.0 / W, units="pix",
                              interpolate=True, mask=None)
    fix = visual.ShapeStim(win, vertices="cross", size=12, fillColor="red", lineColor=None, units="pix")

    def draw(k):
        x = drift_position(k / refresh, P["speed"], P["freq_hz"], P.get("depth", 0.8), P.get("phase_rad", 0.0))
        stim.phase = (float(x) % 1.0, 0.0)
        stim.draw()
        if P.get("fixation", True):
            fix.draw()
    return draw


def build_series(win, P, refresh, root):
    """A disk whose luminance follows one value in [0, 1] per ``hold`` refreshes."""
    from psychopy import visual
    v = np.load(resolve(root, P["file"])).astype(float)
    hold = int(P.get("hold", 1))
    disk = visual.Circle(win, radius=P.get("radius_frac", 0.4) * win.size[1], units="pix", lineColor=None, edges=128)
    fix = visual.ShapeStim(win, vertices="cross", size=12, fillColor="red", lineColor=None, units="pix")
    state = {"rep": 0}

    def draw(k):
        row = v[state["rep"] % v.shape[0]] if v.ndim == 2 else v
        disk.fillColor = rgb(float(row[(k // hold) % row.size]))
        disk.draw()
        fix.draw()
    draw.set_rep = lambda r: state.update(rep=r)
    return draw


def build_movie_tag(win, P, refresh, root):
    """A looping movie under a black layer whose opacity follows the tag."""
    from psychopy import visual
    mov = visual.MovieStim(win, str(resolve(root, P["movie"])), size=win.size, units="pix", loop=True,
                           noAudio=True, autoStart=False)
    overlay = make_overlay(win, dict(freq_hz=P["freq_hz"], depth=P.get("depth", 0.5), color="black"), refresh)
    fix = visual.ShapeStim(win, vertices="cross", size=12, fillColor="red", lineColor=None, units="pix")

    def draw(k):
        if k == 0:
            mov.play()
        mov.draw()
        overlay(k)
        if P.get("fixation", True):
            fix.draw()
    draw.stop = mov.pause
    return draw


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("protocol", type=Path)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--screen", type=int, default=0)
    ap.add_argument("--size", type=int, nargs=2, default=None, help="window size when windowed")
    ap.add_argument("--monitor", default="testMonitor", help="Monitor Center name (gamma calibration)")
    ap.add_argument("--photodiode", action="store_true", help="draw the photodiode patch")
    ap.add_argument("--patch-px", type=int, default=90)
    ap.add_argument("--auto", action="store_true", help="start blocks and answer questions without keys")
    ap.add_argument("--wait-recorder", type=float, default=0.0,
                    help="wait up to this many seconds for an LSL consumer before starting")
    ap.add_argument("--use-display-refresh", action="store_true",
                    help="take the measured refresh rate when it differs from the protocol (sine tags only)")
    ap.add_argument("--settle", type=float, default=3.0, help="seconds between recorder connection and start")
    ap.add_argument("--blocks", default=None, help="comma-separated block labels or indices to run")
    ap.add_argument("--max-s", type=float, default=None, help="cut every trial to this many seconds (rehearsal)")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--volume", type=float, default=1.0)
    ap.add_argument("--pace", action="store_true",
                    help="time the frames by the clock at the protocol rate (rehearsal on a display without "
                         "a fixed refresh rate)")
    ap.add_argument("--out", type=Path, default=None, help="folder for the run log (default: next to protocol)")
    args = ap.parse_args(argv)

    proto = json.loads(args.protocol.read_text())
    R = float(proto["refresh_hz"])
    root = args.protocol.resolve().parent

    from pylsl import IRREGULAR_RATE, StreamInfo, StreamOutlet, local_clock
    from psychopy import prefs
    prefs.hardware["audioLib"] = ["ptb"]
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
    if args.pace:
        win.waitBlanking = False
        print(f"frames timed by the clock at {R:g} per second. For rehearsal only.")
    elif spread > 0.10:
        print("warning: the flip intervals vary. The window is not locked to the display refresh "
              "(windowed mode, variable refresh rate or hybrid graphics). Use --fullscreen on a "
              "display with a fixed refresh rate.")
    if not args.pace and not (abs(measured - R) / R < 0.01):
        msg = f"display runs at {measured:.2f} Hz and the protocol was made for {R:.2f} Hz"
        if not args.use_display_refresh:
            win.close()
            raise SystemExit(msg + ". Remake the protocol with --refresh, or pass --use-display-refresh.")
        R = float(round(measured))
        print(f"warning: {msg}. Running at {R:g} Hz, with sine tags sampled at that rate.")

    # choose blocks, expand to trials, build every stimulus before the first trial
    chosen = list(range(len(proto["blocks"])))
    if args.blocks:
        want = [w.strip() for w in args.blocks.split(",")]
        chosen = [i for i, b in enumerate(proto["blocks"]) if b["label"] in want or str(i) in want]
    trials = [(bi, r) for bi in chosen for r in range(int(proto["blocks"][bi].get("repeats", 1)))]
    if proto.get("shuffle"):
        rng = np.random.default_rng(proto.get("seed", 0))
        trials = [trials[i] for i in rng.permutation(len(trials))]
    draws, sounds, end_sounds = {}, {}, {}
    for bi in chosen:
        b = proto["blocks"][bi]
        P = b.get("paradigm")
        if P is None:
            draws[bi] = None
        elif P["kind"] == "frames":
            draws[bi] = build_frames(win, P, R, root)
        elif P["kind"] == "series":
            draws[bi] = build_series(win, P, R, root)
        elif P["kind"] == "movie_tag":
            draws[bi] = build_movie_tag(win, P, R, root)
        elif P["kind"] == "clip":
            draws[bi] = build_clip(win, P, R, root)
        elif P["kind"] == "drift":
            draws[bi] = build_drift(win, P, R, root)
        else:
            P = dict(P, refresh_hz=R)
            ns = SimpleNamespace(refresh=R, outlet=None, image=b.get("image"), base=b.get("base"),
                                 oddball=b.get("oddball"))
            for key in ("image", "base", "oddball"):
                v = getattr(ns, key)
                if v:
                    setattr(ns, key, str(resolve(root, v)))
            draws[bi] = build(win, P, win.size[1] / P["size"][1], ns)
        if b.get("audio") and not args.no_audio:
            from psychopy import sound
            files = b["audio"] if isinstance(b["audio"], list) else [b["audio"]]
            sounds[bi] = [sound.Sound(str(resolve(root, f)), volume=args.volume) for f in files]
        if b.get("end_audio") and not args.no_audio:
            from psychopy import sound
            end_sounds[bi] = sound.Sound(str(resolve(root, b["end_audio"])), volume=args.volume)

    fix = visual.ShapeStim(win, vertices="cross", size=12, fillColor="red", lineColor=None, units="pix")
    text = visual.TextStim(win, text="", color="white", height=24, wrapWidth=0.8 * win.size[0], units="pix")
    dim = visual.Circle(win, radius=10, units="pix", fillColor=[-1, -1, -1], lineColor=None, opacity=0.55, edges=64)
    px = args.patch_px
    patch = visual.Rect(win, width=px, height=px, units="pix", lineColor=None,
                        pos=(-win.size[0] / 2 + px / 2, -win.size[1] / 2 + px / 2))

    def draw_patch(on):
        if args.photodiode:
            patch.fillColor = [1, 1, 1] if on else [-1, -1, -1]
            patch.draw()

    def wait_key(message, keys=("space",)):
        text.text = message
        event.clearEvents()
        while True:
            text.draw()
            draw_patch(False)
            win.flip()
            got = event.getKeys(list(keys) + ["escape"])
            if "escape" in got:
                return None
            if got:
                return got[0]
            if args.auto:
                return keys[0]

    def rate(items):
        """Ask each rating on a mouse slider (0 to 100) confirmed with space.

        Returns a list of (key, value, seconds to confirm), or None on escape.
        """
        out = []
        win.mouseVisible = True
        for it in items:
            sl = visual.Slider(win, ticks=(0, 100), labels=(it["low"], it["high"]), granularity=0,
                               style="rating", size=(0.55 * win.size[0], 22), pos=(0, -0.06 * win.size[1]),
                               units="pix", color="white", fillColor="red", borderColor="white",
                               labelHeight=20, flip=False)
            q = visual.TextStim(win, text=it["question"], color="white", height=26, units="pix",
                                wrapWidth=0.8 * win.size[0], pos=(0, 0.12 * win.size[1]))
            hint = visual.TextStim(win, text="Click on the line, then press space.", color=[0.4, 0.4, 0.4],
                                   height=18, units="pix", pos=(0, -0.22 * win.size[1]))
            event.clearEvents()
            t0 = time.time()
            while True:
                q.draw(); sl.draw(); hint.draw()
                draw_patch(False)
                win.flip()
                got = event.getKeys(["space", "escape"])
                if "escape" in got:
                    win.mouseVisible = False
                    return None
                if args.auto:
                    out.append((it["key"], 50.0, 0.0))
                    break
                if "space" in got and sl.getRating() is not None:
                    out.append((it["key"], float(sl.getRating()), time.time() - t0))
                    break
        win.mouseVisible = False
        return out

    t_end = time.time() + args.wait_recorder
    while args.wait_recorder and not (mk.have_consumers() and fr.have_consumers()) and time.time() < t_end:
        text.text = "Waiting for the recorder"
        text.draw()
        win.flip()
    recording = mk.have_consumers() and fr.have_consumers()
    if not args.auto:
        if wait_key("The marker and frame streams are live." + NL + NL + "Start the recording now." + NL + NL
                    + ("A recorder is connected." if recording else "No recorder is connected yet.")
                    + NL + NL + "Press space to continue.") is None:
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

    pace = {"next": 0.0}

    def paced():
        """With --pace, hold the coming flip until one frame period after the last."""
        if args.pace:
            now = local_clock()
            if pace["next"] < now - 0.1:
                pace["next"] = now
            while local_clock() < pace["next"]:
                pass
            pace["next"] += 1.0 / R

    log = []
    send("session_start", protocol=proto.get("name", args.protocol.stem), refresh_hz=R,
         measured_refresh_hz=measured, photodiode=bool(args.photodiode), n_trials=len(trials),
         fullscreen=bool(args.fullscreen))
    aborted = False
    last_block = None
    H = win.size[1]
    if proto.get("intro") and wait_key(proto["intro"] + NL + NL + "Press space to start.") is None:
        trials, aborted = [], True
    every = int(proto.get("break_every") or 0)
    for ti, (bi, rep) in enumerate(trials):
        b = proto["blocks"][bi]
        P = b.get("paradigm") or dict(kind="rest")
        if every and ti and ti % every == 0:
            msg = proto.get("break_text", "Take a short break.").format(done=ti, total=len(trials))
            if wait_key(msg + NL + NL + "Press space to continue.") is None:
                aborted = True
                break
            last_block = None
        prompt = b.get("prompt", True)
        if bi != last_block and (b.get("text") or (prompt and not args.auto)) and (prompt or b.get("text")):
            if wait_key((b.get("text") or b["label"]) + NL + NL + "Press space to start.") is None:
                aborted = True
                break
        last_block = bi
        for _ in range(int(round(proto.get("iti_s", 2.0) * R))):       # blank, fixation, patch black
            fix.draw()
            draw_patch(False)
            paced()
            win.flip()
        dur = min(b["duration_s"], args.max_s) if args.max_s else b["duration_s"]
        n = int(round(dur * R))
        rng = np.random.default_rng(1000 + ti)
        seq = np.repeat(rng.integers(0, 2, n // 3 + 1), 3)[:n]         # patch holds each state for 3 frames
        seq[:3] = 1
        tags = b.get("tags") or {}
        freqs, phases = tags_of(P)
        freqs = tags.get("freqs_hz", freqs)
        phases = tags.get("phases_rad", phases if len(phases) == len(freqs) else [0.0] * len(freqs))
        targets = sorted(b["targets"][rep % len(b["targets"])]) if b.get("targets") else []
        cond = b.get("cond", {})
        if isinstance(cond, list):
            cond = cond[rep % len(cond)]
        draw = draws[bi]
        if hasattr(draw, "set_rep"):
            draw.set_rep(rep)
        snd = sounds[bi][rep % len(sounds[bi])] if bi in sounds else None
        event.clearEvents()
        k = 0
        for k in range(n):
            if draw is None:
                fix.draw()
            else:
                draw(k)
            hit = None
            for tg in targets:
                if tg[0] <= k < tg[0] + tg[4]:
                    dim.pos = (tg[1] * H, tg[2] * H)
                    dim.radius = tg[3] * H
                    dim.draw()
                    if k == tg[0]:
                        hit = tg
            draw_patch(bool(seq[k]))
            if k == 0 and snd is not None:
                snd.play(when=win.getFutureFlipTime(clock="ptb"))
            paced()
            win.callOnFlip(on_flip)
            win.flip()
            t = stamp["t"]
            fr.push_sample([float(ti), float(k), float(seq[k])], t)
            log.append((ti, k, int(seq[k]), t))
            if k == 0:
                send("trial_start", t, trial=ti, block=bi, rep=rep, label=b["label"], kind=P["kind"],
                     freqs_hz=freqs, phases_rad=phases, refresh_hz=R, n_frames=n,
                     im_hz=tags.get("im_hz", []), audio_hz=tags.get("audio_hz", []),
                     audio=bool(snd is not None), cond=cond)
            if hit is not None:
                send("target", t, trial=ti, frame=k, x=hit[1], y=hit[2])
            keys = event.getKeys()
            if "escape" in keys:
                aborted = True
                break
            for key in keys:
                send("key", trial=ti, frame=k, key=key)
        if snd is not None:
            snd.stop()
        if draw is not None and hasattr(draw, "stop"):
            draw.stop()
        fix.draw()
        draw_patch(False)
        win.callOnFlip(on_flip)
        win.flip()
        send("trial_end", stamp["t"], trial=ti, frames_shown=k + 1)
        if bi in end_sounds:
            end_sounds[bi].play()
        if aborted:
            break
        if b.get("ask"):
            ans = wait_key(b["ask"], keys=[str(d) for d in range(10)])
            if ans is None:
                aborted = True
                break
            send("response", trial=ti, answer=ans, n_targets=len(targets),
                 n_left=sum(1 for tg in targets if tg[1] < 0), n_right=sum(1 for tg in targets if tg[1] > 0))
        if b.get("rate"):
            got = rate(b["rate"])
            if got is None:
                aborted = True
                break
            for key, value, rt in got:
                send("rating", trial=ti, item=key, value=value, rt_s=round(rt, 3))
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
