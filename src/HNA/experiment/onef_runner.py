"""Run the spectral-exponent tracking task in PsychoPy with LSL timing streams.

The protocol comes from ``scripts/acquisition/make_onef.py`` (one JSON per
participant, next to a ``stimuli`` folder). The runner needs PsychoPy, numpy,
scipy, OpenCV and pylsl, which the PsychoPy standalone ships.

    "C:\\Program Files\\PsychoPy\\python.exe" scripts/presentation/onef_session.py onef/sub-01.json --fullscreen

A trial
    1. fixation for the interval between trials (2 to 3.25 s). Its last 0.5 s
       is the rest window of the analysis.
    2. the cross turns green for 0.25 s and white again
    3. 0.5 s after the cue, light and sound start together and run 4 to 4.5 s
    4. the attended stream holds one target, a sinusoidal modulation of 0.4 s
       at 6 to 7.5 Hz. Space within 0.15 to 1.5 s of its onset is a hit. A
       press before that makes the trial incorrect.
The depth of the target follows one staircase per attended modality and kind
of block (noise, scene), which holds the share of correct trials near 70%.
After each block the screen shows the percentage correct and a break of at
least one minute.

Timing streams are those of ``HNA.experiment.runner``: ``HNA_markers`` (JSON
events ``session_start``, ``block_start``, ``rest``, ``cue``, ``trial_start``,
``target``, ``key``, ``trial_end``, ``response``, ``block_end``,
``session_end``) and ``HNA_frames`` (trial number, frame number and photodiode
patch state at every stimulus flip). ``trial_start`` carries the whole trial
of the protocol and the target depth, so the recording alone tells what was
shown.

``--auto`` runs without a participant: a simulated observer presses the key
and the breaks are skipped. ``--max-trials`` shortens every block.

The light values are linear only on a display with a gamma table. Give the
calibrated monitor with ``--monitor``.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from . import onef

NL = chr(10)

TEXT = {
    "en": dict(
        start="The marker and frame streams are live." + NL + NL + "Start the recording now." + NL + NL
              + "{rec}" + NL + NL + "Press space to continue.",
        rec_yes="A recorder is connected.", rec_no="No recorder is connected yet.",
        welcome="A light and a sound will play together for a few seconds, again and again." + NL + NL
                + "Both waver irregularly. At some moment the one you attend to flutters regularly "
                  "for a short time. Press SPACE as fast as you can when you notice it." + NL + NL
                + "Keep your eyes on the cross in the centre. Blink between trials." + NL + NL
                + "Press space for a few practice trials.",
        attend_visual="Attend to the LIGHT." + NL + NL + "Press SPACE when the light flutters regularly. "
                      "Ignore the sound." + NL + NL + "Press space to start.",
        attend_auditory="Attend to the SOUND." + NL + NL + "Press SPACE when the sound flutters regularly. "
                        "Ignore the light." + NL + NL + "Press space to start.",
        practice_done="Practice finished. The task now gets harder and stays hard. Missing some targets "
                      "is expected." + NL + NL + "Press space to continue.",
        feedback="Block {i} of {n} finished." + NL + NL + "{pct:.0f}% correct." + NL + NL + "Take a break. {wait}",
        wait="You can continue in {s} s.", go="Press space to continue.",
        end="Finished. Thank you."),
    "fr": dict(
        start="Les flux de marqueurs et d'images sont actifs." + NL + NL + "Lancez l'enregistrement." + NL + NL
              + "{rec}" + NL + NL + "Appuyez sur espace pour continuer.",
        rec_yes="Un enregistreur est connecté.", rec_no="Aucun enregistreur connecté pour l'instant.",
        welcome="Une lumière et un son seront présentés ensemble pendant quelques secondes, à plusieurs reprises."
                + NL + NL + "Les deux varient de façon irrégulière. À un moment, celui auquel vous prêtez attention "
                  "oscille régulièrement pendant un court instant. Appuyez sur ESPACE le plus vite possible "
                  "quand vous le remarquez." + NL + NL
                + "Gardez les yeux sur la croix au centre. Clignez des yeux entre les essais." + NL + NL
                + "Appuyez sur espace pour quelques essais de pratique.",
        attend_visual="Prêtez attention à la LUMIÈRE." + NL + NL + "Appuyez sur ESPACE quand la lumière oscille "
                      "régulièrement. Ignorez le son." + NL + NL + "Appuyez sur espace pour commencer.",
        attend_auditory="Prêtez attention au SON." + NL + NL + "Appuyez sur ESPACE quand le son oscille "
                        "régulièrement. Ignorez la lumière." + NL + NL + "Appuyez sur espace pour commencer.",
        practice_done="Pratique terminée. La tâche devient plus difficile et le reste. Il est normal de manquer "
                      "des cibles." + NL + NL + "Appuyez sur espace pour continuer.",
        feedback="Bloc {i} sur {n} terminé." + NL + NL + "{pct:.0f} % de réponses correctes." + NL + NL
                 + "Prenez une pause. {wait}",
        wait="Vous pourrez continuer dans {s} s.", go="Appuyez sur espace pour continuer.",
        end="Terminé. Merci."),
}


def score_trial(presses, onset_s: float, window=(0.15, 1.5)) -> dict:
    """Hit, false alarm and response time from the key presses of a trial (s from stimulus onset)."""
    presses = sorted(presses)
    early = [p for p in presses if p < onset_s + window[0]]
    hits = [p for p in presses if onset_s + window[0] <= p <= onset_s + window[1]]
    return dict(hit=bool(hits), false_alarm=bool(early), correct=bool(hits) and not early,
                rt_s=round(hits[0] - onset_s, 4) if hits else None)


class ClipReader:
    """Frames of the rendered clips, read by index."""

    def __init__(self, root: Path, clips: dict):
        import cv2
        self.cv2 = cv2
        self.caps = {}
        for name, rel in clips.items():
            p = Path(rel) if Path(rel).is_absolute() else root / rel
            if p.exists():
                self.caps[name] = cv2.VideoCapture(str(p))

    def read(self, name: str, start: int, n: int) -> list:
        cap = self.caps[name]
        cap.set(self.cv2.CAP_PROP_POS_FRAMES, start)
        out = []
        for _ in range(n):
            ok, fr = cap.read()
            if not ok:
                break
            out.append(np.ascontiguousarray(fr[::-1, :, ::-1]))  # RGB, bottom row first, as OpenGL stores it
        if not out:
            raise RuntimeError(f"clip {name} gave no frame at {start}")
        while len(out) < n:
            out.append(out[-1])
        return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("protocol", type=Path)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--screen", type=int, default=0)
    ap.add_argument("--size", type=int, nargs=2, default=[960, 540], help="window size when windowed")
    ap.add_argument("--monitor", default="testMonitor", help="Monitor Center name (gamma calibration)")
    ap.add_argument("--lang", default="en", choices=sorted(TEXT))
    ap.add_argument("--photodiode", action="store_true", help="draw the photodiode patch")
    ap.add_argument("--patch-px", type=int, default=90)
    ap.add_argument("--auto", action="store_true", help="simulated observer, no breaks, no key waits")
    ap.add_argument("--blocks", default=None, help="comma-separated block indices to run")
    ap.add_argument("--max-trials", type=int, default=None, help="trials per block (rehearsal)")
    ap.add_argument("--skip-practice", action="store_true")
    ap.add_argument("--break-s", type=float, default=None, help="shortest break between blocks")
    ap.add_argument("--wait-recorder", type=float, default=0.0)
    ap.add_argument("--settle", type=float, default=3.0, help="seconds between recorder connection and start")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--volume", type=float, default=1.0)
    ap.add_argument("--use-display-refresh", action="store_true",
                    help="take the measured refresh rate (rounded to a multiple of 60 Hz) when it differs "
                         "from the protocol")
    ap.add_argument("--pace", action="store_true",
                    help="time the frames by the clock at 60 per second (rehearsal on a display without a "
                         "fixed refresh rate)")
    ap.add_argument("--out", type=Path, default=None, help="folder for the logs (default: next to protocol)")
    args = ap.parse_args(argv)

    proto = json.loads(args.protocol.read_text())
    root = args.protocol.resolve().parent
    R = float(proto["refresh_hz"])
    T = TEXT[args.lang]
    tm = proto["timing"]
    bank = onef.load_bank(root / proto["bank"])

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
    fr_out = StreamOutlet(finfo)

    def send(ev, t=None, **kw):
        mk.push_sample([json.dumps(dict(ev=ev, **kw))], t if t is not None else local_clock())

    win = visual.Window(size=args.size, fullscr=args.fullscreen, screen=args.screen, units="pix",
                        color=[-1, -1, -1], colorSpace="rgb", monitor=args.monitor, allowGUI=False,
                        waitBlanking=True)
    win.mouseVisible = False
    for _ in range(60):
        win.flip()
    stamps = np.array([win.flip() for _ in range(300)])
    iv = np.diff(stamps)
    measured = float(1.0 / np.median(iv))
    spread = float(iv.std() / np.median(iv))
    print(f"display refresh {measured:.3f} Hz (flip interval SD {100 * spread:.1f}% of a frame), protocol {R:.3f} Hz")
    if args.pace:
        R = onef.FPS_V
        win.waitBlanking = False
        print("frames timed by the clock at 60 per second. For rehearsal only.")
    elif spread > 0.10:
        print("warning: the flip intervals vary. Use --fullscreen on a display with a fixed refresh rate, "
              "or --pace for a rehearsal.")
    if not args.pace and not (abs(measured - R) / R < 0.01):
        msg = f"display runs at {measured:.2f} Hz and the protocol was made for {R:.2f} Hz"
        if not args.use_display_refresh:
            win.close()
            raise SystemExit(msg + ". Remake the protocol with --refresh, or pass --use-display-refresh.")
        R = float(round(measured / onef.FPS_V) * onef.FPS_V)
        if R <= 0:
            win.close()
            raise SystemExit(msg + ", below the frame rate of the stimuli.")
        print(f"warning: {msg}. Running at {R:g} Hz, each stimulus frame held for {int(R / onef.FPS_V)} refreshes.")
    hold = int(round(R / onef.FPS_V))

    W, H = win.size
    clips = ClipReader(root, proto.get("clips", {}))
    disk = visual.Circle(win, radius=0.4 * H, units="pix", lineColor=None, edges=128)
    image = None
    veil = visual.Rect(win, width=W, height=H, units="pix", fillColor=[-1, -1, -1], lineColor=None)
    fix_bg = visual.ShapeStim(win, vertices="cross", size=18, fillColor=[-1, -1, -1], lineColor=None, units="pix")
    fix = visual.ShapeStim(win, vertices="cross", size=12, fillColor=[1, 1, 1], lineColor=None, units="pix")
    text = visual.TextStim(win, text="", color="white", height=24, wrapWidth=0.8 * W, units="pix")
    px = args.patch_px
    patch = visual.Rect(win, width=px, height=px, units="pix", lineColor=None,
                        pos=(-W / 2 + px / 2, -H / 2 + px / 2))

    def draw_fix(colour=(1, 1, 1)):
        fix_bg.draw()
        fix.fillColor = list(colour)
        fix.draw()

    def draw_patch(on):
        if args.photodiode:
            patch.fillColor = [1, 1, 1] if on else [-1, -1, -1]
            patch.draw()

    def wait_key(message, keys=("space",), min_s=0.0, countdown=None):
        event.clearEvents()
        t0 = time.time()
        while True:
            left = min_s - (time.time() - t0)
            text.text = message if countdown is None else message.format(
                wait=T["wait"].format(s=int(np.ceil(left))) if left > 0 else T["go"])
            text.draw()
            draw_patch(False)
            win.flip()
            got = event.getKeys(list(keys) + ["escape"])
            if "escape" in got:
                return None
            if args.auto or (got and left <= 0):
                return keys[0]

    t_end = time.time() + args.wait_recorder
    while args.wait_recorder and not (mk.have_consumers() and fr_out.have_consumers()) and time.time() < t_end:
        text.text = "Waiting for the recorder"
        text.draw()
        win.flip()
    recording = mk.have_consumers() and fr_out.have_consumers()
    if not args.auto:
        if wait_key(T["start"].format(rec=T["rec_yes"] if recording else T["rec_no"])) is None:
            win.close()
            core.quit()
        recording = mk.have_consumers() and fr_out.have_consumers()
    t_end = time.time() + args.settle
    while time.time() < t_end:
        win.flip()
    print("recorder connected" if recording else "warning: no LSL consumer on the marker and frame streams")

    stamp = {"t": 0.0}

    def on_flip():
        stamp["t"] = local_clock()

    pace = {"next": 0.0}

    def flip():
        if args.pace:                                       # hold every frame for 1/60 s by the clock
            now = local_clock()
            if pace["next"] < now - 0.1:
                pace["next"] = now
            while local_clock() < pace["next"]:
                pass
            pace["next"] += 1.0 / onef.FPS_V
        win.callOnFlip(on_flip)
        win.flip()
        return stamp["t"]

    def put_frame(fr):
        """Write a frame into the texture of the image. The stimulus class takes
        about 10 ms to accept a new array, and this call takes about 1 ms."""
        import ctypes
        from pyglet import gl as GL
        GL.glBindTexture(GL.GL_TEXTURE_2D, image._texID)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, fr.shape[1], fr.shape[0], GL.GL_RGB, GL.GL_UNSIGNED_BYTE,
                           fr.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))

    sc = proto["staircase"]
    stairs = {}
    observer = onef.SimObserver(seed=proto.get("seed", 0)) if args.auto else None
    rows, frame_log = [], []
    state = dict(ti=0, aborted=False)
    rng = np.random.default_rng(proto.get("seed", 0) + 7)

    def run_trial(tr, practice=False):
        nonlocal image
        ti = state["ti"]
        state["ti"] += 1
        mod = tr["target"]["modality"]
        key_ = (mod, "scene" if tr["cond_v"] != "disk" else "noise")
        st = stairs.setdefault(key_, onef.Staircase(sc["start"], sc["step_db"], sc["target"], sc["lo"], sc["hi"]))
        depth = 1.0 if practice else st.depth
        # everything the trial needs, made while the cross is on screen
        draw_fix()
        draw_patch(False)
        t_iti = flip()
        vis = onef.trial_visual(bank, tr, depth if mod == "visual" else None)
        n = vis.size * hold
        snd = None
        if not args.no_audio:
            from psychopy import sound
            a = onef.trial_audio(bank, tr, depth if mod == "auditory" else None)
            snd = sound.Sound(value=np.c_[a, a], sampleRate=onef.FS_A, stereo=True, volume=args.volume)
        frames = None
        if tr["cond_v"] != "disk":
            frames = clips.read(onef.clip_name(tr), tr["start_v"], vis.size)
            if image is None:
                h, w = frames[0].shape[:2]
                s = min(W / w, H / h)
                from PIL import Image
                image = visual.ImageStim(win, image=Image.fromarray(frames[0][::-1]), size=(w * s, h * s),
                                         units="pix", interpolate=True)
        press = observer.respond(mod, depth, tr["target"]["onset_s"]) if observer else None
        seq = np.repeat(rng.integers(0, 2, n // 3 + 1), 3)[:n]
        seq[:3] = 1
        # interval between trials, with its last part as the rest window
        n_rest, n_cue = int(round(tm["rest_s"] * R)), int(round(tm["cue_s"] * R))
        n_pre = int(round(tm["cue_to_onset_s"] * R))
        while local_clock() - t_iti < tr["iti_s"] - tm["rest_s"]:
            draw_fix()
            draw_patch(False)
            flip()
        for k in range(n_rest):
            draw_fix()
            draw_patch(False)
            t = flip()
            if k == 0:
                send("rest", t, trial=ti, duration_s=tm["rest_s"])
        for k in range(n_pre):
            draw_fix((-1, 1, -1) if k < n_cue else (1, 1, 1))
            draw_patch(False)
            t = flip()
            if k == 0:
                send("cue", t, trial=ti)
        event.clearEvents()
        presses, t0 = [], None
        k_target = int(round(tr["target"]["onset_s"] * R))
        n_post = max(0, int(round((tr["target"]["onset_s"] + tm["response_window_s"][1]) * R)) - n)
        for k in range(n + n_post):
            if k < n:
                j = k // hold
                if frames is None:
                    disk.fillColor = [2.0 * float(vis[j]) - 1.0] * 3
                    disk.draw()
                else:
                    if k % hold == 0:
                        put_frame(frames[j])
                    image.draw()
                    g = float(vis[j])
                    if g < 0.999:
                        veil.opacity = 1.0 - g
                        veil.draw()
                draw_patch(bool(seq[k]))
            else:
                draw_patch(False)
            draw_fix()
            if k == 0 and snd is not None:
                snd.play(when=win.getFutureFlipTime(clock="ptb"))
            t = flip()
            if k == 0:
                t0 = t
                send("trial_start", t, trial=ti, block=tr["block"], label=f"onef_{tr['cond_v']}", part="onef",
                     kind="onef", freqs_hz=[], phases_rad=[], refresh_hz=R, n_frames=n, audio=snd is not None,
                     cond=dict(tr, depth=round(depth, 4), practice=bool(practice)))
            if k < n:
                fr_out.push_sample([float(ti), float(k), float(seq[k])], t)
                frame_log.append((ti, k, int(seq[k]), t))
            if k == k_target:
                send("target", t, trial=ti, frame=k, modality=mod, depth=round(depth, 4),
                     freq_hz=tr["target"]["freq_hz"])
            if k == n - 1:
                send("trial_end", t, trial=ti, frames_shown=n)
                if snd is not None:
                    snd.stop()
            if press is not None and t - t0 >= press:
                presses.append(t - t0)
                send("key", t, trial=ti, frame=k, key="space", simulated=True)
                press = None
            keys = event.getKeys(["space", "escape"])
            if "escape" in keys:
                state["aborted"] = True
                send("trial_end", t, trial=ti, frames_shown=min(k + 1, n), aborted=True)
                if snd is not None:
                    snd.stop()
                return None
            if "space" in keys:
                presses.append(t - t0)
                send("key", t, trial=ti, frame=k, key="space")
        res = score_trial(presses, tr["target"]["onset_s"], tm["response_window_s"])
        if not practice:
            st.update(res["correct"])
        send("response", trial=ti, answer="1" if res["hit"] else "0", depth=round(depth, 4), **res)
        row = dict(trial=ti, index=tr["index"], block=tr["block"], kind=tr["kind"], attend=tr["attend"],
                   cond_v=tr["cond_v"], scene=tr.get("scene"), carrier_a=tr["carrier_a"], beta_v=tr["beta_v"],
                   beta_a=tr["beta_a"], exp_v=tr.get("exp_v"), exp_a=tr.get("exp_a"), dur_s=tr["dur_s"],
                   target_onset_s=tr["target"]["onset_s"], target_hz=tr["target"]["freq_hz"],
                   depth=round(depth, 4), n_presses=len(presses), t_onset_lsl=t0, **res)
        rows.append(row)
        return row

    def save():
        out = args.out or root
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{args.protocol.stem}.{time.strftime('%Y%m%d-%H%M%S')}"
        if rows:
            with open(out / f"{stem}.behaviour.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        with open(out / f"{stem}.frames.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["trial", "frame", "patch", "flip_lsl_s"])
            w.writerows(frame_log)
        (out / f"{stem}.staircases.json").write_text(json.dumps(
            {f"{m}_{k}": dict(depth=s.depth, history=s.history) for (m, k), s in stairs.items()}, indent=1))
        return out / f"{stem}.behaviour.csv"

    send("session_start", protocol="onef", participant=proto.get("participant"), refresh_hz=R,
         measured_refresh_hz=measured, photodiode=bool(args.photodiode), fullscreen=bool(args.fullscreen),
         auto=bool(args.auto))
    chosen = [b for b in proto["blocks"]
              if args.blocks is None or str(b["index"]) in [x.strip() for x in args.blocks.split(",")]]
    try:
        if not args.skip_practice and proto.get("practice"):
            if wait_key(T["welcome"]) is None:
                state["aborted"] = True
            last = None
            for tr in proto["practice"][:args.max_trials and 2 * args.max_trials]:
                if state["aborted"]:
                    break
                if tr["attend"] != last:
                    if wait_key(T[f"attend_{tr['attend']}"]) is None:
                        state["aborted"] = True
                        break
                    last = tr["attend"]
                run_trial(tr, practice=True)
            if not state["aborted"] and wait_key(T["practice_done"]) is None:
                state["aborted"] = True
        for bi, b in enumerate(chosen):
            if state["aborted"]:
                break
            if wait_key(T[f"attend_{b['attend']}"]) is None:
                state["aborted"] = True
                break
            send("block_start", block=b["index"], kind=b["kind"], attend=b["attend"])
            got = []
            for tr in b["trials"][:args.max_trials]:
                r = run_trial(tr)
                if r is None:
                    break
                got.append(r)
            pct = 100.0 * np.mean([r["correct"] for r in got]) if got else 0.0
            send("block_end", block=b["index"], percent_correct=round(float(pct), 1), n=len(got))
            print(f"block {b['index']} ({b['kind']}, attend {b['attend']}): {pct:.0f}% correct, depths "
                  + ", ".join(f"{m} {k} {s.depth:.3f}" for (m, k), s in stairs.items()), flush=True)
            if state["aborted"]:
                break
            brk = tm["break_s"] if args.break_s is None else args.break_s
            last_block = bi == len(chosen) - 1
            if wait_key(T["feedback"].format(i=bi + 1, n=len(chosen), pct=pct, wait="{wait}"),
                        min_s=0.0 if (args.auto or last_block) else brk, countdown=True) is None:
                state["aborted"] = True
    finally:
        send("session_end", aborted=state["aborted"])
        for _ in range(int(R * 0.5)):
            win.flip()
        path = save()
        win.close()
    a = np.array(frame_log)
    drops = 0
    if a.size:
        for ti in np.unique(a[:, 0]):
            d = np.diff(a[a[:, 0] == ti, 3])
            drops += int(np.sum(d > 1.5 / R))
    print(f"{len(rows)} trials, {len(frame_log)} stimulus frames, {drops} dropped; behaviour {path}")
    core.quit()


if __name__ == "__main__":
    main()
