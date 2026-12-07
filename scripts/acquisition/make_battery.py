#!/usr/bin/env python3
"""Build the frequency-tagging battery: stimulus files and the session protocol.

    python make_battery.py out_dir --assets rendered_clips --refresh 60

The battery runs from standard tagging to naturalistic stimulus statistics.

1. rest             eyes closed and eyes open, 60 s each
2. ssvep            flicker at four frame-locked frequencies, and pattern reversal
3. assr             a 500 Hz tone with 40 Hz amplitude modulation, and with two
                    rates (37 and 43 Hz) for the auditory difference frequency
4. attention        two patches at 7.5 and 12 Hz, attend left or right, count dimmings
5. intermodulation  the two halves of a 1/f texture at 6 and 7.5 Hz
6. hft              hierarchical frequency tagging (Gordon et al. 2017): SWIFT
                    image cycles at 1.2 Hz under a 12 Hz contrast modulation,
                    with high and low certainty about the next image
7. scenes           rendered sea and tree clips with light and motion tagged at
                    7.5 and 5 Hz, then with the two frequencies exchanged
8. onef             light and sound with 1/f^x amplitude spectra, x from 0 to 3,
                    attend light or sound (Waschke et al. 2021)
9. onef_scenes      rendered sea whose chop follows 1/f^x noise, x = 0, 1, 2

``--assets`` holds the rendered clips: ``sea_views/eye_level.mp4``,
``tree_examples/single_tree_breeze.mp4``, ``fire_examples/campfire_natural.mp4``
and ``driver_examples_v2/chop_beta{0,1,2}.mp4`` (30 frames per second).
``--only`` builds a subset, and ``--short`` cuts every duration for a rehearsal.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from HNA.generation import battery as B
from HNA.generation import tagging as tg

PARTS = ["rest", "ssvep", "assr", "attention", "intermodulation", "hft", "scenes", "onef", "onef_scenes"]


def write_wav(path, x, fs=48000):
    import soundfile as sf
    sf.write(str(path), np.c_[x, x], fs, subtype="PCM_16")


def grey_square(path, frame, box, side=256):
    import cv2
    from HNA.generation.video_io import iter_frames_rgb
    for k, fr in enumerate(iter_frames_rgb(path)):
        if k == frame:
            x0, y0, s = box
            g = cv2.cvtColor(np.ascontiguousarray(fr[y0:y0 + s, x0:x0 + s]), cv2.COLOR_RGB2GRAY)
            g = cv2.resize(g, (side, side), interpolation=cv2.INTER_AREA).astype(float) / 255
            return np.clip((g - g.mean()) / g.std() * 0.18 + 0.5, 0, 1)
    raise ValueError(f"{path} has no frame {frame}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--refresh", type=float, default=60.0, help="60 or 120")
    ap.add_argument("--only", default=None, help="comma-separated parts")
    ap.add_argument("--short", action="store_true", help="short durations for a rehearsal")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    R = a.refresh
    if R % 30:
        raise SystemExit("the battery needs a refresh rate that is a multiple of 30 Hz")
    parts = a.only.split(",") if a.only else PARTS
    k = 0.2 if a.short else 1.0                              # duration factor
    stim = a.out / "stimuli"
    stim.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    size = (960, 540)
    base = dict(size=size, refresh_hz=R)
    look = "Keep your eyes on the red cross. Blink between trials."
    blocks, notes = [], {}

    if "rest" in parts:
        blocks += [dict(label="rest_eyes_closed", part="rest", duration_s=60 * k, cond=dict(eyes="closed"),
                        text="Close your eyes and stay relaxed for one minute. A tone marks the end.",
                        end_audio="stimuli/beep.wav"),
                   dict(label="rest_eyes_open", part="rest", duration_s=60 * k, cond=dict(eyes="open"),
                        text="Eyes open, on the red cross, for one minute.")]
        write_wav(stim / "beep.wav", B.am_tone(0.4, [0.0], carrier_hz=440.0, depth=0.0, level=0.15))

    if "ssvep" in parts:
        for i, f in enumerate((7.5, 10.0, 12.0, 15.0)):
            blocks.append(dict(label=f"ssvep_flicker_{f:g}Hz", part="ssvep", duration_s=12 * k, repeats=2,
                               text=look if i == 0 else None, cond=dict(freq_hz=f),
                               paradigm=tg.Flicker(target=tg.Target(f), radius_frac=0.42, **base).to_dict()))
        blocks.append(dict(label="ssvep_checkerboard_7.5Hz", part="ssvep", duration_s=12 * k, repeats=2,
                           paradigm=tg.Checkerboard(reversal_hz=7.5, **base).to_dict()))

    if "assr" in parts:
        dur = 30 * k
        write_wav(stim / "assr_40.wav", B.am_tone(dur, [40.0]))
        write_wav(stim / "assr_37_43.wav", B.am_tone(dur, [37.0, 43.0]))
        listen = "Listen to the sound. Keep your eyes on the red cross."
        blocks += [dict(label="assr_40Hz", part="assr", duration_s=dur, repeats=2, text=listen,
                        audio="stimuli/assr_40.wav", tags=dict(freqs_hz=[], audio_hz=[40.0])),
                   dict(label="assr_37_43Hz", part="assr", duration_s=dur, repeats=2,
                        audio="stimuli/assr_37_43.wav", tags=dict(freqs_hz=[], audio_hz=[37.0, 43.0], im_hz=[6.0]))]

    if "attention" in parts:
        dur, reps = 20 * k, 4
        hemi = tg.Hemifield(f_left=7.5, f_right=12.0, **base)
        x = hemi.offset_frac * size[0] / size[1]
        n = int(dur * R)
        for side in ("left", "right"):
            targets = []
            for _ in range(reps):
                tl = []
                for s in (-1, 1):
                    slots = np.arange(int(1.0 * R), max(n - int(R), int(1.0 * R) + 1), int(0.9 * R))
                    for f0 in sorted(rng.choice(slots, size=min(int(rng.integers(1, 4)), slots.size),
                                                replace=False)):
                        tl.append([int(f0 + rng.integers(0, int(0.3 * R))), s * x, 0.0, hemi.radius_frac,
                                   int(0.2 * R)])
                targets.append(tl)
            blocks.append(dict(label=f"attention_{side}", part="attention", duration_s=dur, repeats=reps,
                               text=f"Eyes on the red cross. Attend to the {side.upper()} patch and count how "
                                    "often it dims. Ignore the other patch.",
                               ask=f"How many times did the {side} patch dim? Press a digit.",
                               targets=targets, cond=dict(attend=side, f_left=7.5, f_right=12.0),
                               paradigm=tg.Hemifield(f_left=7.5, f_right=12.0, cue=side, **base).to_dict()))

    if "intermodulation" in parts:
        f1, f2 = 6.0, 7.5
        im = B.im_frequencies(f1, f2)
        im = {n: f for n, f in im.items() if "+" in n or "-" in n}
        blocks.append(dict(label="intermodulation_halves", part="intermodulation", duration_s=30 * k, repeats=2,
                           text=look, tags=dict(freqs_hz=[f1, f2], im_hz=sorted(im.values())),
                           cond=dict(f1=f1, f2=f2, im=im),
                           paradigm=tg.Intermodulation(f1=f1, f2=f2, **base).to_dict()))
        import cv2
        tex = tg._natural_texture(size, 0)
        tex = tex if tex.ndim == 3 else np.repeat(tex[..., None], 3, axis=2)
        cv2.imwrite(str(stim / "im_texture.png"), (np.clip(tex, 0, 1) * 255).astype(np.uint8)[..., ::-1])
        blocks[-1]["image"] = "stimuli/im_texture.png"

    if "hft" in parts:
        f_swift, f_ssvep = 1.2, 12.0
        n_cyc_frames = int(round(R / f_swift))
        tree = grey_square(a.assets / "tree_examples/single_tree_breeze.mp4", 100, (105, 0, 270))
        fire = grey_square(a.assets / "fire_examples/campfire_natural.mp4", 100, (150, 50, 190))
        cyc = B.hft_cycles(tree, fire, n_cyc_frames, seed=a.seed + 1)
        np.save(stim / "hft_frames.npy", cyc.reshape(-1, *cyc.shape[2:]))
        n_cycles = int(round(50 * k * f_swift))
        rows, cond = [], []
        for p_tree, count in ((0.9, "tree"), (0.5, "tree"), (0.1, "fire"), (0.5, "fire")):
            n_tree = int(round(p_tree * n_cycles))
            order = rng.permutation(np.r_[np.zeros(n_tree, int), np.ones(n_cycles - n_tree, int)])
            rows.append(np.concatenate([o * n_cyc_frames + np.arange(n_cyc_frames) for o in order]))
            cond.append(dict(certainty=max(p_tree, 1 - p_tree), p_tree=p_tree, n_tree=n_tree,
                             n_fire=n_cycles - n_tree, count=count))
        np.save(stim / "hft_index.npy", np.stack(rows))
        im = B.im_frequencies(f_swift, f_ssvep, order=3, f_max=30)
        im = {n: f for n, f in im.items() if ("+" in n or "-" in n) and 8 < f < 16}
        blocks.append(dict(label="hft", part="hft", duration_s=n_cycles / f_swift, repeats=4, cond=cond,
                           text="A tree or a fire appears briefly in the noise, again and again. Count the "
                                "trees in trials 1 and 2 and the fires in trials 3 and 4. Eyes on the red cross.",
                           ask="Last digit of your count? Press a digit.",
                           tags=dict(freqs_hz=[f_swift, f_ssvep], im_hz=sorted(im.values())),
                           paradigm=dict(kind="frames", file="stimuli/hft_frames.npy", index="stimuli/hft_index.npy",
                                         hold=1, scale=0.9,
                                         overlay=dict(freq_hz=f_ssvep, depth=0.7, color="grey"))))
        notes["hft"] = dict(swift_hz=f_swift, ssvep_hz=f_ssvep, frames_per_cycle=n_cyc_frames, im=im)

    if "scenes" in parts:
        dur = 20 * k
        clips = dict(sea="sea_views/eye_level.mp4", tree="tree_examples/single_tree_breeze.mp4")
        first = True
        for name, src in clips.items():
            for light, motion in ((7.5, 5.0), (5.0, 7.5)):
                out = stim / f"scene_{name}_light{light:g}_motion{motion:g}.npy"
                r = B.tag_scene(a.assets / src, out, dur, light_hz=light, motion_hz=motion, start_s=5.0)
                Path(out).with_suffix(".mp4").unlink(missing_ok=True)
                notes[out.stem] = {key: (round(v["peak_hz"], 3), round(v["snr_db"], 1))
                                   for key, v in r.items() if isinstance(v, dict)}
                blocks.append(dict(label=out.stem, part="scenes", duration_s=dur, repeats=1,
                                   text="Watch the scene. Keep your eyes on the red cross." if first else None,
                                   tags=dict(freqs_hz=[light, motion]),
                                   cond=dict(clip=name, light_hz=light, motion_hz=motion),
                                   paradigm=dict(kind="frames", file=f"stimuli/{out.name}", hold=int(R // 30),
                                                 loop=False)))
                first = False

    if "onef" in parts:
        dur, betas = 12 * k, [0, 1, 2, 3]
        n = int(round(dur * R))
        fs_a = 1000.0
        for att in ("visual", "auditory"):
            bv = np.r_[betas, betas]
            ba = np.r_[np.roll(betas, 1), np.roll(betas, 2)]             # every pair differs, exponents uncorrelated
            order = rng.permutation(8)
            series, wavs, cond = [], [], []
            for j, i in enumerate(order):
                flutter = bool(j % 2)
                onset = float(rng.uniform(0.4, 0.8) * dur)
                v = B.powerlaw_modulator(n, R, float(bv[i]), seed=100 + 10 * j + (att == "auditory"), lo=0.5, hi=1.0)
                m = B.powerlaw_modulator(int(dur * fs_a), fs_a, float(ba[i]), f_hi=100.0,
                                         seed=500 + 10 * j + (att == "auditory"), lo=0.05, hi=1.0)
                if flutter and att == "visual":
                    v = B.add_flutter(v, R, onset)
                if flutter and att == "auditory":
                    m = B.add_flutter(m, fs_a, onset, depth=0.8)
                series.append(v)
                w = f"onef_{att}_{j}.wav"
                write_wav(stim / w, B.powerlaw_am_noise(m, fs_a, seed=900 + j))
                wavs.append(f"stimuli/{w}")
                cond.append(dict(attend=att, beta_visual=int(bv[i]), beta_auditory=int(ba[i]), flutter=flutter,
                                 flutter_onset_s=round(onset, 2) if flutter else None))
            np.save(stim / f"onef_{att}_series.npy", np.stack(series))
            what = "LIGHT" if att == "visual" else "SOUND"
            blocks.append(dict(label=f"onef_attend_{att}", part="onef", duration_s=dur, repeats=8, cond=cond,
                               audio=wavs, tags=dict(freqs_hz=[]),
                               text=f"The disk flickers and a noise plays. Attend to the {what}. In some trials "
                                    f"the {what.lower()} flutters briefly. Eyes on the red cross.",
                               ask=f"Did the {what.lower()} flutter? Press 1 for yes, 0 for no.",
                               paradigm=dict(kind="series", file=f"stimuli/onef_{att}_series.npy", hold=1,
                                             radius_frac=0.4)))

    if "onef_scenes" in parts:
        dur = 24 * k
        for i, beta in enumerate((0, 1, 2)):
            out = stim / f"sea_chop_beta{beta}.npy"
            B.clip_to_npy(a.assets / f"driver_examples_v2/chop_beta{beta}.mp4", out, duration_s=dur, start_s=5.0)
            blocks.append(dict(label=out.stem, part="onef_scenes", duration_s=dur, repeats=1,
                               text="Watch the sea. Keep your eyes on the red cross." if i == 0 else None,
                               tags=dict(freqs_hz=[]), cond=dict(beta_motion=beta),
                               paradigm=dict(kind="frames", file=f"stimuli/{out.name}", hold=int(R // 30),
                                             loop=False)))

    blocks = [{key: v for key, v in b.items() if v is not None} for b in blocks]
    proto = dict(name="battery_short" if a.short else "battery", refresh_hz=R, size=list(size), iti_s=2.5,
                 blocks=blocks, notes=notes)
    (a.out / "battery.json").write_text(json.dumps(proto, indent=1, default=float))
    print(f"{'part':16} {'trials':>6} {'minutes':>8}")
    total = 0.0
    for part in PARTS:
        bs = [b for b in blocks if b["part"] == part]
        if bs:
            t = sum((b["duration_s"] + proto["iti_s"]) * b.get("repeats", 1) for b in bs) / 60
            total += t
            print(f"{part:16} {sum(b.get('repeats', 1) for b in bs):>6} {t:>8.1f}")
    print(f"{'total':16} {sum(b.get('repeats', 1) for b in blocks):>6} {total:>8.1f}")
    for key, v in notes.items():
        print(key, v)
    print(a.out / "battery.json")


if __name__ == "__main__":
    main()
