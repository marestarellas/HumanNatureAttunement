#!/usr/bin/env python3
"""Build the spectral-exponent tracking task: shared stimuli and one protocol per participant.

    python make_onef.py onef --participant 01 --design replication --refresh 60

The first call renders the shared stimuli into ``<out>/stimuli`` (the series
and sound carriers in ``bank.npz``, six clips of 30 s at 60 frames per second
and their whole-frame measures in ``clips.npz``). Later calls reuse them and
write ``<out>/sub-<participant>_<design>.json``.

Designs (blocks of 36 trials, attention alternating from block to block)
    replication     12 blocks of the disk and white noise, as in Waschke et al. (2021)
    generalisation  12 blocks of rendered scenes with fire and water sounds
    combined        6 blocks of each kind, in pairs
    rehearsal       1 block of each kind
``--noise-blocks`` and ``--scene-blocks`` give any other split.

The script prints the trial counts, the session length and, per condition,
the exponent each nominal value delivers.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from HNA.experiment import onef


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--participant", default="00")
    ap.add_argument("--design", default="combined", choices=sorted(onef.DESIGNS))
    ap.add_argument("--noise-blocks", type=int, default=None)
    ap.add_argument("--scene-blocks", type=int, default=None)
    ap.add_argument("--refresh", type=float, default=60.0, help="60 or 120")
    ap.add_argument("--trials", type=int, default=36, help="trials per block")
    ap.add_argument("--resolution", type=int, nargs=2, default=[640, 360])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="seed of the shared stimuli")
    ap.add_argument("--no-clips", action="store_true", help="skip rendering (noise blocks only)")
    a = ap.parse_args()

    stim = a.out / "stimuli"
    stim.mkdir(parents=True, exist_ok=True)
    n_noise, n_scene = onef.DESIGNS[a.design]
    n_noise = a.noise_blocks if a.noise_blocks is not None else n_noise
    n_scene = a.scene_blocks if a.scene_blocks is not None else n_scene

    bank_path = stim / "bank.npz"
    if not bank_path.exists():
        onef.make_bank(bank_path, seed=a.seed)
        print(f"wrote {bank_path}")
        import soundfile as sf
        b = onef.load_bank(bank_path)
        for k in ("white", "fire", "water"):                      # ten seconds of each carrier, to listen to
            sf.write(str(stim / f"carrier_{k}.wav"), 0.2 * b[f"carrier_{k}"][:10 * onef.FS_A], onef.FS_A)
    if n_scene and not a.no_clips:
        from HNA.experiment.onef_stimuli import CLIPS, build_clips
        if not (stim / "clips.npz").exists() or any(not (stim / f"{c}.mp4").exists() for c in CLIPS):
            print("rendering clips (about 30 minutes each on one core) ...", flush=True)
            build_clips(stim, bank_path, tuple(a.resolution), seed=a.seed, workers=a.workers)
    bank = onef.load_bank(bank_path)
    if n_scene and "clip_plain_water_brightness" not in bank:
        raise SystemExit("scene blocks need the rendered clips. Run without --no-clips.")

    proto = onef.design(a.participant, n_noise, n_scene, a.refresh, a.trials, bank=bank)
    path = onef.save_protocol(proto, a.out / f"sub-{a.participant}_{a.design}.json")
    trials = onef.all_trials(proto)
    tm = proto["timing"]
    minutes = sum(t["dur_s"] + t["iti_s"] + tm["cue_to_onset_s"] for t in trials) / 60
    print(f"{path}: {len(proto['blocks'])} blocks, {len(trials)} trials, {minutes:.0f} min of trials, "
          f"{minutes + (len(proto['blocks']) - 1) * tm['break_s'] / 60:.0f} min with the shortest breaks")
    print("blocks:", " ".join(f"{b['kind'][0]}{b['attend'][0]}" for b in proto["blocks"]),
          "(n noise, s scene; v attend light, a attend sound)")
    cnt = Counter((t["cond_v"], t["attend"]) for t in trials)
    for (c, att), n in sorted(cnt.items()):
        print(f"  {c:13} attend {att:9} {n:4} trials")
    bv, ba = np.array([t["beta_v"] for t in trials]), np.array([t["beta_a"] for t in trials])
    print(f"correlation of light and sound exponents over trials: {np.corrcoef(bv, ba)[0, 1]:+.3f}")
    print("delivered exponent (mean, SD over trials) per nominal value")
    for c in sorted({t["cond_v"] for t in trials}):
        row = []
        for b in onef.BETAS:
            e = [t["exp_v"] for t in trials if t["cond_v"] == c and t["beta_v"] == b and t["exp_v"] is not None]
            row.append(f"{b}: {np.mean(e):.2f} ({np.std(e):.2f})" if e else f"{b}: none")
        print(f"  light {c:13} " + "  ".join(row))
    row = []
    for b in onef.BETAS:
        e = [t["exp_a"] for t in trials if t["beta_a"] == b]
        row.append(f"{b}: {np.mean(e):.2f} ({np.std(e):.2f})")
    print(f"  sound {'':13} " + "  ".join(row))


if __name__ == "__main__":
    main()
