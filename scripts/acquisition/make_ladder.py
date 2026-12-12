#!/usr/bin/env python3
"""Build the frequency ladder: shared clips and the two protocols of a participant.

    python make_ladder.py experiments/ladder --participant 01 --refresh 60
    python make_ladder.py experiments/ladder --participant 01 --paced

The first call renders the clips into ``<out>/stimuli`` (four plain scenes of
30 s at 60 frames per second, 32 retimed motion clips of 12 s, and 24 slow
clips of 62 s at 30 frames per second, about an hour on four cores) and
writes ``stimuli/check.json`` with what each driven clip carries at its
frequency. Later calls reuse them and write ``sub-<id>_ladder_fast.json`` and
``sub-<id>_ladder_slow.json`` (``_ladder_slow_paced.json`` with ``--paced``).

``--refresh 120`` adds 40 Hz light to the fast tier. ``--reuse`` names the
folder of the 1/f task's stimuli, whose fire and water clips are the same
renders and are copied.

The protocols run with ``scripts/presentation/tagging_session.py`` and are
read by ``scripts/acquisition/ladder_report.py``. ``HNA.experiment.ladder``
describes the design.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from HNA.experiment import ladder as L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--participant", default="00")
    ap.add_argument("--refresh", type=float, default=60.0)
    ap.add_argument("--paced", action="store_true", help="paced-breathing version of the slow tier")
    ap.add_argument("--resolution", type=int, nargs=2, default=[640, 360])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="seed of the shared clips")
    ap.add_argument("--reuse", type=Path, default=None, help="stimuli folder of the 1/f task")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()

    stim = a.out / "stimuli"
    if not a.no_render:
        reuse = {s: a.reuse / f"plain_{s}.mp4" for s in ("fire", "water")} if a.reuse else None
        L.build_stimuli(stim, tuple(a.resolution), a.seed, a.workers, reuse=reuse)
        chk = L.check_stimuli(stim)
        print("SNR in dB at the driven frequency (brightness, frame change of normalised frames)")
        for k, v in chk.items():
            if "brightness_cv" in v:
                print(f"  {k:28} brightness {v['brightness']:.3f}, varies {100 * v['brightness_cv']:.1f}%")
            else:
                print(f"  {k:28} brightness {v['brightness']:6.1f}  frame change {v['frame_change_norm']:6.1f}")
    fast, slow = L.design(a.participant, a.refresh, paced=a.paced)
    for p in (fast, slow):
        path = L.save(p, a.out / f"sub-{a.participant}_{p['name']}.json")
        print(f"{path}: {sum(b.get('repeats', 1) for b in p['blocks'])} trials, {L.minutes(p):.0f} min")


if __name__ == "__main__":
    main()
