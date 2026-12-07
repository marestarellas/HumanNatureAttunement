#!/usr/bin/env python3
"""Write a session protocol for ``scripts/presentation/tagging_session.py``.

    python make_tagging_protocol.py sync_check  protocols/sync_check.json
    python make_tagging_protocol.py first_test  protocols/first_test.json --refresh 60

``sync_check``  two 10 Hz flicker trials of 8 s, about 30 s in all, for the timing test.
``first_test``  eyes closed and eyes open rest, flicker at four frame-locked
                frequencies, pattern reversal, radial motion and the two
                attention conditions of hemifield tagging, about 9 minutes.
``movie``       a nature movie with a luminance tag (pass ``--movie``).

The flicker frequencies are whole numbers of frames per cycle at ``--refresh``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from HNA.generation import tagging as tg
from HNA.generation.drivers import ssvep_frequencies


def nearest_locked(refresh, wanted):
    locked = ssvep_frequencies(refresh, f_min=3.0)
    out = []
    for w in wanted:
        f = min(locked, key=lambda x: abs(x - w))
        if f not in out:
            out.append(f)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preset", choices=["sync_check", "first_test", "movie"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--refresh", type=float, default=60.0)
    ap.add_argument("--movie", help="movie file for the movie preset")
    ap.add_argument("--freq", type=float, default=None, help="tag frequency for the movie preset")
    ap.add_argument("--depth", type=float, default=0.5, help="luminance modulation depth of the movie tag")
    a = ap.parse_args()
    R = a.refresh
    size = (960, 540)
    base = dict(size=size, refresh_hz=R)

    def flicker(f, **kw):
        return tg.Flicker(target=tg.Target(f), radius_frac=0.42, **base, **kw).to_dict()

    f10 = nearest_locked(R, [10.0])[0]
    if a.preset == "sync_check":
        blocks = [dict(label=f"flicker_{f10:g}Hz", paradigm=flicker(f10), duration_s=8.0, repeats=2)]
        proto = dict(name="sync_check", iti_s=1.5)
    elif a.preset == "movie":
        if not a.movie:
            raise SystemExit("the movie preset needs --movie")
        f = nearest_locked(R, [a.freq or 7.5])[0]
        blocks = [dict(label=f"movie_{f:g}Hz", duration_s=30.0, repeats=4,
                       text="Watch the scene. Keep your eyes on the red cross.",
                       paradigm=dict(kind="movie_tag", movie=a.movie, freq_hz=f, depth=a.depth))]
        proto = dict(name="movie_tag", iti_s=3.0)
    else:
        freqs = nearest_locked(R, [7.5, 10.0, 12.0, 15.0])
        fl, fr = nearest_locked(R, [7.5, 12.0])
        rest = "Keep still and relaxed for 30 seconds."
        look = "Look at the red cross. Blink between trials when you can."
        blocks = [
            dict(label="rest_eyes_closed", duration_s=30.0, text="Close your eyes. " + rest),
            dict(label="rest_eyes_open", duration_s=30.0, text="Eyes open, on the red cross. " + rest),
        ]
        for i, f in enumerate(freqs):
            blocks.append(dict(label=f"flicker_{f:g}Hz", paradigm=flicker(f), duration_s=15.0, repeats=3,
                               text=look if i == 0 else None))
        blocks += [
            dict(label="checkerboard", duration_s=15.0, repeats=3, text=look,
                 paradigm=tg.Checkerboard(reversal_hz=nearest_locked(R, [7.5])[0], **base).to_dict()),
            dict(label="radial_motion", duration_s=15.0, repeats=3,
                 paradigm=tg.RadialMotion(freq_hz=nearest_locked(R, [6.0])[0], **base).to_dict()),
            dict(label="hemifield_attend_left", duration_s=15.0, repeats=3,
                 text="Eyes on the red cross. Attend to the LEFT patch.",
                 paradigm=tg.Hemifield(f_left=fl, f_right=fr, cue="left", **base).to_dict()),
            dict(label="hemifield_attend_right", duration_s=15.0, repeats=3,
                 text="Eyes on the red cross. Attend to the RIGHT patch.",
                 paradigm=tg.Hemifield(f_left=fl, f_right=fr, cue="right", **base).to_dict()),
        ]
        proto = dict(name="first_test", iti_s=3.0)
    blocks = [{k: v for k, v in b.items() if v is not None} for b in blocks]
    proto.update(refresh_hz=R, size=list(size), blocks=blocks)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(proto, indent=1, default=float))
    total = sum(b["duration_s"] * b.get("repeats", 1) + proto["iti_s"] * b.get("repeats", 1) for b in blocks)
    print(f"{a.out}: {len(blocks)} blocks, {sum(b.get('repeats', 1) for b in blocks)} trials, "
          f"{total / 60:.1f} min of trials")


if __name__ == "__main__":
    main()
