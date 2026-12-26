"""A 5-minute controlled slow-rhythm test: a disk whose light rises and falls at 0.25 to 4 Hz."""
import json, sys
import numpy as np
pass  # HNA comes from the installed toolbox
from HNA.generation import tagging as tg

R, SIZE = 120.0, [960, 540]
FREQS = (0.25, 0.5, 1.0, 2.0, 4.0)
DUR, REPEATS = 28.0, 2
PHASE = np.pi / 2                       # cosine from trial onset, as in the ladder


def disk(f):
    # luminance between 0.05 and 0.85 of white: a full slow swing, far from flicker
    return tg.Flicker(target=tg.Target(f, phase_rad=PHASE, mean=0.45, depth=0.4),
                      radius_frac=0.45, size=SIZE, refresh_hz=R, linear=False).to_dict()


blocks = [dict(label=f"slow_light_disk_{f:g}Hz", part="slow_quick", duration_s=DUR, repeats=REPEATS, prompt=False,
               tags=dict(freqs_hz=[f], phases_rad=[PHASE]), paradigm=disk(f),
               cond=[dict(tier="slow", prop="light", source="disk", freq_hz=f, scene=None, paced=False)] * REPEATS)
          for f in FREQS]
proto = dict(name="slow_quick", participant="pilot01", seed=7, refresh_hz=R, size=SIZE, iti_s=2.0, shuffle=True,
             intro="A disk will slowly brighten and dim, for about half a minute at a time, ten times in a row."
                   + chr(10) + chr(10) + "Keep your eyes on the cross in the centre. Breathe as you like. "
                   "Blink between trials when you can.",
             blocks=blocks)
out = sys.argv[1]
json.dump(proto, open(out, "w"), indent=1)
n = sum(b["repeats"] for b in blocks)
print(out, n, "trials", round(n * (DUR + 2.0) / 60, 1), "min")
