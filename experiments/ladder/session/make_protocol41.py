"""Protocol for the full natural-scene tagging round.

4 scene x method pairs x 4 tags (7.5, 10, 12, 17.5 Hz) x 2 repeats = 32 trials of 41 s. Analysis uses five 8 s
epochs from 1 s after onset, so each pair gets 40 epochs and each pair x tag 10. Five slider ratings follow
every trial.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sources"))
from bake41 import PAIRS, FREQS, REPEATS, TRIAL_S

ROOT = (Path(__file__).resolve().parents[3].as_posix() + "/experiments/ladder")
PHASE = np.pi / 2
RATE = [
    dict(key="naturalness", question="How natural did the scene look?", low="Artificial", high="Fully natural"),
    dict(key="absorption", question="How absorbed were you in the scene?", low="Not at all", high="Completely"),
    dict(key="pleasantness", question="How pleasant was it to watch?", low="Unpleasant", high="Very pleasant"),
    dict(key="calm", question="How did you feel while watching?", low="Very calm", high="Very activated"),
    dict(key="mind_wandering", question="Where was your mind while watching?", low="On the scene",
         high="Elsewhere"),
]
blocks = []
for name, (src, method) in PAIRS.items():
    scene = src.split("__")[1].removesuffix(".mp4")
    for f in FREQS:
        blocks.append(dict(label=f"nat41_{name}_{f:g}Hz", part="nat_tag", duration_s=TRIAL_S, repeats=REPEATS,
                           prompt=False, rate=RATE,
                           tags=dict(freqs_hz=[f], phases_rad=[PHASE]),
                           cond=[dict(tier="fast", prop=method, source="scene", freq_hz=f, scene=scene, pair=name,
                                      seed=r) for r in range(REPEATS)],
                           paradigm=dict(kind="clip", files=[f"stimuli/nat41/{name}_{f:g}Hz_r{r}.mp4" for r in range(REPEATS)],
                                         starts=[0] * REPEATS, hold=1)))
NL = chr(10)
proto = dict(name="nat_tag41", participant="pilot01", seed=41, refresh_hz=120.0, size=[960, 540], iti_s=2.5,
             shuffle=True, break_every=8, break_text="{done} of {total} scenes done. Take a short break.",
             intro="Natural scenes will appear for about forty seconds at a time." + NL + NL
                   + "Keep your eyes on the red cross in the centre while the scene plays, and blink normally."
                   + NL + NL + "After each scene, answer five short questions with the mouse.",
             blocks=blocks)
out = f"{ROOT}/sub-pilot01_nat_tag41.json"
json.dump(proto, open(out, "w"), indent=1)
n = sum(b["repeats"] for b in blocks)
print(out, n, "trials", round(n * (TRIAL_S + 2.5 + 5 * 4) / 60, 1), "min with about 4 s per rating")
