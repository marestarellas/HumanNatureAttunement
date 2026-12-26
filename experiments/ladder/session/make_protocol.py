"""Protocol for the natural-scene tagging test: 4 scene x method pairs x 4 frequencies x 2 repeats, 12 s each."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sources"))
from bake import PAIRS, FREQS, REPEATS

ROOT = (Path(__file__).resolve().parents[3].as_posix() + "/experiments/ladder")
PHASE = np.pi / 2
blocks = []
for name, (src, method) in PAIRS.items():
    scene = src.split("__")[1].removesuffix(".mp4")
    for f in FREQS:
        blocks.append(dict(label=f"nat_{name}_{f:g}Hz", part="nat_tag", duration_s=12.0, repeats=REPEATS, prompt=False,
                           tags=dict(freqs_hz=[f], phases_rad=[PHASE]),
                           cond=[dict(tier="fast", prop=method, source="scene", freq_hz=f, scene=scene, pair=name)] * REPEATS,
                           paradigm=dict(kind="clip", files=[f"stimuli/nat/{name}_{f:g}Hz_r{r}.mp4" for r in range(REPEATS)],
                                         starts=[0] * REPEATS, hold=1)))
proto = dict(name="nat_tag", participant="pilot01", seed=23, refresh_hz=120.0, size=[960, 540], iti_s=2.5, shuffle=True,
             break_every=16, break_text="{done} of {total} trials done. Take a short break.",
             intro="Natural scenes will appear for twelve seconds at a time." + chr(10) + chr(10)
                   + "Keep your eyes on the red cross in the centre the whole time. Blink between trials.",
             blocks=blocks)
out = f"{ROOT}/sub-pilot01_nat_tag.json"
json.dump(proto, open(out, "w"), indent=1)
n = sum(b["repeats"] for b in blocks)
print(out, n, "trials", round(n * 14.5 / 60, 1), "min")
