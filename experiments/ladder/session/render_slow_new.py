"""Render the four slow-tier scene clips that the 2 and 4 Hz trials need."""
import sys, time
from concurrent.futures import ProcessPoolExecutor
pass  # HNA comes from the installed toolbox
from HNA.experiment import ladder as L

FOLDER = (Path(__file__).resolve().parents[3].as_posix() + "/experiments/ladder/stimuli")
JOBS = [("slow", ("grass", "light", 2.0)), ("slow", ("trees", "motion", 2.0)),
        ("slow", ("trees", "light", 4.0)), ("slow", ("sky", "motion", 4.0))]

if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        for out in ex.map(L._job, [(k, a, FOLDER, (640, 360), 0) for k, a in JOBS]):
            print(f"{out}  {time.time() - t0:.0f} s", flush=True)
    chk = L.check_stimuli(FOLDER, fast=False, slow=True)
    for k, v in chk.items():
        if any(s in k for s in ("_2Hz", "_4Hz")):
            print(k, {kk: round(vv, 1) for kk, vv in v.items() if isinstance(vv, float)}, flush=True)
