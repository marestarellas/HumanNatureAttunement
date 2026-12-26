"""Render the four tagging scenes at 60 fps, 42 s, 640x360, two seeds each (sources for the 41 s trials)."""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
pass  # HNA comes from the installed toolbox
OUT = Path(__file__).parent / "media" / "src42"
SCENES = [("water", "granite_ripples"), ("water", "slate_film"), ("fire", "woodfire"), ("trees", "leaf_closeup")]
JOBS = [(n, p, s) for n, p in SCENES for s in (0, 1)]


def job(a):
    from HNA.generation.scenes import render_scene
    name, preset, seed = a
    out = OUT / f"{name}__{preset}_s{seed}.mp4"
    if not out.exists():
        kw = dict(preset_name=preset) if name == "trees" else dict(preset=preset)
        tmp = out.with_suffix(".part.mp4")
        render_scene(name, tmp, duration_s=42.0, fps=60.0, resolution=(640, 360), seed=seed, **kw)
        tmp.replace(out)
    return str(out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        for o in ex.map(job, JOBS):
            print(o, f"{time.time() - t0:.0f} s", flush=True)
