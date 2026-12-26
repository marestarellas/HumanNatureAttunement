"""Render the five picked procedural scenes at 60 fps, 10 s, 640x360 (sources for the tagging demos)."""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
pass  # HNA comes from the installed toolbox
OUT = Path(__file__).parent / "media" / "src"
JOBS = [("water", "granite_ripples"), ("water", "slate_film"), ("sea", "light_swell"), ("fire", "woodfire"),
        ("trees", "leaf_closeup")]


def job(a):
    from HNA.generation.scenes import render_scene
    name, preset = a
    out = OUT / f"{name}__{preset}.mp4"
    if not out.exists():
        kw = dict(preset_name=preset) if name == "trees" else dict(preset=preset)
        render_scene(name, out, duration_s=10.0, fps=60.0, resolution=(640, 360), seed=0, **kw)
    return str(out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=5) as ex:
        for o in ex.map(job, JOBS):
            print(o, f"{time.time() - t0:.0f} s", flush=True)
