"""Grass scene: presets, the bend of blades in wind, gusts, scores."""
from dataclasses import replace

import numpy as np
import pytest

from HNA.generation import Score, Sine, grass
from HNA.generation.scenes import render_scene, resolve_score, scene_info

RES = (160, 90)


def _renderer(preset="meadow", n=12, seed=2, **changes):
    w, g, s, v = grass.get(preset)
    wk = {k: x for k, x in changes.items() if hasattr(w, k)}
    gk = {k: x for k, x in changes.items() if hasattr(g, k)}
    return grass.GrassRenderer(replace(w, **wk), replace(g, **gk), s, v, RES, 24, n, seed=seed)


def test_presets_render_distinct_frames():
    means = {}
    for name in grass.PRESETS:
        f = _renderer(name, n=4).frame(2)
        assert f.shape == (RES[1], RES[0], 3) and f.dtype == np.uint8
        assert 30 < f.mean() < 235 and f.std() > 8
        means[name] = f.mean(axis=(0, 1))
    assert means["flower_meadow"][1] > means["flower_meadow"][0] + 15     # green
    assert means["blades_closeup"][1] > means["blades_closeup"][2] + 30
    assert means["wheat_field"][0] > means["wheat_field"][2] + 25         # golden
    assert len({tuple(np.round(m)) for m in means.values()}) == len(means)


def test_seed_sets_the_field_and_frames_come_in_any_order():
    for name in ("meadow", "blades_closeup"):
        a, b, c = _renderer(name, seed=4), _renderer(name, seed=4), _renderer(name, seed=5)
        assert np.array_equal(a.frame(5), b.frame(5))
        assert not np.array_equal(a.frame(5), c.frame(5))
        b.frame(1)
        assert np.array_equal(a.frame(7), b.frame(7))


def test_bend_grows_with_wind_and_falls_with_stiffness():
    assert grass.bend_fraction(0.0) == 0.0
    assert grass.bend_fraction(5.5) == pytest.approx(0.5)
    assert grass.bend_fraction(4.0, 0.5) > grass.bend_fraction(4.0, 1.0) > grass.bend_fraction(4.0, 3.0)
    soft = _renderer("blades_closeup", n=48, stiffness=0.5).blades.theta
    stiff = _renderer("blades_closeup", n=48, stiffness=4.0).blades.theta
    assert soft[24:].mean() > 2.0 * stiff[24:].mean() > 0


def test_wind_speed_sets_the_motion():
    def change(preset, speed):
        r = _renderer(preset, speed_ms=speed)
        f = [r.frame(k).astype(float) for k in range(4, 9)]
        return np.mean([np.abs(f[i + 1] - f[i]).mean() for i in range(4)])
    assert change("meadow", 8.0) > 1.5 * change("meadow", 1.0)
    assert change("blades_closeup", 8.0) > 1.5 * change("blades_closeup", 1.0)


def test_grass_scene_follows_a_shared_light_score(tmp_path):
    spec = scene_info("grass")
    assert set(spec.shared) == {"light.intensity", "motion.turbulence", "wind.strength"}
    score = Score(4, 12).add("light.intensity", Sine(0.5), base=1.0, depth=0.4)
    resolved, _ = resolve_score("grass", Score(4, 12).add("wind.strength", Sine(0.5), base=1.0, depth=0.5),
                                preset="wheat_field")
    assert resolved["wind.speed_ms"].base == grass.get("wheat_field")[0].speed_ms
    r = render_scene("grass", tmp_path / "g.mp4", duration_s=4, fps=12, resolution=RES, score=score,
                     preset="flower_meadow")
    import cv2
    cap = cv2.VideoCapture(r.out)
    lum = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        lum.append(f.mean())
    drive = np.sin(2 * np.pi * 0.5 * np.arange(len(lum)) / 12)
    assert len(lum) == 48 and np.corrcoef(drive, lum)[0, 1] > 0.9
    with pytest.raises(ValueError, match="unknown grass target"):
        grass.synthesise(tmp_path / "x.mp4", duration_s=1, score=Score(1, 12).add("grass.height_m", Sine(1)))
