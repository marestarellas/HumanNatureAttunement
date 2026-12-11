"""Shallow-water scene: surface statistics, optics, motion controls, scores."""
from dataclasses import replace

import numpy as np
import pytest

from HNA.generation import Score, Sine, water
from HNA.generation.scenes import render_scene, resolve_score, scene_info

RES = (160, 100)


def _renderer(preset="pebble_pool", n=40, **changes):
    w, l, b, width = water.get(preset)
    wk = {k: v for k, v in changes.items() if hasattr(w, k)}
    lk = {k: v for k, v in changes.items() if hasattr(l, k)}
    return water.WaterRenderer(replace(w, **wk), replace(l, **lk), b, RES, 24, n, width_m=width,
                               seed=2, quality="draft")


def test_presets_render_distinct_frames():
    means = {}
    for name in water.PRESETS:
        f = _renderer(name, n=4).frame(2)
        assert f.shape == (RES[1], RES[0], 3) and f.dtype == np.uint8
        assert 15 < f.mean() < 235 and f.std() > 8
        means[name] = f.mean(axis=(0, 1))
    assert means["golden_sand"][0] > means["golden_sand"][2] + 30        # warm
    assert means["blue_rapids"][2] > means["blue_rapids"][0]             # blue


def test_surface_slope_follows_steepness():
    plain = dict(swell=0.0, micro=0.0, patchiness=0.0, warp=0.0)
    for s in (0.05, 0.15):
        r = _renderer(steepness=s, **plain)
        hx, hy = r.slopes(5)
        assert np.sqrt(np.mean(hx ** 2 + hy ** 2)) == pytest.approx(s, rel=0.05)


def test_caustics_keep_the_light_and_sharpen_with_depth():
    r = _renderer(swell=0.0, micro=0.0, patchiness=0.0, warp=0.0)
    hx, hy = r.slopes(3)
    flat = np.full_like(hx, 0.002)
    deep = np.full_like(hx, 0.20)
    c_flat, c_deep = r._caustics(hx, hy, flat), r._caustics(hx, hy, deep)
    assert c_flat.mean() == pytest.approx(1.0, abs=0.01) and c_deep.mean() == pytest.approx(1.0, abs=0.01)
    assert c_deep.std() > 5 * c_flat.std()


def test_visibility_veils_the_bottom():
    clear = _renderer(visibility_m=4.0, n=4).frame(2).astype(float)
    murky = _renderer(visibility_m=0.08, n=4).frame(2).astype(float)
    assert murky.mean(axis=2).std() < 0.6 * clear.mean(axis=2).std()     # the stones lose their contrast


def test_tempo_sets_the_speed_of_change():
    def change(tempo):
        r = _renderer(tempo=tempo, drift=0.0, n=12)
        f = [r.frame(k).astype(float) for k in range(4, 8)]
        return np.mean([np.abs(f[i + 1] - f[i]).mean() for i in range(3)])
    assert change(0.6) > 1.8 * change(0.1)


def test_bank_rises_out_of_the_water():
    r = _renderer("golden_sand", n=4)
    d = r.depth(0)
    assert (d < 0).mean() > 0.1 and (d > 0).mean() > 0.4


def test_water_scene_follows_a_shared_light_score(tmp_path):
    spec = scene_info("water")
    assert {"light.intensity", "motion.turbulence"} <= set(spec.shared)
    score = Score(4, 12).add("light.intensity", Sine(0.5), base=1.0, depth=0.5)
    resolved, notes = resolve_score("water", score, preset="golden_sand")
    assert resolved["light.sun_intensity"].base == water.get("golden_sand")[1].sun_intensity
    r = render_scene("water", tmp_path / "w.mp4", duration_s=4, fps=12, resolution=RES, score=score,
                     preset="pebble_pool", quality="draft")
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
    with pytest.raises(ValueError, match="unknown water target"):
        water.synthesise(tmp_path / "x.mp4", duration_s=1, score=Score(1, 12).add("water.ripple_cm", Sine(1)))
