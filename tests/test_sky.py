"""Sky scene: the evolving field, presets, cloud cover, the sun behind clouds, scores."""
from dataclasses import replace

import numpy as np
import pytest

from HNA.generation import Score, Sine, sky
from HNA.generation.scenes import render_scene, resolve_score, scene_info

RES = (160, 90)


def _renderer(preset="cumulus", n=8, seed=2, **changes):
    c, s, a, v = sky.get(preset)
    ck = {k: x for k, x in changes.items() if hasattr(c, k)}
    sk = {k: x for k, x in changes.items() if hasattr(s, k)}
    return sky.SkyRenderer(replace(c, **ck), replace(s, **sk), a, v, RES, 24, n, seed=seed)


def test_evolving_field_keeps_its_variance_shifts_exactly_and_renews():
    f = sky.EvolvingField(64, [5], 3.0, k_lo=3.0, k_hi=24.0, t0=1.0)
    a = f.field(0.3)
    assert a.std() == pytest.approx(1.0, abs=0.12)
    assert f.field(0.77).std() == pytest.approx(a.std(), rel=0.15)        # between two knots as well
    assert np.allclose(f.field(0.3, (5, 0)), np.roll(a, 5, axis=1), atol=1e-4)
    near = np.corrcoef(a.ravel(), f.field(0.32).ravel())[0, 1]
    far = np.corrcoef(a.ravel(), f.field(9.3).ravel())[0, 1]
    assert near > 0.95 and abs(far) < 0.25


def test_presets_render_distinct_frames():
    means = {}
    for name in sky.PRESETS:
        f = _renderer(name).frame(3)
        assert f.shape == (RES[1], RES[0], 3) and f.dtype == np.uint8
        assert 30 < f.mean() < 240 and f.std() > 6
        means[name] = f.mean(axis=(0, 1))
    assert means["sunset"][0] > means["sunset"][2] + 30                   # warm
    assert means["cirrus"][2] > means["cirrus"][0] + 20                   # blue
    assert len({tuple(np.round(m)) for m in means.values()}) == len(means)


def test_seed_sets_the_clouds_and_frames_come_in_any_order():
    a, b, c = _renderer(seed=4), _renderer(seed=4), _renderer(seed=5)
    assert np.array_equal(a.frame(5), b.frame(5))
    assert not np.array_equal(a.frame(5), c.frame(5))
    b.frame(2)
    assert np.array_equal(a.frame(6), b.frame(6))


def test_cover_sets_the_cloud_fraction_and_hides_the_sun():
    def blueness(cover):
        f = _renderer("overhead_closeup", cover=cover).frame(2).astype(float)
        return (f[..., 2] - f[..., 0]).mean()
    assert blueness(0.1) > blueness(0.5) + 15 > blueness(0.9) + 30
    clear = _renderer(cover=0.0).sun_visibility(0)
    full = _renderer(cover=1.0, thickness=2.0).sun_visibility(0)
    assert clear > 0.95 and full < 0.1


def test_clouds_drift_with_the_wind():
    def change(wind):
        r = _renderer(wind_ms=wind, evolution=0.0, n=8)
        return np.abs(r.frame(4).astype(float) - r.frame(3).astype(float)).mean()
    assert change(60.0) > 2.0 * change(5.0)


def test_sky_scene_follows_a_shared_light_score(tmp_path):
    spec = scene_info("sky")
    assert set(spec.shared) == {"light.intensity", "motion.turbulence", "wind.strength"}
    score = Score(4, 12).add("light.intensity", Sine(0.5), base=1.0, depth=0.4)
    resolved, _ = resolve_score("sky", score, preset="sunset")
    assert resolved["sun.intensity"].base == sky.get("sunset")[1].intensity
    r = render_scene("sky", tmp_path / "s.mp4", duration_s=4, fps=12, resolution=RES, score=score,
                     preset="cumulus")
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
    with pytest.raises(ValueError, match="unknown sky target"):
        sky.synthesise(tmp_path / "x.mp4", duration_s=1, score=Score(1, 12).add("clouds.size_m", Sine(1)))
