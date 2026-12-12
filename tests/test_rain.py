"""Rain scene: presets, rings on the pond, streaks, drops on the pane, scores."""
from dataclasses import replace

import numpy as np
import pytest

from HNA.generation import Score, Sine, rain
from HNA.generation.scenes import render_scene, resolve_score, scene_info

RES = (160, 90)


def _renderer(preset="puddle", n=20, seed=2, **changes):
    r, p, s, v = rain.get(preset)
    rk = {k: x for k, x in changes.items() if hasattr(r, k)}
    pk = {k: x for k, x in changes.items() if hasattr(p, k)}
    return rain.RainRenderer(replace(r, **rk), replace(p, **pk), s, v, RES, 24, n, seed=seed)


def test_presets_render_distinct_frames():
    means = {}
    for name in rain.PRESETS:
        f = _renderer(name, n=4).frame(2)
        assert f.shape == (RES[1], RES[0], 3) and f.dtype == np.uint8
        assert 15 < f.mean() < 235 and f.std() > 4
        means[name] = f.mean()
    assert means["dark_streaks"] < means["pond"] - 30                     # dark background
    assert len({round(m, 1) for m in means.values()}) == len(means)


def test_seed_sets_the_drops_and_a_replay_gives_the_same_frame():
    for name in ("puddle", "window_pane", "dark_streaks"):
        a, b, c = _renderer(name, seed=4), _renderer(name, seed=4), _renderer(name, seed=5)
        fa = [a.frame(k) for k in range(8)]
        assert np.array_equal(fa[7], [b.frame(k) for k in range(8)][7])
        assert not np.array_equal(fa[7], [c.frame(k) for k in range(8)][7])
        assert np.array_equal(a.frame(5), fa[5])                          # asked again, out of order


def test_a_ring_travels_at_the_ring_speed():
    r = _renderer("puddle", n=30, rate=0.0, ring_speed_ms=0.25, calm_s=3.0)
    r._pond_to(0)
    assert float(np.abs(r.u).max()) == 0.0                                # without rain the water is flat
    gh, gw = r.g_shape
    d = r._geo[4]
    r.drops = np.array([[gh // 2, gw // 2, 1 / 24, 8.0, 0.0, 0.0]])
    for k in range(1, 13):
        r._pond_step(k)
    yy, xx = np.mgrid[0:gh, 0:gw]
    dist = np.hypot(yy - gh // 2, xx - gw // 2) * d
    front = dist[np.abs(r.u) > 0.05 * np.abs(r.u).max()].max()            # outer edge of the ring
    assert front == pytest.approx(0.25 * 12 / 24, rel=0.3)


def test_rate_sets_the_rings_the_streaks_and_the_drops_on_the_pane():
    def waves(rate):
        r = _renderer("puddle", rate=rate)
        r._pond_to(10)
        return float(r.u.std())
    assert waves(60.0) > 2.0 * waves(4.0) > 0

    def streaks(rate):
        f = _renderer("dark_streaks", rate=rate, gustiness=0.0).frame(3).astype(float)
        return f.mean()
    assert streaks(150.0) > streaks(10.0) + 2

    def wet(rate):
        r = _renderer("window_pane", rate=rate, gustiness=0.0)
        r._pane_to(5)
        return float((r.hs > 0.1).mean())
    assert wet(800.0) > 2.0 * wet(100.0) > 0


def test_slant_leans_the_streaks():
    def lean(slant):
        f = _renderer("dark_streaks", rate=200.0, slant_deg=slant, gustiness=0.0).frame(3).astype(float).mean(axis=2)
        gy, gx = np.gradient(f)
        return float((gx * gy).mean())                                    # sign follows the lean
    assert lean(25.0) * lean(-25.0) < 0


def test_rain_scene_follows_a_shared_light_score(tmp_path):
    spec = scene_info("rain")
    assert set(spec.shared) == {"light.intensity", "motion.turbulence", "wind.strength"}
    score = Score(4, 12).add("light.intensity", Sine(0.5), base=1.0, depth=0.4)
    resolved, _ = resolve_score("rain", Score(4, 12).add("motion.turbulence", Sine(0.5), base=1.0, depth=0.5),
                                preset="downpour")
    assert resolved["rain.rate"].base == rain.get("downpour")[0].rate
    r = render_scene("rain", tmp_path / "r.mp4", duration_s=4, fps=12, resolution=RES, score=score,
                     preset="puddle")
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
    with pytest.raises(ValueError, match="unknown rain target"):
        rain.synthesise(tmp_path / "x.mp4", duration_s=1, score=Score(1, 12).add("pond.calm_s", Sine(1)))
