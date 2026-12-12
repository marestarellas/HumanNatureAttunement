"""Tests for the fire generator (HNA.generation.fire)."""
import numpy as np
import pytest

pytest.importorskip("cv2")


def _frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return np.array(out)


def test_puff_frequency_law():
    from HNA.generation.fire import puff_frequency
    assert puff_frequency(1.0) == pytest.approx(1.5)
    assert puff_frequency(0.25) == pytest.approx(3.0)


def test_seed_reproducible():
    from HNA.generation.fire import get, render_frames
    flame, scene = get("campfire")
    a = [f for _, f in render_frames(flame, scene, 0.4, 15, (96, 54), seed=4)]
    b = [f for _, f in render_frames(flame, scene, 0.4, 15, (96, 54), seed=4)]
    c = [f for _, f in render_frames(flame, scene, 0.4, 15, (96, 54), seed=5)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c))


def test_score_binds_and_moves_luminance(tmp_path):
    from HNA.generation import Score, Track, Keyframes
    from HNA.generation.fire import synthesise, _bind_score, get
    from HNA.generation.score import read_sidecar
    drv = Keyframes(t=[0.0, 1.0, 2.0], y=[0.0, 1.0, 1.0], kind="step")
    score = Score(2.0, 15).add("fire.intensity", drv, base=0.3, depth=1.2)
    flame, scene = _bind_score(score, *get("candle"))
    assert isinstance(flame.intensity, Track)
    assert flame.intensity(0.5) == pytest.approx(0.3)
    assert flame.intensity(1.5) == pytest.approx(1.5)
    out = tmp_path / "fire.mp4"
    res = synthesise(out, duration_s=2.0, fps=15, resolution=(128, 72), preset="candle",
                     seed=1, score=score)
    assert out.exists() and res.puff_hz > 5
    fr = _frames(out).astype(float)
    assert fr.shape[0] == 30
    low, high = fr[3:13].mean(), fr[18:28].mean()
    assert high > low * 1.15
    side = read_sidecar(out)
    assert side["score"]["tracks"][0]["target"] == "fire.intensity"
    assert side["render"]["generator"] == "HNA.generation.fire"


def test_structural_and_unknown_targets_rejected():
    from HNA.generation import Score, Sine
    from HNA.generation.fire import _bind_score, get
    with pytest.raises(ValueError, match="structure"):
        _bind_score(Score(1, 10).add("fire.diameter_m", Sine(1)), *get("campfire"))
    with pytest.raises(ValueError):
        _bind_score(Score(1, 10).add("water.foam_coverage", Sine(1)), *get("campfire"))
    with pytest.raises(ValueError):
        _bind_score(Score(1, 10).add("time.speed", Sine(1)), *get("campfire"))


def test_macros_labels():
    from HNA.generation import Sine, WindTurbulence
    from HNA.generation.fire import macros
    assert macros.breathing_glow(Sine(0.1))[0].target == "fire.intensity"
    g = macros.gusts(WindTurbulence(duration_s=10))
    assert [t.target for t in g] == ["fire.lean", "fire.turbulence"]
    assert macros.puff_rate(Sine(0.1))[0].target == "fire.puff_hz"


def _one_frame(preset, k=6, **flame_kw):
    from dataclasses import replace
    from HNA.generation.fire import get
    from HNA.generation.fire.render import FireRenderer
    flame, scene = get(preset)
    r = FireRenderer(replace(flame, **flame_kw), scene, (160, 100), 24, 12, seed=1)
    return r.frame(k).astype(float)


def test_new_presets_render_and_differ_in_colour():
    from HNA.generation.fire import PRESETS
    new = ("woodfire", "hearth", "log_closeup", "flame_curtain", "bonfire", "glowing_embers",
           "blue_burner", "spirit_bowl")
    assert set(new) <= set(PRESETS)
    frames = {n: _one_frame(n) for n in new}
    for n, f in frames.items():
        assert f.shape == (100, 160, 3) and f.max() > 60, n
    bright = lambda f: f[f.sum(axis=2) > 200]
    assert bright(frames["blue_burner"])[:, 2].mean() > bright(frames["blue_burner"])[:, 0].mean()   # blue flame
    assert bright(frames["bonfire"])[:, 0].mean() > bright(frames["bonfire"])[:, 2].mean()           # warm flame
    assert (frames["flame_curtain"].sum(axis=2) > 200).mean() > 0.3                                   # fills the frame


def test_palette_and_detail_change_the_flame_and_defaults_keep_it():
    base = _one_frame("campfire")
    assert np.array_equal(base, _one_frame("campfire", palette="wood", detail=0.0))
    green = _one_frame("campfire", palette="copper")
    lit = base.sum(axis=2) > 300
    assert green[lit][:, 1].mean() > green[lit][:, 0].mean()
    streaked = _one_frame("campfire", detail=0.9)
    assert streaked[lit].mean() < base[lit].mean()
    with pytest.raises(ValueError):
        _one_frame("campfire", palette="plasma")


def test_advected_flame_is_reproducible_and_follows_intensity():
    from dataclasses import replace
    from HNA.generation.fire import get
    from HNA.generation.fire.render import FireRenderer
    flame, scene = get("woodfire")
    assert flame.model == "advected"

    def clip(fl, seed=2, n=10):
        r = FireRenderer(fl, scene, (160, 100), 24, n, seed=seed)
        return [r.frame(k).astype(float) for k in range(n)]
    a, b, c = clip(flame), clip(flame), clip(flame, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[-1], c[-1])
    assert np.abs(a[-1] - a[-2]).mean() > 0.5                         # the flames move
    lit = lambda fr: float((fr.sum(axis=2) > 250).mean())
    small = clip(replace(flame, intensity=0.3))
    assert np.mean([lit(f) for f in a[4:]]) > 1.5 * np.mean([lit(f) for f in small[4:]])
    with pytest.raises(ValueError):
        FireRenderer(replace(flame, model="smoke"), scene, (96, 60), 24, 2, seed=0)


def test_scrolled_texture_never_comes_round_again():
    from HNA.generation.fire.render import _noise_tex, _scroll
    tex = _noise_tex(np.random.default_rng(0), 256, 3, 64, 1.0)
    u, v = np.meshgrid(np.arange(48, dtype=np.float32) * 1.3, np.arange(48, dtype=np.float32) * 1.3)
    a = np.array([_scroll(tex, u, v, off) for off in np.arange(0.0, 600.0, 4.0)])
    r = lambda i, j: float(np.corrcoef(a[i].ravel(), a[j].ravel())[0, 1])
    assert r(5, 6) > 0.3                                   # it moves smoothly
    assert abs(r(5, 5 + 64)) < 0.2                         # one texture period later the pattern is new
    steps = np.abs(np.diff(a, axis=0)).mean(axis=(1, 2))
    assert steps.max() < 1.5 * steps.mean()                # no jump when a copy takes its new offset
