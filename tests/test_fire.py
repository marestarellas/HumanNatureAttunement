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
