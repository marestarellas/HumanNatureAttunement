"""Tests for HNA.generation.trees: determinism, wind response, scores and sidecars."""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

HAVE_CV2 = importlib.util.find_spec("cv2") is not None
needs_cv2 = pytest.mark.skipif(not HAVE_CV2, reason="needs opencv")

RES = (96, 54)


def _frames(seed, n=4, preset="single_tree"):
    from HNA.generation.trees import build_scene, simulate
    sc, specs = build_scene(preset, RES, 2, seed=seed)
    sim = simulate(sc.oscillator_bank(), n / 10.0, 10, specs["wind"], specs["trees"],
                   specs["leaves"], seed=seed)
    return [sc.frame(k, sim, 1.0, 0.3, float(k)) for k in range(n)]


@needs_cv2
def test_tree_growth_and_frames_are_seed_reproducible():
    from HNA.generation.trees import grow_tree, TreeShape
    a, b = grow_tree(TreeShape(), seed=3), grow_tree(TreeShape(), seed=3)
    assert a.n_leaves == b.n_leaves and np.array_equal(a.leaf_shade, b.leaf_shade)
    assert np.all(a.parent[1:] < np.arange(1, a.n_segments))       # parents precede children
    f1, f2, f3 = _frames(5), _frames(5), _frames(6)
    assert all(np.array_equal(x, y) for x, y in zip(f1, f2))
    assert not np.array_equal(f1[0], f3[0])


def test_trunk_sway_peaks_near_its_natural_frequency():
    from scipy.signal import welch
    from HNA.generation.trees import Wind, Dynamics, Leaves
    from HNA.generation.trees.dynamics import OscillatorBank, simulate
    bank = OscillatorBank(f_n=np.array([0.35, 1.0]), zeta=np.array([0.1, 0.12]),
                          compliance=np.array([0.02, 0.04]), gain=np.array([-1.0, -0.7]),
                          x=np.array([0.0, 1.0]), cell=np.array([0, 1]))
    sim = simulate(bank, 400.0, 20, Wind(speed_ms=6.0, turbulence=0.3), Dynamics(), Leaves(),
                   seed=1)
    f, P = welch(sim["theta"][:, 0] - sim["theta"][:, 0].mean(), fs=20, nperseg=2048)
    band = (f > 0.15) & (f < 2.0)
    assert abs(f[band][np.argmax(P[band])] - 0.35) < 0.08
    # a stronger wind bends the trunk further downwind (negative angle for wind to the right)
    assert sim["theta"][:, 0].mean() < 0


@needs_cv2
def test_wind_track_raises_motion_energy_and_writes_sidecar(tmp_path):
    from HNA.generation import Score, Constant
    from HNA.generation.score import read_sidecar
    from HNA.generation.trees import synthesise
    from HNA.generation.validate import measure_video
    motion = {}
    for u in (1.0, 9.0):
        sc = Score(3.0, 10).add("wind.speed_ms", Constant(u), label="wind.gust")
        res = synthesise(str(tmp_path / f"u{u:g}.mp4"), "single_tree", duration_s=3.0, fps=10,
                         resolution=RES, score=sc, codec="mp4v", seed=2)
        motion[u] = float(np.nanmean(measure_video(res.out)["motion"]))
        side = read_sidecar(res.out)
        assert side["render"]["generator"] == "HNA.generation.trees"
        assert side["score"]["tracks"][0]["target"] == "wind.speed_ms"
        assert set(res.masks) == {"trees", "sky", "ground"}
    assert motion[9.0] > 1.5 * motion[1.0]


def test_tree_score_binding_rejects_unknown_and_static_targets():
    from HNA.generation import Score, Sine
    from HNA.generation.trees import _bind_score, Wind, Dynamics, Leaves, Sun, Sky
    specs = dict(wind=Wind(), trees=Dynamics(), leaves=Leaves(), sun=Sun(), sky=Sky())
    ok = _bind_score(Score(5, 10).add("wind.speed_ms", Sine(0.1), base=4, depth=2), specs)
    assert callable(ok["wind"].speed_ms)
    for bad in ("wind.corner_hz", "trees.trunk_hz", "leaves.colors", "water.foam_coverage",
                "wind.nope", "time.speed"):
        with pytest.raises(ValueError):
            _bind_score(Score(5, 10).add(bad, Sine(0.1)), specs)


def test_tree_macros_build_labelled_tracks():
    from HNA.generation import Score, Sine, PowerLawNoise, WindTurbulence
    from HNA.generation.trees import macros
    sc = Score(10, 30).extend(macros.breathing_sway(Sine(0.1)))
    assert sc["wind.speed_ms"].label == "wind.rhythm"
    assert sc["wind.turbulence"](np.array([0.0, 5.0])).tolist() == [0.08, 0.08]
    g = macros.gust_complexity(PowerLawNoise(beta=1, duration_s=10))
    assert g[0].lo == 0.3 and g[0].label == "wind.complexity"
    assert macros.wind_gusts(WindTurbulence(duration_s=10))[0].label == "wind.gust"
