"""Tests for the Blender plants (HNA.generation.blender3d). Rendering needs Blender and is not tested here."""
import numpy as np
import pytest

from HNA.generation import blender3d as B
from HNA.generation.blender3d import drive, geom


def test_noise_is_smooth_and_has_no_period():
    x = np.linspace(0, 400, 40001)
    v = geom.value_noise3(x, np.zeros_like(x), np.zeros_like(x), seed=1)
    assert 0 <= v.min() and v.max() <= 1 and np.abs(np.diff(v)).max() < 0.05
    seg = v[:4000] - v[:4000].mean()
    for lag in (1000, 2560, 10000, 25600):                  # no repeat at lattice-like lags
        other = v[lag:lag + 4000] - v[lag:lag + 4000].mean()
        assert abs(np.corrcoef(seg, other)[0, 1]) < 0.6


def test_grass_bends_with_the_wind():
    g = geom.grass_field(2000, None, (0.0, 0.0), seed=2)
    calm, _ = geom.deform_grass(g, 0.0, 0.0, 0.0, 0.0)
    windy, _ = geom.deform_grass(g, 0.0, 0.0, 1.0, 0.0)
    tips = g["s"] == 1.0
    assert (windy[tips, 0] - calm[tips, 0]).mean() > 0.05          # tips move downwind (+x)
    assert np.allclose(windy[g["s"] == 0.0, :2], calm[g["s"] == 0.0, :2], atol=1e-2)   # roots stay


def test_tree_motion_grows_with_wind():
    t = geom.grow_birch(3, height=12.0, leaf_density=0.4)
    assert t["bark"]["V"].shape[0] == len(t["bark"]["w0"]) and len(t["pivot"]) == t["leaves"]["V"].shape[0] // 6
    n = 90
    def sway(U):
        d = drive.tree_drive(t, 0.0, np.full(n, U), np.full(n, 0.3), np.ones(n), 30.0, seed=1)
        return float(np.abs(d["b1"][30:, :, 0]).mean()), d
    weak, _ = sway(2.0)
    strong, d = sway(6.0)
    assert strong > 4 * weak
    assert d["trunk"].shape == (n, 3) and d["tw"].shape == (n, t["n_tw"], 3)


def test_job_binds_the_score(tmp_path):
    from HNA.generation import Score, Sine
    sc = Score(0.5, 10).add("sun.intensity", Sine(1.0), base=1.0, depth=0.5).add("wind.speed_ms", Sine(1.0),
                                                                                    base=4.0, depth=2.0)
    p = B.build_job("meadow", tmp_path / "job.npz", 0.5, 10, score=sc, seed=0)
    z = np.load(p)
    assert z["sun"].shape == (5,) and np.ptp(z["sun"]) > 0.4
    assert np.all(np.diff(z["g_phase"]) > 0)                       # the gust field keeps moving downwind
    with pytest.raises(ValueError):
        B.build_job("meadow", tmp_path / "x.npz", 0.5, 10, score=Score(0.5, 10).add("fire.brightness", Sine(1.0)))


def test_registered_with_shared_targets():
    from HNA.generation.scenes import scene_info
    s = scene_info("plants3d")
    assert s.shared["wind.strength"] == "wind.speed_ms" and s.shared["light.intensity"] == "sun.intensity"
