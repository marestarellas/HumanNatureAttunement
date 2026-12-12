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


NEW_PRESETS = ("leaf_closeup", "golden_canopy", "birch_grove", "weeping_willow", "autumn_maple",
               "conifer_stand", "forest_interior", "winter_oak")


@needs_cv2
def test_new_presets_render_move_and_differ():
    first = {}
    for name in NEW_PRESETS:
        fr = _frames(3, n=3, preset=name)
        assert fr[0].shape == (RES[1], RES[0], 3) and fr[0].dtype == np.uint8
        assert not np.array_equal(fr[0], fr[2]), name            # the wind moves the picture
        first[name] = fr[0].astype(float)
    names = list(first)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert np.abs(first[a] - first[b]).mean() > 4.0, (a, b)


@needs_cv2
@pytest.mark.parametrize("name", ["autumn_maple", "forest_interior", "leaf_closeup"])
def test_new_presets_are_seed_reproducible(name):
    a, b = _frames(7, 3, name), _frames(7, 3, name)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    if name == "leaf_closeup":
        assert not np.array_equal(a[2], _frames(8, 3, name)[2])


def test_species_and_habits_shape_the_tree():
    from HNA.generation.trees import grow_tree, species, SPECIES, TreeShape
    assert set(SPECIES) >= {"oak", "birch", "willow", "maple", "spruce", "pine", "bare", "bough"}
    with pytest.raises(ValueError):
        species("baobab")
    assert species("oak") == TreeShape() and species("birch", height_m=9.0).height_m == 9.0
    spruce = grow_tree(species("spruce", whorls=8), seed=1)
    assert spruce.branch_order.max() == 2
    tip = spruce.end0[spruce.order == 0][-1]
    assert abs(tip[0]) < 1.5 and tip[1] > 0.9 * spruce.shape.height_m       # one straight leader
    low = spruce.branch_mid[(spruce.branch_order == 1) & (spruce.branch_mid[:, 1] < 6.0)]
    high = spruce.branch_mid[(spruce.branch_order == 1) & (spruce.branch_mid[:, 1] > 13.0)]
    assert np.abs(low[:, 0]).mean() > 1.5 * np.abs(high[:, 0]).mean()        # a cone
    willow = grow_tree(species("willow"), seed=1)
    strands = np.isfinite(willow.branch_fn)
    assert strands.sum() > 50 and np.all(willow.branch_flex[strands] == 3.0)
    assert np.all(np.sin(willow.branch_angle[strands]) < -0.9)               # strands hang down
    assert 0.15 < np.median(willow.branch_fn[strands]) < 0.6
    assert grow_tree(species("bare"), seed=1).n_leaves == 0
    bough = grow_tree(species("bough"), seed=1)
    assert np.all(bough.leaf_perp == 0) and np.all(bough.leaf_stalk > 0)     # leaves in rows on stalks
    birch = grow_tree(species("birch"), seed=1)
    oak = grow_tree(TreeShape(), seed=1)
    down = lambda st: np.mean(np.sin(st.abs_angle[st.leaf_seg] + st.leaf_angle) < -0.5)
    assert down(birch) > 2 * down(oak)                                       # leaf_hang


@needs_cv2
def test_weeping_strands_swing_at_their_pendulum_frequency():
    from HNA.generation.trees import build_scene
    sc, _ = build_scene("weeping_willow", RES, 1, seed=0)
    bank = sc.oscillator_bank()
    st = sc.pl[0].structure
    strands = np.isfinite(st.branch_fn)
    assert np.allclose(bank.f_n[sc.pl[0].osc][strands], st.branch_fn[strands])
    assert np.all(bank.gain[sc.pl[0].osc][strands] > 0.9)


@needs_cv2
def test_season_and_air_controls_change_the_picture():
    from HNA.generation.trees import build_scene, simulate, preset, Sun, Sky, Leaves
    from dataclasses import replace

    def frame(name, k=4, **kw):
        sc, specs = build_scene(name, RES, 2, seed=2, **kw)
        sim = simulate(sc.oscillator_bank(), 0.5, 10, specs["wind"], specs["trees"],
                       specs["leaves"], seed=2)
        return sc.frame(k, sim, 1.0, 0.0, 0.0).astype(float)

    base = frame("single_tree")
    warm = frame("single_tree", sun=Sun(warmth=0.8))
    assert warm[..., 2].mean() < base[..., 2].mean() - 1.0                   # less blue in the light
    misty = frame("single_tree", sky=replace(preset("single_tree")["sky"], mist=1.0))
    assert misty.std() < base.std()
    snow = frame("single_tree", sky=replace(preset("single_tree")["sky"], snowfall=1.0))
    assert np.abs(snow - base).max() > 60 and np.abs(snow - base).mean() < 15
    pr = preset("autumn_maple")
    still = frame("autumn_maple", leaves=replace(pr["leaves"], fall_rate=0.0, litter=0.0))
    shed = frame("autumn_maple", leaves=replace(pr["leaves"], fall_rate=12.0, litter=0.0))
    litter = frame("autumn_maple", leaves=replace(pr["leaves"], fall_rate=0.0, litter=1.0))
    assert np.abs(shed - still).mean() > 0.05 and np.abs(litter - still).mean() > 0.5
    plain = frame("birch_grove", leaves=replace(preset("birch_grove")["leaves"], bark_marks=0.0))
    assert not np.array_equal(plain, frame("birch_grove"))
    green = frame("single_tree", leaves=Leaves(colors=((0.2, 0.36, 0.11),) * 3))
    red = frame("single_tree", leaves=Leaves(colors=((0.72, 0.22, 0.07),) * 3))
    assert red[..., 0].mean() > green[..., 0].mean() + 3.0


@needs_cv2
def test_new_presets_follow_a_score_and_keep_static_fields_fixed(tmp_path):
    from HNA.generation import Score, Sine
    from HNA.generation.scenes import render_scene
    from HNA.generation.trees import _bind_score, Wind, Dynamics, Leaves, Sun, Sky
    for name in ("forest_interior", "leaf_closeup"):
        sc = (Score(0.5, 10).add("light.intensity", Sine(0.3), base=1.0, depth=0.5, lo=0.0)
              .add("wind.strength", Sine(0.3), base=4.0, depth=2.0, lo=0.0)
              .add("leaves.flutter", Sine(0.3), base=1.0, depth=0.5, lo=0.0)
              .add("wind.gust_ms", Sine(0.3), base=0.0, depth=2.0))
        r = render_scene("trees", str(tmp_path / f"{name}.mp4"), duration_s=0.5, fps=10,
                         resolution=RES, score=sc, seed=1, codec="mp4v", preset_name=name)
        assert r.native.preset == name and "trees" in r.native.masks
    specs = dict(wind=Wind(), trees=Dynamics(), leaves=Leaves(), sun=Sun(), sky=Sky())
    for bad in ("sun.warmth", "sky.mist", "sky.snowfall", "leaves.fall_rate", "leaves.litter",
                "leaves.bark_marks", "leaves.glint_color"):
        with pytest.raises(ValueError):
            _bind_score(Score(5, 10).add(bad, Sine(0.1)), specs)


@needs_cv2
def test_sun_flecks_and_bokeh_follow_the_wind_without_wrapping():
    from HNA.generation.trees import build_scene
    from HNA.generation.trees.render import _drift_noise
    sc, _ = build_scene("forest_interior", RES, 2, seed=1)
    n = sc.oscillator_bank().f_n.size
    th = np.zeros(n)
    sc._theta_now = th
    calm = sc.background(1.0, 0.0, 0.0).astype(float)
    th2 = th.copy()
    th2[sc.bgosc["osc"]] = 0.02
    sc._theta_now = th2
    assert np.abs(sc.background(1.0, 0.0, 0.0).astype(float) - calm).mean() > 0.05
    th2[sc.bgosc["osc"]] = 50.0                                 # far past the padded range
    sc._theta_now = th2
    assert np.isfinite(sc.background(1.0, 0.0, 0.0)).all()
    # the mist noise stays aperiodic along its drift axis
    x = np.arange(0, 4000, 0.37)
    v = _drift_noise(x, np.zeros_like(x), 5, octaves=1)
    ac = np.correlate(v - v.mean(), v - v.mean(), "full")[v.size:]
    assert np.abs(ac[200:5000]).max() < 0.2 * ac[0]
