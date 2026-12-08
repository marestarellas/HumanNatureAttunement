"""Audio descriptors, signal profile, file fingerprints, folder batch and surrogates."""
import numpy as np
import pytest
import soundfile as sf

from HNA.core import Signal, list_surrogates, make_surrogate
from HNA.coupling import couple
from HNA.signals import describe, describe_folder, fingerprint, profile
from HNA.signals.audio import audio_descriptors

SR = 22050


def _noise(n, beta, rng):
    X = np.fft.rfft(rng.normal(size=n))
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    x = np.fft.irfft(X / f ** (beta / 2), n)
    return x / np.abs(x).max() * 0.5


def test_audio_descriptors_read_known_sounds():
    rng = np.random.default_rng(0)
    n = 4 * SR
    t = np.arange(n) / SR
    white, fs = audio_descriptors(samples=_noise(n, 0, rng), sr=SR)
    pink, _ = audio_descriptors(samples=_noise(n, 1, rng), sr=SR)
    tone, _ = audio_descriptors(samples=0.5 * np.sin(2 * np.pi * 1000 * t), sr=SR)
    assert fs == pytest.approx(50.0)
    assert abs(np.median(white["spectral_slope"])) < 0.15
    assert np.median(pink["spectral_slope"]) == pytest.approx(1.0, abs=0.15)
    assert np.median(tone["spectral_centroid"]) == pytest.approx(1000, abs=20)
    assert np.median(tone["spectral_flatness"]) < 0.01 < 0.3 < np.median(white["spectral_flatness"])
    assert np.median(tone["loudness_db"]) == pytest.approx(10 * np.log10(0.125), abs=0.2)


def _swell_wav(path, f_mod=0.25, seconds=60, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * SR) / SR
    x = _noise(t.size, 1, rng) * (0.55 + 0.45 * np.sin(2 * np.pi * f_mod * t))
    sf.write(str(path), x, SR)
    return path


def test_describe_and_fingerprint_audio(tmp_path):
    wav = _swell_wav(tmp_path / "swell.wav")
    sigs = describe(wav)
    assert {"env_broad", "loudness_db", "spectral_centroid", "spectral_flux"} <= set(sigs)
    assert all(isinstance(s, Signal) for s in sigs.values())
    assert set(describe(wav, envelopes=False)) == set(audio_descriptors(wav)[0])
    fp = fingerprint(wav)
    assert fp["modality"] == "audio"
    assert fp["loudness_db.breathing_peak_hz"] == pytest.approx(0.25, abs=0.04)
    assert fp["loudness_db.power_breathing"] > 0.5
    assert fp["carrier.beta"] == pytest.approx(1.0, abs=0.2)


def test_profile_of_a_signal():
    fs = 20.0
    t = np.arange(0, 120, 1 / fs)
    rng = np.random.default_rng(1)
    p = profile(Signal(np.sin(2 * np.pi * 0.2 * t) + 0.2 * rng.normal(size=t.size), fs), complexity=False)
    assert p["breathing_peak_hz"] == pytest.approx(0.2, abs=0.04)
    assert p["power_breathing"] > 0.6
    assert np.isnan(p["power_beta"])          # above the Nyquist frequency of the signal
    assert "dfa_alpha" not in p


def test_describe_folder_keeps_failed_files(tmp_path):
    _swell_wav(tmp_path / "a.wav", 0.2, 40)
    _swell_wav(tmp_path / "sub.wav", 0.3, 40, seed=1)
    (tmp_path / "broken.wav").write_bytes(b"not a sound")
    (tmp_path / "notes.txt").write_text("skipped")
    df = describe_folder(tmp_path, out=tmp_path / "out" / "table.csv")
    assert list(df["clip"]) == ["a", "broken", "sub"]
    assert df["error"].notna().sum() == 1
    assert df.set_index("clip").loc["sub", "loudness_db.breathing_peak_hz"] == pytest.approx(0.3, abs=0.05)
    assert (tmp_path / "out" / "table.csv").exists()
    sf.write(str(tmp_path / "quiet.wav"), np.zeros(SR * 3), SR)
    quiet = fingerprint(tmp_path / "quiet.wav")
    assert quiet["silent"] and "carrier.beta" not in quiet
    man = tmp_path / "manifest.csv"
    man.write_text("clip,path,category\nfirst,a.wav,sea\n")
    df2 = describe_folder(man)
    assert df2.loc[0, "category"] == "sea" and df2.loc[0, "modality"] == "audio"


def test_frequency_shift_is_the_null_for_a_tagged_response():
    fs = 250
    t = np.arange(0, 40, 1 / fs)
    rng = np.random.default_rng(2)
    drive = np.sin(2 * np.pi * 10 * t)
    resp = 0.3 * np.sin(2 * np.pi * 10 * t + 1.0) + rng.normal(size=t.size)
    assert {"phase_shuffle", "time_shift", "block_shuffle", "frequency_shift"} <= set(list_surrogates())
    kw = dict(fs=fs, f0=10, bw_hz=1, n_surrogates=60)
    locked = couple(drive, resp, "plv", surrogate="frequency_shift", **kw)
    kept = couple(drive, resp, "plv", surrogate="phase_shuffle", **kw)
    assert locked.value > 0.9 and locked.p < 0.05 and locked.null.mean() < 0.4
    assert kept.null.mean() > 0.8          # the phase shuffle keeps the tag in place
    s = make_surrogate(resp, "frequency_shift", np.random.default_rng(0), fs=fs)
    assert s.shape == resp.shape and np.std(s) == pytest.approx(np.std(resp), rel=0.1)
    assert sorted(make_surrogate(resp, "block_shuffle", np.random.default_rng(0), fs=fs)) == sorted(resp)


def test_runner_tags_follow_the_protocol_table():
    from HNA.experiment.protocol import TAGS_OF
    from HNA.experiment.runner import tags_of
    P = {"kind": "multitarget", "freqs_hz": [8.0, 10.0, 12.0], "phases_rad": [0.0, 1.0, 2.0]}
    assert tags_of(P) == (TAGS_OF["multitarget"](P), [0.0, 1.0, 2.0])
    assert tags_of({"kind": "flicker", "target": {"freq_hz": 15.0}}) == ([15.0], [0.0])
    assert tags_of({"kind": "frames"}) == ([], [])


def _moving_clip(path, n=90, fps=30.0, w=160, h=96):
    """Top half flickers at 3 Hz, bottom half carries a drifting texture."""
    import cv2
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur((rng.random((h, w * 3)) * 255).astype(np.uint8), (0, 0), 2)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for k in range(n):
        f = np.zeros((h, w), np.uint8)
        f[: h // 2] = int(127 + 100 * np.sin(2 * np.pi * 3 * k / fps))
        f[h // 2:] = tex[h // 2:, 2 * k: 2 * k + w]
        vw.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    vw.release()
    return path


def test_region_signals_separate_parts_of_the_frame(tmp_path):
    from HNA.modalities.video import region_signals
    from HNA.signals import fingerprint_regions
    clip = _moving_clip(tmp_path / "two.mp4")
    rr = region_signals(clip, regions={"top": (0, 0, 1, 0.5), "bottom": (0, 0.5, 1, 1)}, target_long=160)
    top, bottom = rr.names.index("top"), rr.names.index("bottom")
    lum = rr.signals["luminance"]
    assert lum[:, top].std() > 10 * lum[:, bottom].std()            # the flicker is in the top half
    flow = rr.signals["flow_mag"][5:]
    assert flow[:, bottom].mean() == pytest.approx(2.0, abs=0.3)      # the texture drifts 2 px per frame
    assert flow[:, bottom].mean() > 2 * flow[:, top].mean()
    grid = region_signals(clip, grid=(2, 4), target_long=160, flow=False)
    assert grid.grid_shape == (2, 4) and grid.signals["luminance"].shape == (90, 8)
    assert grid.map("luminance").shape == (2, 4)
    tiles = region_signals(clip, patch_frac=0.5, target_long=160, flow=False)
    assert tiles.grid_shape == (2, 3)                                 # 48 px tiles on 160 x 96
    assert region_signals(clip, patch_px=24, target_long=160, flow=False).grid_shape == (4, 6)
    moving = np.tile([[0.0, 0.0, 0.5, 0.5]], (90, 1))
    mask = np.zeros((96, 160), bool)
    mask[:48] = True
    mm = region_signals(clip, regions={"gaze": moving, "mask": mask}, target_long=160, flow=False)
    assert np.allclose(mm.signals["luminance"][:, 1], lum[:, top], atol=0.02)
    with pytest.raises(ValueError):
        region_signals(clip, grid=(2, 2), patch_px=10)
    sigs = describe(clip, grid=(2, 2), whole=False, region_params={"flow": False, "target_long": 160})
    assert sigs["region.luminance"].channel("r0c0").data.shape == (90,)
    df = fingerprint_regions(clip, grid=(2, 2), flow=False, target_long=160, window_s=2)
    assert list(df["region"]) == ["r0c0", "r0c1", "r1c0", "r1c1"] and {"row", "col", "x0", "luminance.beta"} <= set(df)
    table = describe_folder(tmp_path, by_region={"grid": (1, 2), "flow": False, "window_s": 2})
    assert len(table) == 2 and set(table["clip"]) == {"two"}


def test_shared_scene_targets_scale_the_scene_setting():
    from HNA.generation import Score, Sine, trees
    from HNA.generation.scenes import SHARED_TARGETS, list_scenes, resolve_score, scene_info
    for name in list_scenes():
        assert "light.intensity" in scene_info(name).shared and set(scene_info(name).shared) <= set(SHARED_TARGETS)
    score = (Score(10, 30).add("wind.strength", Sine(0.2), base=1.0, depth=0.5, lo=0.2)
             .add("trees.freq_scale", Sine(0.1), base=1.0, depth=0.1))
    out, notes = resolve_score("trees", score, preset_name="grove")
    speed = trees.preset("grove", 0)["wind"].speed_ms
    tr = out["wind.speed_ms"]
    assert (tr.base, tr.depth, tr.lo, tr.label) == (speed, 0.5 * speed, 0.2 * speed, "wind.strength")
    assert out["trees.freq_scale"].depth == 0.1 and len(notes) == 1
    assert score["wind.strength"].base == 1.0                       # the given score is left as it was
    with pytest.raises(ValueError, match="no shared target"):
        resolve_score("sea", Score(5, 30).add("wind.strength", Sine(0.2), base=1.0))
    both = Score(5, 30).add("light.intensity", Sine(0.2), base=1.0).add("sun.intensity", Sine(0.3), base=1.0)
    with pytest.raises(ValueError, match="same parameter"):
        resolve_score("sea", both)


def test_shared_light_target_moves_the_fire(tmp_path):
    from HNA.generation import Score, Sine
    from HNA.generation.scenes import render_scene
    from HNA.modalities.video import region_signals
    score = Score(6, 30).add("light.intensity", Sine(0.5), base=1.0, depth=0.4)
    r = render_scene("fire", tmp_path / "fire.mp4", duration_s=6, fps=30, resolution=(160, 90), score=score)
    assert any("fire.brightness" in n for n in r.notes)
    lum = region_signals(r.out, regions={"all": (0, 0, 1, 1)}, flow=False).signals["luminance"][:, 0]
    drive = np.sin(2 * np.pi * 0.5 * np.arange(lum.size) / 30)
    assert np.corrcoef(drive, lum)[0, 1] > 0.5


def test_retuned_presets_keep_the_earlier_ones_by_name():
    from HNA.generation import fire, trees
    new, old = fire.get("campfire")[0], fire.get("campfire_regular")[0]
    assert (old.puff_depth, old.puff_jitter, old.flicker) == (0.35, 0.10, 0.0)
    assert new.puff_depth < old.puff_depth and new.flicker > 0
    assert fire.get("candle")[0].puff_depth == 0.0 and fire.get("candle_regular")[0].puff_depth == 0.30
    assert "flicker" in fire.SCORABLE_FLAME
    p, q = trees.preset("single_tree"), trees.preset("single_tree_fluttering")
    assert (q["wind"].turbulence, q["leaves"].flutter, q["dynamics"].twig_hz) == (0.3, 1.0, 5.0)
    assert p["wind"].turbulence > q["wind"].turbulence and p["leaves"].flutter < 1.0
    assert set(trees.PRESETS) >= {"grove", "grove_fluttering", "canopy_closeup"}
    assert trees.preset("canopy_closeup")["leaves"].flutter == 1.0


def test_sea_sky_light_follows_a_scored_sun():
    from dataclasses import replace
    from HNA.generation.sea import Sky
    from HNA.generation.sea.render_simple import _sky_color, _sky_gain
    rays = np.array([[0.0, 0.8, 0.6]])
    sun_dir, col = np.array([0.0, -1.0, 0.2]), np.ones(3)
    assert _sky_gain(Sky(), 1.3) == 1.0                                # unset: the sky keeps its colours
    lit = replace(Sky(), sun_ref=1.0)
    assert np.allclose(_sky_color(rays, lit, sun_dir, col, 1.3), 1.3 * _sky_color(rays, lit, sun_dir, col, 1.0), atol=1e-3)
    assert np.allclose(_sky_color(rays, Sky(), sun_dir, col, 1.0), _sky_color(rays, lit, sun_dir, col, 1.0))


def test_compare_to_filmed_reads_a_fingerprint():
    from HNA.generation.reference import FAMILY_OF_SCENE, FILMED, compare_to_filmed, distance_to_filmed
    assert set(FAMILY_OF_SCENE.values()) <= set(FILMED)
    med = {m: v["median"] for m, v in FILMED["fire"].items()}
    t = compare_to_filmed(med, "fire")
    assert t["inside"].all() and distance_to_filmed(med, "fire") == pytest.approx(0.0, abs=1e-9)
    off = dict(med, **{"frame_diff.power_theta": 0.57})
    row = compare_to_filmed(off, "fire").set_index("metric").loc["frame_diff.power_theta"]
    assert not row["inside"] and row["distance"] > 2
    with pytest.raises(KeyError):
        compare_to_filmed(med, "lava")
