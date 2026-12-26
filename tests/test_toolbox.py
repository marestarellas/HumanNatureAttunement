"""Smoke tests for the HNA toolbox: imports, study independence, core estimators."""
from __future__ import annotations

import importlib
import importlib.util
import pkgutil
import re
from pathlib import Path

import numpy as np
import pytest

import HNA

SRC = Path(HNA.__file__).resolve().parent
OPTIONAL = {"cv2": ("HNA.modalities.video",),
            "bpy": tuple(f"HNA.generation.blender3d.{m}" for m in ("blender_job", "looks", "wind_gn", "wind_tree"))}   # bpy exists only inside Blender

# Names that belong to a particular study (subject layout, condition labels,
# pipeline file names). None of them may appear in toolbox code.
STUDY_TOKENS = re.compile(
    r"\b(VIZ|MULTI|RS1|RS2)\b|subjects\.json|merged_annotated|data/processed|"
    r"hna_pilot|CONDITION_COLORS|CONDITION_ORDER|condition_triggers"
)


def _all_modules():
    for info in pkgutil.walk_packages([str(SRC)], prefix="HNA."):
        yield info.name


@pytest.mark.parametrize("name", sorted(_all_modules()))
def test_every_module_imports(name):
    for dep, prefix in OPTIONAL.items():
        if name.startswith(prefix) and importlib.util.find_spec(dep) is None:  # prefix is a tuple
            pytest.skip(f"{name} needs optional dependency {dep}")
    importlib.import_module(name)


def test_version_is_set():
    assert re.match(r"^\d+\.\d+\.\d+", HNA.__version__)


def test_no_study_specific_names_in_code():
    hits = []
    for path in SRC.rglob("*.py"):
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if STUDY_TOKENS.search(line):
                hits.append(f"{path.relative_to(SRC)}:{i}: {line.strip()}")
    assert not hits, "study-specific names in toolbox code:\n" + "\n".join(hits)


def _pair(fs=20.0, dur=300.0, f0=0.2, lag_s=0.5, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, 1 / fs)
    x = np.sin(2 * np.pi * f0 * t) + noise * rng.standard_normal(t.size)
    y = np.sin(2 * np.pi * f0 * (t - lag_s)) + noise * rng.standard_normal(t.size)
    return x, y, fs


def test_plv_separates_locked_from_independent():
    from HNA.coupling import plv_phase_sync

    x, y, fs = _pair()
    locked = plv_phase_sync(x, y, fs, f0=0.2)
    rng = np.random.default_rng(1)
    indep = plv_phase_sync(x, rng.standard_normal(x.size), fs, f0=0.2)
    assert locked.plv > 0.9
    assert indep.plv < locked.plv - 0.5


def test_windowed_xcorr_finds_the_lag():
    from HNA.coupling import windowed_xcorr

    x, y, fs = _pair(f0=0.05, lag_s=2.0, noise=0.1)
    res = windowed_xcorr(x, y, fs, win_sec=120.0, step_sec=30.0, max_lag_sec=5.0)
    assert np.all(res.peak_r > 0.8)
    assert np.median(np.abs(res.peak_lag_s)) == pytest.approx(2.0, abs=0.3)


def test_bandpass_keeps_the_passband():
    from HNA.dsp import bandpass

    fs = 100.0
    t = np.arange(0, 60, 1 / fs)
    slow, fast = np.sin(2 * np.pi * 1.0 * t), np.sin(2 * np.pi * 20.0 * t)
    out = bandpass(slow + fast, fs, 0.5, 2.0)
    core = slice(500, -500)
    assert np.corrcoef(out[core], slow[core])[0, 1] > 0.99


def test_windowed_xcorr_windows_are_independent():
    # Each window is demeaned on a copy: a window's peak equals the peak of
    # the same segment analysed alone, and the inputs stay unchanged.
    from HNA.coupling import windowed_xcorr

    x, y, fs = _pair(f0=0.05, lag_s=2.0, noise=0.5)
    x = x + np.linspace(0, 3, x.size)
    x0, y0 = x.copy(), y.copy()
    kw = dict(win_sec=60.0, step_sec=10.0, max_lag_sec=5.0, detrend=False, zscore=False)
    res = windowed_xcorr(x, y, fs, **kw)
    assert np.array_equal(x, x0) and np.array_equal(y, y0)
    w, h = int(60 * fs), int(10 * fs)
    k = 5
    alone = windowed_xcorr(x[k * h:k * h + w], y[k * h:k * h + w], fs, **kw)
    assert res.peak_r[k] == pytest.approx(alone.peak_r[0], abs=1e-12)


def test_welch_band_powers_peaks_in_alpha():
    from HNA.features.psd import welch_band_powers

    fs = 256.0
    t = np.arange(0, 20, 1 / fs)
    rng = np.random.default_rng(0)
    x = np.sin(2 * np.pi * 10.0 * t) + 0.1 * rng.standard_normal(t.size)
    p = welch_band_powers(x, fs=fs)
    abs_p = {k: v for k, v in p.items() if k.endswith("_abs")}
    assert max(abs_p, key=abs_p.get) == "alpha_abs"


def test_sea_fp_and_wind_speed_are_inverse():
    from HNA.generation.sea import U10_to_fp, fp_to_U10

    for fp in (0.08, 0.2, 0.5):
        assert U10_to_fp(fp_to_U10(fp)) == pytest.approx(fp)


def test_sea_ocean_is_reproducible_by_seed():
    from HNA.generation.sea import FFTOcean

    a = FFTOcean(N=64, L=200.0, U10=6.0, seed=3).state_at(1.5).h
    b = FFTOcean(N=64, L=200.0, U10=6.0, seed=3).state_at(1.5).h
    c = FFTOcean(N=64, L=200.0, U10=6.0, seed=4).state_at(1.5).h
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_sea_slower_wind_gives_faster_waves():
    # The height spectrum at a point peaks higher in frequency for a
    # higher requested f_p (lower wind speed).
    from scipy.signal import welch
    from HNA.generation.sea import FFTOcean, fp_to_U10

    fs = 8.0
    t = np.arange(0, 120, 1 / fs)
    peaks = []
    for fp in (0.12, 0.4):
        oc = FFTOcean(N=64, L=200.0, U10=fp_to_U10(fp), seed=1)
        h = np.array([oc.state_at(tt).h[::8, ::8].ravel() for tt in t])
        f, p = welch(h, fs=fs, nperseg=int(fs * 40), axis=0)
        peaks.append(f[1:][np.argmax(p.mean(1)[1:])])
    assert peaks[1] > 2 * peaks[0]


@pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="needs opencv")
def test_sea_renders_and_reads_back(tmp_path):
    from HNA.generation.sea import synthesise
    from HNA.modalities.video import quantify_video

    res = synthesise(str(tmp_path / "clip.mp4"), f_p_hz=0.3, duration_s=6, fps=10,
                     resolution=(96, 54), grid_N=32, progress=False)
    feats = quantify_video(res.out_mp4, target_long=96, include_flow=False,
                           include_modal=False, include_complexity=False)
    assert feats.timestack is not None
    assert np.isfinite(feats.timestack.dominant_freq_hz)


# ---------------------------------------------------------------------------
# Drivers, scores, channels (HNA.generation)
# ---------------------------------------------------------------------------

HAVE_CV2 = importlib.util.find_spec("cv2") is not None


@pytest.mark.parametrize("beta", [0.0, 1.0, 2.0])
def test_power_law_noise_has_requested_exponent(beta):
    from HNA.generation import PowerLawNoise
    from HNA.generation.validate import spectral_exponent
    d = PowerLawNoise(beta=beta, duration_s=300, seed=1, f_lo_hz=0.01, f_hi_hz=5)
    t, y = d.sample(30, 300)
    assert abs(spectral_exponent(y, 30, 0.02, 4) - beta) < 0.1
    assert abs(y.std() - 1) < 0.05


def test_drivers_round_trip_through_json():
    import json
    from HNA.generation import Sine, PowerLawNoise, Pacer, Delay, Clip, driver_from_dict
    d = Clip(0.5 * Sine(0.1) + Delay(PowerLawNoise(beta=1, duration_s=60, seed=2), lag_s=1)
             - Pacer(0.15), lo=-2, hi=2)
    d2 = driver_from_dict(json.loads(json.dumps(d.to_dict())))
    t = np.linspace(0, 200, 1001)
    assert np.array_equal(d(t), d2(t))
    assert isinstance(d(3.0), float)


def test_ssvep_frequencies_are_frame_locked():
    from HNA.generation import ssvep_frequencies, is_frame_locked
    fs = ssvep_frequencies(60, f_min=6)
    assert {20.0, 15.0, 12.0, 10.0, 7.5, 6.0} <= set(fs)
    assert all(is_frame_locked(f, 60) for f in fs)
    assert not is_frame_locked(12.0, 30)


def test_score_samples_saves_and_flags_problems(tmp_path):
    from HNA.generation import Score, Sine, Square
    sc = (Score(10, 30).add("image.gain", Sine(0.5), base=1, depth=0.2)
          .add("image.sky.gain", Square(12), base=1, depth=0.1)
          .add("sun.intensity", Sine(20.0), base=1, depth=0.5, lo=0.8))
    df = sc.sample()
    assert len(df) == 300 and list(df.columns[:2]) == ["t_s", "frame"]
    warn = " ".join(sc.check())
    assert "not frame-locked" in warn and "Nyquist" in warn and "clipped" in warn
    p = sc.save(tmp_path / "s.json")
    assert np.allclose(Score.load(p).sample().values, df.values)
    sc.save_csv(tmp_path / "s.csv")
    assert (tmp_path / "s.csv").exists()


def test_frame_modulator_gain_acts_in_linear_light_and_in_regions():
    from HNA.generation import Score, Constant
    from HNA.generation.channels import FrameModulator, horizon_masks, srgb_to_linear
    frame = np.full((40, 60, 3), 128, np.uint8)
    regions = horizon_masks(60, 40, horizon_frac=0.5, feather_frac=1e-6)
    sc = Score(1, 30).add("image.sky.gain", Constant(2.0))
    out = FrameModulator(sc, regions).apply(frame, 0.0)
    lin_in = srgb_to_linear(np.float32(128 / 255))
    lin_top = srgb_to_linear(out[5, 5, 0] / 255.0)
    assert abs(lin_top / lin_in - 2.0) < 0.02
    assert np.array_equal(out[35], frame[35])
    with pytest.raises(ValueError):
        FrameModulator(Score(1, 30).add("image.trees.gain", Constant(1.0)), regions)


def test_sea_score_rejects_wind_tracks():
    from HNA.generation import Score, Sine
    from HNA.generation.sea import synthesise
    with pytest.raises(ValueError, match="wind_gusts"):
        synthesise("unused.mp4", duration_s=1, fps=5, resolution=(16, 9), grid_N=16,
                   progress=False, score=Score(1, 5).add("wind.speed_U10", Sine(0.1)))


@pytest.mark.skipif(not HAVE_CV2, reason="needs opencv")
def test_sea_score_moves_light_and_validates(tmp_path):
    from HNA.generation import Score, Sine
    from HNA.generation.sea import synthesise, macros
    from HNA.generation.validate import validate_track
    sc = Score(12, 10).extend(macros.sun(Sine(0.5), depth=0.6))
    res = synthesise(str(tmp_path / "sun.mp4"), f_p_hz=0.2, duration_s=12, fps=10,
                     resolution=(96, 54), grid_N=32, progress=False, score=sc)
    v = validate_track(res.out_mp4, sc, "sun.intensity")
    assert v["r"] > 0.5 and v["peaks"][0]["passed"]
    assert (tmp_path / "sun.mp4.score.json").exists()


@pytest.mark.skipif(not HAVE_CV2, reason="needs opencv")
def test_modulate_video_retimes_footage(tmp_path):
    from HNA.generation import Score, Constant
    from HNA.generation.channels import modulate_video
    from HNA.generation.video_io import VideoWriter, probe
    src = tmp_path / "bar.mp4"
    with VideoWriter(src, 10, (32, 16), codec="mp4v") as w:
        for k in range(60):
            f = np.zeros((16, 32, 3), np.uint8)
            f[:, k % 32] = 255
            w.write(f)
    sc = Score(2.0, 10).add("time.speed", Constant(2.0))
    r = modulate_video(src, tmp_path / "fast.mp4", sc, codec="mp4v")
    assert r["n_frames"] == 20 and abs(r["source_used_s"] - 3.8) < 0.05
    assert probe(tmp_path / "fast.mp4")["n_frames"] == 20
    with pytest.raises(ValueError, match="needs source frame"):
        modulate_video(src, tmp_path / "too_long.mp4", Score(5.0, 10).add("time.speed", Constant(2.0)),
                       codec="mp4v")


@pytest.mark.skipif(not HAVE_CV2, reason="video module needs opencv")
def test_codec_peaks_finds_narrow_peaks_and_ignores_slopes():
    from HNA.generation import PowerLawNoise
    from HNA.modalities.video.fingerprint import codec_peaks
    t, x = PowerLawNoise(beta=2, duration_s=60, seed=3, f_hi_hz=14.9, fs_hz=30).sample(30, 60)
    assert codec_peaks(x, 30.0) == []
    pulsed = x + 0.05 * (np.arange(t.size) % 3 == 0)      # P-frame every 3 frames
    assert 10.0 in codec_peaks(pulsed, 30.0)


@pytest.mark.skipif(not HAVE_CV2, reason="needs opencv")
def test_timestack_returns_nan_without_interior_peak(tmp_path):
    from HNA.generation import PowerLawNoise
    from HNA.generation.video_io import VideoWriter
    from HNA.modalities.video import extract_timestack
    t, y = PowerLawNoise(beta=2, duration_s=40, seed=1, f_hi_hz=4).sample(10, 40)
    with VideoWriter(tmp_path / "drift.mp4", 10, (32, 32), codec="mp4v") as w:
        for v in y:
            w.write(np.full((32, 32, 3), int(np.clip(128 + 40 * v, 0, 255)), np.uint8))
    assert np.isnan(extract_timestack(str(tmp_path / "drift.mp4"), 10.0).dominant_freq_hz)
    tt = np.arange(400) / 10
    with VideoWriter(tmp_path / "wave.mp4", 10, (32, 32), codec="mp4v") as w:
        for v in np.sin(2 * np.pi * 0.5 * tt):
            w.write(np.full((32, 32, 3), int(128 + 60 * v), np.uint8))
    assert abs(extract_timestack(str(tmp_path / "wave.mp4"), 10.0).dominant_freq_hz - 0.5) < 0.13
