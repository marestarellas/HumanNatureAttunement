"""Shared contracts: Signal, registries, scenes, protocol."""
import json

import numpy as np
import pytest

from HNA.core import Signal, align, as_pair, sliding, spectral_exponent, tag_snr
from HNA.coupling import (CouplingResult, couple, couple_all, list_methods, register,
                          to_frame, plv_phase_sync, windowed_xcorr)
from HNA.features import extract, list_features, register_feature, dfa_alpha


def _pair(fs=20.0, dur=300.0, lag_s=1.5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, 1 / fs)
    drive = np.sin(2 * np.pi * 0.1 * t) + 0.6 * np.cumsum(rng.standard_normal(t.size)) / 30
    x = drive + 0.3 * rng.standard_normal(t.size)
    y = np.roll(drive, int(lag_s * fs)) + 0.3 * rng.standard_normal(t.size)
    return x, y, fs


def test_signal_shapes_and_crop():
    s = Signal(np.arange(1000.0), 100.0, name="a", t0=5.0, events=({"t": 6.0, "ev": "x"}, {"t": 12.0}))
    assert s.duration_s == 10.0 and s.t_end == 15.0
    c = s.crop(6.0, 7.0)
    assert c.n_samples == 100 and c.t0 == 6.0 and c.data[0] == 100.0 and len(c.events) == 1
    m = Signal(np.ones((50, 3)), 10.0, channels=("a", "b", "c"))
    assert m.channel("b").data.shape == (50,) and m.mean(["a", "c"]).data.ndim == 1
    with pytest.raises(ValueError):
        Signal(np.ones((50, 3)), 10.0, channels=("a",))


def test_align_puts_two_rates_on_one_grid():
    t = np.arange(0, 60, 1 / 100.0)
    a = Signal(np.sin(2 * np.pi * 0.5 * t), 100.0, t0=0.0)
    tb = np.arange(10, 50, 1 / 25.0)
    b = Signal(np.sin(2 * np.pi * 0.5 * tb), 25.0, t0=10.0)
    x, y = align(a, b)
    assert x.fs == y.fs == 25.0 and x.t0 == y.t0 == 10.0 and x.n_samples == y.n_samples
    assert np.corrcoef(x.data[20:-20], y.data[20:-20])[0, 1] > 0.999
    xa, ya, fs = as_pair(a, b)
    assert fs == 25.0 and xa.size == ya.size


def test_registry_matches_the_family_functions():
    x, y, fs = _pair()
    r = couple(x, y, "plv", fs=fs, f0=0.1)
    assert isinstance(r, CouplingResult) and r.family == "oscillatory"
    assert r.value == pytest.approx(plv_phase_sync(x, y, fs, f0=0.1).plv)
    r = couple(x, y, "xcorr", fs=fs, max_lag_sec=5.0)
    ref = windowed_xcorr(x, y, fs, win_sec=len(x) / fs, step_sec=len(x) / fs, max_lag_sec=5.0)
    assert r.value == pytest.approx(ref.peak_r[0])
    assert abs(abs(r.extras["peak_lag_s"]) - 1.5) < 0.2


def test_windows_and_surrogates_for_any_method():
    x, y, fs = _pair()
    noise = np.random.default_rng(5).standard_normal(x.size)
    r = couple(x, y, "pearson", fs=fs, win_sec=60, step_sec=30, n_surrogates=99, surrogate="time_shift")
    assert r.values.size == r.times_s.size == 9 and r.p is not None
    r0 = couple(x, noise, "xcorr", fs=fs, max_lag_sec=5.0, n_surrogates=99)
    r1 = couple(x, y, "xcorr", fs=fs, max_lag_sec=5.0, n_surrogates=99)
    assert r1.p <= 0.02 and r0.p > 0.05


def test_couple_all_and_new_method():
    x, y, fs = _pair(dur=120.0)

    @register("abs_pearson", family="linear", needs_fs=False)
    def _abs_pearson(a, b, fs=None):
        return abs(float(np.corrcoef(a, b)[0, 1])), {"sign": float(np.sign(np.corrcoef(a, b)[0, 1]))}

    assert "abs_pearson" in list_methods("linear")
    res = couple_all(x, y, fs=fs, families=["linear"])
    table = to_frame(res)
    assert {"pearson", "xcorr", "abs_pearson"} <= set(table["method"]) and "sign" in table.columns
    assert couple(x, y, "abs_pearson", win_sec=30, fs=fs).values.size > 1
    with pytest.raises(TypeError):
        couple(x, y, "pac_tort", fs=fs)          # bands are required
    with pytest.raises(KeyError):
        couple(x, y, "nope", fs=fs)


def test_signals_of_different_modalities_couple_directly():
    x, y, fs = _pair()
    env = Signal(x, fs, name="swell", modality="audio")
    body = Signal(y[::2], fs / 2, name="respiration", modality="respiration")
    r = couple(env, body, "xcorr", max_lag_sec=5.0)
    assert r.value > 0.5 and r.params["fs"] == fs / 2


def test_extract_features():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.standard_normal(4000))
    f = extract(x, ["dfa_alpha", "spectral_exponent", "perm_entropy"], fs=100.0)
    assert f["dfa_alpha"] == pytest.approx(dfa_alpha(x)) and 1.5 < f["spectral_exponent"] < 2.5
    eeg = Signal(rng.standard_normal((2000, 2)), 250.0, channels=("Oz", "Pz"), modality="eeg")
    table = extract(eeg, ["perm_entropy", "band_power"], win_sec=2.0, step_sec=2.0)
    assert set(table["channel"]) == {"Oz", "Pz"} and len(table) == 8 and "band_power.alpha_rel" in table

    @register_feature("rms", family="spectral")
    def _rms(x, fs=None):
        return float(np.sqrt(np.mean(np.square(x))))

    assert "rms" in list_features() and extract(x, ["rms"])["rms"] > 0


def test_spectral_measures_have_one_copy():
    from HNA.acquisition import sync
    from HNA.generation import validate
    from HNA.core import spectral
    assert validate.spectral_exponent is spectral.spectral_exponent
    assert validate.peak_snr is spectral.peak_snr
    assert sync.tag_snr is spectral.tag_snr
    t = np.arange(0, 20, 1 / 250.0)
    x = 3.0 * np.sin(2 * np.pi * 12 * t) + np.random.default_rng(0).standard_normal(t.size)
    s = tag_snr(x, 250.0, 12.0)
    assert s["amplitude"] == pytest.approx(3.0, abs=0.1) and s["snr_db"] > 25
    white = np.random.default_rng(2).standard_normal(20000)
    assert abs(spectral_exponent(white, 250.0, 3, 45)) < 0.15
    assert abs(spectral_exponent(white + 5 * np.sin(2 * np.pi * 10 * np.arange(20000) / 250.0),
                                 250.0, 3, 45, exclude_hz=[10.0])) < 0.2


def test_sliding_windows():
    t, out = sliding(lambda a: a.mean(), np.arange(100.0), fs=10.0, win_sec=2.0, step_sec=1.0)
    assert len(out) == 9 and t[0] == 1.0 and out[0] == pytest.approx(9.5)


def test_scene_registry():
    from HNA.generation import Score, Sine
    from HNA.generation.scenes import list_scenes, render_scene, scene_info
    assert {"sea", "fire", "trees"} <= set(list_scenes())
    assert "fire." in scene_info("fire").targets
    bad = Score(duration_s=2.0, fps=30.0).add("wind.speed", Sine(0.2), base=1.0)
    with pytest.raises(ValueError):
        render_scene("fire", "unused.mp4", score=bad)


def test_protocol_expected(tmp_path):
    from HNA.experiment import Protocol
    proto = dict(name="t", refresh_hz=60.0, iti_s=2.0, blocks=[
        dict(label="ssvep_flicker_7.5Hz", part="ssvep", duration_s=10.0, repeats=2,
             paradigm=dict(kind="flicker", target=dict(freq_hz=7.5))),
        dict(label="ssvep_flicker_7Hz", part="ssvep", duration_s=10.0,
             paradigm=dict(kind="flicker", target=dict(freq_hz=7.0))),
        dict(label="assr_two", part="assr", duration_s=30.0, audio="missing.wav",
             tags=dict(freqs_hz=[], audio_hz=[37.0, 43.0], im_hz=[6.0])),
        dict(label="hft", part="hft", duration_s=50.0, repeats=2, cond=[{"certainty": 0.9}, {"certainty": 0.5}],
             paradigm=dict(kind="frames", file="x.npy"), tags=dict(freqs_hz=[1.2, 12.0], im_hz=[10.8, 13.2])),
    ])
    path = tmp_path / "p.json"
    path.write_text(json.dumps(proto), encoding="utf8")
    p = Protocol.load(path)
    assert p.n_trials == 6 and p.duration_s == pytest.approx(172.0)
    assert p.blocks[0].expected()["freqs_hz"] == [7.5]
    assert p.blocks[2].kind == "audio" and p.blocks[2].expected()["im_hz"] == [6.0]
    assert p.blocks[3].expected(1)["cond"] == {"certainty": 0.5}
    problems = p.check()
    assert any("7 Hz" in m for m in problems) and any("missing.wav" in m for m in problems)
    assert not any("7.5 Hz" in m for m in problems)


def test_session_analysis_recovers_a_tag():
    """A synthetic recording with a 10 Hz response during one trial."""
    from HNA.experiment.analysis import tag_table, trial_table
    from HNA.experiment.trials import Session, Trial
    fs = 250.0
    t = np.arange(0, 30, 1 / fs)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((t.size, 3)) * 2.0
    on = (t >= 5) & (t < 25)
    X[on, 1] += 2.0 * np.sin(2 * np.pi * 10.0 * t[on])
    eeg = Signal(X, fs, name="EEG", modality="eeg", t0=100.0, channels=("PO7", "Oz", "PO8"))
    tr = Trial(index=1, label="ssvep_flicker_10Hz", part="ssvep", t_start=105.0, t_end=125.0,
               refresh_hz=60.0, rate=1.0, freqs_hz=[10.0])
    sess = Session(eeg=eeg, trials=[tr])
    rows = tag_table(sess)
    tag = next(r for r in rows if r["kind"] == "tag")
    assert tag["snr_db"] > 10 and tag["amplitude_uv"] == pytest.approx(2.0 / 3, abs=0.2)
    assert abs(trial_table(sess)[0]["exp_visual"]) < 0.4


def test_from_score_gives_ground_truth_signals():
    from HNA.generation import Score, Sine
    from HNA.signals import from_score
    sc = Score(duration_s=10.0, fps=30.0).add("image.gain", Sine(0.5), base=1.0)
    sig = from_score(sc)["image.gain"]
    assert sig.fs == pytest.approx(30.0) and sig.modality == "driver" and sig.n_samples == 300
