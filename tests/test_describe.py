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
