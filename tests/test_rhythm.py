"""Rhythm retrieval: spectra, the 1/f part, peaks, sine fits, tables of measures."""
import numpy as np
import pytest

from HNA.core import rhythm as R
from HNA.core.signal import Signal

FS = 24.0


def _noise(T, beta, seed):
    rng = np.random.default_rng(seed)
    n = int(T * FS)
    f = np.fft.rfftfreq(n, 1 / FS)
    amp = np.where(f > 0, np.maximum(f, 1e-9) ** (-beta / 2), 0.0)
    x = np.fft.irfft(amp * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)), n)
    return x / x.std()


def _tones(T, seed=0):
    t = np.arange(int(T * FS)) / FS
    return _noise(T, 1.0, seed) + np.sin(2 * np.pi * 0.3 * t) + 0.7 * np.sin(2 * np.pi * 0.5 * t + 1.0)


def test_spectrum_methods_share_one_interface():
    assert {"periodogram", "welch", "multitaper"} <= set(R.list_spectra())
    x = _noise(60, 1.0, 0)
    for m in R.list_spectra():
        s = R.spectrum(x, FS, m)
        f, P = s
        assert f.size == P.size and s.dof >= 2 and s.resolution_hz > 0
    assert R.spectrum(x, FS, "multitaper").dof > R.spectrum(x, FS, "periodogram").dof
    with pytest.raises(ValueError):
        R.spectrum(x, FS, "nope")


@pytest.mark.parametrize("beta", [0.0, 1.0, 2.0])
def test_slope_of_noise_is_recovered(beta):
    got = [R.retrieve(_noise(120, beta, s), FS)["beta"] for s in range(6)]
    assert abs(np.mean(got) - beta) < 0.15


def test_robust_fit_keeps_tones_out_of_the_slope():
    lin, rob = [], []
    for s in range(6):
        spec = R.spectrum(_tones(120, s) + 2 * np.sin(2 * np.pi * 0.12 * np.arange(120 * 24) / FS), FS, "multitaper")
        lin.append(R.aperiodic(spec, (0.05, 5.0), "linear")["beta"])
        rob.append(R.aperiodic(spec, (0.05, 5.0), "robust")["beta"])
    assert abs(np.mean(rob) - 1.0) < abs(np.mean(lin) - 1.0)
    assert abs(np.mean(rob) - 1.0) < 0.15


def test_retrieve_finds_asked_tones_and_names_the_rest():
    r = R.retrieve(_tones(60), FS, asked=(0.3, 0.5))
    assert all(a["present"] for a in r["asked"])
    assert abs(r["asked"][0]["found_hz"] - 0.3) < 0.02 and abs(r["asked"][1]["found_hz"] - 0.5) < 0.02
    assert abs(r["asked"][0]["amplitude"] - 1.0) < 0.2 and abs(r["asked"][1]["amplitude"] - 0.7) < 0.2
    # asking for one tone leaves the other as an extra peak
    r1 = R.retrieve(_tones(60), FS, asked=(0.3,))
    assert any(abs(p["hz"] - 0.5) < 0.02 for p in r1["extra"])
    keys = R.rhythm_keys(r)
    assert keys["at_0.3.present"] == 1.0 and keys["n_peaks"] >= 2


def test_noise_alone_gives_few_peaks():
    n = sum(len(R.retrieve(_noise(60, b, s), FS)["peaks"]) for b in (0.0, 1.0, 2.0) for s in range(10))
    assert n <= 6                                   # 30 clips


def test_sine_fit_reads_amplitude_and_phase_from_under_two_cycles():
    t = np.arange(int(16 * FS)) / FS
    x = 3.0 + 0.02 * t + 0.8 * np.cos(2 * np.pi * 0.1 * t + 0.6)
    (f,) = R.sine_fit(x, FS, [0.1])
    assert abs(f["amplitude"] - 0.8) < 0.02 and abs(f["phase_rad"] - 0.6) < 0.05 and f["share"] > 0.9


def test_relation_names_harmonics_and_sums():
    assert R.relation(0.6, (0.3, 0.5), 0.02) == "2 x 0.3"
    assert R.relation(0.8, (0.3, 0.5), 0.02) == "0.3 + 0.5"
    assert R.relation(0.2, (0.3, 0.5), 0.02) == "0.5 - 0.3"
    assert R.relation(0.41, (0.3, 0.5), 0.02) == ""


def test_rhythm_table_tells_which_measure_carries_the_rhythm():
    from HNA.signals import rhythm_table, family_of
    t = np.arange(int(60 * FS)) / FS
    drive = np.sin(2 * np.pi * 0.3 * t)
    sigs = {"luminance": Signal(0.5 + 0.2 * drive + 0.02 * _noise(60, 1, 1), FS, name="luminance"),
            "frame_diff": Signal(_noise(60, 1, 2), FS, name="frame_diff")}
    tab = rhythm_table(sigs, asked=(0.3,), driver=drive).set_index("signal")
    assert tab.loc["luminance", "at_0.3.present"] == 1.0 and tab.loc["frame_diff", "at_0.3.present"] == 0.0
    assert tab.loc["luminance", "driver_r"] > 0.9 and abs(tab.loc["frame_diff", "driver_r"]) < 0.5
    assert tab.loc["luminance", "family"] == "light" and family_of("flow_mag_mean") == "flow"
    assert len(rhythm_table(sigs, families=("light",))) == 1


def test_region_agreement_separates_a_shared_pulse_from_a_travelling_wave(tmp_path):
    import cv2
    from HNA.signals import region_agreement
    w, h, fps, n = 96, 96, 24.0, 24 * 20
    xx = np.linspace(0, 1, w)[None, :] * np.ones((h, 1))
    rng = np.random.default_rng(0)
    for name, phase in (("pulse", 0.0 * xx), ("wave", 2 * np.pi * xx)):
        vw = cv2.VideoWriter(str(tmp_path / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for k in range(n):
            img = 120 + 60 * np.sin(2 * np.pi * 0.5 * k / fps - phase) + rng.normal(0, 4, (h, w))
            vw.write(cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
        vw.release()
    kw = dict(asked=(0.5,), grid=(1, 4), measures=("luminance",), region_params=dict(flow=False))
    pulse = region_agreement(tmp_path / "pulse.mp4", **kw).iloc[0]
    wave, detail = region_agreement(tmp_path / "wave.mp4", return_regions=True, **kw)
    wave = wave.iloc[0]
    assert pulse["at_0.5.frame"] and pulse["at_0.5.regions"] == 1.0 and pulse["at_0.5.sync"] > 0.95
    # a wave that crosses the frame pulses in every region and cancels in the whole-frame mean
    assert wave["at_0.5.regions"] == 1.0 and wave["at_0.5.sync"] < 0.3
    assert wave["at_0.5.amplitude_frame"] < 0.2 * wave["at_0.5.amplitude_regions"]
    assert pulse["at_0.5.amplitude_frame"] > 0.8 * pulse["at_0.5.amplitude_regions"]
    assert len(detail) == 4


def test_profile_and_fingerprint_rows_carry_the_peaks():
    from HNA.signals import profile
    p = profile(Signal(_tones(60), FS), complexity=False, asked=(0.3,))
    assert p["n_peaks"] >= 2 and p["at_0.3.present"] == 1.0 and abs(p["beta_floor"] - 1.0) < 0.4
