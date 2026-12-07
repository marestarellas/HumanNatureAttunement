"""Stimulus generators of the tagging battery."""
import numpy as np
import pytest

from HNA.generation import battery as B


def test_im_frequencies():
    im = B.im_frequencies(6.0, 7.5)
    assert im["f2-f1"] == 1.5 and im["f1+f2"] == 13.5 and im["2f1-f2"] == 4.5 and im["2f2-f1"] == 9.0
    assert len(set(im.values())) == len(im)          # harmonics and intermodulation terms stay apart
    hft = B.im_frequencies(1.2, 12.0, f_max=30)
    assert hft["f2-f1"] == 10.8 and hft["f1+f2"] == 13.2


def test_swift_keeps_image_once_and_energy_always():
    pywt = pytest.importorskip("pywt")
    rng = np.random.default_rng(0)
    img = np.clip(0.5 + 0.15 * rng.normal(size=(128, 128)), 0, 1)
    seq = B.swift_sequence(img, 20, seed=1, levels=4)
    assert np.allclose(seq[0], img, atol=5e-3)              # dmey reconstructs to about 1e-3
    assert np.abs(seq[10] - img).mean() > 0.05
    assert np.allclose(seq.mean(axis=(1, 2)), img.mean(), atol=1e-3)       # mean luminance
    e = [sum(float((np.asarray(d) ** 2).sum()) for lev in pywt.wavedec2(f, "dmey", mode="periodization", level=4)[1:]
             for d in lev) for f in seq]
    assert np.ptp(e) / np.mean(e) < 1e-2                                    # detail energy


def test_powerlaw_modulator_exponent():
    for beta in (0, 1, 2):
        x = B.powerlaw_modulator(60 * 60, 60.0, beta, seed=3)
        P = np.abs(np.fft.rfft(x - x.mean())) ** 2
        f = np.fft.rfftfreq(x.size, 1 / 60.0)
        m = (f > 0.2) & (f < 25)
        slope = -np.polyfit(np.log10(f[m]), np.log10(P[m]), 1)[0]
        assert abs(slope - beta) < 0.35
        assert x.min() >= 0 and x.max() <= 1


def test_am_tone_envelope():
    from scipy.signal import hilbert
    fs = 48000
    x = B.am_tone(4.0, [40.0], fs=fs)
    env = np.abs(hilbert(x.astype(float)))[fs // 2:-fs // 2]
    P = np.abs(np.fft.rfft(env - env.mean()))
    f = np.fft.rfftfreq(env.size, 1 / fs)
    assert abs(f[np.argmax(P)] - 40.0) < 0.5
    two = B.am_tone(4.0, [37.0, 43.0], fs=fs)
    P2 = np.abs(np.fft.rfft(two.astype(float)))
    f2 = np.fft.rfftfreq(two.size, 1 / fs)
    assert P2[(f2 > 5.5) & (f2 < 6.5)].max() < 1e-3 * P2.max()             # the sound holds no 6 Hz energy
