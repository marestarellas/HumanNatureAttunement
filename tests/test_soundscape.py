"""Soundscape: the loudness of the sound follows the drive, with its 1/f exponent and its tagged frequencies."""
import numpy as np
import pytest
from scipy.signal import welch

from HNA.generation import soundscape as ss

FPS = 30


def _pl(beta, seed, n=1200, sd=0.3):
    rng = np.random.default_rng(seed)
    m = 4 * n
    f = np.fft.rfftfreq(m, 1 / FPS)
    a = np.zeros(f.size)
    band = (f >= 0.05) & (f <= 15)
    a[band] = f[band] ** (-beta / 2)
    x = np.fft.irfft(a * np.exp(2j * np.pi * rng.random(f.size)), m)[:n]
    return np.clip(1 + (x - x.mean()) / x.std() * sd, 0.25, None)


@pytest.mark.parametrize("look", list(ss.PRESETS))
def test_shape_level_and_tracking(look):
    U = 4.5 * _pl(1, 1)
    x = ss.soundscape(U, FPS, look, seed=1, level=0.15)
    assert x.dtype == np.float32 and x.shape == (int(len(U) / FPS * ss.FS), 2)
    assert np.isfinite(x).all() and np.abs(x).max() <= 1.0
    assert abs(np.sqrt(np.mean(x.astype(float) ** 2)) - 0.15) < 0.01
    c = ss.check(x, ss.FS, U, FPS)
    assert c["r"] > 0.95
    assert abs(c["sound_exponent"] - c["series_exponent"]) < 0.15


def test_steep_series_and_mono():
    U = 4.5 * _pl(2, 2)
    x = ss.soundscape(U, FPS, "tree_below", seed=3, stereo=False)
    assert x.ndim == 1
    c = ss.check(x, ss.FS, U, FPS)
    assert c["r"] > 0.95 and abs(c["sound_exponent"] - c["series_exponent"]) < 0.15


def test_tagged_frequencies_carry_through():
    t = np.arange(1200) / FPS
    U = 4.5 * (1 + 0.3 * np.sin(2 * np.pi * 0.25 * t) + 0.3 * np.sin(2 * np.pi * 1.0 * t))
    e = ss.envelope(ss.soundscape(U, FPS, "canopy", seed=4), ss.FS, FPS)
    f, p = welch(e - e.mean(), FPS, nperseg=10 * FPS)
    for f0 in (0.25, 1.0):
        k = np.argmin(abs(f - f0))
        nb = (abs(f - f0) > 0.15) & (abs(f - f0) < 0.5)
        assert 10 * np.log10(p[k] / np.median(p[nb])) > 20


def test_steady_wind_gives_steady_loudness():
    e = ss.envelope(ss.soundscape(np.full(600, 4.5), FPS, "meadow_low", seed=5), ss.FS, FPS)[5:-5]
    assert e.std() / e.mean() < 0.1


def test_rejects_negative_wind_and_unknown_layer():
    with pytest.raises(ValueError):
        ss.soundscape(np.r_[1.0, -1.0, 1.0], FPS)
    with pytest.raises(ValueError):
        ss.layer("birds", np.ones(4800))
