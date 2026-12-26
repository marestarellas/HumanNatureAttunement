"""HNA.generation.naturalistic and the tagged-clip checks in HNA.generation.validate."""
import shutil

import numpy as np
import pytest

from HNA.generation import naturalistic as N
from HNA.generation.validate import drive_transfer, frame_measures, tag_snr

cv2 = pytest.importorskip("cv2")
FS = 120.0


def test_onef_drive_bounds_notches_and_band():
    n = int(41 * FS)
    s = N.onef_drive(n, FS, 1, seed=3)
    assert np.abs(s).max() <= 1 + 1e-12 and abs(s.mean()) < 1e-9
    assert 0.2 < s.std() < 0.4
    P = np.abs(np.fft.rfft(s)) ** 2
    f = np.fft.rfftfreq(n, 1 / FS)
    for t in N.NOTCH:                                   # clipping leaks a little, the notches stay far below the band
        for h in (1, 2):
            if h * t < FS / 2:
                assert P[np.abs(f - h * t) <= 0.3].mean() < 1e-3 * P[(f > 0.1) & (f < 3)].mean()
    capped = N.onef_drive(n, FS, 1, seed=3, fmax=3.5)
    Pc = np.abs(np.fft.rfft(capped)) ** 2
    assert Pc[f > 6].sum() < 1e-3 * Pc.sum()
    np.testing.assert_array_equal(s, N.onef_drive(n, FS, 1, seed=3))


def test_steeper_exponent_has_less_high_frequency_power():
    n = int(41 * FS)
    f = np.fft.rfftfreq(n, 1 / FS)
    ratio = {}
    for x in (1, 3):
        P = np.abs(np.fft.rfft(N.onef_drive(n, FS, x, seed=5))) ** 2
        ratio[x] = P[(f > 1) & (f < 3)].sum() / P[(f > 0.1) & (f < 0.3)].sum()
    assert ratio[3] < ratio[1] / 10


def test_cosine_tag_starts_at_peak():
    t = N.cosine_tag(240, FS, 10.0)
    assert t[0] == 1.0 and tag_snr(t, FS, 10.0) > 1e3


def _frames(T=12, H=72, W=128, seed=0):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((H, W, 3)).astype(np.float32), (0, 0), 2)
    return np.stack([(np.roll(base, k, axis=1) * 255).astype(np.uint8) for k in range(T)])


@pytest.mark.parametrize("method", N.ImageTagger.METHODS)
def test_image_tagger_identity_at_zero_and_change_otherwise(method):
    fr = _frames()
    tg = N.ImageTagger(fr, method)
    x = fr[0].astype(np.float32) / 255
    np.testing.assert_allclose(tg(x, 0.0), x, atol=1e-6)
    assert np.abs(tg(x, 1.0) - x).max() > 1e-3


def test_pulse_scales_and_shimmer_keeps_mean():
    fr = _frames()
    x = fr[0].astype(np.float32) / 255
    np.testing.assert_allclose(N.ImageTagger(fr, "pulse", 0.06)(x, 1.0), 1.06 * x, rtol=1e-6)
    y = N.ImageTagger(fr, "shimmer")(x, 1.0)
    assert abs(y.mean() - x.mean()) < 2e-3


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        N.ImageTagger(_frames(), "sparkle")


def test_noise_texture_statistics_and_drift():
    tile = N.noise_texture(1, n=256)
    assert abs(tile.mean() - 0.33) < 0.01 and 0.09 < tile.std() < 0.13
    tex = N.DriftingTexture(tile, (64, 48), speed_px_s=45.0, direction_deg=0.0)
    np.testing.assert_allclose(tex.frame(0.0), tile[:48, :64], atol=1e-6)
    np.testing.assert_allclose(tex.frame(1.0), tile[:48, 45:109], atol=1e-5)   # 45 px to the right after 1 s


def test_source_time_and_retimer():
    np.testing.assert_allclose(N.source_time(np.ones(5), FS), np.arange(5) / FS)
    fr = _frames()
    rt = N.FlowRetimer(fr)
    np.testing.assert_array_equal(rt.at(3.0), fr[3].astype(np.float32) / 255)
    np.testing.assert_array_equal(rt.at(3.5, interpolate=False), fr[3].astype(np.float32) / 255)
    mid = rt.at(3.5)                                   # half way between two shifted frames: close to a half-pixel shift
    assert np.abs(mid - fr[3].astype(np.float32) / 255).mean() < np.abs(fr[4].astype(np.float32) - fr[3]).mean() / 255


def test_spatial_slope_keeps_mean_and_contrast():
    x = _frames()[0].astype(np.float32) / 255
    tilt = N.SpatialSlope((128, 72))
    for v in (-0.4, 0.4):
        y = tilt(x, v)
        L0, L1 = N.luminance(x), N.luminance(y)
        assert abs(L1.mean() - L0.mean()) < 1e-5 and abs(L1.std() - L0.std()) < 1e-5


def test_drive_transfer_follows_the_drive():
    m = N.onef_drive(int(41 * FS), FS, 1, seed=9, fmax=3.5)
    rng = np.random.default_rng(0)
    coh, _ = drive_transfer(m + 0.05 * rng.standard_normal(m.size), m, FS)
    assert coh > 0.9
    coh0, _ = drive_transfer(rng.standard_normal(m.size), m, FS)
    assert coh0 < 0.2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_clip_round_trip_carries_the_tag(tmp_path):
    W, H, n, f = 64, 48, int(4 * FS), 10.0
    tagv = N.cosine_tag(n, FS, f)
    path = tmp_path / "clip.mp4"
    with N.ClipWriter(path, (W, H), FS, crf=10) as clip:
        for k in range(n):
            clip.write(np.full((H, W, 3), 0.5 * (1 + 0.2 * tagv[k]), np.float32))
    assert path.exists() and not path.with_suffix(".part.mp4").exists()
    assert N.read_frames(path, (W, H)).shape == (n, H, W, 3)
    ms = frame_measures(path, (W, H))
    assert len(ms["luminance"]) == n and tag_snr(ms["luminance"], FS, f) > 50
