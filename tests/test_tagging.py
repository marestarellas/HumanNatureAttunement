"""Tests for the SSVEP and frequency-tagging paradigms, and the sea renderer's footprint filtering."""
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from HNA.generation import tagging as tg

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(size=(96, 54), refresh_hz=60.0)


def _ffmpeg():
    from HNA.generation.video_io import ffmpeg_path
    return ffmpeg_path() is not None


@pytest.mark.parametrize("stim", [
    tg.Flicker(target=tg.Target(10.0), **SMALL),
    tg.Checkerboard(reversal_hz=7.5, check_px=8, **SMALL),
    tg.MultiTarget(**SMALL),
    tg.Hemifield(**SMALL),
    tg.Intermodulation(**SMALL),
    tg.RadialMotion(**SMALL),
    tg.Oddball(base_images=[np.zeros((54, 96, 3))], oddball_images=[np.ones((54, 96, 3))], **SMALL),
])
def test_frames_and_roundtrip(stim):
    fr = stim.frame(3)
    assert fr.shape == (54, 96, 3) and fr.dtype == np.uint8
    d = json.loads(json.dumps(stim.to_dict(), default=float))
    assert d["kind"] == stim.kind
    if stim.kind != "oddball":
        back = tg.from_dict(d)
        assert np.array_equal(back.frame(3), fr)


def test_square_flicker_needs_frame_lock():
    assert tg.Flicker(target=tg.Target(7.0, waveform="square"), **SMALL).check()
    assert not tg.Flicker(target=tg.Target(7.5, waveform="square"), **SMALL).check()


def test_intermodulation_terms():
    im = tg.Intermodulation(f1=5.88, f2=7.14, **SMALL).intermodulation_hz()
    for f in (1.26, 4.62, 8.4, 13.02):
        assert any(abs(f - x) < 1e-6 for x in im)


@pytest.mark.skipif(not _ffmpeg(), reason="needs ffmpeg")
def test_render_and_validate_multitarget(tmp_path):
    stim = tg.MultiTarget(freqs_hz=(7.5, 12.0), rows=1, cols=2, **SMALL)
    path = tg.render(stim, tmp_path / "mt.mkv", 5.0)
    rows = tg.validate(stim, path)
    assert all(r["passed"] for r in rows)
    assert np.allclose([r["peak_hz"] for r in rows], [7.5, 12.0], atol=0.11)
    assert (tmp_path / "mt.mkv.tagging.json").exists()


def test_psychopy_runner_matches_toolbox():
    spec = importlib.util.spec_from_file_location(
        "psychopy_tagging", ROOT / "scripts" / "presentation" / "psychopy_tagging.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    target = tg.Target(8.57, phase_rad=1.1, waveform="sine", depth=0.8)
    d = tg.Flicker(target=target, **SMALL).to_dict()["target"]
    t = np.arange(120) / 60.0
    assert np.allclose([mod.target_value(d, x) for x in t], target.value(t))


def test_sea_footprint_filter_smooths_distant_water():
    from HNA.generation.sea import Camera, Sun, Sky, WaterSpec
    from HNA.generation.sea.fft_ocean import FFTOcean
    from HNA.generation.sea.render_simple import render_frame
    ocean = FFTOcean(N=128, L=200.0, U10=8.0, seed=1)
    cam = Camera(height_m=40.0, pitch_deg=-12.0, fov_deg=55.0)
    args = (ocean, 1.0, cam, Sun(), Sky(), WaterSpec(), (192, 108))
    a = render_frame(*args, lod=False).astype(float).mean(axis=2)
    b = render_frame(*args, lod=True).astype(float).mean(axis=2)
    band = slice(28, 45)                          # distant water just below the horizon
    rough = lambda img: np.abs(np.diff(img[band], axis=1)).mean()
    assert rough(b) < 0.7 * rough(a)
    assert np.allclose(a[-10:].mean(), b[-10:].mean(), atol=6)   # near water barely changes
