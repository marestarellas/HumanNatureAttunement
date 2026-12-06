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
OPTIONAL = {"cv2": "HNA.modalities.video"}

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
        if name.startswith(prefix) and importlib.util.find_spec(dep) is None:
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
