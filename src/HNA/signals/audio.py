"""Frame-wise descriptors of a sound, as slow time courses.

``audio_descriptors(path)`` reads a sound file and returns, at ``frame_fs``
frames per second (default 50), what the sound does besides getting louder
and quieter:

- ``loudness_db``: RMS level of the frame in dB.
- ``spectral_centroid``: centre of mass of the spectrum in Hz (brightness).
- ``spectral_bandwidth``: spread of the spectrum around the centroid in Hz.
- ``spectral_flatness``: geometric over arithmetic mean of the power spectrum,
  from 0 (tonal) to 1 (noise-like).
- ``spectral_flux``: summed positive change of the magnitude spectrum from
  the previous frame (onsets, splashes, crackles).
- ``spectral_slope``: exponent of a 1/f fit to the frame's spectrum between
  ``slope_band`` (colour of the noise, 0 white, 1 pink, 2 brown).
- ``energy_low``, ``energy_mid``, ``energy_high``: level in dB in three
  carrier ranges (20-250 Hz, 250-2000 Hz, 2000-8000 Hz).

These complement the band envelopes of ``HNA.modalities.audio.decompose_envelope``.
``read_audio`` also reads the sound track of a video file through ffmpeg.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

__all__ = ["audio_descriptors", "read_audio", "has_audio_track", "CARRIER_BANDS", "NoAudioTrack",
           "SILENCE_DB"]

CARRIER_BANDS = {"low": (20.0, 250.0), "mid": (250.0, 2000.0), "high": (2000.0, 8000.0)}
#: a sound whose overall RMS level is below this is treated as silent
SILENCE_DB = -90.0


class NoAudioTrack(ValueError):
    """The file holds no sound stream."""


_VIDEO_EXT = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ogv", ".mpg", ".mpeg",
              ".mts", ".m2ts", ".ts", ".wmv", ".flv", ".3gp", ".m4a", ".mp3", ".aac")


def has_audio_track(path) -> bool:
    """True when ffprobe finds a sound stream in the file (False without ffprobe)."""
    exe = shutil.which("ffprobe")
    if not exe:
        return False
    r = subprocess.run([exe, "-v", "error", "-select_streams", "a", "-show_entries",
                        "stream=index", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    return r.returncode == 0 and bool(r.stdout.strip())


def read_audio(path, target_sr: Optional[int] = 22050) -> Tuple[np.ndarray, int]:
    """Mono samples and their rate. Video containers and compressed sound
    (mp3, aac) are decoded with ffmpeg."""
    import soundfile as sf
    path = Path(path)
    if path.suffix.lower() in _VIDEO_EXT:
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("ffmpeg is needed to read the sound track of a video")
        if shutil.which("ffprobe") and not has_audio_track(path):
            raise NoAudioTrack(f"{path.name} has no sound track")
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "track.wav"
            cmd = [exe, "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1"]
            if target_sr:
                cmd += ["-ar", str(int(target_sr))]
            r = subprocess.run(cmd + [str(wav)], capture_output=True, text=True)
            if r.returncode != 0 or not wav.exists():
                raise RuntimeError(f"no sound track read from {path.name}: {r.stderr.strip()[:200]}")
            x, sr = sf.read(str(wav), dtype="float64", always_2d=True)
    else:
        x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if target_sr and sr != target_sr:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(sr), int(target_sr))
        x = resample_poly(x, int(target_sr) // g, int(sr) // g)
        sr = int(target_sr)
    return x, int(sr)


def audio_descriptors(path=None, frame_fs: float = 50.0, target_sr: int = 22050,
                      n_fft: int = 1024, slope_band: Tuple[float, float] = (100.0, 8000.0),
                      samples: Optional[np.ndarray] = None, sr: Optional[int] = None
                      ) -> Tuple[Dict[str, np.ndarray], float]:
    """``({name: values}, frame rate)`` for a sound file, or for ``samples`` at ``sr``."""
    if samples is None:
        x, sr = read_audio(path, target_sr)
    else:
        x, sr = np.asarray(samples, float), int(sr)
    hop = max(1, int(round(sr / frame_fs)))
    fs_out = sr / hop
    n_frames = 1 + max(0, (len(x) - n_fft) // hop)
    if n_frames < 2:
        raise ValueError("sound shorter than two analysis frames")
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    names = ["loudness_db", "spectral_centroid", "spectral_bandwidth", "spectral_flatness",
             "spectral_flux", "spectral_slope"] + [f"energy_{b}" for b in CARRIER_BANDS]
    out = {k: np.empty(n_frames) for k in names}
    sel_slope = (freqs >= slope_band[0]) & (freqs <= min(slope_band[1], 0.45 * sr))
    logf = np.log10(freqs[sel_slope])
    A = np.vstack([logf, np.ones_like(logf)]).T
    pinv = np.linalg.pinv(A)
    band_sel = {b: (freqs >= lo) & (freqs < min(hi, sr / 2)) for b, (lo, hi) in CARRIER_BANDS.items()}
    eps = 1e-20
    prev = None
    chunk = 2048
    for c0 in range(0, n_frames, chunk):
        idx = np.arange(c0, min(n_frames, c0 + chunk))
        frames = x[idx[:, None] * hop + np.arange(n_fft)[None, :]]
        out["loudness_db"][idx] = 10 * np.log10(np.mean(frames ** 2, axis=1) + eps)
        mag = np.abs(np.fft.rfft(frames * win, axis=1))
        P = mag ** 2
        tot = P.sum(axis=1) + eps
        cen = (P * freqs).sum(axis=1) / tot
        out["spectral_centroid"][idx] = cen
        out["spectral_bandwidth"][idx] = np.sqrt((P * (freqs[None, :] - cen[:, None]) ** 2).sum(axis=1) / tot)
        Pb = P[:, 1:] + eps
        out["spectral_flatness"][idx] = np.exp(np.mean(np.log(Pb), axis=1)) / np.mean(Pb, axis=1)
        before = np.vstack([mag[:1] if prev is None else prev[None, :], mag[:-1]])
        out["spectral_flux"][idx] = np.clip(mag - before, 0, None).sum(axis=1)
        prev = mag[-1]
        out["spectral_slope"][idx] = -(np.log10(P[:, sel_slope] + eps) @ pinv[0])
        for b, s in band_sel.items():
            out[f"energy_{b}"][idx] = 10 * np.log10(P[:, s].sum(axis=1) + eps) if s.any() else np.nan
    return out, float(fs_out)
