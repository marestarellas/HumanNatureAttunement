"""Environmental signals: a sound or video file as named Signals.

    from HNA.signals import describe

    sea = describe("sea.wav")        # {"env_broad": Signal, "env_swell_0p1": Signal, ...}
    clip = describe("sea.mp4")       # {"luminance": Signal, "frame_diff": Signal, ...}

``describe`` picks the describer from the file extension. A describer is a
function ``fn(path, **params) -> {name: Signal}``. To add a modality::

    from HNA.signals import register_describer

    @register_describer("thermal", extensions=(".csv",))
    def describe_thermal(path, **params):
        ...
        return {"temperature": Signal(values, fs, name="temperature", modality="thermal")}

``from_score`` returns the driver of each track of a generated stimulus as a
Signal, which is the ground truth a recording or a read-back is compared with.

Summaries, one row of numbers per file::

    from HNA.signals import profile, fingerprint, describe_folder

    profile(clip["luminance"])          # rhythm, 1/f and complexity of one Signal
    fingerprint("sea.mp4")              # the summary row of a file
    table = describe_folder("clips/")   # one row per file, as a DataFrame

``profile`` gives, for any slow Signal, the relative power per physiological
band, the breathing-band peak, the 1/f exponent and three complexity
measures. ``fingerprint`` picks the summary of the file type. For a video it
is ``HNA.modalities.video.fingerprint`` plus the sound track when the file has
one (keys start with ``audio.``). For a sound it is the profile of its
loudness and brightness time courses and the time means of its descriptors.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from ..core.signal import Signal
from .audio import NoAudioTrack

__all__ = ["describe", "register_describer", "list_describers", "describe_audio",
           "describe_video", "from_score", "profile", "fingerprint", "fingerprint_audio",
           "fingerprint_video", "register_fingerprint", "describe_folder", "modality_of"]

_DESCRIBERS: Dict[str, Tuple[Callable, Tuple[str, ...]]] = {}
_FINGERPRINTS: Dict[str, Callable] = {}


def register_describer(modality: str, extensions: Tuple[str, ...] = ()):
    def deco(fn):
        _DESCRIBERS[modality] = (fn, tuple(e.lower() for e in extensions))
        return fn
    return deco


def register_fingerprint(modality: str):
    """Register ``fn(path, **params) -> dict`` as the summary row of a modality."""
    def deco(fn):
        _FINGERPRINTS[modality] = fn
        return fn
    return deco


def modality_of(path) -> Optional[str]:
    """The registered modality of a file extension, or None."""
    ext = Path(path).suffix.lower()
    hits = [m for m, (_, exts) in _DESCRIBERS.items() if ext in exts]
    return hits[0] if len(hits) == 1 else None


def list_describers() -> Dict[str, Tuple[str, ...]]:
    return {m: ext for m, (_, ext) in _DESCRIBERS.items()}


def describe(path, modality: Optional[str] = None, **params) -> Dict[str, Signal]:
    """Named Signals of an environmental file."""
    if modality is None:
        ext = Path(path).suffix.lower()
        hits = [m for m, (_, exts) in _DESCRIBERS.items() if ext in exts]
        if len(hits) != 1:
            raise ValueError(f"no single describer for {ext!r}, pass modality= (known: {sorted(_DESCRIBERS)})")
        modality = hits[0]
    return _DESCRIBERS[modality][0](path, **params)


@register_describer("audio", extensions=(".wav", ".flac", ".ogg", ".aiff", ".aif"))
def describe_audio(path, envelopes: bool = True, descriptors: bool = True,
                   frame_fs: float = 50.0, **params) -> Dict[str, Signal]:
    """Signals of a sound file.

    ``envelopes``: the band envelopes of ``HNA.modalities.audio.decompose_envelope``
    (``env_broad``, ``env_swell_0p1``, ..., at 256 Hz, ``params`` go to it).
    ``descriptors``: loudness, brightness, noisiness, flux, spectral slope and
    carrier-band levels from ``HNA.signals.audio.audio_descriptors`` at
    ``frame_fs`` frames per second.
    """
    out: Dict[str, Signal] = {}
    meta = {"path": str(path)}
    if envelopes:
        from ..modalities.audio import decompose_envelope
        df, fs = decompose_envelope(path, **params)
        out.update({c: Signal(df[c].to_numpy(float), fs, name=c, modality="audio", meta=meta)
                    for c in df.columns if c != "time_s"})
    if descriptors:
        from .audio import audio_descriptors
        d, fs_d = audio_descriptors(path, frame_fs=frame_fs)
        out.update({k: Signal(v, fs_d, name=k, modality="audio", meta=meta) for k, v in d.items()})
    return out


@register_describer("video", extensions=(".mp4", ".mov", ".mkv", ".avi", ".webm"))
def describe_video(path, **params) -> Dict[str, Signal]:
    """Light, motion and texture signals of a video (``HNA.modalities.video.quantify_video``)."""
    from ..modalities.video import quantify_video
    vf = quantify_video(str(path), **params)
    return {k: Signal(np.asarray(v, float), vf.fs, name=k, modality="video", meta={"path": str(path)})
            for k, v in vf.signals.items()}


def from_score(score, fps: Optional[float] = None) -> Dict[str, Signal]:
    """The value of each track of a ``Score`` at every frame, as Signals."""
    df = score.sample(fps)
    t = df["t_s"].to_numpy(float)
    fs = float(fps or score.fps)
    return {k: Signal(df[k].to_numpy(float), fs, name=k, modality="driver", t0=float(t[0]))
            for k in df.columns if k not in ("t_s", "frame")}


# --------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------
def profile(sig, fs: Optional[float] = None, window_s: float = 30.0,
            beta_band: Tuple[float, float] = (0.05, 5.0), bands=None,
            complexity: bool = True, peak_band: str = "breathing") -> Dict[str, float]:
    """Rhythm, 1/f and complexity summary of one slow Signal (or array with ``fs``).

    Keys: ``power_<band>`` (relative power per band of ``HNA.core.rhythm.BANDS``),
    ``<peak_band>_peak_hz``, ``_fwhm_hz``, ``_height`` and ``_sd_hz``, ``beta``
    (1/f exponent over ``beta_band``, limited by the duration and the Nyquist
    frequency), and with ``complexity`` the DFA exponent, the multiscale
    entropy area and the permutation entropy.
    """
    from ..core.rhythm import BANDS, band_peak, band_profile, peak_stability, welch_spectrum
    from ..core.spectral import spectral_exponent
    if isinstance(sig, Signal):
        x, fs = np.asarray(sig.mean().data if sig.data.ndim > 1 else sig.data, float), float(sig.fs)
    else:
        if not fs:
            raise TypeError("profile needs fs with an array")
        x, fs = np.asarray(sig, float), float(fs)
    x = x[np.isfinite(x)]
    bands = BANDS if bands is None else bands
    T = x.size / fs
    out = {f"power_{b}": v for b, v in band_profile(x, fs, window_s, bands).items()}
    f, P = welch_spectrum(x, fs, window_s)
    lo, hi = bands[peak_band]
    pk, width, height = band_peak(f, P, lo, hi)
    out[f"{peak_band}_peak_hz"] = pk
    out[f"{peak_band}_peak_fwhm_hz"] = width
    out[f"{peak_band}_peak_height"] = height
    out[f"{peak_band}_peak_sd_hz"] = peak_stability(x, fs, window_s, lo, hi)
    b_lo, b_hi = max(beta_band[0], 3.0 / T), min(beta_band[1], 0.4 * fs)
    out["beta"] = spectral_exponent(x, fs, b_lo, b_hi) if b_hi > b_lo else float("nan")
    if complexity:
        from ..modalities.video.temporal_complexity import complexity_summary
        cx = complexity_summary(x, fs)
        for k in ("dfa_alpha", "mse_area", "perm_entropy"):
            out[k] = float(cx.get(k, np.nan))
    return out


@register_fingerprint("audio")
def fingerprint_audio(path, signals: Tuple[str, ...] = ("loudness_db", "spectral_centroid", "spectral_flux"),
                      window_s: float = 30.0, frame_fs: float = 50.0, complexity: bool = True) -> dict:
    """Summary row of a sound (or of the sound track of a video).

    The profile of each time course in ``signals`` (keys ``loudness_db.beta``,
    ``spectral_centroid.power_breathing``, ...), the time mean and SD of every
    descriptor (``mean.spectral_flatness``, ``sd.loudness_db``), and
    ``carrier.beta``, the 1/f exponent of the sound itself between 100 Hz and
    8 kHz. ``level_db`` is the RMS level of the whole sound. A sound below
    ``HNA.signals.audio.SILENCE_DB`` gives ``silent=True`` and no other measure.
    """
    from ..core.spectral import spectral_exponent
    from .audio import SILENCE_DB, audio_descriptors, read_audio
    x, sr = read_audio(path)
    level = 10 * np.log10(float(np.mean(x ** 2)) + 1e-20) if len(x) else -200.0
    out: dict = dict(path=str(path), duration_s=len(x) / sr, sample_rate=sr,
                     level_db=float(level), silent=bool(level < SILENCE_DB))
    if out["silent"]:
        return out
    d, fs = audio_descriptors(samples=x, sr=sr, frame_fs=frame_fs)
    out["frame_fs"] = fs
    for s in signals:
        for k, v in profile(d[s], fs, window_s=window_s, complexity=complexity).items():
            out[f"{s}.{k}"] = v
    for k, v in d.items():
        out[f"mean.{k}"] = float(np.nanmean(v))
        out[f"sd.{k}"] = float(np.nanstd(v))
    out["carrier.beta"] = spectral_exponent(x, sr, 100.0, min(8000.0, 0.45 * sr), nperseg=4096)
    return out


@register_fingerprint("video")
def fingerprint_video(path, audio_track: bool = True, **params) -> dict:
    """Summary row of a video: ``HNA.modalities.video.fingerprint``, and with
    ``audio_track`` the sound track's ``fingerprint_audio`` under ``audio.`` keys
    (``has_audio`` tells whether the file carries one)."""
    from ..modalities.video import fingerprint as _video_fp
    from .audio import has_audio_track
    out = _video_fp(str(path), **params)
    if audio_track:
        out["has_audio"] = bool(has_audio_track(path))
        if out["has_audio"]:
            try:
                a = fingerprint_audio(path)
                out.update({f"audio.{k}": v for k, v in a.items() if k not in ("path", "duration_s")})
            except Exception as e:  # a damaged track leaves the video row usable
                out["audio.error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def fingerprint(path, modality: Optional[str] = None, **params) -> dict:
    """Summary row of an environmental file, by its modality."""
    modality = modality or modality_of(path)
    if modality not in _FINGERPRINTS:
        raise ValueError(f"no fingerprint for {Path(path).suffix!r}, pass modality= "
                         f"(known: {sorted(_FINGERPRINTS)})")
    row = _FINGERPRINTS[modality](path, **params)
    row["modality"] = modality
    return row


def _fp_row(args):
    path, extra, params, modality = args
    modality = modality or modality_of(path)
    try:
        row = fingerprint(path, modality=modality, **params.get(modality or "", {}))
    except NoAudioTrack:
        row = {"path": str(path), "modality": modality, "has_audio": False}
    except Exception as e:
        row = {"path": str(path), "modality": modality, "error": f"{type(e).__name__}: {e}"[:300]}
    row.update(extra)
    return row


def describe_folder(source, out=None, pattern: str = "**/*", workers: int = 1,
                    params: Optional[dict] = None, progress: bool = False,
                    modality: Optional[str] = None):
    """One summary row per environmental file, as a DataFrame.

    ``source`` is a folder (every file under it whose extension has a
    describer, filtered by the glob ``pattern``), a list of paths, or a CSV
    manifest with a ``path`` column whose other columns (``clip``,
    ``category``, ``licence``, ...) are carried into the table. Relative
    manifest paths are read from the manifest's folder.

    ``params`` maps a modality to arguments of its fingerprint, for example
    ``{"video": {"target_long": 160}}``. ``workers`` above 1 runs files in
    separate processes. ``out`` writes the table as CSV. ``modality`` applies
    one fingerprint to every file, for example ``"audio"`` to summarise only
    the sound tracks of a folder of videos. A file that fails
    keeps its row, with the message in the ``error`` column.
    """
    import pandas as pd
    params = params or {}
    extras = []
    if isinstance(source, (str, Path)) and Path(source).is_dir():
        root = Path(source)
        paths = sorted(p for p in root.glob(pattern) if p.is_file() and modality_of(p))
        extras = [{"clip": p.relative_to(root).with_suffix("").as_posix()} for p in paths]
    elif isinstance(source, (str, Path)):
        man = pd.read_csv(source).fillna("")
        base = Path(source).parent
        paths = [p if Path(p).is_absolute() else base / p for p in man["path"]]
        extras = [{k: v for k, v in r.items() if k != "path"} for r in man.to_dict("records")]
    else:
        paths = [Path(p) for p in source]
        extras = [{"clip": p.stem} for p in paths]
    if not paths:
        raise FileNotFoundError(f"no environmental file found in {source}")
    jobs = [(str(p), e, params, modality) for p, e in zip(paths, extras)]
    rows = []
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as pool:
            for i, row in enumerate(pool.map(_fp_row, jobs)):
                rows.append(row)
                if progress:
                    print(f"[{i + 1}/{len(jobs)}] {Path(row['path']).name}", flush=True)
    else:
        for i, job in enumerate(jobs):
            rows.append(_fp_row(job))
            if progress:
                print(f"[{i + 1}/{len(jobs)}] {Path(job[0]).name}", flush=True)
    df = pd.DataFrame(rows)
    front = [c for c in ("clip", "category", "modality", "duration_s", "fps") if c in df.columns]
    df = df[front + [c for c in df.columns if c not in front]]
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df
