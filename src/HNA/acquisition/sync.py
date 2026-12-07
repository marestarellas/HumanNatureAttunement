"""
Clock reconstruction for a packet-based EEG stream and alignment to a
frame-locked visual stimulus.

The case in mind is a g.tec Unicorn BCI Core-8 streamed by ``gteclsl``. The
device sends packets of 4 samples over Bluetooth Low Energy and has no trigger
input. ``gteclsl`` stamps each packet with the LSL clock on arrival, so the
stamps carry the radio delay and its jitter. The device counts its packets,
and its sample clock is a crystal, so the sample index is an exact device
clock. This module fits the line from sample index to LSL time through the
packets that arrived fastest and gives every sample a time on that line.

The stimulus side works the same way. The presentation script logs the LSL
time of every screen flip, and the stimulus value at frame ``k`` is a function
of ``k`` alone, so the stimulus phase at any LSL time follows from the flip
log, dropped frames included.

Two constant delays remain after both fits: the fastest radio transfer and the
display lag. A photodiode on one EEG input measures their sum
(``photodiode_lag``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

__all__ = ["load_recording", "find_stream", "chunk_phase", "align_counter", "fit_device_clock",
           "rebuild_eeg", "frame_report", "stimulus_time", "tag_response", "tag_snr", "photodiode_lag"]

COUNTER_WRAP = 1 << 24


# --------------------------------------------------------------------------- loading
def load_recording(path) -> Dict[str, dict]:
    """Read an ``.npz`` from ``scripts/acquisition/record_lsl.py`` or an ``.xdf`` from LabRecorder.

    Returns ``{stream name: dict(type, srate, labels, data, t)}`` with ``t`` on
    the common LSL clock. XDF files are read with ``dejitter_timestamps=False``
    because this module replaces that step with the packet-counter fit.
    """
    path = Path(path)
    out = {}
    if path.suffix.lower() == ".xdf":
        import pyxdf
        streams, _ = pyxdf.load_xdf(str(path), dejitter_timestamps=False, synchronize_clocks=True)
        for s in streams:
            info = s["info"]
            labels = []
            try:
                for ch in info["desc"][0]["channels"][0]["channel"]:
                    labels.append(ch["label"][0])
            except (KeyError, IndexError, TypeError):
                pass
            data = s["time_series"]
            if isinstance(data, list):                      # string markers
                data = np.array([d[0] if isinstance(d, (list, tuple)) else d for d in data], dtype=object)
            out[info["name"][0]] = dict(type=info["type"][0], srate=float(info["nominal_srate"][0]),
                                        labels=labels, data=np.asarray(data),
                                        t=np.asarray(s["time_stamps"], float))
        return out
    z = np.load(path, allow_pickle=True)
    for name, meta in json.loads(str(z["__streams__"])).items():
        out[name] = dict(type=meta["type"], srate=meta["srate"], labels=meta["labels"],
                         data=z[f"{meta['key']}__data"],
                         t=z[f"{meta['key']}__t"] + meta.get("time_correction", 0.0))
    return out


def find_stream(rec: Dict[str, dict], type_: str, suffix: str = "") -> Optional[str]:
    """Name of the first stream of ``type_`` whose name ends with ``suffix``."""
    for name, s in rec.items():
        if s["type"] == type_ and name.endswith(suffix):
            return name
    return None


# --------------------------------------------------------------------------- device clock
def chunk_phase(t: np.ndarray, srate: float, n: int = 4, tol: float = 1e-6) -> int:
    """Index (0..n-1) of the first sample that ends a packet.

    LSL back-dates the samples of a chunk by exactly ``1 / srate`` each, so
    stamp differences inside a packet equal ``1 / srate`` and the differences
    between packets take other values.
    """
    d = np.diff(np.asarray(t, float))
    brk = np.flatnonzero(np.abs(d - 1.0 / srate) > tol)     # sample i ends a packet
    if brk.size == 0:
        return n - 1
    return int(np.argmax(np.bincount(brk % n, minlength=n)))


def align_counter(eeg_t: np.ndarray, aux_t: np.ndarray, aux_counter: np.ndarray, srate: float = 250.0,
                  n: int = 4) -> np.ndarray:
    """Device sample index of every EEG sample, from the packet counter stream.

    ``gteclsl --aux`` pushes one counter sample right after each EEG packet, so
    packet ``m`` of the EEG stream pairs with counter sample ``m + offset`` for
    one constant ``offset``. The offset is the most frequent value found by
    matching stamps. Samples outside a full, counted packet get index -1.
    """
    eeg_t = np.asarray(eeg_t, float)
    aux_t = np.asarray(aux_t, float)
    ph = chunk_phase(eeg_t, srate, n)
    ends = np.arange(ph, eeg_t.size, n)
    m = np.arange(ends.size)
    k = np.searchsorted(aux_t, eeg_t[ends] - 2e-5, side="left")
    d = k - m
    off = int(np.bincount(d - d.min()).argmax() + d.min())
    c = np.asarray(aux_counter).astype(np.int64)
    c = np.concatenate([[0], np.cumsum(np.diff(c) % COUNTER_WRAP)])   # unwrapped, from 0
    idx = np.full(eeg_t.size, -1, np.int64)
    ok = (m + off >= 0) & (m + off < c.size)
    base = c[(m + off)[ok]] * n
    for j in range(n):                                       # sample j of the packet
        pos = ends[ok] - (n - 1 - j)
        good = pos >= 0
        idx[pos[good]] = base[good] + j
    first = idx[idx >= 0].min()
    idx[idx >= 0] -= first - first % n
    return idx


def fit_device_clock(index: np.ndarray, arrival: np.ndarray, srate: float = 250.0, block_s: float = 2.0) -> dict:
    """Line from device sample index to LSL time through the fastest arrivals.

    ``arrival = slope * index + intercept + delay`` with ``delay >= 0``. Each
    block of ``block_s`` seconds contributes its packet with the smallest
    delay, and the line is the least-squares fit through those packets.
    ``index`` and ``arrival`` hold one entry per packet (the last sample of
    the packet and its arrival stamp).
    """
    index = np.asarray(index, float)
    arrival = np.asarray(arrival, float)
    lag = arrival - index / srate
    blocks = np.floor((index - index[0]) / (block_s * srate)).astype(int)
    pick = []
    for b in np.unique(blocks):
        w = np.flatnonzero(blocks == b)
        pick.append(w[np.argmin(lag[w])])
    pick = np.array(pick)
    if pick.size >= 3:
        slope, intercept = np.polyfit(index[pick], arrival[pick], 1)
        for _ in range(3):                                   # keep the blocks that reached the floor
            r = arrival[pick] - (slope * index[pick] + intercept)
            mad = 1.4826 * np.median(np.abs(r - np.median(r)))
            keep = r <= np.median(r) + 2 * mad + 1e-9
            if keep.sum() < 3 or keep.all():
                break
            pick = pick[keep]
            slope, intercept = np.polyfit(index[pick], arrival[pick], 1)
    else:
        slope, intercept = 1.0 / srate, float(lag.min())
    delay = arrival - (slope * index + intercept)
    res = arrival[pick] - (slope * index[pick] + intercept)
    return dict(slope=float(slope), intercept=float(intercept), srate_hz=float(1.0 / slope),
                ppm=float((1.0 / slope / srate - 1.0) * 1e6), floor_sd_ms=float(1e3 * res.std()),
                delay_median_ms=float(1e3 * np.median(delay)),
                delay_p95_ms=float(1e3 * np.percentile(delay, 95)),
                delay_max_ms=float(1e3 * delay.max()), n_blocks=int(pick.size))


def rebuild_eeg(eeg: dict, aux: Optional[dict] = None, n: int = 4, block_s: float = 2.0) -> dict:
    """EEG on a gap-free device timeline with LSL times from the counter fit.

    Returns ``data`` (samples x channels, NaN where packets were lost), ``t``
    (LSL time of every sample), ``clock`` (``fit_device_clock`` output) and
    ``lost_samples``. Without the counter stream the samples are taken as
    contiguous, which holds while ``gteclsl`` reports ``dropped=0``.
    """
    t = np.asarray(eeg["t"], float)
    x = np.asarray(eeg["data"], float)
    fs = eeg["srate"]
    if aux is not None and len(aux["t"]) > 2:
        idx = align_counter(t, aux["t"], np.asarray(aux["data"])[:, 0], fs, n)
    else:
        ph = chunk_phase(t, fs, n)
        idx = np.arange(t.size) - (ph + 1) % n
        idx[idx < 0] = -1
    ok = idx >= 0
    idx, t, x = idx[ok], t[ok], x[ok]
    ends = np.flatnonzero(idx % n == n - 1)
    clock = fit_device_clock(idx[ends], t[ends], fs, block_s)
    N = int(idx[-1] + 1)
    data = np.full((N, x.shape[1]), np.nan)
    data[idx] = x
    return dict(data=data, t=clock["slope"] * np.arange(N) + clock["intercept"], clock=clock,
                lost_samples=int(N - idx.size), srate=clock["srate_hz"], labels=list(eeg.get("labels", [])))


# --------------------------------------------------------------------------- stimulus clock
def frame_report(flip_t: np.ndarray, refresh_hz: Optional[float] = None) -> dict:
    """Refresh rate, flip jitter and dropped frames from the flip times of one trial."""
    iv = np.diff(np.asarray(flip_t, float))
    period = float(np.median(iv))
    nominal = 1.0 / refresh_hz if refresh_hz else period
    good = iv[iv < 1.5 * nominal]
    return dict(refresh_hz=1.0 / period, n_frames=int(iv.size + 1), dropped=int(np.sum(iv > 1.5 * nominal)),
                interval_sd_ms=float(1e3 * good.std()) if good.size else float("nan"),
                longest_ms=float(1e3 * iv.max()) if iv.size else float("nan"))


def stimulus_time(flip_t: np.ndarray, frame: np.ndarray, refresh_hz: float, t: np.ndarray,
                  smooth: bool = True) -> np.ndarray:
    """Stimulus time ``k / refresh`` shown on screen at LSL times ``t`` (NaN outside the trial).

    With ``smooth`` the flip times are replaced by their straight-line fit
    inside each run of frames without a drop, which removes the software
    jitter of the flip stamps. The fit applies when the flip intervals vary by
    less than 10% of a frame. Above that the display is running unlocked and
    the stamps are used as logged. Stimulus time advances linearly inside each
    frame, the continuous version of the sampled waveform.
    """
    flip_t = np.asarray(flip_t, float).copy()
    frame = np.asarray(frame, float)
    iv = np.diff(flip_t)
    period = np.median(iv)
    if smooth and iv[iv < 1.5 * period].std() < 0.10 * period:
        cuts = np.flatnonzero(np.diff(flip_t) > 1.5 * period) + 1
        for seg in np.split(np.arange(flip_t.size), cuts):
            if seg.size >= 10:
                a, b = np.polyfit(seg - seg[0], flip_t[seg], 1)
                flip_t[seg] = a * (seg - seg[0]) + b
    t = np.asarray(t, float)
    i = np.searchsorted(flip_t, t, side="right") - 1
    out = np.full(t.shape, np.nan)
    ok = (i >= 0) & (t < flip_t[-1] + period)
    ii = i[ok]
    nxt = np.where(ii + 1 < flip_t.size, flip_t[np.minimum(ii + 1, flip_t.size - 1)], flip_t[ii] + period)
    frac = np.clip((t[ok] - flip_t[ii]) / np.minimum(nxt - flip_t[ii], 1.5 * period), 0.0, 1.0)
    out[ok] = (frame[ii] + frac) / refresh_hz
    return out


# --------------------------------------------------------------------------- tagged response
def tag_response(x: np.ndarray, t_stim: np.ndarray, freq_hz: float, phase_rad: float = 0.0) -> dict:
    """Amplitude and phase lag of ``x`` at the tag, against ``sin(2 pi f t_stim + phase)``.

    ``lag_s`` is the phase lag as a time, between 0 and one cycle. A response
    ``A sin(2 pi f (t_stim - L) + phase)`` gives ``amplitude = A`` and
    ``lag_s = L`` modulo ``1 / f``.
    """
    ok = np.isfinite(x) & np.isfinite(t_stim)
    xs = x[ok] - x[ok].mean()
    ref = np.exp(-1j * (2 * np.pi * freq_hz * t_stim[ok] + phase_rad))
    z = 2.0 * np.mean(xs * ref)                     # (A / i) exp(-i 2 pi f L)
    lag = (-np.angle(1j * z)) % (2 * np.pi)
    return dict(amplitude=float(np.abs(z)), phase_lag_rad=float(lag),
                lag_s=float(lag / (2 * np.pi * freq_hz)), z=complex(1j * z), n=int(ok.sum()))


def tag_snr(x: np.ndarray, srate: float, freq_hz: float, n_neighbours: int = 10, skip: int = 1) -> dict:
    """Amplitude at ``freq_hz`` over the mean amplitude of the neighbouring bins, in dB.

    The trial is cut to a whole number of tag cycles so the tag falls on one bin.
    """
    x = np.asarray(x, float)
    x = np.where(np.isfinite(x), x, np.nanmean(x))
    n_cyc = int(np.floor(x.size / srate * freq_hz))
    n = int(round(n_cyc * srate / freq_hz))
    x = x[:n] - x[:n].mean()
    w = np.hanning(n)
    amp = 2.0 * np.abs(np.fft.rfft(x * w)) / w.sum()
    k = int(round(freq_hz * n / srate))
    lo = np.r_[k - skip - n_neighbours:k - skip, k + skip + 1:k + skip + 1 + n_neighbours]
    lo = lo[(lo > 0) & (lo < amp.size)]
    noise = float(amp[lo].mean())
    return dict(amplitude=float(amp[k]), noise=noise, snr_db=float(20 * np.log10(amp[k] / noise)),
                resolution_hz=float(srate / n))


def photodiode_lag(pd: np.ndarray, t: np.ndarray, flip_t: np.ndarray, patch: np.ndarray,
                   max_lag_s: float = 0.25, step_s: float = 0.0005) -> dict:
    """Delay between the logged flips and the light recorded on a photodiode channel.

    ``patch`` is the patch state (0 or 1) drawn at each flip. The lag is the
    shift of the flip-log waveform that correlates best with the channel, on a
    0.5 ms grid. It measures the display lag plus the constant part of the
    radio delay that the device-clock fit leaves in the EEG times.
    """
    pd = np.asarray(pd, float)
    pd = np.where(np.isfinite(pd), pd, np.nanmedian(pd))
    lags = np.arange(0.0, max_lag_s, step_s)
    flip_t = np.asarray(flip_t, float)
    patch = np.asarray(patch, float)
    win = (t >= flip_t[0] - 0.2) & (t <= flip_t[-1] + max_lag_s + 0.2)
    y = pd[win] - pd[win].mean()
    tw = t[win]
    r = np.empty(lags.size)
    for j, L in enumerate(lags):
        i = np.searchsorted(flip_t, tw - L, side="right") - 1
        s = np.where(i >= 0, patch[np.clip(i, 0, patch.size - 1)], 0.0)
        s = s - s.mean()
        den = np.sqrt((s * s).sum() * (y * y).sum())
        r[j] = (s * y).sum() / den if den > 0 else 0.0
    sign = 1.0 if r.max() >= -r.min() else -1.0
    j = int(np.argmax(sign * r))
    return dict(lag_s=float(lags[j]), r=float(r[j]), polarity=int(sign))
