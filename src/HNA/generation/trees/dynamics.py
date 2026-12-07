"""
Wind loading and branch motion.

Each branch is a damped oscillator in its bending angle,

    theta'' + 2 zeta omega theta' + omega^2 theta = omega^2 C g F(t),

driven by the wind force ``F = (U / U_ref)^2`` at the branch position. ``C``
is the branch's compliance (its static deflection in radians at
``U_ref``), ``g = -sin(angle)`` projects a horizontal wind onto the bending
direction (a vertical trunk bends fully, a branch along the wind does not
bend), and the natural frequency ``omega / 2 pi`` rises with branch order
from the trunk to the twigs. Children inherit the motion of their parents
through the kinematic chain, so a twig tip moves with the trunk, its main
branch and its own sway.

The wind at a branch is the scene wind speed, scaled by turbulence: a
Kaimal gust series that travels across the scene at the mean wind speed
(gusts reach trees on the left first when the wind blows to the right),
plus a smaller local component per region of the crown. Aerodynamic
damping grows with wind speed.

Leaves flutter faster than any branch. Their phase follows a bank of
narrow-band oscillators whose frequency grows with wind speed (about
0.55 Hz per m/s, from 1.5 to 9 Hz), and their amplitude grows with wind
speed. Grass blades are oscillators of 1.2 to 2.6 Hz.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..drivers import WindTurbulence

__all__ = ["OscillatorBank", "simulate", "U_REF"]

U_REF = 8.0


@dataclass
class OscillatorBank:
    f_n: np.ndarray        # natural frequency (Hz)
    zeta: np.ndarray       # damping ratio
    compliance: np.ndarray # static deflection at U_REF (rad)
    gain: np.ndarray       # projection of the wind on the bending direction
    x: np.ndarray          # scene position (m) for the gust delay
    cell: np.ndarray       # local turbulence cell index


def _series(v, t):
    if callable(v):
        out = np.asarray(v(t), dtype=np.float64)
        return np.broadcast_to(out, t.shape).astype(np.float64)
    return np.full(t.shape, float(v))


def simulate(bank: OscillatorBank, duration_s: float, fps: float, wind, trees, leaves,
             seed: int = 0, n_cells: int = 8, n_flutter: int = 48,
             sim_rate_hz: float = 120.0) -> dict:
    """Integrate every oscillator and return per-frame angles and flutter phases.

    ``wind``, ``trees`` and ``leaves`` are the bound dataclasses (fields may
    be score tracks). Returns ``theta`` (frames x oscillators), ``speed``
    (frames), ``flutter_phase`` (frames x n_flutter), ``flutter_amp``
    (frames), ``t`` (frames).
    """
    n_frames = int(round(duration_s * fps))
    sub = max(1, int(np.ceil(sim_rate_hz / fps)))
    dt = 1.0 / (fps * sub)
    n_steps = n_frames * sub
    ts = np.arange(n_steps) * dt
    U = np.maximum(_series(wind.speed_ms, ts) + _series(wind.gust_ms, ts), 0.0)
    I = np.maximum(_series(wind.turbulence, ts), 0.0)
    cosd = np.cos(np.deg2rad(_series(wind.direction_deg, ts)))
    fscale = np.maximum(_series(trees.freq_scale, ts), 1e-3)
    sgain = _series(trees.sway_gain, ts)
    flut = np.maximum(_series(leaves.flutter, ts), 0.0)

    dur = duration_s + 20.0
    big = WindTurbulence(corner_hz=wind.corner_hz, duration_s=dur, seed=seed + 11,
                         f_hi_hz=min(4.0, 0.45 * fps * sub), fs_hz=40.0)
    cells = [WindTurbulence(corner_hz=0.4, duration_s=dur, seed=seed + 101 + i,
                            f_hi_hz=min(5.0, 0.45 * fps * sub), fs_hz=40.0)
             for i in range(n_cells)]
    G_cell = np.stack([c(ts) for c in cells], axis=1)   # steps x cells
    Uc = max(float(np.mean(U)), 1.0)
    delay = (bank.x - bank.x.min()) / Uc

    n = bank.f_n.size
    th = np.zeros(n)
    v = np.zeros(n)
    w0 = 2 * np.pi * bank.f_n
    theta = np.zeros((n_frames, n), dtype=np.float32)
    CG = bank.compliance * bank.gain
    for k in range(n_steps):
        t = ts[k]
        g = 0.85 * big._eval(t - delay) + 0.5 * G_cell[k, bank.cell]
        Ub = U[k] * (1.0 + I[k] * g)
        F = (Ub / U_REF) ** 2 * np.sign(Ub)
        w = w0 * fscale[k]
        z = bank.zeta + 0.004 * np.abs(Ub)
        a = w * w * (CG * sgain[k] * cosd[k] * F - th) - 2.0 * z * w * v
        v += a * dt
        th += v * dt
        if k % sub == sub - 1:
            theta[k // sub] = th

    # leaf flutter bank
    rng = np.random.default_rng(seed + 7)
    mult = rng.uniform(0.7, 1.35, n_flutter)
    f_fl = np.clip(0.55 * U, 1.5, 9.0)
    dphi = 2 * np.pi * f_fl[:, None] * mult[None, :] * dt
    diff = rng.normal(0.0, 1.0, (n_steps, n_flutter)) * np.sqrt(dt) * 2.2
    phase = np.cumsum(dphi + diff, axis=0) + rng.uniform(0, 2 * np.pi, n_flutter)
    amp = flut * (0.12 + 0.88 * np.clip(U / 10.0, 0.0, 1.6))
    idx = np.arange(n_frames) * sub + sub - 1
    return dict(t=np.arange(n_frames) / fps, theta=theta, speed=U[idx],
                flutter_phase=phase[idx].astype(np.float32),
                flutter_amp=amp[idx], sub=sub)
