"""Per-frame wind drive for the 3D plants: oscillators loaded by a turbulent wind.

Runs in the toolbox. ``tree_drive`` integrates damped oscillators for the
trunk, the branches and the twigs of each tree, each loaded by the drag of
the wind at its own place (U^2), with the gusts arriving later downwind.
"""
from __future__ import annotations

import numpy as np

U_REF = 4.0


def gust_noise(n, fs, seed, corner_hz=0.05, hi_hz=3.0):
    """Unit-variance turbulence with a Kaimal-like spectrum, ``n`` samples, no wrap inside the clip."""
    rng = np.random.default_rng(seed)
    m = 2 * n
    f = np.fft.rfftfreq(m, 1 / fs)
    amp = np.zeros(f.size)
    amp[1:] = (1 + (f[1:] / corner_hz)) ** (-5 / 6) * np.exp(-(f[1:] / hi_hz) ** 2)
    x = np.fft.irfft(amp * np.exp(2j * np.pi * rng.random(f.size)), m)[:n]
    return x / (x.std() + 1e-12)


def _oscillators(force, f_hz, zeta, gain, fs):
    """Displacements of damped oscillators (columns) under ``force`` (time x columns)."""
    w = 2 * np.pi * np.asarray(f_hz, float)
    x = np.zeros(force.shape[1])
    v = np.zeros(force.shape[1])
    out = np.empty_like(force)
    dt = 1.0 / fs
    for i in range(force.shape[0]):
        a = w * w * (gain * force[i] - x) - 2 * zeta * w * v
        v = v + a * dt
        x = x + v * dt
        out[i] = x
    return out


def tree_drive(geom, x_pos, U, turb, flutter, fps, seed, sub=8, wind_dir=0.0):
    """Trunk, branch, twig and leaf motion of one tree for every frame.

    ``U``, ``turb`` and ``flutter`` are per-frame arrays (wind speed in m/s,
    turbulence intensity, leaf flutter gain). Returns a dict of arrays with
    one row per frame.
    """
    rng = np.random.default_rng(seed)
    n = len(U)
    fs = fps * sub
    N = n * sub + sub
    tt = np.arange(N) / fs
    Uf = np.interp(tt, np.arange(n) / fps, U)
    Tf = np.interp(tt, np.arange(n) / fps, turb)
    Ubar = max(float(np.mean(U)), 0.5)
    g = gust_noise(N + int(4 * fs), fs, seed)
    gc = gust_noise(N + int(4 * fs), fs, seed + 1)
    wd = np.array([np.cos(wind_dir), np.sin(wind_dir), 0.0])
    cd = np.array([-np.sin(wind_dir), np.cos(wind_dir), 0.0])

    def wind_at(xs, local):
        """Wind speed at downwind positions ``xs`` (m), plus a local share of independent noise."""
        delay = ((np.asarray(xs) - xs_min) / Ubar * fs).astype(int)
        idx = np.clip(np.arange(N)[:, None] - delay[None, :] + int(4 * fs), 0, len(g) - 1)
        loc = np.stack([gust_noise(N, fs, int(rng.integers(1 << 30)), 0.3, 4.0) for _ in range(len(xs))], 1) \
            if local > 0 else 0.0
        u = Uf[:, None] * (1 + Tf[:, None] * ((1 - local) * g[idx] + local * loc))
        return np.maximum(u, 0.0), Tf[:, None] * gc[idx]

    def disp(pos, f_hz, zeta, gain_x, gain_c, local):
        xs = pos @ wd[:2] if pos.ndim == 2 else np.atleast_1d(pos @ wd[:2])
        u, c = wind_at(xs, local)
        F = (u / U_REF) ** 2
        dx = _oscillators(F, f_hz, zeta, gain_x, fs)
        dc = _oscillators(c * (u / U_REF), np.asarray(f_hz, float) * 1.07, zeta, gain_c, fs)
        D = dx[..., None] * wd + dc[..., None] * cd
        D[..., 2] -= 0.25 * np.abs(dx)
        return D[::sub][:n]

    global xs_min
    xs_min = float(x_pos) - 10.0
    H = geom["height"]
    trunk = disp(np.array([[x_pos, 0.0]]), [0.33 * 14.0 / H], 0.07, 0.012 * H, 0.004 * H, 0.0)[:, 0]
    b1p = geom["b1_pos"][:, :2] + np.array([x_pos, 0.0])
    b1 = disp(b1p, rng.uniform(0.7, 1.3, len(b1p)), 0.10, 0.07 * geom["b1_len"], 0.035 * geom["b1_len"], 0.3)
    b2p = geom["b2_pos"][:, :2] + np.array([x_pos, 0.0])
    b2 = disp(b2p, rng.uniform(1.4, 2.6, len(b2p)), 0.12, 0.10 * geom["b2_len"], 0.06 * geom["b2_len"], 0.5)
    # twigs: hanging, they swing like pendulums on their branch
    ntw = geom["n_tw"]
    tw_f = rng.uniform(1.0, 1.8, ntw)
    tw_p = np.repeat(b2p, int(np.ceil(ntw / max(len(b2p), 1))), axis=0)[:ntw]
    tw = disp(tw_p, tw_f, 0.08, np.full(ntw, 0.10), np.full(ntw, 0.08), 0.7)
    return dict(trunk=trunk.astype(np.float32), b1=b1.astype(np.float32), b2=b2.astype(np.float32),
                tw=tw.astype(np.float32), U=U.astype(np.float32), flutter=flutter.astype(np.float32))
