"""3D plant geometry and wind deformation in numpy, for the Blender renderer (``blender3d``).

Everything here runs in both Pythons: the toolbox computes the geometry and
the per-frame drive, Blender applies ``deform_*`` each frame and renders.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- noise
def _hash(ix, iy, iz, seed):
    h = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 144665) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def value_noise3(x, y, z, seed=0):
    """Smooth value noise in [0, 1] on an unbounded lattice (no period)."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    xi, yi, zi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64), np.floor(z).astype(np.int64)
    fx, fy, fz = x - xi, y - yi, z - zi
    ux, uy, uz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz)
    out = 0.0
    for dx in (0, 1):
        wx = ux if dx else 1 - ux
        for dy in (0, 1):
            wy = uy if dy else 1 - uy
            for dz in (0, 1):
                wz = uz if dz else 1 - uz
                out = out + wx * wy * wz * _hash(xi + dx, yi + dy, zi + dz, seed)
    return out


def fbm3(x, y, z, octaves=3, seed=0):
    out, amp, tot, f = 0.0, 1.0, 0.0, 1.0
    for o in range(octaves):
        out = out + amp * value_noise3(x * f, y * f, z * f, seed + 17 * o)
        tot += amp
        amp *= 0.5
        f *= 2.03
    return out / tot


# --------------------------------------------------------------------------- tubes and leaves
def _frame(d):
    d = d / np.linalg.norm(d)
    a = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


class Builder:
    """Collects vertices, faces and per-vertex wind attributes."""

    def __init__(self):
        self.V, self.F, self.attr = [], [], {}
        self.n = 0

    def add(self, verts, faces, **attr):
        verts = np.asarray(verts, float)
        self.V.append(verts)
        self.F.append(np.asarray(faces, np.int64) + self.n)
        for k, v in attr.items():
            v = np.asarray(v)
            if v.ndim == 0:
                v = np.full(len(verts), v.item())
            assert len(v) == len(verts), (k, v.shape, verts.shape)
            self.attr.setdefault(k, []).append(v)
        self.n += len(verts)

    def arrays(self):
        out = dict(V=np.concatenate(self.V).astype(np.float32), F=np.concatenate(self.F).astype(np.int32))
        for k, v in self.attr.items():
            out[k] = np.concatenate(v)
        return out


def tube(points, radii, sides):
    """Vertices and quad faces of a tube along ``points``."""
    P = np.asarray(points, float)
    n = len(P)
    V = []
    u0 = None
    for i in range(n):
        d = P[min(i + 1, n - 1)] - P[max(i - 1, 0)]
        u, w = _frame(d)
        if u0 is not None and np.dot(u, u0) < 0:
            u, w = -u, -w
        u0 = u
        ang = np.arange(sides) * 2 * np.pi / sides
        V.append(P[i] + radii[i] * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w))
    V = np.concatenate(V)
    F = []
    for i in range(n - 1):
        for s in range(sides):
            a, b = i * sides + s, i * sides + (s + 1) % sides
            F.append((a, b, b + sides, a + sides))
    return V, np.array(F)


# --------------------------------------------------------------------------- birch
def grow_birch(seed=0, height=14.0, trunk_r=0.17, crown_from=0.3, n_lat=26, leaf_len=0.075, leaf_density=1.0):
    """A silver birch: a straight leader, ascending branches whose ends droop,
    and hanging twigs with small triangular leaves.

    Returns the geometry and, per vertex, what moves it in the wind:
    ``w0`` trunk weight, ``b1``/``w1`` first-order branch and weight,
    ``b2``/``w2`` second-order branch and weight, ``tw``/``ww`` twig and
    weight, and for leaf vertices ``leaf`` (index), with ``pivot``/``axis``
    per leaf.
    """
    rng = np.random.default_rng(seed)
    bark, leafb = Builder(), Builder()
    pivots, axes, leaf_twig = [], [], []
    n_b1 = n_b2 = n_tw = 0
    b1_info, b2_info = [], []

    # leader
    nseg = 28
    z = np.linspace(0, height, nseg + 1)
    drift = np.cumsum(rng.normal(0, 0.035, (nseg + 1, 2)), axis=0)
    drift -= drift[0]
    lead = np.c_[drift * (z[:, None] / height) ** 0.8, z]
    lr = trunk_r * (1 - 0.93 * (z / height) ** 0.85) + 0.004
    V, F = tube(lead, lr, 10)
    h = np.repeat(z / height, 10)
    bark.add(V, F, w0=h ** 2, b1=-1, w1=0.0, b2=-1, w2=0.0, tw=-1, ww=0.0, kind=0)

    def lead_at(frac):
        i = frac * nseg
        a = int(min(np.floor(i), nseg - 1))
        t = i - a
        return lead[a] * (1 - t) + lead[a + 1] * t, lr[a] * (1 - t) + lr[a + 1] * t

    def branch_line(p0, d0, length, droop, nseg, wiggle):
        pts = [p0]
        d = d0 / np.linalg.norm(d0)
        step = length / nseg
        for i in range(nseg):
            d = d + np.array([0, 0, -droop * step]) + rng.normal(0, wiggle, 3) * step
            d /= np.linalg.norm(d)
            pts.append(pts[-1] + d * step)
        return np.array(pts)

    phi = rng.uniform(0, 2 * np.pi)
    for k in range(n_lat):
        frac = crown_from + (1 - crown_from) * (k + rng.uniform(0.2, 0.8)) / n_lat
        phi += np.radians(137.5) + rng.normal(0, 0.15)
        prof = np.sin(np.pi * min(1.0, (frac - crown_from) / (1 - crown_from) * 0.85 + 0.12)) ** 0.8
        L1 = height * 0.30 * prof * rng.uniform(0.8, 1.15) + 0.4
        elev = np.radians(rng.uniform(45, 65)) + np.radians(15) * (frac - 0.5)
        d0 = np.array([np.cos(phi) * np.cos(elev), np.sin(phi) * np.cos(elev), np.sin(elev)])
        p0, r_at = lead_at(frac)
        pts = branch_line(p0, d0, L1, droop=0.55 / max(L1, 1), nseg=8, wiggle=0.25)
        r1 = max(0.012, 0.55 * r_at) * np.linspace(1, 0.25, len(pts))
        s1 = np.linspace(0, 1, len(pts))
        V, F = tube(pts, r1, 6)
        hb = frac
        bark.add(V, F, w0=np.full(len(V), hb ** 2), b1=n_b1, w1=np.repeat(s1 ** 2, 6), b2=-1, w2=0.0, tw=-1, ww=0.0, kind=0)
        b1_info.append((pts[0], L1, frac))
        this_b1 = n_b1
        n_b1 += 1
        # second order along the branch
        n2 = int(L1 / 0.38)
        for j in range(n2):
            t = (j + rng.uniform(0.3, 0.9)) / max(n2, 1)
            i = int(t * (len(pts) - 1))
            q0 = pts[i]
            dpar = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
            dpar /= np.linalg.norm(dpar)
            side = np.cross(dpar, [0, 0, 1.0])
            side /= np.linalg.norm(side) + 1e-9
            sgn = 1 if j % 2 else -1
            d2 = dpar * 0.6 + side * sgn * 0.7 + np.array([0, 0, rng.uniform(-0.1, 0.35)])
            L2 = (1 - t) * L1 * 0.45 + 0.25
            q = branch_line(q0, d2, L2, droop=1.2 / max(L2, 0.5), nseg=4, wiggle=0.35)
            r2 = max(0.005, r1[i] * 0.5) * np.linspace(1, 0.3, len(q))
            s2 = np.linspace(0, 1, len(q))
            V, F = tube(q, r2, 4)
            w1base = (i / (len(pts) - 1)) ** 2
            bark.add(V, F, w0=np.full(len(V), hb ** 2), b1=this_b1, w1=np.full(len(V), w1base), b2=n_b2,
                     w2=np.repeat(s2 ** 2, 4), tw=-1, ww=0.0, kind=0)
            b2_info.append((q[0], L2))
            this_b2 = n_b2
            n_b2 += 1
            # hanging twigs along the second-order branch
            n3 = max(2, int(L2 / 0.12 * leaf_density))
            for m in range(n3):
                tt = (m + rng.uniform(0.2, 0.8)) / n3
                ii = int(tt * (len(q) - 1))
                c0 = q[ii]
                dd = np.array([rng.normal(0, 0.35), rng.normal(0, 0.35), -1.0])
                L3 = rng.uniform(0.25, 0.7)
                c = branch_line(c0, dd, L3, droop=0.0, nseg=3, wiggle=0.25)
                w2base = (ii / (len(q) - 1)) ** 2
                s3 = np.linspace(0, 1, len(c))
                V = np.repeat(c, 2, axis=0)
                V[1::2] += np.array([0.003, 0.003, 0])
                Ft = [(2 * a, 2 * a + 1, 2 * a + 3, 2 * a + 2) for a in range(len(c) - 1)]
                bark.add(V, Ft, w0=np.full(len(V), hb ** 2), b1=this_b1, w1=np.full(len(V), w1base), b2=this_b2,
                         w2=np.full(len(V), w2base), tw=n_tw, ww=np.repeat(s3 ** 1.5, 2), kind=1)
                # leaves along the twig
                nl = int(rng.integers(5, 10) * leaf_density)
                for li in range(nl):
                    ta = rng.uniform(0.1, 1.0)
                    seg = min(int(ta * (len(c) - 1)), len(c) - 2)
                    fr = ta * (len(c) - 1) - seg
                    base = c[seg] * (1 - fr) + c[seg + 1] * fr
                    out = rng.normal(0, 1, 3)
                    out[2] = -abs(out[2]) * 0.6 - 0.4
                    out /= np.linalg.norm(out)
                    stalk = base + out * 0.018
                    size = leaf_len * rng.uniform(0.75, 1.15)
                    ax = out
                    nrm = np.cross(ax, rng.normal(0, 1, 3))
                    nrm /= np.linalg.norm(nrm)
                    wid = np.cross(nrm, ax)
                    # triangular-ovate birch leaf, 6 points
                    prof = [(0.0, 0.0), (0.25, 0.42), (0.55, 0.36), (1.0, 0.0), (0.55, -0.36), (0.25, -0.42)]
                    Lv = np.array([stalk + ax * size * a + wid * size * 0.62 * b + nrm * size * 0.08 * a * a
                                   for a, b in prof])
                    Lf = [(0, 1, 2, 3), (0, 3, 4, 5)]
                    ws = np.full(6, s3[min(seg + 1, len(s3) - 1)] ** 1.5)
                    leafb.add(Lv, Lf, w0=np.full(6, hb ** 2), b1=this_b1, w1=np.full(6, w1base), b2=this_b2,
                              w2=np.full(6, w2base), tw=n_tw, ww=ws, leaf=len(pivots), kind=2)
                    pivots.append(base)
                    axes.append(wid)
                    leaf_twig.append(n_tw)
                n_tw += 1
    return dict(bark=bark.arrays(), leaves=leafb.arrays(), pivot=np.array(pivots, np.float32),
                axis=np.array(axes, np.float32), n_b1=n_b1, n_b2=n_b2, n_tw=n_tw,
                b1_pos=np.array([b[0] for b in b1_info], np.float32), b1_len=np.array([b[1] for b in b1_info]),
                b2_pos=np.array([b[0] for b in b2_info], np.float32), b2_len=np.array([b[1] for b in b2_info]),
                height=height)


# --------------------------------------------------------------------------- grass
def grass_field(n, area, cam, seed=0, length=(0.35, 0.75), width=0.006, segs=5, near=1.5, far=45.0,
                fov_deg=70.0, heading_deg=0.0):
    """Blades scattered in the camera's view, denser near the camera.

    Returns rest data per blade (root, azimuth, length, width, rest bend) and
    per vertex (blade index, position along the blade s, side). The vertices
    are placed by ``deform_grass``.
    """
    rng = np.random.default_rng(seed)
    # distance with density falling as 1/d (equal blades per unit of screen area)
    d = near * (far / near) ** rng.random(n)
    a = np.radians(heading_deg) + np.radians(fov_deg) * (rng.random(n) - 0.5) * 1.15
    root = np.c_[cam[0] + d * np.cos(a), cam[1] + d * np.sin(a), np.zeros(n)]
    scale = 1.0 + 0.8 * (d / far)                       # far blades a little larger, fewer
    L = rng.uniform(*length, n) * np.where(rng.random(n) < 0.08, 1.4, 1.0)
    W = width * rng.uniform(0.7, 1.3, n) * scale
    az = rng.uniform(0, 2 * np.pi, n)
    rest = rng.normal(0.25, 0.18, n)                    # rest bend (radians over the blade)
    lean_dir = rng.uniform(0, 2 * np.pi, n)
    hue = rng.random(n)
    s = np.repeat(np.linspace(0, 1, segs + 1), 2)
    side = np.tile([-1.0, 1.0], segs + 1)
    nv = 2 * (segs + 1)
    blade = np.repeat(np.arange(n), nv)
    F = []
    for i in range(segs):
        F.append((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2))
    F = (np.array(F)[None] + (np.arange(n) * nv)[:, None, None]).reshape(-1, 4)
    return dict(root=root.astype(np.float32), az=az, L=L, W=W, rest=rest, lean_dir=lean_dir, hue=hue, dist=d,
                blade=blade, s=np.tile(s, n), side=np.tile(side, n), F=F.astype(np.int32), segs=segs)


def deform_grass(g, t, wind_phase, wind_amp, flutter_amp, wind_dir=0.0, gust_scale=7.0, evolve=0.08, seed=3):
    """Vertex positions of every blade at time ``t``.

    ``wind_phase`` is the distance the gust field has travelled (m), the
    integral of wind speed, so the field moves at the wind speed and its
    pattern never repeats. ``wind_amp`` sets the bend of a blade under a full
    gust (radians over its length), ``flutter_amp`` the bend of its own
    quick sway.
    """
    r = g["root"].astype(float)
    wd = np.array([np.cos(wind_dir), np.sin(wind_dir)])
    xs = (r[:, 0] * wd[0] + r[:, 1] * wd[1] - wind_phase) / gust_scale
    ys = (-r[:, 0] * wd[1] + r[:, 1] * wd[0]) / gust_scale
    gust = fbm3(xs, ys, np.full(len(xs), t * evolve), 3, seed)
    gust = np.clip((gust - 0.35) / 0.4, 0, 1) ** 1.6
    fl = fbm3(np.arange(len(xs)) * 0.37, np.full(len(xs), 0.5), t * 1.7 + g["hue"] * 9, 2, seed + 5) - 0.5
    theta_w = wind_amp * (0.15 + gust) + flutter_amp * fl          # bend toward the wind direction
    # rest bend in the blade's own lean direction, wind bend along the wind
    bx = g["rest"] * np.cos(g["lean_dir"]) + theta_w * wd[0]
    by = g["rest"] * np.sin(g["lean_dir"]) + theta_w * wd[1]
    th = np.hypot(bx, by) + 1e-6
    ux, uy = bx / th, by / th
    b = g["blade"]
    s = g["s"]
    L = g["L"][b]
    a = th[b] * s
    # circular arc: along the bend direction and up
    horiz = L * (1 - np.cos(a)) / np.maximum(th[b], 1e-6)
    up = L * np.sin(a) / np.maximum(th[b], 1e-6)
    wv = g["W"][b] * (1 - 0.85 * s ** 1.5) * 0.5 * g["side"]
    az = g["az"][b]
    x = r[b, 0] + horiz * ux[b] + wv * np.cos(az)
    y = r[b, 1] + horiz * uy[b] + wv * np.sin(az)
    z = up
    return np.c_[x, y, z].astype(np.float32), gust


# --------------------------------------------------------------------------- tree deformation
def deform_tree(geom, part, trunk, b1, b2, tw, leaf_angle):
    """Vertex positions of a tree part ('bark' or 'leaves') for one frame.

    ``trunk`` is the tip displacement of the tree (3,), ``b1``, ``b2`` and
    ``tw`` the displacements of every first-order branch, second-order branch
    and twig (n, 3), and ``leaf_angle`` the flutter angle of every leaf.
    """
    p = geom[part]
    V = p["V"].astype(float)
    d = p["w0"][:, None] * trunk[None, :]
    for key, wkey, arr in (("b1", "w1", b1), ("b2", "w2", b2), ("tw", "ww", tw)):
        idx = p[key]
        m = idx >= 0
        d[m] += p[wkey][m, None] * arr[idx[m]]
    if part == "leaves":
        li = p["leaf"]
        piv = geom["pivot"][li].astype(float)
        ax = geom["axis"][li].astype(float)
        ang = leaf_angle[li]
        v = V - piv
        c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
        v = v * c + np.cross(ax, v) * s + ax * np.sum(ax * v, 1)[:, None] * (1 - c)
        V = piv + v
    return (V + d).astype(np.float32)
