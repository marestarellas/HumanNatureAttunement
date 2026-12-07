"""
Procedural tree structure: a branch hierarchy with leaves, in metres.

A tree grows from its root at ``(0, 0)`` by recursive branching. Each
branch is a chain of 1 to 3 straight segments with a small random bend
(gnarl), so a branch curves when it bends in the wind. Children leave from
the branch end and from the joints along it, with spread angles, an upward
(phototropic) pull and a slight droop that grows with order. Branch
thickness follows the pipe model (cross-section area is conserved at each
fork). Branch tips that would leave the crown envelope (an ellipse) are
shortened, which rounds the crown.

Leaves sit in clusters on the twigs (the highest order) and along the
branches below them. Each leaf stores the segment it hangs from and its
offset in that segment's frame, so leaves follow every deflection of the
branches above them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

__all__ = ["TreeShape", "TreeStructure", "grow_tree"]


@dataclass
class TreeShape:
    """Static form of one tree (sizes in metres, angles in degrees)."""
    height_m: float = 12.0
    trunk_frac: float = 0.30        # trunk length to the first fork, as a fraction of height
    trunk_width_m: float = 0.75
    orders: int = 5                 # branch orders above the trunk
    children: Tuple[int, int] = (2, 3)
    lateral_prob: float = 0.7       # chance of a side branch at each joint
    spread_deg: float = 38.0
    length_ratio: float = 0.76
    upward_bias: float = 0.14
    droop_deg: float = 5.0          # downward bend added per order
    gnarl_deg: float = 9.0
    crown_center: Tuple[float, float] = (0.0, 0.62)   # fractions of height
    crown_radii: Tuple[float, float] = (0.47, 0.40)   # fractions of height
    leaf_size_m: float = 0.32
    leaves_per_twig: int = 24
    leaf_spread: float = 1.0        # cluster radius as a fraction of twig length
    inner_leaves: float = 0.5       # leaves on the orders below the twigs, per twig leaf
    leaf_orders: int = 3            # orders carrying leaves (twigs and the ones below)
    smooth: int = 3                 # straight segments per branch for orders 0 to 2
    lean_deg: float = 0.0           # whole-tree lean (positive leans right)


@dataclass
class TreeStructure:
    # segments (parents precede children)
    parent: np.ndarray       # int, -1 for the root segment
    rel_angle: np.ndarray    # rest angle relative to the parent (rad)
    abs_angle: np.ndarray    # rest absolute angle (rad, 0 = +x, pi/2 = up)
    length: np.ndarray       # m
    w0: np.ndarray           # width at base (m)
    w1: np.ndarray           # width at tip (m)
    order: np.ndarray        # 0 = trunk
    branch: np.ndarray       # branch id per segment
    nsub: np.ndarray         # segments in the branch of this segment
    level: np.ndarray        # depth in the segment chain
    base0: np.ndarray        # rest base (n, 2)
    end0: np.ndarray         # rest end (n, 2)
    z: np.ndarray            # depth in [-1, 1] (positive toward the viewer)
    # branches
    branch_order: np.ndarray
    branch_angle: np.ndarray  # rest absolute angle of the branch's first segment
    branch_mid: np.ndarray    # rest mid point (nb, 2)
    # leaves
    leaf_seg: np.ndarray
    leaf_along: np.ndarray   # position along the segment, in segment lengths
    leaf_perp: np.ndarray    # perpendicular offset (m)
    leaf_angle: np.ndarray   # leaf axis relative to its segment (rad)
    leaf_size: np.ndarray    # m
    leaf_shade: np.ndarray   # rest shade in [0, 1]
    leaf_hue: np.ndarray     # colour variant index
    leaf_z: np.ndarray       # depth in [-1, 1]
    shape: TreeShape = field(default_factory=TreeShape)
    levels: List[np.ndarray] = field(default_factory=list)

    @property
    def n_segments(self) -> int:
        return int(self.parent.size)

    @property
    def n_branches(self) -> int:
        return int(self.branch_order.size)

    @property
    def n_leaves(self) -> int:
        return int(self.leaf_seg.size)


def _dir(a):
    return np.array([np.cos(a), np.sin(a)])


def grow_tree(shape: TreeShape, seed: int = 0, n_hues: int = 3,
              light_dir: Tuple[float, float] = (-0.55, 0.83)) -> TreeStructure:
    """Grow one tree. ``light_dir`` (unit, x right, y up) points toward the sun."""
    rng = np.random.default_rng(seed)
    H = shape.height_m
    cc = np.array([shape.crown_center[0] * H, shape.crown_center[1] * H])
    cr = np.array([shape.crown_radii[0] * H, shape.crown_radii[1] * H])
    segs = []     # dicts
    branches = []
    leaves = []

    def inside(p):
        q = (p - cc) / cr
        return float(q @ q)

    def add_branch(parent_seg, base, angle, length, width, order, z):
        bid = len(branches)
        if order < 3:
            nsub = max(1, int(shape.smooth))
        elif order < shape.orders:
            nsub = 2
        else:
            nsub = 1
        # shorten so the tip stays near the crown envelope
        tip = base + length * _dir(angle)
        if order > 0:
            e = inside(tip)
            if e > 1.0:
                # scale length so the tip lands inside, with jitter
                lo, hi = 0.0, length
                for _ in range(12):
                    mid = 0.5 * (lo + hi)
                    if inside(base + mid * _dir(angle)) > rng.uniform(0.82, 1.0):
                        hi = mid
                    else:
                        lo = mid
                length = max(lo, 0.25 * length)
        w_end = width * (0.72 if order == 0 else 0.62)
        branches.append(dict(order=order, angle=angle, mid=base + 0.5 * length * _dir(angle)))
        a = angle
        p = base
        prev = parent_seg
        prev_abs = segs[parent_seg]["abs"] if parent_seg >= 0 else 0.0
        seg_ids = []
        for k in range(nsub):
            if k > 0:
                a = a + np.deg2rad(rng.normal(0.0, shape.gnarl_deg))
                if order > 0:
                    a = a - np.deg2rad(shape.droop_deg) * order * 0.25 * np.cos(a)
            L = length / nsub
            wa = width + (w_end - width) * k / nsub
            wb = width + (w_end - width) * (k + 1) / nsub
            end = p + L * _dir(a)
            lvl = (segs[prev]["level"] + 1) if prev >= 0 else 0
            segs.append(dict(parent=prev, rel=a - prev_abs, abs=a, len=L, w0=wa, w1=wb,
                             order=order, branch=bid, nsub=nsub, level=lvl,
                             base=p.copy(), end=end.copy(),
                             z=float(np.clip(z + rng.normal(0, 0.08), -1, 1))))
            sid = len(segs) - 1
            seg_ids.append(sid)
            prev, prev_abs, p = sid, a, end
        if order >= shape.orders:
            add_leaves(seg_ids, length, z, primary=True)
            return
        if order > shape.orders - shape.leaf_orders and order > 0:
            add_leaves(seg_ids, length, z, primary=False,
                       frac=shape.inner_leaves ** (shape.orders - order))
        # children at the end
        nmin, nmax = shape.children
        nc = int(rng.integers(nmin, nmax + 1))
        w_child = w_end / np.sqrt(nc) * 1.05
        sides = rng.permutation(np.linspace(-1, 1, nc)) if nc > 1 else np.array([0.0])
        for s in sides:
            ca = a + s * np.deg2rad(shape.spread_deg) * rng.uniform(0.7, 1.25)
            ca = ca + shape.upward_bias * (np.pi / 2 - ca) * rng.uniform(0.5, 1.2)
            cl = length * shape.length_ratio * rng.uniform(0.82, 1.12)
            if order == 0:
                cl = H * (1 - shape.trunk_frac) * 0.55 * rng.uniform(0.85, 1.1)
            cz = float(np.clip(z + rng.normal(0, 0.45 if order < 2 else 0.25), -1, 1))
            add_branch(prev, p, ca, cl, w_child, order + 1, cz)
        # lateral children at the joints
        joints = seg_ids[:-1]
        p_lat = shape.lateral_prob * min(1.0, 2.0 / max(len(joints), 1))
        for j, sid in enumerate(joints):
            if order + 1 > shape.orders or rng.random() > p_lat:
                continue
            side = rng.choice([-1.0, 1.0])
            sa = segs[sid]["abs"] + side * np.deg2rad(shape.spread_deg) * rng.uniform(0.9, 1.5)
            sa = sa + shape.upward_bias * (np.pi / 2 - sa) * 0.6
            sl = length * shape.length_ratio * rng.uniform(0.5, 0.85)
            if order == 0:
                sl = H * 0.25 * rng.uniform(0.7, 1.1)
            sw = segs[sid]["w1"] * rng.uniform(0.35, 0.55)
            cz = float(np.clip(z + rng.normal(0, 0.4), -1, 1))
            add_branch(sid, segs[sid]["end"], sa, sl, sw, order + 1, cz)

    def add_leaves(seg_ids, length, z, primary, frac=1.0):
        n_base = shape.leaves_per_twig if primary else int(round(shape.leaves_per_twig * frac))
        if n_base <= 0:
            return
        n = int(rng.poisson(n_base))
        for _ in range(n):
            sid = int(rng.choice(seg_ids))
            along = rng.uniform(0.15, 1.25) if primary else rng.uniform(0.2, 1.0)
            perp = rng.normal(0.0, shape.leaf_spread * length * 0.45)
            leaves.append(dict(seg=sid, along=along, perp=perp,
                               angle=rng.normal(0.0, 0.9) + (np.pi / 2 if rng.random() < 0.5 else -np.pi / 2) * 0.5,
                               size=shape.leaf_size_m * rng.uniform(0.75, 1.25),
                               z=float(np.clip(z + rng.normal(0, 0.35), -1, 1)),
                               hue=int(rng.integers(0, n_hues))))

    trunk_len = H * shape.trunk_frac
    root_angle = np.pi / 2 - np.deg2rad(shape.lean_deg)
    add_branch(-1, np.zeros(2), root_angle, trunk_len, shape.trunk_width_m, 0, 0.0)

    # arrays
    def col(key, dtype=float):
        return np.array([s[key] for s in segs], dtype=dtype)

    base0 = np.array([s["base"] for s in segs])
    end0 = np.array([s["end"] for s in segs])
    level = col("level", int)
    st = TreeStructure(
        parent=col("parent", int), rel_angle=col("rel"), abs_angle=col("abs"),
        length=col("len"), w0=col("w0"), w1=col("w1"), order=col("order", int),
        branch=col("branch", int), nsub=col("nsub", int), level=level,
        base0=base0, end0=end0, z=col("z"),
        branch_order=np.array([b["order"] for b in branches], int),
        branch_angle=np.array([b["angle"] for b in branches]),
        branch_mid=np.array([b["mid"] for b in branches]),
        leaf_seg=np.array([lf["seg"] for lf in leaves], int),
        leaf_along=np.array([lf["along"] for lf in leaves]),
        leaf_perp=np.array([lf["perp"] for lf in leaves]),
        leaf_angle=np.array([lf["angle"] for lf in leaves]),
        leaf_size=np.array([lf["size"] for lf in leaves]),
        leaf_shade=np.zeros(len(leaves)),
        leaf_hue=np.array([lf["hue"] for lf in leaves], int),
        leaf_z=np.array([lf["z"] for lf in leaves]),
        shape=shape)
    st.levels = [np.flatnonzero(level == k) for k in range(int(level.max()) + 1)]

    # rest shade: sunlit side of the crown brighter, interior darker
    if st.n_leaves:
        seg = st.leaf_seg
        a = st.abs_angle[seg]
        pos = (base0[seg] + st.leaf_along[:, None] * st.length[seg, None] * np.c_[np.cos(a), np.sin(a)]
               + st.leaf_perp[:, None] * np.c_[-np.sin(a), np.cos(a)])
        q = (pos - cc) / cr
        r = np.sqrt((q ** 2).sum(1))
        nrm = q / np.maximum(r, 1e-6)[:, None]
        L = np.asarray(light_dir, float)
        L = L / np.linalg.norm(L)
        lit = nrm @ L
        shade = (0.42 + 0.30 * lit * np.clip(r, 0, 1.2) + 0.16 * st.leaf_z
                 + 0.18 * (np.clip(r, 0, 1) - 0.6) + rng.normal(0, 0.09, r.size))
        st.leaf_shade = np.clip(shade, 0.0, 1.0)
    return st
