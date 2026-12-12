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

``TreeShape.habit`` selects the growth form. ``broadleaf`` is the forking
tree described above. ``weeping`` grows the same scaffold and ends every
twig in a long hanging strand (willow). ``conifer`` grows one straight
leader with whorls of side branches whose length follows the crown
profile (spruce, fir, pine). ``crown_shape``, ``leaf_shape``,
``leaf_arrangement``, ``leaf_stalk`` and ``leaf_hang`` set the crown
outline and the foliage. ``SPECIES`` holds named shapes built from these
fields.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

__all__ = ["TreeShape", "TreeStructure", "grow_tree", "SPECIES", "species"]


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
    habit: str = "broadleaf"        # "broadleaf", "weeping" (hanging strands) or "conifer"
    crown_shape: str = "ellipse"    # "ellipse", "cone" (narrow top) or "dome" (flat base)
    leaf_shape: str = "ovate"       # "ovate", "round", "lance", "lobed" or "needle" (a spray)
    leaf_arrangement: str = "cluster"   # "cluster" or "alternate" (leaves in two rows along the twig)
    leaf_stalk: float = 0.0         # stalk length in leaf lengths (the leaf swings about its stalk base)
    leaf_hang: float = 0.0          # 0 leaves point in every direction, 1 leaves hang straight down
    strand_len_m: Tuple[float, float] = (2.0, 4.5)    # weeping habit, length range of the strands
    strand_segments: int = 5        # weeping habit, straight segments per strand
    twig_flex: float = 1.0          # multiplies the compliance of the highest order
    whorls: int = 12                # conifer habit, tiers of side branches along the leader
    trunk_laterals: float = 1.0     # multiplies lateral_prob on the trunk (0 gives a clean bole)


# Named shapes. Each entry lists the fields that differ from the default broadleaf tree.
SPECIES = {
    "oak": dict(),
    "birch": dict(height_m=13.0, trunk_frac=0.40, trunk_width_m=0.30, orders=5, children=(2, 2),
                spread_deg=24.0, length_ratio=0.74, droop_deg=9.0, gnarl_deg=6.0, smooth=4,
                crown_center=(0.0, 0.66), crown_radii=(0.24, 0.37), leaf_shape="round",
                leaf_size_m=0.21, leaves_per_twig=13, leaf_hang=0.7, inner_leaves=0.7,
                leaf_spread=1.25, leaf_orders=4, lateral_prob=0.9, trunk_laterals=0.5),
    "willow": dict(habit="weeping", height_m=11.0, trunk_frac=0.26, trunk_width_m=0.95, orders=4,
                   children=(3, 3), spread_deg=40.0, upward_bias=0.10, length_ratio=0.72,
                   trunk_laterals=0.0,
                   crown_shape="dome", crown_center=(0.0, 0.62), crown_radii=(0.52, 0.34),
                   leaf_shape="lance", leaf_size_m=0.34, leaves_per_twig=22,
                   strand_len_m=(3.0, 7.0), twig_flex=3.0),
    "maple": dict(height_m=12.0, trunk_frac=0.28, trunk_laterals=0.0, crown_center=(0.0, 0.60), trunk_width_m=0.8, spread_deg=42.0,
                  crown_radii=(0.50, 0.44), leaf_shape="lobed", leaf_size_m=0.40,
                  leaves_per_twig=17),
    "spruce": dict(habit="conifer", crown_shape="cone", height_m=19.0, trunk_frac=0.10,
                   trunk_width_m=0.5, orders=2, children=(2, 3), whorls=15, spread_deg=48.0,
                   length_ratio=0.8, upward_bias=0.10, droop_deg=6.0, gnarl_deg=8.0,
                   crown_radii=(0.17, 0.45), leaf_shape="needle", leaf_size_m=0.62,
                   leaves_per_twig=15, lateral_prob=0.85, leaf_hang=0.25),
    "pine": dict(habit="conifer", crown_shape="dome", height_m=17.0, trunk_frac=0.50,
                 trunk_width_m=0.5, orders=2, children=(1, 2), whorls=14, spread_deg=55.0,
                 upward_bias=0.22, droop_deg=1.0, gnarl_deg=14.0, crown_radii=(0.26, 0.25),
                 leaf_shape="needle", leaf_size_m=0.55, leaves_per_twig=9, lateral_prob=0.8),
    "bare": dict(trunk_laterals=0.0, orders=7, leaves_per_twig=0, length_ratio=0.74, gnarl_deg=13.0, spread_deg=36.0,
                 crown_radii=(0.50, 0.42), trunk_width_m=0.9, lateral_prob=0.8),
    "bough": dict(height_m=1.6, trunk_frac=0.30, trunk_width_m=0.026, orders=3, children=(2, 2),
                  lean_deg=62.0, spread_deg=30.0, length_ratio=0.80, upward_bias=0.0,
                  droop_deg=3.0, gnarl_deg=7.0, crown_center=(0.55, 0.30), crown_radii=(0.60, 0.42),
                  leaf_shape="ovate", leaf_arrangement="alternate", leaf_size_m=0.15,
                  leaf_stalk=0.16, leaves_per_twig=7, inner_leaves=0.85, leaf_orders=3),
}


def species(name: str, **overrides) -> "TreeShape":
    """The shape of a named species, with any field replaced by ``overrides``."""
    if name not in SPECIES:
        raise ValueError(f"unknown species {name!r} (have {sorted(SPECIES)})")
    return TreeShape(**{**SPECIES[name], **overrides})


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
    branch_flex: np.ndarray = None   # compliance multiplier per branch
    branch_fn: np.ndarray = None     # natural frequency per branch (Hz), NaN for the order default
    leaf_stalk: np.ndarray = None    # stalk length per leaf (m)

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
        if shape.crown_shape == "cone":
            # half width shrinks from the full radius at the base to a point at the top
            v = np.clip((q[1] + 1.0) / 2.0, 0.0, 1.0)
            hw = max((1.0 - v) ** 0.85, 0.04)
            return float(max((q[0] / hw) ** 2, q[1] ** 2 if q[1] > 0 else (q[1] * 1.15) ** 2))
        if shape.crown_shape == "dome" and q[1] < 0:
            return float(q[0] ** 2 + (q[1] * 2.6) ** 2)
        return float(q @ q)

    def add_branch(parent_seg, base, angle, length, width, order, z):
        bid = len(branches)
        if order < 3:
            nsub = max(1, int(shape.smooth))
        elif order < shape.orders:
            nsub = 2
        else:
            nsub = 1
        strand = shape.habit == "weeping" and order >= shape.orders and order > 0
        if strand:
            # a strand hangs from the twig position and ends above the ground
            nsub = max(2, int(shape.strand_segments))
            angle = -np.pi / 2 + rng.normal(0.0, 0.10)
            length = min(rng.uniform(*shape.strand_len_m), max(base[1] - rng.uniform(0.7, 2.2), 0.4))
        # shorten so the tip stays near the crown envelope
        tip = base + length * _dir(angle)
        if order > 0 and not strand:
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
        if strand:
            # a hanging strand swings as a pendulum of its own length
            branches[-1].update(fn=0.5 / np.sqrt(max(length, 0.3)) * rng.uniform(0.9, 1.1),
                                flex=shape.twig_flex)
            w_end = width * 0.5
        elif order >= shape.orders and shape.twig_flex != 1.0:
            branches[-1].update(flex=shape.twig_flex)
        a = angle
        p = base
        prev = parent_seg
        prev_abs = segs[parent_seg]["abs"] if parent_seg >= 0 else 0.0
        seg_ids = []
        for k in range(nsub):
            if k > 0 and strand:
                a = a + np.deg2rad(rng.normal(0.0, 3.0))
            elif k > 0:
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
        if strand:
            add_strand_leaves(seg_ids, length, z)
            return
        if shape.habit == "weeping" and shape.orders - 2 <= order < shape.orders and order > 0:
            # strands also hang from the joints of the outer branches
            for sid in seg_ids:
                for _ in range(int(rng.integers(1, 3))):
                    add_branch(sid, segs[sid]["end"], 0.0, 0.0, max(w_end * 0.3, 0.01),
                               shape.orders, float(np.clip(z + rng.normal(0, 0.35), -1, 1)))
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
        if order == 0 and shape.trunk_laterals != 1.0:
            p_lat = p_lat * shape.trunk_laterals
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

    def hang(sid, angle):
        """Leaf angle relative to its segment, pulled toward straight down by ``leaf_hang``."""
        if shape.leaf_hang <= 0:
            return angle
        down = -np.pi / 2 + rng.normal(0.0, 0.25) - segs[sid]["abs"]
        d = (down - angle + np.pi) % (2 * np.pi) - np.pi
        return angle + shape.leaf_hang * d

    def add_leaves(seg_ids, length, z, primary, frac=1.0):
        n_base = shape.leaves_per_twig if primary else int(round(shape.leaves_per_twig * frac))
        if n_base <= 0:
            return
        if shape.leaf_arrangement == "alternate":
            add_row_leaves(seg_ids, z, n_base, primary)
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
            if shape.leaf_hang > 0:
                leaves[-1]["angle"] = hang(sid, leaves[-1]["angle"])

    def add_row_leaves(seg_ids, z, n, primary):
        """Leaves in two rows along the branch, one per node, sides alternating."""
        side = rng.choice([-1.0, 1.0])
        ns = len(seg_ids)
        for i in range(n):
            u = (i + rng.uniform(0.3, 0.7)) / n * ns
            sid = seg_ids[min(int(u), ns - 1)]
            side = -side
            ang = side * np.deg2rad(rng.uniform(32.0, 62.0)) * (1.0 - 0.5 * (i + 1) / n)
            leaves.append(dict(seg=sid, along=u - min(int(u), ns - 1), perp=0.0, angle=hang(sid, ang),
                               size=shape.leaf_size_m * rng.uniform(0.7, 1.2) * (0.75 + 0.25 * np.sin(np.pi * (i + 0.5) / n)),
                               z=float(np.clip(z + rng.normal(0, 0.12), -1, 1)),
                               hue=int(rng.integers(0, n_hues))))
        if primary:
            sid = seg_ids[-1]
            leaves.append(dict(seg=sid, along=1.0, perp=0.0, angle=hang(sid, rng.normal(0.0, 0.2)),
                               size=shape.leaf_size_m * rng.uniform(0.8, 1.1),
                               z=float(np.clip(z + rng.normal(0, 0.12), -1, 1)),
                               hue=int(rng.integers(0, n_hues))))

    def add_strand_leaves(seg_ids, length, z):
        """Narrow leaves along a hanging strand, pointing down the strand."""
        n = int(rng.poisson(max(shape.leaves_per_twig * length / 3.0, 1.0)))
        for _ in range(n):
            sid = int(rng.choice(seg_ids))
            leaves.append(dict(seg=sid, along=rng.uniform(0.0, 1.0), perp=rng.normal(0.0, 0.04),
                               angle=rng.normal(0.0, 0.45),
                               size=shape.leaf_size_m * rng.uniform(0.75, 1.25),
                               z=float(np.clip(z + rng.normal(0, 0.2), -1, 1)),
                               hue=int(rng.integers(0, n_hues))))

    def chain(parent_seg, base, angle, length, width, w_end, order, nsub, z, bend=0.0,
              gnarl=0.0):
        """One branch of ``nsub`` segments that turns by ``bend`` radians per joint."""
        branches.append(dict(order=order, angle=angle, mid=base + 0.5 * length * _dir(angle)))
        a, p, prev = angle, np.asarray(base, float), parent_seg
        prev_abs = segs[parent_seg]["abs"] if parent_seg >= 0 else 0.0
        ids = []
        for k in range(nsub):
            if k > 0:
                a = a + bend + np.deg2rad(rng.normal(0.0, gnarl))
            L = length / nsub
            end = p + L * _dir(a)
            lvl = (segs[prev]["level"] + 1) if prev >= 0 else 0
            segs.append(dict(parent=prev, rel=a - prev_abs, abs=a, len=L,
                             w0=width + (w_end - width) * k / nsub,
                             w1=width + (w_end - width) * (k + 1) / nsub,
                             order=order, branch=len(branches) - 1, nsub=nsub, level=lvl,
                             base=p.copy(), end=end.copy(),
                             z=float(np.clip(z + rng.normal(0, 0.05), -1, 1))))
            prev, prev_abs, p = len(segs) - 1, a, end
            ids.append(prev)
        return ids

    def spray_leaves(seg_ids, z, n):
        """Needle sprays along a conifer branch, angled forward on both sides."""
        for _ in range(int(rng.poisson(n))):
            sid = int(rng.choice(seg_ids))
            side = rng.choice([-1.0, 1.0])
            leaves.append(dict(seg=sid, along=rng.uniform(0.0, 1.05),
                               perp=side * abs(rng.normal(0.0, 0.25)) * shape.leaf_size_m,
                               angle=hang(sid, side * rng.uniform(0.15, 0.75)),
                               size=shape.leaf_size_m * rng.uniform(0.7, 1.3),
                               z=float(np.clip(z + rng.normal(0, 0.3), -1, 1)),
                               hue=int(rng.integers(0, n_hues))))

    def grow_conifer(root_angle):
        nw = max(3, int(shape.whorls))
        bole = float(np.clip(shape.trunk_frac, 0.02, 0.8))
        nseg = nw + 2
        trunk = chain(-1, np.zeros(2), root_angle, H * 0.98, shape.trunk_width_m,
                      shape.trunk_width_m * 0.06, 0, nseg, 0.0, gnarl=shape.gnarl_deg * 0.12)
        R = shape.crown_radii[0] * H
        for j, sid in enumerate(trunk[:-1]):
            v = (j + 1) / nseg
            if v < bole:
                continue
            u = (v - bole) / max(1.0 - bole, 1e-6)            # 0 at the crown base, 1 at the tip
            if shape.crown_shape == "ellipse":
                prof = np.sqrt(max(1.0 - (2 * u - 1) ** 2, 0.0)) * 0.9 + 0.1
            elif shape.crown_shape == "dome":
                prof = np.sqrt(max(1.0 - u ** 2, 0.0)) * 0.9 + 0.1
            else:
                prof = (1.0 - u) ** 0.9 * 0.93 + 0.07
            nb = int(rng.integers(shape.children[0], shape.children[1] + 1)) + 2
            first = rng.choice([-1.0, 1.0])
            for i in range(nb):
                side = first if i % 2 == 0 else -first
                az = rng.uniform(0.0, 1.0) ** 1.15 * 1.45    # azimuth away from the picture plane
                fore = 0.22 + 0.78 * np.cos(az)
                L = R * prof * fore * rng.uniform(0.8, 1.12)
                # lower branches droop, upper branches ascend
                elev = np.deg2rad(-3.0 * shape.droop_deg + (38.0 + 3.0 * shape.droop_deg) * u ** 1.3
                                  + rng.normal(0.0, 5.0))
                ang = elev if side > 0 else np.pi - elev
                bz = float(np.clip(rng.choice([-1.0, 1.0]) * np.sin(az) + rng.normal(0, 0.1), -1, 1))
                w = max(segs[sid]["w1"] * 0.32, 0.012)
                ids = chain(sid, segs[sid]["end"], ang, L, w, w * 0.3, 1, 3, bz,
                            bend=side * np.deg2rad(shape.upward_bias * 60.0),
                            gnarl=shape.gnarl_deg * 0.4)
                spray_leaves(ids, bz, shape.leaves_per_twig * (0.35 + L / max(R, 1e-6)))
                if shape.orders < 2:
                    continue
                for k, bs in enumerate(ids):
                    for s2 in (-1.0, 1.0):
                        if rng.random() > shape.lateral_prob:
                            continue
                        tl = L * shape.length_ratio * (0.55 - 0.13 * k) * rng.uniform(0.7, 1.15)
                        ta = segs[bs]["abs"] + s2 * np.deg2rad(shape.spread_deg) * rng.uniform(0.8, 1.2)
                        tid = chain(bs, segs[bs]["end"] if k < 2 else 0.5 * (segs[bs]["base"] + segs[bs]["end"]),
                                    ta, tl, w * 0.4, w * 0.15, 2, 1,
                                    float(np.clip(bz + rng.normal(0, 0.2), -1, 1)))
                        branches[-1].update(flex=shape.twig_flex)
                        spray_leaves(tid, bz, shape.leaves_per_twig * (0.3 + tl / max(R, 1e-6)))
        # the leader tip carries foliage
        spray_leaves(trunk[-2:], 0.0, shape.leaves_per_twig * 0.8)

    trunk_len = H * shape.trunk_frac
    root_angle = np.pi / 2 - np.deg2rad(shape.lean_deg)
    if shape.habit == "conifer":
        grow_conifer(root_angle)
    else:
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
    st.branch_flex = np.array([b.get("flex", 1.0) for b in branches], float)
    st.branch_fn = np.array([b.get("fn", np.nan) for b in branches], float)
    st.leaf_stalk = shape.leaf_stalk * st.leaf_size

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
