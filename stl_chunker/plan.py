"""Decide where to cut.

The model is halved again and again until every part fits. Each candidate cut is tried on a
light copy of the model and scored on geometry, printability and joint strength. Halving (rather
than a fixed grid) also means the parts always go back together: undo the cuts in reverse, and
every step pushes two finished halves together along one straight line.
"""
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from manifold3d import JoinType

from .mesh import bounds, dims
from .orient import poses

DENSITY = 1.24e-6 * 9.81  # solid PLA, newtons per mm3
# Moves an axis onto z without mirroring, so the cut can be read as a flat outline.
TO_Z = {0: [[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]],
        1: [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]],
        2: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]}
FROM_Z = {0: lambda u, v, w: (w, u, v), 1: lambda u, v, w: (v, w, u), 2: lambda u, v, w: (u, v, w)}


@dataclass
class Config:
    limits: tuple = (200.0, 200.0, 230.0)
    dowels: tuple = ((6.0, 12.0), (4.0, 8.0))  # (diameter, depth into each part), preferred first
    clearance: float = 0.2      # gap around a dowel, per side
    wall: float = 2.4           # solid material kept around and behind every hole
    support_angle: float = 45.0
    samples: int = 14           # cut positions tried per direction
    min_volume: float = 100.0   # mm3; smaller loose crumbs are reported and left out
    weights: dict = field(default_factory=lambda: {
        "thin": 3.0,      # geometry: share of the cut that is thin wall, or thin skin just behind it
        "joint": 3.0,     # structure: share of the cut with no room for dowels
        "stress": 2.0,    # structure: bending load on the glued face
        "support": 2.0,   # printing: supports, bed grip and layer direction of both halves
        "pieces": 1.0,    # assembly: loose extra islands and parts
        "seam": 1.0,      # structure: almost meeting an earlier cut leaves overlaps too narrow to join
        "balance": 0.3,   # assembly: prefer two similar halves
    })


@dataclass
class Cut:
    axis: int
    pos: float
    cost: float
    terms: dict
    stress: float        # MPa, if the lighter side hung sideways from this joint (solid plastic)
    tried: int = 0
    low: list = field(default_factory=list)   # part numbers on each side, filled in later
    high: list = field(default_factory=list)


def normal(axis):
    n = [0.0, 0.0, 0.0]
    n[axis] = 1.0
    return n


def section(solid, axis, pos):
    return solid.transform(np.array(TO_Z[axis], float)).slice(pos)


def shrink(outline, by):
    return outline.offset(-by, JoinType.Round, 2.0, 24)


def bending(outline):
    """Weakest section modulus (mm3) of a cut face: how well it resists being bent open."""
    a = sx = sy = ixx = iyy = ixy = 0.0
    points = []
    for poly in outline.to_polygons():
        p = np.asarray(poly, float)
        q = np.roll(p, -1, axis=0)
        c = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
        a += c.sum() / 2
        sx += ((p[:, 0] + q[:, 0]) * c).sum() / 6
        sy += ((p[:, 1] + q[:, 1]) * c).sum() / 6
        ixx += ((p[:, 1] ** 2 + p[:, 1] * q[:, 1] + q[:, 1] ** 2) * c).sum() / 12
        iyy += ((p[:, 0] ** 2 + p[:, 0] * q[:, 0] + q[:, 0] ** 2) * c).sum() / 12
        ixy += ((p[:, 0] * q[:, 1] + 2 * p[:, 0] * p[:, 1] + 2 * q[:, 0] * q[:, 1]
                 + q[:, 0] * p[:, 1]) * c).sum() / 24
        points.append(p)
    if a <= 0:
        return 0.0
    cx, cy = sx / a, sy / a
    inertia = np.array([[iyy - a * cx * cx, ixy - a * cx * cy], [ixy - a * cx * cy, ixx - a * cy * cy]])
    values, vectors = np.linalg.eigh(inertia)
    pts = np.vstack(points) - [cx, cy]
    return float(min(values[i] / max(np.abs(pts @ vectors[:, i]).max(), 1e-6) for i in (0, 1)))


def centroid(solid, axis):
    from .mesh import arrays
    v, f = arrays(solid)
    t = v[f]
    six = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))
    return float((six * t[:, :, axis].sum(1)).sum() / max(six.sum(), 1e-9) / 4)


def pieces_needed(size, limits):
    return np.ceil(np.asarray(size) / np.asarray(limits) - 1e-6).astype(int)


def ways_to_fit(size, limits):
    """The tall direction of the printer can serve any side of the part. That may save parts, but it
    decides how they stand, so every way is offered together with its share of extra parts."""
    x, y, z = limits
    count = {o: int(np.prod(pieces_needed(size, o))) for o in [(x, y, z), (x, z, y), (z, y, x)]}
    fewest = min(count.values())
    out = {}
    for option, total in count.items():
        for axis, n in enumerate(pieces_needed(size, option)):
            key = axis, option[axis], int(n)
            out[key] = min(out.get(key, 9.0), (total - fewest) / (fewest + 2))   # two more parts matter less when there are few
    return sorted((*key, extra) for key, extra in out.items())


def candidates(solid, cfg, seams=()):
    lo, hi = bounds(solid)
    for axis, limit, n, extra in ways_to_fit(hi - lo, cfg.limits):
        if n < 2:
            continue
        room = limit - 0.01
        windows = [(hi[axis] - (n - i) * room, lo[axis] + i * room) for i in range(1, n)]
        each = max(3, cfg.samples // len(windows))
        for a, b in windows:
            tries = list(np.linspace(a, b, each + 2)[1:-1])  # inside the window: both sides keep slack
            tries += sorted({p for ax, p in seams if ax == axis and a <= p <= b})
            for pos in tries:
                yield axis, float(pos), float((pos - lo[axis]) / (hi[axis] - lo[axis])), extra


def score(solid, axis, pos, share, extra, cfg, seams=()):
    w = cfg.weights
    radius, depth = cfg.dowels[-1][0] / 2 + cfg.clearance, cfg.dowels[-1][1] + cfg.wall
    turned = solid.transform(np.array(TO_Z[axis], float))
    face = turned.slice(pos)
    area = face.area()
    if area < 1:
        return None
    solid_zone = face ^ turned.slice(pos - depth) ^ turned.slice(pos + depth)
    near_zone = face ^ turned.slice(pos - 3) ^ turned.slice(pos + 3)
    sturdy = np.mean([shrink(shrink(z, 1.2), -1.2).area() for z in (near_zone, solid_zone)])
    islands = face.decompose()
    room = shrink(solid_zone, radius + cfg.wall)
    held = sum(i.area() for i in islands if (i ^ room).area() > 1)

    high, low = solid.split_by_plane(normal(axis), pos)
    light = low if low.volume() < high.volume() else high
    lever = abs(centroid(light, axis) - pos)
    stress = DENSITY * light.volume() * lever / max(bending(face), 1e-6)

    halves = [h for side in (low, high) for h in side.decompose() if h.volume() > cfg.min_volume]
    total = sum(h.volume() for h in halves)
    printing = 0.0
    for h in halves:
        ways = poses(h, cfg.limits, cfg.support_angle, unfinished=True)
        printing += h.volume() / total * (ways[0].cost if ways else 2.5)
    near = min((abs(pos - p) for ax, p in seams if ax == axis), default=0.0)
    apart = 2 * (cfg.dowels[0][0] + 2 * cfg.wall)
    terms = {
        "thin": 1 - min(sturdy / area, 1),
        "joint": 1 - min(held / area, 1),
        "stress": float(np.clip(np.log10(max(stress, 1e-9) / 0.01) / 3, 0, 1)),
        "support": printing,
        "pieces": 1 - 2 / max(len(islands) + len(halves) - 1, 2) + extra,
        "seam": 1.0 if 0.01 < near < apart else 0.0,
        "balance": abs(share - 0.5) * 2,
    }
    terms = {k: float(t) for k, t in terms.items()}
    return Cut(axis, pos, sum(w[k] * t for k, t in terms.items()), terms, float(stress))


def lighten(solid, target=60_000):
    """A light copy for planning. Cuts are always made on the full model."""
    tolerance = float(dims(solid).max()) / 2000
    limit = tolerance * 16
    while solid.num_tri() > target and tolerance <= limit:
        solid = solid.simplify(tolerance)
        tolerance *= 2
    return solid


def choose(light, cfg, seams=()):
    options = list(candidates(light, cfg, seams))
    light.num_tri()  # finish any pending work before sharing it between threads
    with ThreadPoolExecutor(6) as pool:
        tried = [c for c in pool.map(lambda o: score(light, *o, cfg, seams), options) if c]
    if not tried:
        raise RuntimeError("no usable cut position was found")
    best = min(tried, key=lambda c: c.cost)
    best.tried = len(tried)
    return best


def parse_cut(text):
    """'y=160', 'x' (best position near the middle) or 'x@y>160' (only pieces beyond y=160)."""
    m = re.fullmatch(r"([xyz])(?:=(-?[\d.]+))?(?:@([xyz])([<>])(-?[\d.]+))?", text.replace(" ", "").lower())
    if not m:
        raise ValueError(f"--cut {text!r} is not understood. Use y=160, x, or x@y>160")
    where = ("xyz".index(m[3]), m[4], float(m[5])) if m[3] else None
    return "xyz".index(m[1]), float(m[2]) if m[2] else None, where


def ordered_cut(piece, light, order, cfg, seams):
    """The cut the user asked for, if it applies to this piece."""
    axis, pos, where = order
    lo, hi = bounds(piece)
    if where:
        middle = (lo[where[0]] + hi[where[0]]) / 2
        if (middle > where[2]) != (where[1] == ">"):
            return None
    if pos is None:
        tries = lo[axis] + (hi[axis] - lo[axis]) * np.linspace(0.38, 0.62, 25)
    elif lo[axis] + 1 < pos < hi[axis] - 1:
        tries = [pos]
    else:
        return None
    share = lambda p: float((p - lo[axis]) / (hi[axis] - lo[axis]))
    scored = [c for c in (score(light, axis, float(p), share(p), 0.0, cfg, seams) for p in tries) if c]
    if not scored:
        return None
    best = min(scored, key=lambda c: c.cost)
    best.tried = len(scored)
    return best


def split(solid, cfg, log=print, orders=()):
    """Return (parts, cuts, crumbs). Cuts list the part numbers on each side, in cutting order."""
    parts, cuts, crumbs = [], [], []

    def visit(piece, light, orders):
        """Cut one connected piece until it fits; return its part numbers."""
        seams = [(c.axis, c.pos) for c in cuts]
        cut = None
        while orders and not cut:
            cut, orders = ordered_cut(piece, light, orders[0], cfg, seams), orders[1:]
        if not cut:
            if fits_printer(piece, cfg):
                parts.append(piece)
                return [len(parts) - 1]
            cut = choose(light, cfg, seams)
        cuts.append(cut)
        log(f"  cut {len(cuts)}: {'xyz'[cut.axis]} = {cut.pos:.1f} mm (best of {cut.tried})")
        plane = normal(cut.axis), cut.pos
        (high, low), (light_high, light_low) = piece.split_by_plane(*plane), light.split_by_plane(*plane)
        cut.low, cut.high = bodies(low, light_low, orders), bodies(high, light_high, orders)
        return cut.low + cut.high

    def bodies(solid, light, orders):
        found, copies = [], light.decompose()
        for body in solid.decompose():
            if body.volume() < cfg.min_volume:
                crumbs.append(body.volume())
            else:
                found += visit(body, match(body, copies), orders)
        return found

    bodies(solid, lighten(solid), tuple(orders))
    return parts, cuts, crumbs


def match(body, copies):
    """The light copy of this body, found by its outer box; made fresh if none is close."""
    box = np.array(body.bounding_box())
    off = [np.abs(np.array(c.bounding_box()) - box).max() for c in copies]
    if off and min(off) < 0.02 * dims(body).max() + 0.5:
        return copies[int(np.argmin(off))]
    return lighten(body)


def fits_printer(solid, cfg):
    if all(a <= b + 1e-3 for a, b in zip(sorted(dims(solid)), sorted(cfg.limits))):
        return True
    return bool(poses(solid, cfg.limits, cfg.support_angle))   # it may still fit turned on the bed
