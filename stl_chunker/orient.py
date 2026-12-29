"""Choose which way up a part prints."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull

from .mesh import arrays

# Rotations that put each side of the part on the bed.
TURNS = {
    "-z": np.eye(3),
    "+z": np.diag([1.0, -1.0, -1.0]),
    "-x": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float),
    "+x": np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], float),
    "-y": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float),
    "+y": np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], float),
}


@dataclass
class Pose:
    side: str            # side of the model that sits on the bed
    cost: float
    support: float       # share of the printed volume that would be support, 0..1 (estimate)
    contact: float       # mm2 touching the bed
    height: float
    slender: float       # height / width of the footprint
    spin: float = 0.0    # degrees turned on the bed, for wide round parts that only fit at an angle


def poses(solid, limits=None, support_angle=45.0, unfinished=False):
    """All allowed poses, best first. Supports, bed grip and layer direction all count.
    An unfinished piece may still be too long: those sides will be cut again, so they rule nothing out."""
    v, f = arrays(solid)
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) / 2
    area = np.linalg.norm(cross, axis=1)
    normal = cross / np.maximum(area, 1e-12)[:, None]
    volume = max(solid.volume(), 1e-6)
    steep = -np.sin(np.radians(support_angle)) - 1e-3
    out = []
    for side, turn in TURNS.items():
        up = turn[2]
        z = tri @ up
        base = z.min()
        flat = turn[:2] @ v.T
        size = np.array([np.ptp(flat[0]), np.ptp(flat[1]), z.max() - base])
        check = np.where(size > max(limits), min(limits), size) if limits and unfinished else size
        spin = 0.0
        if limits is not None and not fits(check, limits):
            spin = angle_to_fit(flat, size[2], limits)
            if spin is None:
                continue
        nz = normal @ up
        on_bed = z.max(1) < base + 0.05
        contact = float(area[on_bed].sum())
        hang = (nz < steep) & ~on_bed
        support = float((area[hang] * -nz[hang] * (z[hang].mean(1) - base)).sum())
        support /= support + volume
        footprint = max(size[0] * size[1], 1e-6)
        slender = size[2] / max(min(size[0], size[1]), 1e-6)
        # Layers split most easily when a long, thin part stands upright.
        weak = size[2] / size.max() * (1 - size.min() / size.max())
        cost = support + 0.4 * (1 - min(contact / footprint, 1)) + 0.4 * weak
        if contact < 100:
            cost += 0.5
        out.append(Pose(side, float(cost), support, contact, float(size[2]), float(slender), spin))
    return sorted(out, key=lambda p: p.cost)


def fits(size, limits):
    a, b, h = size
    x, y, z = np.asarray(limits) + 1e-3
    return h <= z and ((a <= x and b <= y) or (a <= y and b <= x))


def angle_to_fit(flat, height, limits):
    """The turn on the bed that leaves most room, or None if no turn fits."""
    if height > limits[2] + 1e-3 or np.ptp(flat, axis=1).min() > 1.5 * max(limits[:2]):
        return None
    rim = flat[:, ConvexHull(flat.T).vertices]
    a = np.radians(np.arange(0, 180, 1.0))
    wide = np.ptp(np.outer(np.cos(a), rim[0]) - np.outer(np.sin(a), rim[1]), axis=1)
    deep = np.ptp(np.outer(np.sin(a), rim[0]) + np.outer(np.cos(a), rim[1]), axis=1)
    room = np.minimum(limits[0] - wide, limits[1] - deep)
    return float(np.degrees(a[room.argmax()])) if room.max() >= 0 else None


def lay_down(solid, side, spin=0.0):
    """Turn a part onto its chosen side, centred on the bed origin and touching z=0."""
    turned = solid.transform(np.hstack([TURNS[side], np.zeros((3, 1))])).rotate((0, 0, spin))
    x0, y0, z0, x1, y1, _ = turned.bounding_box()
    return turned.translate([-(x0 + x1) / 2, -(y0 + y1) / 2, -z0])
