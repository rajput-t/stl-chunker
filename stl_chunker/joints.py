"""Put matching dowel holes into the faces that meet."""
from dataclasses import dataclass, field

import numpy as np
from manifold3d import CrossSection, Manifold, OpType

from .plan import FROM_Z, normal, section, shrink


@dataclass
class Joint:
    cut: int
    a: int
    b: int
    area: float                 # mm2 of glue face
    dowels: list = field(default_factory=list)   # (diameter, depth, x, y, z)


def _rod(axis, u, v, pos, radius, half):
    rod = Manifold.cylinder(2 * half, radius, radius, 32, True)
    turn = {0: (0, 90, 0), 1: (90, 0, 0), 2: (0, 0, 0)}[axis]
    return rod.rotate(turn).translate(FROM_Z[axis](u, v, pos))


def _spread(room, count, picked=()):
    """Pick spots as far apart as possible: a wide pair resists twisting and bending best."""
    spots = []
    for poly in room.to_polygons():
        p = np.asarray(poly, float)
        q = np.roll(p, -1, axis=0)
        for a, b in zip(p, q):
            n = max(int(np.linalg.norm(b - a) // 5), 1)
            spots += [a + (b - a) * t for t in np.arange(n) / n]
    spots = np.array(spots)
    old = len(picked)
    picked = list(picked) or [spots[np.argmax(np.linalg.norm(spots - spots.mean(0), axis=1))]]
    while len(picked) < count:
        gap = np.min([np.linalg.norm(spots - p, axis=1) for p in picked], axis=0)
        if gap.max() < 12:
            break
        picked.append(spots[np.argmax(gap)])
    return picked[old:]


def connect(parts, cuts, cfg):
    """Return (parts with holes, joints). Every hole is checked to be fully inside solid material."""
    joints = []
    drilled = [[] for _ in parts]   # holes to cut from each part
    guarded = [[] for _ in parts]   # the same holes with their walls, to keep holes apart
    for number, cut in enumerate(cuts):
        slabs = _slabs(parts, cut, cfg)   # only material near the seam matters here
        low = {i: section(slabs[i], cut.axis, cut.pos - 0.05) for i in cut.low}
        high = {i: section(slabs[i], cut.axis, cut.pos + 0.05) for i in cut.high}
        for a, sa in low.items():
            for b, sb in high.items():
                face = sa ^ sb
                if face.area() < 1:
                    continue
                joint = Joint(number, a, b, face.area())
                for spot in face.decompose():
                    joint.dowels += _place(spot, slabs, a, b, cut, cfg, drilled, guarded)
                joints.append(joint)
    out = [Manifold.batch_boolean([p, *holes], OpType.Subtract) if holes else p
           for p, holes in zip(parts, drilled)]
    return out, joints


def _slabs(parts, cut, cfg):
    reach = max(depth for _, depth in cfg.dowels) + cfg.wall + 2
    up = normal(cut.axis)
    down = [-n for n in up]
    return {**{i: parts[i].trim_by_plane(up, cut.pos - reach) for i in cut.low},
            **{i: parts[i].trim_by_plane(down, -cut.pos - reach) for i in cut.high}}


def _place(face, parts, a, b, cut, cfg, drilled, guarded):
    want = 2 if face.area() < 2500 else 3 if face.area() < 10000 else 4
    for diameter, depth in cfg.dowels:
        radius = diameter / 2 + cfg.clearance
        room = face
        for part, sign in ((a, -1), (b, 1)):
            for reach in (0.5, 1.0):
                room = room ^ section(parts[part], cut.axis, cut.pos + sign * reach * (depth + cfg.wall))
        room = shrink(room, radius + cfg.wall)
        placed = []
        for _ in range(12):   # rounds: rejected spots are blocked out and others tried
            if len(placed) == want or room.area() < 0.5:
                break
            spots = _spread(room, want, [np.array(p[:2]) for p in placed])
            if not spots:
                break
            for u, v in spots:
                thick = _rod(cut.axis, u, v, cut.pos, radius + cfg.wall - 0.05, depth + cfg.wall - 0.05)
                clash = any((thick ^ h).volume() > 1e-3 for i in (a, b) for h in guarded[i])
                if clash or (thick - parts[a] - parts[b]).volume() > 0.02 * thick.volume():
                    room = room - CrossSection.circle(3.0, 16).translate((u, v))
                else:
                    placed.append((u, v, thick))
        if not placed:
            continue
        for u, v, thick in placed:
            hole = _rod(cut.axis, u, v, cut.pos, radius, depth + 0.5)
            for i in (a, b):
                drilled[i].append(hole)
                guarded[i].append(thick)
        return [(diameter, depth, *FROM_Z[cut.axis](float(u), float(v), cut.pos)) for u, v, _ in placed]
    return []


def dowel_plates(joints, cfg):
    """All dowels lying down, so their layers run lengthwise and they do not snap."""
    sizes = [(d, h) for j in joints for d, h, *_ in j.dowels]
    if not sizes:
        return [], {}
    counts = {s: sizes.count(s) for s in sorted(set(sizes), reverse=True)}
    todo = [s for s, n in counts.items() for _ in range(n + max(1, n // 10))]  # a few spares
    across, along = max(2 * h for _, h in todo) + 6, max(d for d, _ in todo) + 4
    columns, rows = (max(1, int(cfg.limits[i] // step)) for i, step in enumerate((across, along)))
    plates = []
    for start in range(0, len(todo), columns * rows):
        rods = []
        for i, (d, h) in enumerate(todo[start:start + columns * rows]):
            r, length = d / 2, 2 * h - 1
            rod = Manifold.batch_boolean([
                Manifold.cylinder(length - 1.6, r, r, 48, True),
                Manifold.cylinder(length, r - 0.8, r - 0.8, 48, True)], OpType.Add).hull()
            rods.append(rod.rotate((0, 90, 0)).trim_by_plane((0, 0, 1), -r * 0.8).translate(
                (i % columns * across, i // columns * along, 0)))
        plates.append(Manifold.batch_boolean(rods, OpType.Add))
    return plates, counts
