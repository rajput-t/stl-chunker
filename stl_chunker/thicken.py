"""Give thin, open shells (helmets, masks, domes) more wall on the inside. The outside is untouched."""
import numpy as np
from manifold3d import Manifold
from scipy.spatial import cKDTree

from .mesh import arrays, bounds


def _samples(solid, per_mm2, seed=0):
    v, f = arrays(solid)
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(f), int(size.sum() / 2 * per_mm2), p=size / size.sum())
    a, b = rng.random((2, len(pick), 1))
    flip = a + b > 1
    a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
    t = tri[pick]
    return t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0]), cross[pick] / size[pick, None]


def inner_surface(points, normals, lo, size, cell=2.0, step=3.0):
    """Points facing a hollow: walls all round it and a roof above."""
    shape = np.ceil(size / cell).astype(int) + 3
    index = lambda p: tuple(np.clip(np.floor((p - lo) / cell).astype(int) + 1, 0, shape - 1).T)
    wall = np.zeros(shape, bool)
    wall[index(points)] = True
    hollow = ~wall
    for axis in (0, 1):
        ahead = np.logical_or.accumulate(wall, axis)
        behind = np.flip(np.logical_or.accumulate(np.flip(wall, axis), axis), axis)
        hollow &= ahead & behind
    hollow &= np.flip(np.logical_or.accumulate(np.flip(wall, 2), 2), 2)
    return hollow[index(points + step * normals)]


def thicken(solid, amount, edge=1.5):
    """Grow the walls of a hollow inwards by `amount` mm."""
    lo, hi = bounds(solid)
    points, normals = _samples(solid, 2.0)
    inside = inner_surface(points, normals, lo, hi - lo)
    if inside.mean() < 0.02:
        raise ValueError("--thicken found no hollow. It needs a shell that is open at the bottom, like a helmet")
    points, normals = points[inside], normals[inside]
    tree = cKDTree(points)
    # Positive inside the new lining: from just within the old wall to `amount` mm into the hollow.
    shape = np.ceil((hi - lo) / edge).astype(int) + 3
    base = lo - edge
    grid = np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), -1).reshape(-1, 3) * edge + base
    far, near = tree.query(grid, k=8, distance_upper_bound=amount + 4, workers=-1)
    known = np.isfinite(far[:, -1])
    field = np.full(len(grid), -1.0)
    way = grid[known, None] - points[near[known]]
    depth = (way * normals[near[known]]).sum(-1).mean(1)      # averaged, so a scan's noise fades out
    reach = far[known, 0]
    aside = np.sqrt(np.maximum(reach ** 2 - (way[:, 0] * normals[near[known, 0]]).sum(-1) ** 2, 0))
    field[known] = np.minimum(np.minimum(depth + 0.6, amount - reach), 2.0 - aside)
    field = field.reshape(shape)
    nx, ny, nz = shape
    values = field.tolist()

    def at(x, y, z):   # blend the eight grid values around the point
        x, y, z = (x - base[0]) / edge, (y - base[1]) / edge, (z - base[2]) / edge
        i, j, k = int(x), int(y), int(z)
        if not (0 <= x < nx - 1 and 0 <= y < ny - 1 and 0 <= z < nz - 1):
            return -1.0
        x, y, z = x - i, y - j, z - k
        p, q = values[i], values[i + 1]
        a, b, c, d = p[j], p[j + 1], q[j], q[j + 1]
        low = (a[k] * (1 - y) + b[k] * y) * (1 - x) + (c[k] * (1 - y) + d[k] * y) * x
        high = (a[k + 1] * (1 - y) + b[k + 1] * y) * (1 - x) + (c[k + 1] * (1 - y) + d[k + 1] * y) * x
        return low * (1 - z) + high * z
    lining = Manifold.level_set(at, [*lo, *hi], edge, 0.0)
    for body in lining.decompose():
        if body.volume() > 0.02 * lining.volume():   # leave out specks
            solid = solid + body
    return solid
