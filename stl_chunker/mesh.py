"""Load an STL, repair it if needed, and small helpers around manifold3d solids."""
from pathlib import Path

import numpy as np
import trimesh
from manifold3d import Manifold, Mesh


class MeshError(RuntimeError):
    pass


def arrays(solid):
    m = solid.to_mesh()
    return np.asarray(m.vert_properties)[:, :3].astype(np.float64), np.asarray(m.tri_verts).astype(np.int64)


def from_arrays(v, f):
    mesh = Mesh(np.ascontiguousarray(v, np.float32), np.ascontiguousarray(f, np.uint32))
    solid = Manifold(mesh.merge())
    if solid.is_empty():
        raise MeshError("the mesh has no volume")
    return solid


def bounds(solid):
    b = np.array(solid.bounding_box())
    return b[:3], b[3:]


def dims(solid):
    lo, hi = bounds(solid)
    return hi - lo


def read(path):
    """Corner points and triangles. Binary STL is read directly: general loaders keep several copies."""
    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(84)
    count = int.from_bytes(head[80:84], "little")
    if path.suffix.lower() == ".stl" and count and path.stat().st_size == 84 + 50 * count:
        facet = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("extra", "<u2")])
        v = np.memmap(path, facet, "r", 84, count)["v"].reshape(-1, 3).copy()
        return v, np.arange(3 * count, dtype=np.uint32).reshape(-1, 3)
    kind = path.suffix.lower()
    finer = {"tol_linear": 0.05, "tol_angular": 0.2} if kind in (".step", ".stp") else {}
    try:
        raw = trimesh.load(path, force="mesh", process=False, **finer)   # text STL, OBJ, 3MF, PLY...
        v, f = np.asarray(raw.vertices, np.float32), np.asarray(raw.faces, np.uint32)
    except MemoryError:
        raise
    except Exception as err:   # each format's reader fails in its own way
        raise MeshError(f"{path.name} could not be read as a 3D model ({type(err).__name__}: {err})") from err
    # STEP and 3MF state their unit. glTF claims metres, but shared files often hold mm, so leave it.
    if kind in (".step", ".stp", ".3mf") and raw.units:
        v = v * np.float32(trimesh.units.unit_conversion(raw.units, "millimeters"))
    return v, f


def outline(v, f, most=1_000_000, cells=700):
    """Triangles to show on screen. Very large models are thinned by merging corners that are close together."""
    lo, hi = v.min(0), v.max(0)
    if len(f) > most:
        step = max(float((hi - lo).max()) / cells, 1e-9)
        grid = ((v - lo) / step).astype(np.int64)
        _, group = np.unique(grid[:, 0] << 40 | grid[:, 1] << 20 | grid[:, 2], return_inverse=True)
        count = np.bincount(group)
        v = np.stack([np.bincount(group, v[:, k]) / count for k in range(3)], -1)   # the middle of each group
        f = np.unique(group[f].astype(np.uint32), axis=0)
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return (v[f] - lo).reshape(-1, 3).astype(np.float32)


def weld(v, f):
    """Share identical corners. STL repeats every corner about six times, which wastes memory."""
    v = np.ascontiguousarray(v + np.float32(0), np.float32)   # + 0 turns -0.0 into 0.0
    order = np.lexsort(v.T)
    new = np.empty(len(v), bool)
    new[0] = True
    new[1:] = (v[order[1:]] != v[order[:-1]]).any(1)
    number = np.empty(len(v), np.uint32)
    number[order] = (np.cumsum(new) - 1).astype(np.uint32)
    v, f = v[order[new]], number[f]
    flat = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    return v, f[~flat]


def load(path, scale=1.0, tolerance=0.05):
    """Return (solid, notes). Closed solids only: slicers and cuts both need a real inside."""
    notes = []
    v, f = read(path)
    if len(f) == 0:
        raise MeshError(f"{path} contains no triangles")
    if not np.isfinite(v).all():
        raise MeshError(f"{path} contains invalid coordinates")
    v = v * np.float32(scale)
    count = len(f)
    v, f = weld(v, f)
    box = v.max(0) - v.min(0)
    notes.append(f"{count:,} triangles, {box[0]:.0f} x {box[1]:.0f} x {box[2]:.0f} mm")
    try:
        solid = from_arrays(v, f)
    except MemoryError:
        raise
    except Exception:
        solid = _repair(v, f, notes)
    del v, f
    if solid.volume() < 0:
        v, f = arrays(solid)
        solid = from_arrays(v, f[:, ::-1])
        notes.append("the surface was inside out and has been flipped")
    if tolerance > 0:  # detail far below what a 0.4 mm nozzle can print only slows everything down
        before = solid.num_tri()
        solid = solid.simplify(tolerance)
        if solid.num_tri() < before:
            notes.append(f"simplified within {tolerance} mm to {solid.num_tri():,} triangles")
    lo, hi = bounds(solid)
    if np.abs((hi - lo) - box).max() > 0.5:
        notes.append("WARNING: repair changed the outer size; compare the preview with your model")
    return solid.translate((-lo).tolist()), notes


def _repair(v, f, notes):
    import pymeshfix
    m = trimesh.Trimesh(v, f, process=True)
    before = abs(m.volume)
    fixer = pymeshfix.MeshFix(np.asarray(m.vertices), np.asarray(m.faces, dtype=np.int32))
    fixer.repair(joincomp=False, remove_smallest_components=False)
    try:
        solid = from_arrays(np.asarray(fixer.points), np.asarray(fixer.faces))
    except Exception as err:
        raise MeshError(f"the mesh is too damaged to repair automatically ({err}). "
                        "Try 'Make Manifold' in Blender's 3D Print toolbox first.") from err
    change = abs(abs(solid.volume()) - before) / max(before, 1e-9) * 100
    notes.append(f"the mesh had holes or bad edges and was repaired (volume changed by {change:.1f}%)")
    if change > 5:
        notes.append("WARNING: the repair changed a lot; compare the preview with your model")
    return solid


def save(solid, path):
    v, f = arrays(solid)
    trimesh.Trimesh(v, f, process=False).export(path)
