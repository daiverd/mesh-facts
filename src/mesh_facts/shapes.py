# SPDX-License-Identifier: GPL-3.0-or-later
"""Flat shapes of a model: its silhouette from a side, a cut through it,
and a printable tactile plate of silhouettes. After 3DMake
(github.com/tdeck/3dmake, GPL-3), which makes them with OpenSCAD's
``projection()``; here they are made with shapely, no OpenSCAD.

Needs the ``shapes`` extra (``pip install mesh-facts[shapes]``).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .mesh import Mesh, _index

#: Each view: the model's axes that become right and up on the page, as a
#: person sees it standing on that side ("left": standing at the left,
#: looking right; the model's back is on their left).
VIEWS: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    "top": ((1, 0, 0), (0, 1, 0)),
    "bottom": ((-1, 0, 0), (0, 1, 0)),
    "front": ((1, 0, 0), (0, 0, 1)),
    "back": ((-1, 0, 0), (0, 0, 1)),
    "left": ((0, -1, 0), (0, 0, 1)),
    "right": ((0, 1, 0), (0, 0, 1)),
}

#: 3DMake's tactile plate: silhouettes this thick (mm), this far apart.
PLATE_THICKNESS = 0.6
PLATE_GAP = 10.0

#: Silhouettes are snapped to this grid (mm): it keeps the union of many
#: triangles quick and free of slivers far below a nozzle's width.
GRID = 0.01


def _shapely():
    try:
        import shapely
    except ImportError as exc:  # pragma: no cover - the extra is missing
        raise ImportError("silhouettes and cuts need shapely: "
                          "pip install mesh-facts[shapes]") from exc
    return shapely


def _view_axes(view: str) -> Tuple[np.ndarray, np.ndarray]:
    try:
        right, up = VIEWS[view]
    except KeyError:
        raise ValueError(f"no view called {view!r}; the views are "
                         f"{', '.join(VIEWS)}") from None
    return np.array(right, dtype=float), np.array(up, dtype=float)


def silhouette(mesh: Mesh, view: str = "top"):
    """The model's shadow seen from ``view`` (one of :data:`VIEWS`), as a
    shapely (Multi)Polygon in mm, right and up on the page. Holes are
    kept: a ring seen from the top is a ring."""
    shapely = _shapely()
    right, up = _view_axes(view)
    corners = mesh.vertices[mesh.triangles]
    flat = np.stack([corners @ right, corners @ up], axis=2)       # M x 3 x 2
    e1, e2 = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    signed = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    # Faces seen edge-on add nothing; the rest are all kept, facing either
    # way, so an open or inside-out mesh still casts its whole shadow.
    keep = np.abs(signed) > 1e-9
    tris = flat[keep]
    flip = signed[keep] < 0
    tris[flip] = tris[flip][:, ::-1]
    rings = np.concatenate([tris, tris[:, :1]], axis=1)
    polygons = shapely.polygons(rings)
    shape = shapely.union_all(polygons, grid_size=GRID)
    return shapely.make_valid(shape)


def cross_section(mesh: Mesh, z: Optional[float] = None, *,
                  origin: Optional[Sequence[float]] = None,
                  normal: Optional[Sequence[float]] = None,
                  right: Optional[Sequence[float]] = None):
    """The cut through the model at height ``z`` (mm above its floor), or
    through the plane at ``origin`` facing ``normal`` (``right`` says which
    way is right on the page). A shapely (Multi)Polygon in mm, holes kept;
    empty when the plane misses the model."""
    shapely = _shapely()
    if z is not None:
        floor = float(mesh.vertices[:, 2].min())
        origin, normal, right = (0.0, 0.0, floor + float(z)), (0, 0, 1), (1, 0, 0)
    if origin is None or normal is None:
        raise ValueError("give a height z, or a plane's origin and normal")
    n = np.asarray(normal, dtype=float)
    n /= np.linalg.norm(n)
    r = np.asarray(right if right is not None else _any_right(n), dtype=float)
    r = r - np.dot(r, n) * n
    r /= np.linalg.norm(r)
    u = np.cross(n, r)
    rel = mesh.vertices - np.asarray(origin, dtype=float)
    w = rel @ n
    # A vertex exactly on the plane would make a segment of zero length.
    w = np.where(np.abs(w) < 1e-9, 1e-9, w)
    pts = np.column_stack([rel @ r, rel @ u])
    loops = _cut_loops(mesh, w, pts, n)
    # Each loop runs counter-clockwise round solid and clockwise round a
    # hole (the triangles' winding says which); largest first, a solid
    # loop is added and a hole taken away, so an island in a hole stays.
    shape = shapely.Polygon()
    for ring, solid in sorted(loops, key=lambda lp: -abs(_ring_area(lp[0]))):
        poly = shapely.make_valid(shapely.Polygon(ring))
        shape = (shapely.union(shape, poly, grid_size=GRID) if solid
                 else shapely.difference(shape, poly, grid_size=GRID))
    return shapely.make_valid(shape)


def _ring_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2


def _cut_loops(mesh: Mesh, w: np.ndarray, pts: np.ndarray, n: np.ndarray):
    """The closed loops where the plane cuts the mesh, each followed from
    triangle to triangle across the mesh edge they share; open ends (a
    mesh with holes) are dropped. ``[(ring points, solid?)]``."""
    tw = w[mesh.triangles]
    side = tw > 0
    crossing = np.flatnonzero(side.any(axis=1) & ~side.all(axis=1))
    corners = mesh.vertices[mesh.triangles[crossing]]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    # The cut runs along n x (outward normal): solid on its left seen from n.
    along = np.cross(n, normals)
    nxt, points, points3 = {}, {}, {}
    for row, tri in enumerate(mesh.triangles[crossing]):
        found = []
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            if (w[a] > 0) != (w[b] > 0):
                key = (a, b) if a < b else (b, a)
                s = w[a] / (w[a] - w[b])
                points[key] = pts[a] + s * (pts[b] - pts[a])
                points3[key] = mesh.vertices[a] + s * (mesh.vertices[b] - mesh.vertices[a])
                found.append(key)
        if len(found) != 2:
            continue
        e0, e1 = found
        if float(np.dot(points3[e1] - points3[e0], along[row])) < 0:
            e0, e1 = e1, e0
        nxt[e0] = e1
    loops, seen = [], set()
    for first in list(nxt):
        if first in seen:
            continue
        ring, edge = [], first
        while edge in nxt and edge not in seen:
            seen.add(edge)
            ring.append(points[edge])
            edge = nxt[edge]
        if edge == first and len(ring) >= 3:
            arr = np.asarray(ring)
            loops.append((arr, _ring_area(arr) > 0))
    return loops


def _translate(shape, dx: float, dy: float):
    from shapely import affinity
    return affinity.translate(shape, dx, dy)


def _any_right(n: np.ndarray) -> np.ndarray:
    return np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])


def shape_facts(shape) -> Dict[str, float]:
    """A flat shape's numbers: separate areas, holes, area (square mm),
    width and height of its box (mm)."""
    shapely = _shapely()
    parts = [p for p in shapely.get_parts(shape) if not p.is_empty and p.area > 0]
    holes = sum(len(p.interiors) for p in parts if hasattr(p, "interiors"))
    if not parts:
        return {"areas": 0, "holes": 0, "area": 0.0, "width": 0.0, "height": 0.0}
    x0, y0, x1, y1 = shapely.total_bounds(parts)
    return {"areas": len(parts), "holes": int(holes),
            "area": float(sum(p.area for p in parts)),
            "width": float(x1 - x0), "height": float(y1 - y0)}


# --------------------------------------------------------------------------
# A tactile plate of silhouettes
# --------------------------------------------------------------------------

def _rings(polygon) -> List[np.ndarray]:
    from shapely.geometry.polygon import orient
    p = orient(polygon, 1.0)          # outside counter-clockwise, holes clockwise
    return [np.asarray(p.exterior.coords)[:-1]] + [
        np.asarray(r.coords)[:-1] for r in p.interiors]


def extrude(shape, thickness: float = PLATE_THICKNESS) -> Mesh:
    """A flat shape (shapely) made solid, ``thickness`` mm tall from z = 0."""
    shapely = _shapely()
    soup = []
    for polygon in shapely.get_parts(shape):
        if polygon.is_empty or polygon.area <= 0:
            continue
        for tri in shapely.get_parts(shapely.constrained_delaunay_triangles(polygon)):
            c = np.asarray(tri.exterior.coords)[:3]
            if (c[1, 0] - c[0, 0]) * (c[2, 1] - c[0, 1]) \
                    - (c[1, 1] - c[0, 1]) * (c[2, 0] - c[0, 0]) < 0:
                c = c[::-1]
            top = np.column_stack([c, np.full(3, thickness)])
            bottom = np.column_stack([c[::-1], np.zeros(3)])
            soup += [top, bottom]
        for ring in _rings(polygon):
            a, b = ring, np.roll(ring, -1, axis=0)
            lo_a = np.column_stack([a, np.zeros(len(a))])
            lo_b = np.column_stack([b, np.zeros(len(b))])
            hi_a = np.column_stack([a, np.full(len(a), thickness)])
            hi_b = np.column_stack([b, np.full(len(b), thickness)])
            soup += list(np.stack([lo_a, lo_b, hi_b], axis=1))
            soup += list(np.stack([lo_a, hi_b, hi_a], axis=1))
    if not soup:
        raise ValueError("nothing to extrude: the shape is empty")
    return _index(np.asarray(soup, dtype=float))


def silhouette_plate(mesh: Mesh, views: Sequence[str] = ("top", "left", "front"), *,
                     thickness: float = PLATE_THICKNESS, gap: float = PLATE_GAP) -> Mesh:
    """3DMake's tactile plate (its ``3sil`` view): the front silhouette,
    the top one above it and the left one to its left, ``gap`` mm apart
    and ``thickness`` mm tall, to print and read by touch. Any views can be
    asked for: the first three are laid out that way, more go on to the
    right of the front."""
    shapely = _shapely()
    shapes = [silhouette(mesh, v) for v in views]
    if not shapes:
        raise ValueError("no views asked for")
    centred = []
    for shape in shapes:
        x0, y0, x1, y1 = shape.bounds
        centred.append(_translate(shape, -(x0 + x1) / 2, -(y0 + y1) / 2))
    sizes = [(s.bounds[2] - s.bounds[0], s.bounds[3] - s.bounds[1]) for s in centred]
    # 3DMake's layout, with the front in the middle: [top, left, front] ->
    # front at 0, top above it, left to its left.
    order = {name: i for i, name in enumerate(views)}
    front = order.get("front", len(views) - 1)
    placed = [None] * len(views)
    placed[front] = centred[front]
    fw, fh = sizes[front]
    x_right = fw / 2
    for i, shape in enumerate(centred):
        if i == front:
            continue
        w, h = sizes[i]
        if views[i] in ("top", "bottom") and not any(
                p is not None and views[j] in ("top", "bottom")
                for j, p in enumerate(placed)):
            dx, dy = 0.0, fh / 2 + h / 2 + gap
        elif views[i] in ("left", "back") and not any(
                p is not None and views[j] in ("left", "back")
                for j, p in enumerate(placed)):
            dx, dy = -(fw / 2 + w / 2 + gap), 0.0
        else:
            dx, dy = x_right + gap + w / 2, 0.0
            x_right += gap + w
        placed[i] = _translate(shape, dx, dy)
    plate = extrude(shapely.union_all(placed), thickness)
    lo, _ = plate.bounds
    return plate.moved([-lo[0], -lo[1], 0.0])
