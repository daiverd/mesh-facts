# SPDX-License-Identifier: GPL-3.0-or-later
"""Separate pieces of a mesh, and those floating above the bed with
nothing under them."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

from .facts import FLOOR_TOLERANCE, Note, _roots
from .grids import _Grids, _crossings
from .mesh import Mesh

PathLike = Union[str, Path]
logger = logging.getLogger(__name__)


@dataclass
class Pieces:
    """The connected shells of a mesh, with their triangles grouped.

    ``labels`` gives each triangle its piece (0..count-1, in the order of
    each piece's smallest vertex index); ``order`` lists triangle indices
    piece by piece, piece ``k`` holding ``order[starts[k]:starts[k + 1]]``.
    ``lo`` / ``hi`` are each piece's bounding box, ``volume`` its signed
    volume (cubic mm).
    """

    count: int
    labels: np.ndarray
    order: np.ndarray
    starts: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    volume: np.ndarray

    def triangles(self, k: int) -> np.ndarray:
        return self.order[self.starts[k]:self.starts[k + 1]]


def pieces(mesh: Mesh, corners: Optional[np.ndarray] = None) -> Pieces:
    """:class:`Pieces` of ``mesh`` (``corners``: ``mesh.vertices[mesh.triangles]``,
    when the caller has it already)."""
    tris = mesh.triangles
    if len(tris) == 0:
        empty = np.zeros((0, 3))
        return Pieces(0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                      np.zeros(1, dtype=np.int64), empty, empty, np.zeros(0))
    if corners is None:
        corners = mesh.vertices[tris]
    parent = _roots(len(mesh.vertices), np.concatenate([tris[:, 0], tris[:, 1]]),
                    np.concatenate([tris[:, 1], tris[:, 2]]))
    _, labels = np.unique(parent[tris[:, 0]], return_inverse=True)
    labels = labels.ravel()
    count = int(labels.max()) + 1
    order = np.argsort(labels, kind="stable")
    starts = np.concatenate([[0], np.cumsum(np.bincount(labels, minlength=count))])
    first = starts[:-1]
    lo = np.minimum.reduceat(corners.min(axis=1)[order], first, axis=0)
    hi = np.maximum.reduceat(corners.max(axis=1)[order], first, axis=0)
    v0, v1, v2 = corners[:, 0], corners[:, 1], corners[:, 2]
    signed = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    volume = np.bincount(labels, weights=signed, minlength=count)
    return Pieces(count, labels, order, starts, lo, hi, volume)


#: A piece whose lowest faces are this close above another piece (mm), or
#: sunk into it, rests on it (raised text on a tag, a part on a stand).
SUPPORT_GAP = 0.3
#: At most this many raised pieces are checked for something under them.
MAX_FLOAT_CHECKS = 200
#: Sample points per kind (lowest corners, downward faces, just inside).
SAMPLES = 96


@dataclass
class FloatingPiece:
    """A piece that starts above the bed with nothing under it."""

    #: The piece's number in :func:`pieces` order.
    index: int
    width: float
    depth: float
    height: float
    #: Its lowest and highest points above the bed (mm).
    z_from: float
    z_to: float
    #: The centre of its footprint, in the file's coordinates (mm).
    x: float
    y: float

    @property
    def size(self) -> Tuple[float, float, float]:
        return (self.width, self.depth, self.height)


def _column_pairs(points: np.ndarray, lo: np.ndarray, hi: np.ndarray
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """``(point, triangle)`` index pairs whose XY boxes meet: each point
    against the triangles whose box covers its cell of a grid over the
    points' extent, so the work grows with the pairs, not points x
    triangles. ``lo`` / ``hi``: the triangles' XY boxes."""
    x0, y0 = points[:, :2].min(axis=0)
    x1, y1 = points[:, :2].max(axis=0)
    ti = np.flatnonzero((lo[:, 0] <= x1) & (hi[:, 0] >= x0)
                        & (lo[:, 1] <= y1) & (hi[:, 1] >= y0))
    if not len(ti):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    g = int(min(256, max(1, math.sqrt(len(ti) / 2))))
    w = max((x1 - x0) / g, 1e-9)
    h = max((y1 - y0) / g, 1e-9)

    def cell(v, origin, size):
        return np.clip(np.floor((v - origin) / size), 0, g - 1).astype(np.int64)

    i0, i1 = cell(lo[ti, 0], x0, w), cell(hi[ti, 0], x0, w)
    j0, j1 = cell(lo[ti, 1], y0, h), cell(hi[ti, 1], y0, h)
    nx = i1 - i0 + 1
    reps = nx * (j1 - j0 + 1)
    tri = np.repeat(ti, reps)
    k = np.arange(len(tri)) - np.repeat(np.cumsum(reps) - reps, reps)
    nxr = np.repeat(nx, reps)
    cells = (np.repeat(i0, reps) + k % nxr) * g + np.repeat(j0, reps) + k // nxr
    order = np.argsort(cells, kind="stable")
    tri = tri[order]
    first = np.searchsorted(cells[order], np.arange(g * g + 1))
    pcell = cell(points[:, 0], x0, w) * g + cell(points[:, 1], y0, h)
    counts = first[pcell + 1] - first[pcell]
    pair_p = np.repeat(np.arange(len(points)), counts)
    offset = np.arange(len(pair_p)) - np.repeat(np.cumsum(counts) - counts, counts)
    pair_t = tri[np.repeat(first[pcell], counts) + offset]
    return pair_p, pair_t


def _pick(n: int, k: int, rng) -> np.ndarray:
    return np.arange(n) if n <= k else np.sort(rng.choice(n, k, replace=False))


def _rests_on_another(k: int, pcs: Pieces, corners: np.ndarray,
                      tri_lo: np.ndarray, tri_hi: np.ndarray) -> bool:
    """Whether piece ``k`` rests on, is sunk into or runs into another piece.

    Sample points (its lowest corners, the centres of its downward faces,
    and points just inside its surface) are tested against the triangles of
    the pieces whose boxes come near it: a surface within
    :data:`SUPPORT_GAP` of a low point, a low point inside another piece
    (an odd number of crossings above it), or more than 2 % of the inside
    points inside another piece, all mean supported.
    """
    lo, hi, g = pcs.lo[k], pcs.hi[k], SUPPORT_GAP
    near = ((pcs.lo[:, 0] <= hi[0] + g) & (pcs.hi[:, 0] >= lo[0] - g)
            & (pcs.lo[:, 1] <= hi[1] + g) & (pcs.hi[:, 1] >= lo[1] - g)
            & (pcs.lo[:, 2] <= hi[2] + g) & (pcs.hi[:, 2] >= lo[2] - g))
    near[k] = False
    others = np.flatnonzero(near)
    if not len(others):
        return False
    rng = np.random.default_rng(0)
    own = corners[pcs.triangles(k)]
    flat = own.reshape(-1, 3)
    low = np.unique(flat[flat[:, 2] <= lo[2] + FLOOR_TOLERANCE], axis=0)
    low = low[_pick(len(low), SAMPLES, rng)]
    normal = np.cross(own[:, 1] - own[:, 0], own[:, 2] - own[:, 0])
    length = np.linalg.norm(normal, axis=1)
    good = length > 1e-12
    unit = np.zeros_like(normal)
    unit[good] = normal[good] / length[good, None]
    centre = own.mean(axis=1)
    down = np.flatnonzero(good & (unit[:, 2] < -0.5))
    down = centre[down[_pick(len(down), SAMPLES, rng)]]
    inner_i = np.flatnonzero(good)
    inner_i = inner_i[_pick(len(inner_i), SAMPLES, rng)]
    inner = centre[inner_i] - 0.05 * unit[inner_i]
    ray = np.concatenate([low, down])
    points = np.concatenate([ray, inner])
    n_ray = len(ray)

    sizes = pcs.starts[others + 1] - pcs.starts[others]
    idx = np.concatenate([pcs.triangles(j) for j in others])
    owner = np.repeat(np.arange(len(others)), sizes)
    pair_p, pair_t = _column_pairs(points, tri_lo[idx], tri_hi[idx])
    if not len(pair_p):
        return False
    strict, loose, z = _crossings(points[pair_p, 0], points[pair_p, 1],
                                  corners[idx[pair_t]])
    pz = points[pair_p, 2]
    close = (pair_p < n_ray) & loose & (z >= pz - g) & (z <= pz + g)
    if close.any():
        return True
    above = strict & (z > pz)
    keys = pair_p[above] * len(others) + owner[pair_t[above]]
    counts = np.bincount(keys, minlength=len(points) * len(others))
    inside = (counts.reshape(len(points), len(others)) % 2 == 1).any(axis=1)
    if inside[:n_ray].any():
        return True
    return bool(len(inner)) and float(inside[n_ray:].mean()) > 0.02


#: More pieces than this: downward faces are not checked for another piece
#: under them (every one counts as an overhang).
MAX_SUPPORT_PIECES = 2000
#: A downward face this large (square mm) or more must be supported over
#: most of it, not only at its centre.
WHOLE_FACE_AREA = 1.0


def _points_on_another(points: np.ndarray, owner: np.ndarray, grids: "_Grids"
                       ) -> np.ndarray:
    """Which ``points`` (each on piece ``owner[i]``) have another piece's
    surface within :data:`SUPPORT_GAP` above or below them, or lie inside
    another piece (an odd number of its surfaces above). Each piece is
    asked only about the points its box (grown by the gap) holds, through
    its triangles filed in XY (:meth:`_Grids.columns`) and
    :func:`_crossings`, as :func:`floating_pieces` casts its rays."""
    g = SUPPORT_GAP
    pcs, corners = grids.pcs, grids.corners
    ok = np.zeros(len(points), dtype=bool)
    for j in range(pcs.count):
        sel = np.flatnonzero((owner != j)
                             & np.all((points >= pcs.lo[j] - g)
                                      & (points <= pcs.hi[j] + g), axis=1))
        if not len(sel):
            continue
        grid = grids.columns(j)
        low, high = grid.heights(points[sel], grids.tlo, grids.thi)
        z = points[sel, 2]
        sel = sel[(z >= low - g) & (z <= high + g)]   # nothing of j near: no ray
        if not len(sel):
            continue
        p = points[sel]
        pair_p, pair_t = grid.pairs(p, grids.tlo, grids.thi)
        if not len(pair_p):
            continue
        strict, loose, z = _crossings(p[pair_p, 0], p[pair_p, 1], corners[pair_t])
        pz = p[pair_p, 2]
        hit = np.zeros(len(p), dtype=bool)
        hit[pair_p[loose & (z >= pz - g) & (z <= pz + g)]] = True
        hit |= np.bincount(pair_p[strict & (z > pz)], minlength=len(p)) % 2 == 1
        ok[sel[hit]] = True
    return ok


def supported_faces(faces: np.ndarray, *, corners: np.ndarray, pcs: Pieces,
                    grids: Optional["_Grids"] = None) -> np.ndarray:
    """Which of the triangles ``faces`` rest on, or lie inside, another piece.

    The overhang test's other half (the resting / sunk rules, applied to
    faces): a downward face of one piece with another piece's surface
    within :data:`SUPPORT_GAP` above or below it, or inside another piece,
    prints on that piece and is not an overhang (raised text on a tag,
    resting or sunk). A face is supported when its centre is and, for a
    face of :data:`WHOLE_FACE_AREA` or more, at least two of the three
    points half way from the centre to its corners are, so a large face
    hanging over the other piece's edge stays an overhang. The half-way
    points are tested only for large faces whose centre passed. A single
    piece costs nothing; ``grids`` (made when None) is
    :func:`print_in_place`'s, so the triangle boxes are worked out once.
    Returns a mask over ``faces``.
    """
    faces = np.asarray(faces, dtype=np.int64)
    supported = np.zeros(len(faces), dtype=bool)
    if pcs.count < 2 or pcs.count > MAX_SUPPORT_PIECES or not len(faces):
        return supported
    if grids is None:
        grids = _Grids(pcs, corners)
    tri = corners[faces]
    centre = tri.mean(axis=1)
    owner = pcs.labels[faces]
    supported = _points_on_another(centre, owner, grids)
    doubled = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                             axis=1)
    large = np.flatnonzero(supported & (doubled >= 2 * WHOLE_FACE_AREA))
    if len(large):
        half = ((tri[large] + centre[large, None]) / 2).reshape(-1, 3)
        ok = _points_on_another(half, np.repeat(owner[large], 3), grids)
        supported[large[ok.reshape(-1, 3).sum(axis=1) < 2]] = False
    return supported


def floating_pieces(mesh: Mesh, *, corners: Optional[np.ndarray] = None,
                    pcs: Optional[Pieces] = None
                    ) -> Tuple[List[FloatingPiece], List[str]]:
    """Pieces that start above the bed with nothing under them.

    A piece whose lowest point is more than :data:`SUPPORT_GAP` above the
    mesh's floor floats unless it rests on another piece (within the same
    gap), is sunk into one or runs into one: raised text on a tag and a
    part on a stand are fine, and so is a piece starting inside the first
    layer. Nothing is moved. Returns ``(floating, notes)``, the floating
    pieces lowest first; ``notes`` says when only the
    :data:`MAX_FLOAT_CHECKS` largest raised pieces were checked.
    """
    if corners is None:
        corners = mesh.vertices[mesh.triangles]
    if pcs is None:
        pcs = pieces(mesh, corners)
    if pcs.count < 2:
        return [], []
    floor = float(pcs.lo[:, 2].min())
    raised = np.flatnonzero(pcs.lo[:, 2] > floor + SUPPORT_GAP)
    notes: List[str] = []
    if not len(raised):
        return [], notes
    if len(raised) > MAX_FLOAT_CHECKS:
        boxes = np.prod(pcs.hi[raised] - pcs.lo[raised], axis=1)
        notes.append(Note("floating_capped", {"checked": MAX_FLOAT_CHECKS,
                                              "total": int(len(raised))}))
        raised = np.sort(raised[np.argsort(-boxes, kind="stable")[:MAX_FLOAT_CHECKS]])
    tri_lo = corners[:, :, :2].min(axis=1)
    tri_hi = corners[:, :, :2].max(axis=1)
    found = []
    for k in raised:
        if _rests_on_another(int(k), pcs, corners, tri_lo, tri_hi):
            continue
        lo, hi = pcs.lo[k], pcs.hi[k]
        size = hi - lo
        found.append(FloatingPiece(
            index=int(k), width=float(size[0]), depth=float(size[1]),
            height=float(size[2]), z_from=float(lo[2] - floor),
            z_to=float(hi[2] - floor), x=float((lo[0] + hi[0]) / 2),
            y=float((lo[1] + hi[1]) / 2)))
    found.sort(key=lambda f: (f.z_from, f.index))
    return found, notes


# --- A better way up --------------------------------------------------------

#: Pieces whose boxes come this close (mm) are turned together (a
#: print-in-place chain, text on a tag): only a free group can be turned.
