# SPDX-License-Identifier: GPL-3.0-or-later
"""Sampling surfaces and filing triangles in grids, for the ray and
distance checks shared by pieces, print-in-place and hidden pieces."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence, Tuple, Union

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pieces import Pieces

PathLike = Union[str, Path]
logger = logging.getLogger(__name__)


def _crossings(px: np.ndarray, py: np.ndarray, tris: np.ndarray):
    """Where vertical lines through ``(px, py)`` cross ``tris`` (one line
    per triangle): ``(strict, loose, z)``, crossing strictly inside the
    triangle's XY projection, crossing it or its edges, and the height."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    d = ((b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0])
         + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1]))
    ok = np.abs(d) > 1e-12
    d = np.where(ok, d, 1.0)
    w1 = ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / d
    w2 = ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / d
    w3 = 1.0 - w1 - w2
    strict = ok & (w1 > 0) & (w2 > 0) & (w3 > 0)
    eps = 1e-7
    loose = ok & (w1 >= -eps) & (w2 >= -eps) & (w3 >= -eps)
    z = w1 * a[:, 2] + w2 * b[:, 2] + w3 * c[:, 2]
    return strict, loose, z


#: XY cells for vertical rays, in median triangle widths.
COLUMN_SCALE = 2.5


#: Two parts whose surfaces come this close (mm), and no closer, over a
#: real area may be moving parts printed in place.
CLEARANCE_MIN = 0.08
CLEARANCE_MAX = 0.8


#: Coordinates reordered so a ray along X, Y or Z becomes a ray along Z.
_AXES = ((1, 2, 0), (2, 0, 1), (0, 1, 2))


def _surface_samples(tris: np.ndarray, n: int, rng
                     ) -> Tuple[np.ndarray, np.ndarray, float]:
    """``n`` points spread by area over ``tris``, their unit normals, and
    the triangles' total area."""
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    doubled = np.linalg.norm(cross, axis=1)
    total = float(doubled.sum() / 2)
    if total <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), 0.0
    pick = rng.choice(len(tris), n, p=doubled / doubled.sum())
    u, v = rng.random(n), rng.random(n)
    over = u + v > 1
    u[over], v[over] = 1 - u[over], 1 - v[over]
    t = tris[pick]
    points = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    normals = cross[pick] / np.maximum(doubled[pick], 1e-300)[:, None]
    return points, normals, total


def _point_triangle_distance(p, a, b, c) -> np.ndarray:
    """Distance from each point to its triangle, row by row."""
    ab, ac = b - a, c - a
    d1 = np.einsum("ij,ij->i", ab, p - a)
    d2 = np.einsum("ij,ij->i", ac, p - a)
    d3 = np.einsum("ij,ij->i", ab, p - b)
    d4 = np.einsum("ij,ij->i", ac, p - b)
    d5 = np.einsum("ij,ij->i", ab, p - c)
    d6 = np.einsum("ij,ij->i", ac, p - c)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    face = (va >= 0) & (vb >= 0) & (vc >= 0)
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-300, 1e-300, denom)
    q = a + ab * (vb / denom)[:, None] + ac * (vc / denom)[:, None]
    best = np.where(face, np.einsum("ij,ij->i", p - q, p - q), np.inf)
    for s0, s1 in ((a, b), (b, c), (c, a)):
        d = s1 - s0
        length = np.maximum(np.einsum("ij,ij->i", d, d), 1e-300)
        t = np.clip(np.einsum("ij,ij->i", p - s0, d) / length, 0.0, 1.0)
        e = p - s0 - d * t[:, None]
        best = np.minimum(best, np.einsum("ij,ij->i", e, e))
    return np.sqrt(best)


class _TriangleGrid:
    """One piece's triangles in a grid (over ``dims``: all three for
    distances, two for rays along the third), each filed in every cell its
    box covers. A point looks in its own cell and, when there is a reach,
    the cells next to it (the cells are at least the reach wide), so a
    query costs per point, and the filing is done once for every pair the
    piece is in. The cells grow until the filing stays small. A triangle
    can come twice for one point when there is a reach (harmless for a
    nearest distance); never for a ray."""

    def __init__(self, idx: np.ndarray, tlo: np.ndarray, thi: np.ndarray,
                 dims: Sequence[int], reach: float, scale: float = 4.0):
        self.dims = list(dims)
        self.reach = reach
        nd = len(self.dims)
        lo = tlo[idx][:, self.dims]
        hi = thi[idx][:, self.dims]
        self.k = 1 if reach > 0 else 0
        self.origin = (lo.min(axis=0) if len(idx) else np.zeros(nd)) - 2 * reach
        top = (hi.max(axis=0) if len(idx) else np.zeros(nd)) + 2 * reach
        ext = (hi - lo).max(axis=1) if len(idx) else np.ones(1)
        self.cell = max(scale * float(np.median(ext)), reach, 1e-6)
        while True:
            c_lo = np.floor((lo - self.origin) / self.cell).astype(np.int64)
            c_hi = np.floor((hi - self.origin) / self.cell).astype(np.int64)
            size = c_hi - c_lo + 1
            reps = size.prod(axis=1)
            if reps.sum() <= 3 * len(idx) + 100_000:
                break
            self.cell *= 1.5
        self.span = np.floor((top - self.origin) / self.cell).astype(np.int64) + 1
        tri = np.repeat(np.arange(len(idx)), reps)
        rank = np.arange(len(tri)) - np.repeat(np.cumsum(reps) - reps, reps)
        cells = np.zeros((len(tri), nd), dtype=np.int64)
        for a in range(nd - 1, -1, -1):
            s_a = np.repeat(size[:, a], reps)
            cells[:, a] = np.repeat(c_lo[:, a], reps) + rank % s_a
            rank = rank // s_a
        keys = self._key(cells)
        order = np.argsort(keys)
        self.keys, self.tris = keys[order], idx[tri[order]]
        self.steps = np.stack(np.meshgrid(*[np.arange(-self.k, self.k + 1)] * nd,
                                          indexing="ij"), axis=-1).reshape(-1, nd)

    def _key(self, cells: np.ndarray) -> np.ndarray:
        out = np.zeros(len(cells), dtype=np.int64)
        for a in range(len(self.dims)):
            out = out * self.span[a] + cells[:, a]
        return out

    def pairs(self, points: np.ndarray, tlo: np.ndarray, thi: np.ndarray
              ) -> Tuple[np.ndarray, np.ndarray]:
        """``(point, triangle)`` pairs whose boxes (grown by the reach) meet,
        in ``dims``; triangle indices are the mesh's."""
        p = points[:, self.dims]
        cells = np.floor((p - self.origin) / self.cell).astype(np.int64)
        near = (cells[:, None, :] + self.steps[None, :, :]).reshape(-1, len(self.dims))
        ok = np.flatnonzero(np.all((near >= 0) & (near < self.span), axis=1))
        wanted = self._key(near[ok])
        ok = ok // len(self.steps)
        first = np.searchsorted(self.keys, wanted, "left")
        counts = np.searchsorted(self.keys, wanted, "right") - first
        pair_p = np.repeat(ok, counts)
        offset = np.arange(len(pair_p)) - np.repeat(np.cumsum(counts) - counts, counts)
        pair_t = self.tris[np.repeat(first, counts) + offset]
        r = self.reach
        q = p[pair_p]
        meet = np.ones(len(pair_p), dtype=bool)
        for n, a in enumerate(self.dims):
            meet &= (q[:, n] >= tlo[pair_t, a] - r) & (q[:, n] <= thi[pair_t, a] + r)
        return pair_p[meet], pair_t[meet]

    def heights(self, points: np.ndarray, tlo: np.ndarray, thi: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray]:
        """For an XY grid: the lowest and highest Z of the triangles filed in
        each point's cell (inf and -inf for an empty cell or one off the
        grid), so a ray from a point far outside them need not be cast."""
        if not hasattr(self, "_low"):
            keys, first = np.unique(self.keys, return_index=True)
            self._cell_keys = keys
            self._low = np.minimum.reduceat(tlo[self.tris, 2], first)
            self._high = np.maximum.reduceat(thi[self.tris, 2], first)
        low = np.full(len(points), np.inf)
        high = np.full(len(points), -np.inf)
        if not len(self._cell_keys):
            return low, high
        cells = np.floor((points[:, self.dims] - self.origin) / self.cell).astype(np.int64)
        on = np.flatnonzero(np.all((cells >= 0) & (cells < self.span), axis=1))
        key = self._key(cells[on])
        at = np.minimum(np.searchsorted(self._cell_keys, key), len(self._cell_keys) - 1)
        found = self._cell_keys[at] == key
        low[on[found]] = self._low[at[found]]
        high[on[found]] = self._high[at[found]]
        return low, high

    def column(self, points: np.ndarray, axis: int, tlo: np.ndarray, thi: np.ndarray
               ) -> Tuple[np.ndarray, np.ndarray]:
        """``(point, triangle)`` pairs whose boxes the line along ``axis``
        through the point crosses (a 3D grid: every cell of the column),
        each pair once."""
        across = [a for a in range(3) if a != axis]
        cells = np.floor((points - self.origin) / self.cell).astype(np.int64)
        ok = np.flatnonzero(np.all((cells[:, across] >= 0)
                                   & (cells[:, across] < self.span[across]), axis=1))
        n = int(self.span[axis])
        near = np.repeat(cells[ok], n, axis=0)
        near[:, axis] = np.tile(np.arange(n), len(ok))
        owner = np.repeat(ok, n)
        wanted = self._key(near)
        first = np.searchsorted(self.keys, wanted, "left")
        counts = np.searchsorted(self.keys, wanted, "right") - first
        pair_p = np.repeat(owner, counts)
        offset = np.arange(len(pair_p)) - np.repeat(np.cumsum(counts) - counts, counts)
        pair_t = self.tris[np.repeat(first, counts) + offset]
        meet = np.ones(len(pair_p), dtype=bool)
        q = points[pair_p]
        for a in across:
            meet &= (q[:, a] >= tlo[pair_t, a]) & (q[:, a] <= thi[pair_t, a])
        both = np.unique(pair_p[meet] * np.int64(len(tlo)) + pair_t[meet])
        return both // len(tlo), both % len(tlo)


class _Grids:
    """:class:`_TriangleGrid` per piece and purpose, made when first asked."""

    def __init__(self, pcs: Pieces, corners: np.ndarray):
        self.pcs, self.corners = pcs, corners
        a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
        # np.minimum over the three corners: far faster than .min(axis=1)
        # over an axis of length 3.
        self.tlo = np.minimum(np.minimum(a, b), c)
        self.thi = np.maximum(np.maximum(a, b), c)
        self._made: dict = {}

    def get(self, k: int) -> _TriangleGrid:
        """Piece ``k``'s grid."""
        if k not in self._made:
            self._made[k] = _TriangleGrid(self.pcs.triangles(k), self.tlo, self.thi,
                                          (0, 1, 2), CLEARANCE_MAX)
        return self._made[k]

    def columns(self, k: int) -> _TriangleGrid:
        """Piece ``k``'s triangles filed in XY only, for vertical rays."""
        key = ("xy", k)
        if key not in self._made:
            # Columns hold every triangle at every height: smaller cells.
            self._made[key] = _TriangleGrid(self.pcs.triangles(k), self.tlo, self.thi,
                                            (0, 1), 0.0, scale=COLUMN_SCALE)
        return self._made[key]

    def distances(self, points: np.ndarray, k: int,
                  region: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Each point's distance to piece ``k`` (its triangles meeting
        ``region``), inf beyond :data:`CLEARANCE_MAX`."""
        out = np.full(len(points), np.inf)
        pair_p, pair_t = self.get(k).pairs(points, self.tlo, self.thi)
        pair_p, pair_t = self._within(pair_p, pair_t, region)
        if len(pair_p):
            t = self.corners[pair_t]
            np.minimum.at(out, pair_p, _point_triangle_distance(
                points[pair_p], t[:, 0], t[:, 1], t[:, 2]))
        return out

    def rays(self, points: np.ndarray, k: int, axis: int
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Along ``axis`` through each point: ``(piece k hit beyond, hit
        before, odd number of hits beyond)``, against the whole piece (the
        last: inside it)."""
        n = len(points)
        beyond = np.zeros(n, dtype=bool)
        before = np.zeros(n, dtype=bool)
        if not n:
            return beyond, before, np.zeros(n, dtype=bool)
        pair_p, pair_t = self.get(k).column(points, axis, self.tlo, self.thi)
        perm = list(_AXES[axis])
        p = points[:, perm]
        strict, _, z = _crossings(p[pair_p, 0], p[pair_p, 1],
                                  self.corners[pair_t][:, :, perm])
        pz = p[pair_p, 2]
        up = strict & (z > pz)
        beyond[pair_p[up]] = True
        before[pair_p[strict & (z < pz)]] = True
        return beyond, before, np.bincount(pair_p[up], minlength=n) % 2 == 1

    def _within(self, pair_p, pair_t, region):
        lo, hi = region
        keep = np.all((self.thi[pair_t] >= lo) & (self.tlo[pair_t] <= hi), axis=1)
        return pair_p[keep], pair_t[keep]
