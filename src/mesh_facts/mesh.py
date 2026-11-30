# SPDX-License-Identifier: GPL-3.0-or-later
"""An indexed triangle mesh, merging meshes, the outline on the bed."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
logger = logging.getLogger(__name__)


#: An outline with more corners than this (a round part's hull) is
#: replaced by the polygon of this many sides round it: at most 0.3 % of
#: its radius bigger, never smaller.
MAX_OUTLINE_POINTS = 48

#: The sides of the polygon a part is grown with (round it, so a grown
#: outline is never smaller than the true one).
GROW_SIDES = 8

#: Lengths are rounded to this (mm), so the same outline measured from a
#: mesh and read back from the facts cache places the same way.
ROUND = 1e-4

_EPS = 1e-6


@dataclass
class Mesh:
    """An indexed triangle mesh: ``vertices`` (N x 3 float), ``triangles`` (M x 3 int)."""

    vertices: np.ndarray
    triangles: np.ndarray

    @property
    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(min_xyz, max_xyz)``."""
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    @property
    def size(self) -> np.ndarray:
        lo, hi = self.bounds
        return hi - lo

    def centre_offset(self) -> np.ndarray:
        """What :meth:`centred` takes away: the XY box's centre and the floor."""
        lo, hi = self.bounds
        return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])

    def centred(self) -> "Mesh":
        """This mesh moved so its XY bounding box is centred on 0 and its floor is z = 0."""
        return self.moved(-self.centre_offset())

    def moved(self, by: np.ndarray) -> "Mesh":
        return Mesh(self.vertices + np.asarray(by, dtype=np.float64), self.triangles)

    def outline(self) -> np.ndarray:
        """The mesh's outline on the bed, relative to its XY box's centre:
        the convex hull of its shadow (:func:`outline_of`), what
        :func:`arrange` places. Worked out once per mesh."""
        cached = self.__dict__.get("_outline")
        if cached is None:
            lo, hi = self.bounds
            centre = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2])
            cached = outline_of(self.vertices[:, :2] - centre)
            self.__dict__["_outline"] = cached
        return cached


def _index(corners: np.ndarray) -> Mesh:
    """Weld an (M x 3 x 3) triangle soup into an indexed mesh."""
    if len(corners) == 0:
        raise ValueError("the STL has no triangles")
    flat = corners.reshape(-1, 3).astype(np.float64)
    vertices, inverse = np.unique(flat, axis=0, return_inverse=True)
    triangles = inverse.reshape(-1, 3).astype(np.int64)
    # Welding can collapse a sliver triangle onto an edge; those carry no area.
    keep = ((triangles[:, 0] != triangles[:, 1])
            & (triangles[:, 1] != triangles[:, 2])
            & (triangles[:, 0] != triangles[:, 2]))
    return Mesh(vertices, triangles[keep])


def convex_hull(points: np.ndarray) -> np.ndarray:
    """The convex hull of 2D ``points``, counter-clockwise, no repeated or
    collinear corners (Andrew's monotone chain)."""
    pts = np.unique(np.round(np.asarray(points, dtype=float)[:, :2], 9), axis=0)
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)
    upper: List[np.ndarray] = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _round(poly: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(poly, dtype=float) / ROUND) * ROUND


def _circumscribed(poly: np.ndarray, sides: int) -> np.ndarray:
    """The polygon of ``sides`` edges, each touching ``poly`` (convex), at
    evenly spaced directions: it contains ``poly``."""
    angles = np.arange(sides) * (2 * math.pi / sides)
    normals = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    h = (poly @ normals.T).max(axis=0)                 # support in each direction
    out = []
    for k in range(sides):
        a, b = normals[k], normals[(k + 1) % sides]
        m = np.array([a, b])
        out.append(np.linalg.solve(m, [h[k], h[(k + 1) % sides]]))
    return convex_hull(np.array(out))


def outline_of(xy: np.ndarray) -> np.ndarray:
    """A part's outline from its points' XY (any number): the convex hull,
    or, past :data:`MAX_OUTLINE_POINTS` corners, the polygon round it;
    rounded to :data:`ROUND`. Already an outline in, the same outline out."""
    hull = convex_hull(xy)
    if len(hull) > MAX_OUTLINE_POINTS:
        hull = _circumscribed(hull, MAX_OUTLINE_POINTS)
    return convex_hull(_round(hull))


def merge_meshes(meshes: Sequence[Mesh]) -> Mesh:
    """Several meshes as one, each its own shell, positions unchanged."""
    vertices, triangles, offset = [], [], 0
    for mesh in meshes:
        vertices.append(mesh.vertices)
        triangles.append(mesh.triangles + offset)
        offset += len(mesh.vertices)
    return Mesh(np.concatenate(vertices), np.concatenate(triangles))


def box_mesh(size: Sequence[float]) -> Mesh:
    """A cuboid of ``size``: a model's footprint when only its size is known."""
    w, d, h = (max(float(s), 1e-3) for s in size)
    vertices = np.array([[x, y, z] for z in (0, h) for y in (0, d) for x in (0, w)])
    triangles = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6],
                          [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7],
                          [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    return Mesh(vertices, triangles)
