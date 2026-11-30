# SPDX-License-Identifier: GPL-3.0-or-later
"""A piece hidden inside another: a second colour's part, which one
filament merges away."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

from .facts import Note
from .grids import CLEARANCE_MAX, _Grids, _surface_samples
from .mesh import Mesh
from .pieces import Pieces, pieces

PathLike = Union[str, Path]
logger = logging.getLogger(__name__)


HIDDEN_BOX_MARGIN = 0.1
#: ... and at least this share of points just inside its surface (by
#: :data:`HIDDEN_INSET` mm) lie inside the other piece.
HIDDEN_SHARE = 0.9
HIDDEN_INSET = 0.05
HIDDEN_SAMPLES = 200
#: It must also show at the other's surface: this share of points on its
#: own surface at least lie outside the other or within
#: :data:`HIDDEN_AT_SURFACE` mm of its surface (the face of the pumpkin on
#: its top and bottom). A piece buried whole changes nothing in one colour.
HIDDEN_SURFACE_SHARE = 0.02
HIDDEN_AT_SURFACE = 0.05
#: Slivers are not parts: a piece thinner than a line, or smaller than
#: this (cubic mm), is never said (zero-thickness scraps in map exports).
HIDDEN_MIN_THICKNESS = 0.4
HIDDEN_MIN_VOLUME = 1.0
#: More candidate pieces than this, and only the largest are checked.
MAX_HIDDEN_CHECKS = 200


@dataclass
class HiddenPiece:
    """A piece wholly inside another one (the face of a two-colour
    pumpkin inside its body): one filament merges it away."""

    #: The piece's number in :func:`pieces` order, and the one around it.
    index: int
    inside: int
    width: float
    depth: float
    height: float
    outer_width: float
    outer_depth: float
    outer_height: float

    @property
    def size(self) -> Tuple[float, float, float]:
        return (self.width, self.depth, self.height)

    @property
    def outer_size(self) -> Tuple[float, float, float]:
        return (self.outer_width, self.outer_depth, self.outer_height)


def hidden_pieces(mesh: Mesh, *, corners: Optional[np.ndarray] = None,
                  pcs: Optional[Pieces] = None, grids: Optional[_Grids] = None
                  ) -> Tuple[List[HiddenPiece], List[str]]:
    """Pieces lying wholly inside another piece.

    A file made for two colours often holds the second colour's part (a
    face, a logo) inside the body it shows through; a multi-colour slicer
    cuts it out of the body, one filament merges the two and the part does
    not show. A piece counts when it is no sliver (:data:`HIDDEN_MIN_THICKNESS`,
    :data:`HIDDEN_MIN_VOLUME`), its box lies within a larger piece's box
    (:data:`HIDDEN_BOX_MARGIN`) and :data:`HIDDEN_SHARE` of
    :data:`HIDDEN_SAMPLES` points :data:`HIDDEN_INSET` mm inside its
    surface are inside that piece (Z-ray parity; a shell wound inside out
    is turned by the sign of its volume), and it reaches that piece's surface
    (:data:`HIDDEN_SURFACE_SHARE` of points on its own surface outside or
    within :data:`HIDDEN_AT_SURFACE` mm of it): a part buried whole looks
    the same either way. Raised text sunk into a tag
    stands mostly above it, a print-in-place hub is apart from its ring:
    neither counts. Returns ``(hidden, notes)``.
    """
    if corners is None:
        corners = mesh.vertices[mesh.triangles]
    if pcs is None:
        pcs = pieces(mesh, corners)
    if pcs.count < 2:
        return [], []
    m = HIDDEN_BOX_MARGIN
    volume = np.abs(pcs.volume)
    within = np.all((pcs.lo[:, None, :] >= pcs.lo[None, :, :] - m)
                    & (pcs.hi[:, None, :] <= pcs.hi[None, :, :] + m), axis=2)
    within &= volume[:, None] < volume[None, :]
    solid = ((pcs.hi - pcs.lo).min(axis=1) >= HIDDEN_MIN_THICKNESS)         & (volume >= HIDDEN_MIN_VOLUME)
    within &= solid[:, None]
    candidates = np.flatnonzero(within.any(axis=1))
    notes: List[str] = []
    if not len(candidates):
        return [], notes
    if len(candidates) > MAX_HIDDEN_CHECKS:
        notes.append(Note("hidden_capped", {"checked": MAX_HIDDEN_CHECKS,
                                            "total": int(len(candidates))}))
        candidates = np.sort(candidates[np.argsort(-volume[candidates],
                                                   kind="stable")[:MAX_HIDDEN_CHECKS]])
    if grids is None:
        grids = _Grids(pcs, corners)
    rng = np.random.default_rng(0)
    found = []
    for k in candidates.tolist():
        points, normals, _ = _surface_samples(corners[pcs.triangles(k)],
                                              HIDDEN_SAMPLES, rng)
        if not len(points):
            continue
        outward = 1.0 if pcs.volume[k] >= 0 else -1.0
        inset = points - outward * HIDDEN_INSET * normals
        outers = np.flatnonzero(within[k])
        for j in outers[np.argsort(volume[outers], kind="stable")].tolist():
            if grids.rays(inset, j, 2)[2].mean() < HIDDEN_SHARE:
                continue
            region = (pcs.lo[k] - CLEARANCE_MAX, pcs.hi[k] + CLEARANCE_MAX)
            shows = ~grids.rays(points, j, 2)[2]                 | (grids.distances(points, j, region) <= HIDDEN_AT_SURFACE)
            if shows.mean() >= HIDDEN_SURFACE_SHARE:
                size, outer = pcs.hi[k] - pcs.lo[k], pcs.hi[j] - pcs.lo[j]
                found.append(HiddenPiece(
                    index=int(k), inside=int(j), width=float(size[0]),
                    depth=float(size[1]), height=float(size[2]),
                    outer_width=float(outer[0]), outer_depth=float(outer[1]),
                    outer_height=float(outer[2])))
                break
    return found, notes
