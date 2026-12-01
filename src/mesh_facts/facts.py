# SPDX-License-Identifier: GPL-3.0-or-later
"""What a mesh measures: the result record, its constants and the
basic counts (parts, edges, overhang bands)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checks import FlatSide
    from .hidden import HiddenPiece
    from .inplace import FirstLayer, PrintInPlace
    from .mesh import Mesh
    from .orient import WayUp
    from .pieces import FloatingPiece

PathLike = Union[str, Path]
logger = logging.getLogger(__name__)


#: g/cm3 when the stack names no ``filament_density`` (PLA).
DEFAULT_DENSITY = 1.24
#: Vertices this close to the lowest point (mm) are on the bed.
FLOOR_TOLERANCE = 0.05
#: A downward face steeper than this below horizontal is an overhang.
OVERHANG_ANGLE = 45.0
#: How far past OVERHANG_ANGLE's sine a face must lean to count as steeper.
#: sin(45 degrees) is 0.7071067811865475 and a 45 degree face's normal
#: sqrt(0.5) = 0.7071067811865476, one rounding step apart, so every exact 45
#: degree face (a chamfer, a cube on its edge) counted as overhang until
#: 2026-10-15.
_STEEP = math.sin(math.radians(OVERHANG_ANGLE)) + 1e-9
#: Less flat contact than this (square mm) is "points or edges only".
MIN_FLAT_CONTACT = 1.0
#: Triangles with less area than this (square mm) are empty faces.
DEGENERATE_AREA = 1e-9
#: At most this many height ranges are named for overhangs.
MAX_BANDS = 3


@dataclass
class Note:
    """A check that was limited, as a code and its numbers, so the words
    live in one place (:func:`mesh_facts.words.note_sentence`).

    Codes: ``floating_capped`` (checked, total), ``way_up_capped`` (checked,
    total), ``hidden_capped`` (checked, total), ``in_place_too_many_parts``
    (count), ``in_place_too_many_pairs`` (count),
    ``overhang_too_many_pieces`` (count).
    """

    code: str
    numbers: Dict[str, int] = field(default_factory=dict)


@dataclass
class MeshFacts:
    """What :func:`measure` finds. Lengths in mm, areas in square mm,
    volume in cubic mm, grams an upper bound (solid)."""

    name: str
    width: float
    depth: float
    height: float
    triangles: int
    parts: int
    volume: float
    #: Every edge shared by exactly two triangles.
    watertight: bool
    #: Edges used by one triangle only (holes), and by three or more.
    open_edges: int = 0
    nonmanifold_edges: int = 0
    #: Triangles with (next to) no area.
    degenerate_faces: int = 0
    #: True when the outward normals point inwards (negative signed volume).
    inside_out: bool = False
    surface_area: float = 0.0
    #: Area of flat, downward faces lying on the bed.
    contact_area: float = 0.0
    #: ``flat`` (a base), ``point`` (one spot) or ``edge`` (edges or
    #: scattered points, no flat area).
    contact: str = "flat"
    #: Downward faces steeper than :data:`OVERHANG_ANGLE`, off the bed.
    overhang_area: float = 0.0
    #: ``[(from_mm, to_mm), ...]`` above the bed, at most :data:`MAX_BANDS`.
    overhang_bands: List[Tuple[float, float]] = field(default_factory=list)
    density: float = DEFAULT_DENSITY
    #: Where the mesh came from, when :func:`measure` read a file.
    source: Optional[Path] = None
    #: Pieces that start above the bed with nothing under them.
    floating: List["FloatingPiece"] = field(default_factory=list)
    #: A clearly better way to stand a piece, or the model.
    ways_up: List["WayUp"] = field(default_factory=list)
    #: Where those checks were limited (a huge model): :class:`Note` records,
    #: said by :func:`mesh_facts.words.note_sentence`.
    piece_notes: List["Note"] = field(default_factory=list)
    #: Moving parts printed in place, when certain.
    print_in_place: Optional["PrintInPlace"] = None
    #: What the first layer prints.
    first_layer: Optional["FirstLayer"] = None
    #: Pieces inside another piece: another colour's part (2026-10-05).
    hidden: List["HiddenPiece"] = field(default_factory=list)
    #: The size these facts describe, in percent of the file's (100 = as
    #: the file is; :func:`scaled`). Cached facts are always the file's.
    scale: float = 100.0
    #: The outline on the bed, ``[[x, y], ...]`` relative to the XY box's
    #: centre (:meth:`Mesh.outline`, the convex hull of its
    #: shadow): what the packer places, turned (2026-11-05).
    outline: List[List[float]] = field(default_factory=list)
    #: The flattest overhang, degrees from horizontal (0: faces straight
    #: down); None without overhangs (after AccessSlice, 2026-12-01).
    overhang_flattest: Optional[float] = None
    #: The largest flat side (:class:`mesh_facts.checks.FlatSide`).
    largest_flat: Optional["FlatSide"] = None
    #: How many times taller than its foot is wide, when it breaks the
    #: lever rule (:func:`mesh_facts.checks.lever_ratio`); else None.
    lever: Optional[float] = None
    #: The lowest point's height in the file (0: on the bed), and the
    #: centre of its box, as the file places it (mm).
    floor_z: float = 0.0
    centre: List[float] = field(default_factory=list)

    @property
    def size(self) -> Tuple[float, float, float]:
        return (self.width, self.depth, self.height)

    @property
    def grams(self) -> float:
        """Solid weight: volume x density. The slice (infill, walls) is lighter."""
        return self.volume / 1000.0 * self.density

    @property
    def overhang_share(self) -> float:
        """Overhang area as a share (0..1) of the whole surface."""
        return self.overhang_area / self.surface_area if self.surface_area else 0.0


# --------------------------------------------------------------------------
# Measuring
# --------------------------------------------------------------------------


def _roots(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Union-find over ``n`` nodes joined by the pairs ``(a[i], b[i])``.

    Vectorised: every round hooks each pair's larger root under its smaller
    one (``np.minimum.at``), then compresses paths until each node points
    at its root; pairs inside one component drop out. Each node's root is
    the smallest node of its component.
    """
    parent = np.arange(n, dtype=np.int64)
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    while len(a):
        pa, pb = parent[a], parent[b]
        differ = pa != pb
        a, b, pa, pb = a[differ], b[differ], pa[differ], pb[differ]
        if not len(a):
            break
        np.minimum.at(parent, np.maximum(pa, pb), np.minimum(pa, pb))
        while True:
            grand = parent[parent]
            if np.array_equal(grand, parent):
                break
            parent = grand
    return parent


def count_parts(mesh: Mesh) -> int:
    """Separate pieces: connected components over shared vertices.

    A vertex no triangle uses is not a part.
    """
    tris = mesh.triangles
    if len(tris) == 0:
        return 0
    parent = _roots(len(mesh.vertices), np.concatenate([tris[:, 0], tris[:, 1]]),
                    np.concatenate([tris[:, 1], tris[:, 2]]))
    used = np.zeros(len(parent), dtype=bool)
    used[tris.ravel()] = True
    return int((used & (parent == np.arange(len(parent)))).sum())


def _edge_counts(tris: np.ndarray, n_vertices: int) -> np.ndarray:
    """How many triangles use each distinct undirected edge."""
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    edges.sort(axis=1)
    keys = edges[:, 0] * np.int64(n_vertices) + edges[:, 1]
    keys.sort()
    starts = np.flatnonzero(np.concatenate([[True], keys[1:] != keys[:-1], [True]]))
    return np.diff(starts)


def _bands(lo: np.ndarray, hi: np.ndarray, area: np.ndarray,
           gap: float) -> List[Tuple[float, float]]:
    """Overhang faces' height ranges merged into at most :data:`MAX_BANDS`.

    Ranges closer than ``gap`` join; a group under 1 % of the overhang area
    is left out (a lone sliver should not name a height); the rest are cut
    at their widest gaps.
    """
    if not len(lo):
        return []
    order = np.argsort(lo, kind="stable")
    lo, hi, area = lo[order], hi[order], area[order]
    reach = np.maximum.accumulate(hi)
    starts = np.ones(len(lo), dtype=bool)
    starts[1:] = lo[1:] > reach[:-1] + gap
    group = np.cumsum(starts) - 1
    g_lo = lo[starts]
    g_hi = np.maximum.reduceat(hi, np.flatnonzero(starts))
    g_area = np.bincount(group, weights=area)
    keep = g_area >= 0.01 * g_area.sum()
    if not keep.any():
        keep = g_area == g_area.max()
    g_lo, g_hi = g_lo[keep], g_hi[keep]
    if len(g_lo) > MAX_BANDS:
        gaps = g_lo[1:] - g_hi[:-1]
        cuts = np.sort(np.argsort(gaps)[::-1][:MAX_BANDS - 1])
        firsts = np.concatenate([[0], cuts + 1])
        lasts = np.concatenate([cuts, [len(g_lo) - 1]])
        g_lo = g_lo[firsts]
        g_hi = np.array([g_hi[f:l + 1].max() for f, l in zip(firsts, lasts)])
    return [(float(a), float(b)) for a, b in zip(g_lo, g_hi)]


# --------------------------------------------------------------------------
# Pieces: the shells of a mesh, what floats, and a better way up
# --------------------------------------------------------------------------
