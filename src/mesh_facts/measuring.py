# SPDX-License-Identifier: GPL-3.0-or-later
"""measure(): every fact about one mesh."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from .checks import flattest_overhang, largest_flat_side, lever_ratio
from .facts import Note, DEFAULT_DENSITY, DEGENERATE_AREA, FLOOR_TOLERANCE, MIN_FLAT_CONTACT, MeshFacts, _STEEP, _bands, _edge_counts
from .grids import _Grids
from .hidden import hidden_pieces
from .inplace import first_layer, print_in_place
from .mesh import Mesh
from .orient import ways_up
from .pieces import MAX_SUPPORT_PIECES, floating_pieces, pieces, supported_faces
from .readers import load_mesh

PathLike = Union[str, Path]
logger = logging.getLogger(__name__)


def measure(source: Union[Mesh, PathLike], *, name: Optional[str] = None,
            density: Optional[float] = None) -> MeshFacts:
    """The facts of a mesh, or of an STL / 3MF file.

    ``density`` (g/cm3) is the filament's, for :attr:`MeshFacts.grams`:
    :func:`filament_density` of the stack, else :data:`DEFAULT_DENSITY`.
    """
    path = None
    if isinstance(source, Mesh):
        mesh = source
    else:
        path = Path(source)
        mesh = load_mesh(path)
    if len(mesh.triangles) == 0:
        raise ValueError(f"{name or path or 'the mesh'} has no triangles")
    lo, hi = mesh.bounds
    size = hi - lo
    floor = float(lo[2])

    corners = mesh.vertices[mesh.triangles]            # M x 3 x 3
    v0, v1, v2 = corners[:, 0], corners[:, 1], corners[:, 2]
    cross = np.cross(v1 - v0, v2 - v0)
    doubled = np.linalg.norm(cross, axis=1)
    area = doubled / 2
    degenerate = area < DEGENERATE_AREA
    nz = np.zeros(len(area))
    np.divide(cross[:, 2], doubled, out=nz, where=~degenerate)
    signed = float(np.einsum("ij,ij->", v0, np.cross(v1, v2))) / 6.0

    counts = _edge_counts(mesh.triangles, len(mesh.vertices))
    open_edges = int((counts == 1).sum())
    nonmanifold = int((counts > 2).sum())

    z = corners[:, :, 2]
    z_lo, z_hi = z.min(axis=1), z.max(axis=1)
    on_floor = z_hi <= floor + FLOOR_TOLERANCE
    contact_area = float(area[on_floor & (nz < -0.99)].sum())
    if contact_area >= MIN_FLAT_CONTACT:
        contact = "flat"
    else:
        low = mesh.vertices[mesh.vertices[:, 2] <= floor + FLOOR_TOLERANCE]
        spread = np.ptp(low[:, :2], axis=0).max() if len(low) else 0.0
        contact = "point" if spread <= 1.0 else "edge"

    steep = nz < -_STEEP
    over = steep & ~on_floor & ~degenerate

    pcs = pieces(mesh, corners)
    grids = _Grids(pcs, corners) if pcs.count > 1 else None
    floating, float_notes = floating_pieces(mesh, corners=corners, pcs=pcs)
    better, way_notes = ways_up(mesh, corners=corners, pcs=pcs)
    pip, pip_notes = print_in_place(mesh, corners=corners, pcs=pcs, floating=floating,
                                    grids=grids)
    layer = first_layer(mesh, corners=corners, pcs=pcs)
    hidden, hidden_notes = (hidden_pieces(mesh, corners=corners, pcs=pcs, grids=grids)
                            if grids is not None else ([], []))

    # A downward face resting on, or sunk into, another piece prints on it:
    # not an overhang (raised text on a tag).
    over_notes: List[Note] = []
    if pcs.count > MAX_SUPPORT_PIECES:
        over_notes.append(Note("overhang_too_many_pieces", {"count": int(pcs.count)}))
    elif grids is not None:
        faces = np.flatnonzero(over)
        over[faces[supported_faces(faces, corners=corners, pcs=pcs,
                                   grids=grids)]] = False
    flattest = flattest_overhang(corners, over)
    flat = largest_flat_side(mesh, corners=corners)
    # The lever rule, unless the first layer already says the foot is small.
    lever = (lever_ratio(float(size[2]), contact_area)
             if contact == "flat" and not (layer is not None and layer.kind) else None)
    gap = max(0.5, 0.02 * float(size[2]))
    bands = _bands(z_lo[over] - floor, z_hi[over] - floor, area[over], gap)

    return MeshFacts(
        name=name or (path.stem if path else "model"),
        width=float(size[0]), depth=float(size[1]), height=float(size[2]),
        triangles=int(len(mesh.triangles)),
        parts=pcs.count,
        volume=abs(signed),
        watertight=open_edges == 0 and nonmanifold == 0,
        open_edges=open_edges, nonmanifold_edges=nonmanifold,
        degenerate_faces=int(degenerate.sum()),
        inside_out=signed < 0,
        surface_area=float(area.sum()),
        contact_area=contact_area, contact=contact,
        overhang_area=float(area[over].sum()), overhang_bands=bands,
        density=float(density) if density else DEFAULT_DENSITY,
        source=path, floating=floating, ways_up=better,
        piece_notes=float_notes + way_notes + pip_notes + hidden_notes + over_notes,
        print_in_place=pip, first_layer=layer, hidden=hidden,
        outline=mesh.outline().tolist(),
        overhang_flattest=flattest, largest_flat=flat, lever=lever,
        floor_z=floor, centre=((lo + hi) / 2).tolist())
