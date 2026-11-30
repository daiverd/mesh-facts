# SPDX-License-Identifier: GPL-3.0-or-later
"""Print-in-place (pieces that interlock with a gap) and what the
first layer prints, said only when certain."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from .facts import Note, _roots
from .grids import CLEARANCE_MAX, CLEARANCE_MIN, _Grids, _surface_samples
from .mesh import Mesh
from .pieces import Pieces, pieces

PathLike = Union[str, Path]
logger = logging.getLogger(__name__)


#: Surface points sampled on each side of a pair, where their boxes meet.
PIP_SAMPLES = 400
#: At least this much surface (square mm, on both sides) within the
#: clearance, and this many sampled points, for a pair to count.
MIN_CLEARANCE_AREA = 5.0
MIN_CLEARANCE_POINTS = 8
#: More than this share of one piece's sampled surface inside the other:
#: they run into each other (one part, not two that move). Real joints
#: have none (the dragon, the bracelet, the spinners: 0 of 400 points).
INTERSECT_SHARE = 0.005
#: Surfaces closer than :data:`CLEARANCE_MIN` over more than this many
#: square mm, or this share of the close area, touch: no clearance.
MAX_TOUCH_AREA = 1.0
MAX_TOUCH_SHARE = 0.05
#: Entangled: the pieces' boxes overlap by at least this share of the
#: smaller box on every axis, and at least this share of one piece's close
#: points has the other piece on both sides along some axis.
BOX_OVERLAP = 0.2
SANDWICH_SHARE = 0.5
#: The interlocked groups must hold this share of the model's volume.
PIP_VOLUME_SHARE = 0.75
#: Caps: more pieces, or close pairs, than this and moving parts are not
#: looked for.
MAX_PIP_PIECES = 300
MAX_PIP_PAIRS = 400

#: The top of the thickest first layer (mm): layer 1 prints at most the
#: cross-section this far above the floor.
FIRST_LAYER_TOP = 0.3
#: The middle of a 0.2 mm first layer, where PrusaSlicer slices it.
FIRST_LAYER_MIDDLE = 0.1
#: "Almost nothing to stick to": under this many square mm (a 4 by 4 mm
#: patch) **and** under this share of the model's footprint, in one island.
TINY_CONTACT_AREA = 15.0
TINY_CONTACT_SHARE = 0.05
#: "A small patch under a tall model": under this share of the footprint,
#: the model at least this many times as tall as the patch is across (a
#: round patch of the same area), and at least this tall (mm).
PATCH_SHARE = 0.10
PATCH_HEIGHT = 4.0
PATCH_MIN_HEIGHT = 10.0
#: The brim suggested for a small patch (mm).
PATCH_BRIM = 5
#: Narrower than one extrusion line (mm): nothing can be printed there.
LINE_WIDTH = 0.4


@dataclass
class PrintInPlace:
    """Separate pieces that interlock with a small clearance: moving parts
    printed in place (a captive hub, chain links, articulated segments)."""

    #: Piece numbers (:func:`pieces` order), one list per group that moves
    #: together.
    groups: List[List[int]]
    #: Moving parts per group (pieces that run into each other are one part).
    parts: List[int]
    #: The smallest clearance of each joint (mm): lowest and highest.
    gap_min: float
    gap_max: float
    joints: int = 0


@dataclass
class FirstLayer:
    """What the first layer prints: the cross-section :data:`FIRST_LAYER_TOP`
    above the floor. ``kind``, only when certain (:func:`first_layer`):
    ``edge`` or ``point`` (nothing to stick to), ``patch`` (a small base
    under a tall model), else empty."""

    area: float
    #: Its narrow and long extents (mm), along its own main axes.
    width: float
    length: float
    #: Share (0..1) of the model's XY footprint (its bounding box).
    share: float
    islands: int
    #: The cross-section at :data:`FIRST_LAYER_MIDDLE`, and its narrow extent.
    middle_area: float = 0.0
    middle_width: float = 0.0
    kind: str = ""
    #: The model's height (mm), for the patch sentence.
    height: float = 0.0

    @property
    def nothing_in_middle(self) -> bool:
        """No line fits in the middle of a 0.2 mm first layer: PrusaSlicer
        refuses an object with nothing in its first layer."""
        return self.middle_area <= 0 or self.middle_width < LINE_WIDTH


def _pair_side(i: int, j: int, grids: _Grids, region: Tuple[np.ndarray, np.ndarray],
               rng, sandwich: bool = True) -> Optional[dict]:
    """Piece ``i``'s surface against piece ``j``, inside ``region``: the
    share of the sampled points inside ``j``, the area within the
    clearance, the share of those close points with ``j`` on both sides
    along an axis, and the smallest clearance (the 5th percentile, so one
    stray vertex does not set it)."""
    pcs, corners = grids.pcs, grids.corners
    lo, hi = region
    idx = pcs.triangles(i)
    own = idx[np.all((grids.thi[idx] >= lo) & (grids.tlo[idx] <= hi), axis=1)]
    if not len(own):
        return None
    points, normals, area = _surface_samples(corners[own], PIP_SAMPLES, rng)
    if not len(points):
        return None
    if pcs.volume[i] < 0:                       # wound inside out (a mirrored part)
        normals = -normals
    d = grids.distances(points, j, region)
    close = (d >= CLEARANCE_MIN) & (d <= CLEARANCE_MAX)
    inside = np.zeros(len(points), dtype=bool)
    if np.isfinite(d).any():
        _, _, inside = grids.rays(points - 0.05 * normals, j, 2)
    share = float(inside.mean())
    sandwiched = np.zeros(int(close.sum()), dtype=bool)
    if sandwich and close.any() and share <= INTERSECT_SHARE:
        todo = np.flatnonzero(close)
        for axis in (2, 0, 1):              # Z first: its grid is made already
            left = np.flatnonzero(~sandwiched)
            if not len(left) or sandwiched.mean() >= SANDWICH_SHARE:
                break
            beyond, before, _ = grids.rays(points[todo[left]], j, axis)
            sandwiched[left] = beyond & before
    return {"inside": share,
            "close_area": area * float(close.mean()),
            "close_points": int(close.sum()),
            "touch_area": area * float((d < CLEARANCE_MIN).mean()),
            "sandwiched": float(sandwiched.mean()) if len(sandwiched) else 0.0,
            "gap": float(np.percentile(d[close], 5)) if close.any() else None}


def print_in_place(mesh: Mesh, *, corners: Optional[np.ndarray] = None,
                   pcs: Optional[Pieces] = None, floating: Sequence = (),
                   grids: Optional[_Grids] = None
                   ) -> Tuple[Optional[PrintInPlace], List[str]]:
    """Moving parts printed in place, found only when certain.

    Pieces that run into each other (more than :data:`INTERSECT_SHARE` of
    one's sampled surface inside the other) are one part. Two parts
    *interlock* when their surfaces come within :data:`CLEARANCE_MIN` to
    :data:`CLEARANCE_MAX` mm of each other over at least
    :data:`MIN_CLEARANCE_AREA` square mm on both sides (not one vertex),
    touch over less than half that, and are entangled: their boxes overlap
    by :data:`BOX_OVERLAP` of the smaller on every axis, and
    :data:`SANDWICH_SHARE` of one's close points have the other on both
    sides along X, Y or Z (a hub inside a ring, a link through a link).
    Print-in-place when interlocked groups of two or more parts hold
    :data:`PIP_VOLUME_SHARE` of the volume and no piece floats. Returns
    ``(found or None, notes)``; notes say when the check was skipped
    (:data:`MAX_PIP_PIECES`, :data:`MAX_PIP_PAIRS`). ``grids``: the pieces'
    triangle grids, shared with :func:`supported_faces` (made when None).
    """
    if corners is None:
        corners = mesh.vertices[mesh.triangles]
    if pcs is None:
        pcs = pieces(mesh, corners)
    if pcs.count < 2 or len(floating):
        return None, []
    if pcs.count > MAX_PIP_PIECES:
        return None, [Note("in_place_too_many_parts", {"count": int(pcs.count)})]
    g = CLEARANCE_MAX
    lo, hi = pcs.lo - g / 2, pcs.hi + g / 2
    meet = np.all((lo[:, None, :] <= hi[None, :, :]) & (hi[:, None, :] >= lo[None, :, :]),
                  axis=2)
    a, b = np.nonzero(np.triu(meet, 1))
    if not len(a):
        return None, []
    if len(a) > MAX_PIP_PAIRS:
        return None, [Note("in_place_too_many_pairs", {"count": int(len(a))})]
    rng = np.random.default_rng(0)
    if grids is None:
        grids = _Grids(pcs, corners)
    fused, joints = [], []
    for i, j in zip(a.tolist(), b.tolist()):
        region = (np.maximum(pcs.lo[i], pcs.lo[j]) - g,
                  np.minimum(pcs.hi[i], pcs.hi[j]) + g)
        one = _pair_side(i, j, grids, region, rng)
        if one is None:
            continue
        two = _pair_side(j, i, grids, region, rng,
                         sandwich=one["sandwiched"] < SANDWICH_SHARE)
        if two is None:
            continue
        if max(one["inside"], two["inside"]) > INTERSECT_SHARE:
            fused.append((i, j))
            continue
        close = min(one["close_area"], two["close_area"])
        if close < MIN_CLEARANCE_AREA \
                or max(one["close_points"], two["close_points"]) < MIN_CLEARANCE_POINTS:
            continue
        if max(one["touch_area"], two["touch_area"]) > \
                max(MAX_TOUCH_AREA, MAX_TOUCH_SHARE * close):
            continue                            # they touch: no clearance
        overlap = np.minimum(pcs.hi[i], pcs.hi[j]) - np.maximum(pcs.lo[i], pcs.lo[j])
        smaller = np.minimum(pcs.hi[i] - pcs.lo[i], pcs.hi[j] - pcs.lo[j])
        if np.any(overlap < BOX_OVERLAP * np.maximum(smaller, 1e-9)):
            continue
        if max(one["sandwiched"], two["sandwiched"]) < SANDWICH_SHARE:
            continue
        joints.append((i, j, min(one["gap"], two["gap"])))
    if not joints:
        return None, []
    part = _roots(pcs.count, np.array([f[0] for f in fused], dtype=np.int64),
                  np.array([f[1] for f in fused], dtype=np.int64))
    ja = part[np.array([j[0] for j in joints])]
    jb = part[np.array([j[1] for j in joints])]
    keep = ja != jb
    if not keep.any():
        return None, []
    group = _roots(pcs.count, ja[keep], jb[keep])[part]
    joined = set(ja[keep].tolist()) | set(jb[keep].tolist())
    groups: dict = {}
    for k in range(pcs.count):
        if int(part[k]) in joined:
            groups.setdefault(int(group[k]), []).append(k)
    volume = np.abs(pcs.volume)
    held = sum(float(volume[members].sum()) for members in groups.values())
    if held < PIP_VOLUME_SHARE * float(volume.sum()):
        return None, []
    found = sorted(groups.values(), key=lambda members: members[0])
    gaps = [joint[2] for joint, ok in zip(joints, keep) if ok]
    return PrintInPlace(groups=found,
                        parts=[len({int(part[k]) for k in members}) for members in found],
                        gap_min=float(min(gaps)), gap_max=float(max(gaps)),
                        joints=int(keep.sum())), []


def _section(corners: np.ndarray, z: float, sign: np.ndarray
             ) -> Tuple[float, np.ndarray]:
    """The cross-section at height ``z``: its area (each outline oriented by
    its triangle's outward normal, ``sign`` -1 for a piece wound inside
    out) and its outline segments (``S x 2 x 2``)."""
    zc = corners[:, :, 2]
    crossing = (zc.min(axis=1) < z) & (zc.max(axis=1) > z)
    t, s = corners[crossing], sign[crossing]
    if not len(t):
        return 0.0, np.zeros((0, 2, 2))
    above = t[:, :, 2] > z
    seg = np.zeros((len(t), 2, 2))
    filled = np.zeros(len(t), dtype=np.int64)
    for k in range(3):
        p, q = t[:, k], t[:, (k + 1) % 3]
        cut = above[:, k] != above[:, (k + 1) % 3]
        f = (z - p[:, 2]) / np.where(cut, q[:, 2] - p[:, 2], 1.0)
        point = p[:, :2] + f[:, None] * (q[:, :2] - p[:, :2])
        rows = np.flatnonzero(cut)
        seg[rows, np.minimum(filled[rows], 1)] = point[rows]
        filled[rows] += 1
    ok = filled == 2
    seg, t, s = seg[ok], t[ok], s[ok]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, :2] * s[:, None]
    d = seg[:, 1] - seg[:, 0]
    backwards = d[:, 1] * normal[:, 0] - d[:, 0] * normal[:, 1] < 0
    seg[backwards] = seg[backwards][:, ::-1]
    area = 0.5 * float(np.sum(seg[:, 0, 0] * seg[:, 1, 1] - seg[:, 1, 0] * seg[:, 0, 1]))
    return area, seg


def _extent(points: np.ndarray) -> Tuple[float, float]:
    """Narrow and long extents of an outline's points (mm): the smallest
    rectangle lined up with its main axes or with one of its edges (the
    points come in segment pairs; the 256 longest edges are tried)."""
    if len(points) < 2:
        return 0.0, 0.0
    centred = points - points.mean(axis=0)
    _, axes = np.linalg.eigh(centred.T @ centred)
    edges = (points[1::2] - points[0::2]) if len(points) % 2 == 0 else np.zeros((0, 2))
    length = np.linalg.norm(edges, axis=1)
    keep = np.argsort(-length)[:256]
    keep = keep[length[keep] > 1e-9]
    dirs = np.concatenate([axes.T, edges[keep] / length[keep, None]])
    along = centred @ dirs.T                              # points x directions
    across = centred @ np.stack([-dirs[:, 1], dirs[:, 0]], axis=1).T
    a, b = np.ptp(along, axis=0), np.ptp(across, axis=0)
    best = int(np.argmin(a * b + 1e-12 * (a + b)))
    return float(min(a[best], b[best])), float(max(a[best], b[best]))


def _islands(seg: np.ndarray, cell: float = 0.5) -> int:
    """Separate outlines in a cross-section: segments whose ends fall in
    the same or neighbouring grid cells (``cell`` mm) join."""
    if not len(seg):
        return 0
    ends = np.floor(seg.reshape(-1, 2) / cell).astype(np.int64)
    cells, which = np.unique(ends, axis=0, return_inverse=True)
    which = which.ravel()
    a, b = [which[0::2]], [which[1::2]]         # a segment joins its two ends
    span = int(cells[:, 1].max() - cells[:, 1].min()) + 3
    key = (cells[:, 0] - cells[:, 0].min() + 1) * span + (cells[:, 1] - cells[:, 1].min() + 1)
    for dx, dy in ((1, -1), (1, 0), (1, 1), (0, 1)):
        nkey = key + dx * span + dy
        at = np.searchsorted(key, nkey)
        at = np.minimum(at, len(key) - 1)
        hit = key[at] == nkey
        a.append(np.flatnonzero(hit))
        b.append(at[hit])
    roots = _roots(len(cells), np.concatenate(a), np.concatenate(b))
    return int(len(np.unique(roots)))


def first_layer(mesh: Mesh, *, corners: Optional[np.ndarray] = None,
                pcs: Optional[Pieces] = None) -> FirstLayer:
    """What layer 1 prints: the cross-section :data:`FIRST_LAYER_TOP`
    above the floor, its extents and islands, against the XY footprint.

    ``kind`` is said only when certain. ``edge`` (the long side at least
    twice the narrow one) or ``point``, nothing to stick to: under
    :data:`TINY_CONTACT_AREA` square mm, under :data:`TINY_CONTACT_SHARE` of
    the footprint, one island (several small feet far apart are left to the
    next rule), on a model taller than two first layers. Else ``patch``, a
    small but real base under a tall model: under :data:`PATCH_SHARE` of
    the footprint and the model at least :data:`PATCH_HEIGHT` times as tall
    as a round patch of that area is wide (and :data:`PATCH_MIN_HEIGHT` mm
    tall), which is how a figure on two small feet tips or comes off.
    """
    if corners is None:
        corners = mesh.vertices[mesh.triangles]
    if pcs is None:
        pcs = pieces(mesh, corners)
    sign = np.where(pcs.volume < 0, -1.0, 1.0)[pcs.labels]
    lo, hi = mesh.bounds
    floor = float(lo[2])
    footprint = float((hi[0] - lo[0]) * (hi[1] - lo[1]))
    area, seg = _section(corners, floor + FIRST_LAYER_TOP, sign)
    area = abs(area)
    width, length = _extent(seg.reshape(-1, 2))
    islands = _islands(seg)
    middle, mseg = _section(corners, floor + FIRST_LAYER_MIDDLE, sign)
    mwidth, _ = _extent(mseg.reshape(-1, 2))
    share = area / footprint if footprint > 0 else 1.0
    height = float(hi[2] - lo[2])
    across = 2 * math.sqrt(area / math.pi)      # a round patch of that area
    kind = ""
    if area < TINY_CONTACT_AREA and share < TINY_CONTACT_SHARE and islands == 1 \
            and height > 2 * FIRST_LAYER_TOP:
        kind = "edge" if length >= 2 * max(width, 1e-9) else "point"
    elif area > 0 and share < PATCH_SHARE and height >= PATCH_HEIGHT * across \
            and height >= PATCH_MIN_HEIGHT:
        kind = "patch"
    return FirstLayer(area=area, width=width, length=length, share=share,
                      islands=islands, middle_area=abs(middle), middle_width=mwidth,
                      kind=kind, height=height)


# --- A piece hidden inside another ------------------------------------------

#: A piece hides inside another when its box lies within the other's box
#: grown by this much (mm; the pumpkin's face pokes out 0.01 mm) ...
