# SPDX-License-Identifier: GPL-3.0-or-later
"""Facts after AccessSlice's pre-flight checks (github.com/Accessible3D-Edis/AccessSlice,
GPL-3; ideas and thresholds credited there, the code is ours, in numpy):
the largest flat side, the flattest overhang, a tall part on a small foot
(the lever rule), the outline's area and the gap between two outlines,
and printing one object at a time under a printer's head clearances.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from .mesh import Mesh, convex_hull

#: Normals are grouped by direction rounded to this many decimals
#: (AccessSlice's quantisation), the group's area-weighted direction kept.
NORMAL_DECIMALS = 2

#: A flat side worth naming: at least this many square mm and this share of
#: the surface, and this many times the area already on the bed.
FLAT_MIN_AREA = 100.0
FLAT_MIN_SHARE = 0.05
FLAT_OVER_CONTACT = 2.0

#: The lever rule (AccessSlice): a part taller than this many times the width
#: of its foot (the square root of its bed contact) sways as the head
#: passes; a 10 by 10 mm foot carries 80 mm.
LEVER_RATIO = 8.0
#: Not said for parts this short (mm).
LEVER_MIN_HEIGHT = 10.0


# --------------------------------------------------------------------------
# The largest flat side
# --------------------------------------------------------------------------

@dataclass
class FlatSide:
    """The model's largest flat side: its area (square mm), its outward
    direction, its extent across (mm), and whether it is on the bed."""

    area: float
    normal: Tuple[float, float, float]
    width: float
    depth: float
    on_bed: bool = False


def _unit_normals(corners: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    doubled = np.linalg.norm(cross, axis=1)
    keep = doubled > 1e-12
    unit = np.zeros_like(cross)
    unit[keep] = cross[keep] / doubled[keep, None]
    return unit, np.where(keep, doubled / 2, 0.0)


def largest_flat_side(mesh: Mesh, *, corners: Optional[np.ndarray] = None
                      ) -> Optional[FlatSide]:
    """The largest flat side: triangle areas added up per (rounded) normal
    direction, the biggest group winning. Its extent is measured across the
    group's own triangles. None for a mesh without area."""
    corners = mesh.vertices[mesh.triangles] if corners is None else corners
    unit, area = _unit_normals(corners)
    keep = area > 0
    if not keep.any():
        return None
    keys = np.round(unit[keep], NORMAL_DECIMALS)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.reshape(-1)
    totals = np.bincount(group, weights=area[keep])
    best = int(np.argmax(totals))
    members = np.flatnonzero(keep)[group == best]
    direction = (unit[members] * area[members, None]).sum(axis=0)
    length = float(np.linalg.norm(direction))
    if length < 1e-12:
        return None
    normal = direction / length
    from .orient import _plane_axes
    u, v = _plane_axes(normal)
    pts = corners[members].reshape(-1, 3)
    width = float(np.ptp(pts @ u))
    depth = float(np.ptp(pts @ v))
    floor = float(mesh.vertices[:, 2].min())
    on_bed = bool(normal[2] < -0.9999 and corners[members][:, :, 2].max() <= floor + 0.05)
    snapped = tuple(0.0 if abs(c) < 1e-3 else float(c) for c in normal)
    return FlatSide(area=float(totals[best]), normal=snapped, width=width, depth=depth,
                    on_bed=on_bed)


def flat_side_worth_saying(flat: Optional[FlatSide], surface_area: float,
                           contact_area: float) -> bool:
    """A flat side away from the bed, large and clearly larger than what
    already rests there."""
    return (flat is not None and not flat.on_bed
            and flat.area >= FLAT_MIN_AREA
            and flat.area >= FLAT_MIN_SHARE * surface_area
            and flat.area >= FLAT_OVER_CONTACT * contact_area)


# --------------------------------------------------------------------------
# Overhangs at any angle
# --------------------------------------------------------------------------

@dataclass
class OverhangReport:
    """Downward faces flatter than ``angle`` degrees from horizontal (a
    slicer's support threshold), off the bed: their area, the flattest
    one's slope, and the heights they start at. ``contact`` is the
    downward area resting on the bed. Square mm, degrees, mm."""

    angle: float
    area: float
    total: float
    flattest: Optional[float]
    lowest: Optional[float]
    highest: Optional[float]
    contact: float


def overhang_report(mesh: Mesh, angle: float = 45.0, *, contact_mm: float = 0.5,
                    corners: Optional[np.ndarray] = None) -> OverhangReport:
    """What hangs in the air with supports at ``angle`` (0 a flat
    underside, 90 a wall): AccessSlice's report, for any threshold. Heights
    are above the model's own floor."""
    corners = mesh.vertices[mesh.triangles] if corners is None else corners
    unit, area = _unit_normals(corners)
    floor = float(mesh.vertices[:, 2].min())
    down = -unit[:, 2]
    top = corners[:, :, 2].max(axis=1)
    at_bed = top <= floor + contact_mm
    contact = (area > 0) & (down > 0.7) & at_bed
    limit = math.cos(math.radians(angle))
    over = (area > 0) & (down > limit) & ~at_bed
    if not over.any():
        return OverhangReport(angle, 0.0, float(area.sum()), None, None, None,
                              float(area[contact].sum()))
    slopes = np.degrees(np.arccos(np.clip(down[over], -1.0, 1.0)))
    bottoms = corners[over][:, :, 2].min(axis=1) - floor
    return OverhangReport(angle, float(area[over].sum()), float(area.sum()),
                          float(slopes.min()), float(bottoms.min()), float(bottoms.max()),
                          float(area[contact].sum()))


def flattest_overhang(corners: np.ndarray, over: np.ndarray) -> Optional[float]:
    """The flattest of the faces ``over`` marks, degrees from horizontal."""
    if not over.any():
        return None
    unit, _ = _unit_normals(corners[over])
    return float(np.degrees(np.arccos(np.clip(-unit[:, 2], -1.0, 1.0))).min())


# --------------------------------------------------------------------------
# The lever rule
# --------------------------------------------------------------------------

def lever_ratio(height: float, contact_area: float) -> Optional[float]:
    """How many times taller the part is than its foot is wide (the square
    root of its bed contact), when that breaks the lever rule; else None."""
    if contact_area <= 0 or height <= LEVER_MIN_HEIGHT:
        return None
    ratio = height / math.sqrt(contact_area)
    return float(ratio) if ratio > LEVER_RATIO else None


# --------------------------------------------------------------------------
# Outlines from above
# --------------------------------------------------------------------------

Outline = Union[Mesh, np.ndarray, Sequence[Sequence[float]]]


def _hull(thing: Outline) -> np.ndarray:
    if isinstance(thing, Mesh):
        return convex_hull(thing.vertices[:, :2])
    return convex_hull(np.asarray(thing, dtype=float)[:, :2])


def outline_area(thing: Outline) -> float:
    """The area (square mm) of the convex outline seen from above."""
    hull = _hull(thing)
    if len(hull) < 3:
        return 0.0
    x, y = hull[:, 0], hull[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _inside(points: np.ndarray, hull: np.ndarray) -> np.ndarray:
    """Which ``points`` lie inside (or on) a counter-clockwise hull."""
    if len(hull) < 3:
        return np.zeros(len(points), dtype=bool)
    a, b = hull, np.roll(hull, -1, axis=0)
    d = b - a
    rel = points[:, None, :] - a[None, :, :]
    turn = d[None, :, 0] * rel[:, :, 1] - d[None, :, 1] * rel[:, :, 0]
    return (turn >= -1e-9).all(axis=1)


def _point_segments(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances from every point to every segment a->b (P x S)."""
    d = b - a
    length2 = np.maximum((d * d).sum(axis=1), 1e-18)
    rel = points[:, None, :] - a[None, :, :]
    t = np.clip((rel * d[None]).sum(axis=2) / length2[None], 0.0, 1.0)
    nearest = a[None] + t[:, :, None] * d[None]
    return np.linalg.norm(points[:, None, :] - nearest, axis=2)


def outline_gap(a: Outline, b: Outline) -> float:
    """The shortest distance (mm) between two convex outlines seen from
    above, in the coordinates given (a placed mesh, or XY points); 0 when
    they touch or overlap. The slicers measure their head clearance this
    way, between outlines, never between boxes."""
    ha, hb = _hull(a), _hull(b)
    if len(ha) == 0 or len(hb) == 0:
        raise ValueError("an outline needs at least one point")
    if _inside(ha, hb).any() or _inside(hb, ha).any():
        return 0.0
    ea = (ha, np.roll(ha, -1, axis=0)) if len(ha) > 1 else (ha, ha)
    eb = (hb, np.roll(hb, -1, axis=0)) if len(hb) > 1 else (hb, hb)
    if len(ha) > 1 and len(hb) > 1 and _edges_cross(ea, eb):
        return 0.0
    return float(min(_point_segments(ha, *eb).min(), _point_segments(hb, *ea).min()))


def _edges_cross(ea, eb) -> bool:
    p1, p2 = ea[0][:, None], ea[1][:, None]
    p3, p4 = eb[0][None], eb[1][None]

    def orient(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                       - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    o1, o2 = orient(p1, p2, p3), orient(p1, p2, p4)
    o3, o4 = orient(p3, p4, p1), orient(p3, p4, p2)
    return bool(((o1 != o2) & (o3 != o4) & (o1 != 0) & (o2 != 0)
                 & (o3 != 0) & (o4 != 0)).any())


# --------------------------------------------------------------------------
# One object at a time
# --------------------------------------------------------------------------

@dataclass
class Clash:
    """Printing one object at a time, the printhead would hit a finished
    object. ``kind``: ``lid`` (too tall for any one-at-a-time print),
    ``rod`` (two tall objects in one front-to-back band), ``rod_last``
    (a tall object hit unless printed last, ``others`` in its band), or
    ``radius`` (two outlines closer than the clearance radius)."""

    kind: str
    names: List[str]
    #: The objects' heights (mm), as ``names``.
    heights: List[float] = field(default_factory=list)
    #: The printer's limit this breaks (mm).
    limit: float = 0.0
    #: ``radius``: the gap between the outlines (mm).
    gap: float = 0.0
    #: ``rod_last``: the shorter objects in its band.
    others: List[str] = field(default_factory=list)


def one_at_a_time(items: Sequence[Tuple[str, Mesh]], printer) -> List[Clash]:
    """What would go wrong printing ``items`` (name and mesh, placed on
    the bed) one at a time on ``printer``: its ``lid_clearance``,
    ``rod_clearance`` (with ``rod_distance``, the band's widening front to
    back) and ``clearance_radius``. A rule whose number the printer lacks
    is not checked."""
    objs = []
    for name, mesh in items:
        lo, hi = mesh.bounds
        objs.append((name, float(hi[2]), float(lo[1]), float(hi[1]), mesh))
    found: List[Clash] = []
    lid = getattr(printer, "lid_clearance", None)
    rod = getattr(printer, "rod_clearance", None)
    dist = float(getattr(printer, "rod_distance", None) or 0.0)
    radius = getattr(printer, "clearance_radius", None)
    if lid is not None:
        for name, height, *_ in objs:
            if height > lid + 1e-6:
                found.append(Clash("lid", [name], [height], float(lid)))
    if rod is not None:
        seen = set()
        for i, (name, height, y0, y1, _) in enumerate(objs):
            if height <= rod + 1e-6:
                continue
            band = [j for j, o in enumerate(objs)
                    if j != i and o[2] <= y1 + dist and o[3] >= y0 - dist]
            for j in band:
                other = objs[j]
                if other[1] > rod + 1e-6 and frozenset((i, j)) not in seen:
                    seen.add(frozenset((i, j)))
                    found.append(Clash("rod", [name, other[0]], [height, other[1]],
                                       float(rod)))
            short = [objs[j][0] for j in band if objs[j][1] <= rod + 1e-6]
            if short:
                found.append(Clash("rod_last", [name], [height], float(rod),
                                   others=short))
    if radius is not None:
        for i, a in enumerate(objs):
            for b in objs[i + 1:]:
                gap = outline_gap(a[4], b[4])
                if gap < radius - 1e-6:
                    found.append(Clash("radius", [a[0], b[0]], [a[1], b[1]],
                                       float(radius), gap=gap))
    return found
