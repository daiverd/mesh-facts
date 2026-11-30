# SPDX-License-Identifier: GPL-3.0-or-later
"""A better way up: each piece or group scored standing on each side
and on its large flat faces (ideas after Tweaker-3)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

from .facts import Note, DEGENERATE_AREA, FLOOR_TOLERANCE, MIN_FLAT_CONTACT, _STEEP, _roots
from .mesh import Mesh
from .pieces import Pieces, _pick, pieces

PathLike = Union[str, Path]
logger = logging.getLogger(__name__)


GROUP_MARGIN = 0.5
#: More pieces than this: no way up is suggested for them one by one.
MAX_GROUPING_PIECES = 2000
#: At most this many groups (the largest boxes) get a way up checked.
MAX_WAY_UP_GROUPS = 50
#: A face cluster needs this share of the surface to be tried as the base.
FACE_SHARE = 0.02
#: At most this many face clusters are tried besides the six axis faces.
MAX_FACE_CANDIDATES = 6
#: Less overhang gain than this (square mm) is not worth a suggestion.
MIN_OVERHANG_GAIN = 20.0
#: A group with more triangles than this is scored on an even sample of
#: them (areas scaled back up), which keeps a 2-million-triangle model fast.
WAY_UP_TRIANGLES = 300_000

#: The six axis-aligned ways to stand, as the file's direction that faces
#: the bed.
AXIS_WAYS = (
    ((0.0, 0.0, -1.0), "as it is"),
    ((0.0, 0.0, 1.0), "upside down"),
    ((0.0, -1.0, 0.0), "on its front"),
    ((0.0, 1.0, 0.0), "on its back"),
    ((-1.0, 0.0, 0.0), "on its left side"),
    ((1.0, 0.0, 0.0), "on its right side"),
)


@dataclass
class WayUp:
    """A better way to stand a piece (or a group, or the whole model).

    ``down`` is the direction, in the file's coordinates, that would face
    the bed; ``words`` says it ("upside down", "on its front", "tilted 35
    degrees towards its back"). Nothing is turned: a suggestion only.
    """

    #: Piece numbers (:func:`pieces` order) turned together.
    pieces: List[int]
    #: True when that is the whole model.
    whole: bool
    width: float
    depth: float
    height: float
    words: str
    down: Tuple[float, float, float]
    #: The flat face that would sit on the bed (mm), and its area.
    face_width: float
    face_depth: float
    contact_area: float
    overhang_area: float
    overhang_share: float
    #: The same, as it is.
    was_contact: str
    was_contact_area: float
    was_overhang_area: float
    was_overhang_share: float

    @property
    def size(self) -> Tuple[float, float, float]:
        return (self.width, self.depth, self.height)


def _plane_axes(down: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Two axes across a face whose outward normal is ``down``: the file's
    own axes for an axis face (x then y, x then z, y then z)."""
    a = np.abs(down)
    if a[2] > 0.999:
        return np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    if a[1] > 0.999:
        return np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    if a[0] > 0.999:
        return np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    u = np.cross([0.0, 0.0, 1.0], down)
    u /= np.linalg.norm(u)
    return u, np.cross(down, u)


def _way_words(down: np.ndarray) -> str:
    for axis, words in AXIS_WAYS:
        if float(np.dot(down, axis)) > 0.9995:
            return words
    angle = math.degrees(math.acos(max(-1.0, min(1.0, -float(down[2])))))
    dx, dy = float(down[0]), float(down[1])
    if abs(dy) >= abs(dx):
        side = "front" if dy < 0 else "back"
    else:
        side = "left side" if dx < 0 else "right side"
    return f"tilted {angle:.0f} degrees towards its {side}"


def _score_way(down, tri_corners, unit, area, usable, floor_s):
    """Contact area, overhang area and the contact face's extent with
    ``down`` facing the bed (``floor_s``: the farthest point that way)."""
    s = tri_corners @ down                      # T x 3: distance towards the bed
    on_floor = s.min(axis=1) >= floor_s - FLOOR_TOLERANCE
    facing = unit @ down
    base = on_floor & (facing > 0.99)
    contact = float(area[base].sum())
    steep = facing > _STEEP
    overhang = float(area[steep & ~on_floor & usable].sum())
    face = (0.0, 0.0)
    if contact > 0:
        face = _face_extent(down, tri_corners[base])
    return contact, overhang, face


def _face_extent(down: np.ndarray, tris: np.ndarray) -> Tuple[float, float]:
    """The size of a flat face: along the file's axes for an axis face,
    else the smallest rectangle lined up with one of its edges."""
    u, v = _plane_axes(down)
    pts = tris.reshape(-1, 3)
    xy = np.stack([pts @ u, pts @ v], axis=1)
    if np.abs(down).max() > 0.999:
        return float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1]))
    corners = xy.reshape(-1, 3, 2)
    edges = (corners[:, [1, 2, 0]] - corners).reshape(-1, 2)
    edges = edges[np.linalg.norm(edges, axis=1) > 1e-9][:256]
    best = (float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])))
    for e in edges:
        a = e / np.linalg.norm(e)
        size = (float(np.ptp(xy @ a)), float(np.ptp(xy @ np.array([-a[1], a[0]]))))
        if size[0] * size[1] < best[0] * best[1] - 1e-9:
            best = size
    return best


def _face_candidates(unit: np.ndarray, area: np.ndarray, total: float) -> List[np.ndarray]:
    """Normals of the largest flat face clusters (bins about 3 degrees
    wide) that are not one of the axis faces."""
    q = np.rint(unit * 20).astype(np.int64) + 20            # 0..40 per axis
    key = (q[:, 0] * 41 + q[:, 1]) * 41 + q[:, 2]
    weight = np.bincount(key, weights=area, minlength=41 ** 3)
    best = np.argsort(-weight)[:4 * MAX_FACE_CANDIDATES]
    seen: List[np.ndarray] = [np.array(a) for a, _ in AXIS_WAYS]
    picked: List[np.ndarray] = []
    for b in best:
        if weight[b] < FACE_SHARE * total or len(picked) >= MAX_FACE_CANDIDATES:
            break
        members = key == b
        n = (area[members, None] * unit[members]).sum(axis=0)
        length = np.linalg.norm(n)
        if length < 1e-12:
            continue
        n = n / length
        if any(float(np.dot(n, o)) > math.cos(math.radians(3)) for o in seen + picked):
            continue
        picked.append(n)
    return picked


def way_up(tri_corners: np.ndarray, *, all_corners: Optional[np.ndarray] = None
           ) -> Optional[dict]:
    """A clearly better way to stand these triangles on the bed, or None.

    Tries the six axis faces and the normals of the largest flat face
    clusters as the face that goes down, scoring each by flat area on the
    bed, overhang area (downward faces steeper than :data:`OVERHANG_ANGLE`,
    off the bed) and height. Suggested only when clearly better than as it
    is: overhang at least halved and down by :data:`MIN_OVERHANG_GAIN`
    square mm and 5 % of the surface, keeping a flat base at least half as
    big; or a point or edge contact becoming a flat face of 10 square mm
    or more without adding overhang. ``all_corners`` (when ``tri_corners``
    is a sample) sets the floor and height from every triangle. Ideas
    after Tweaker-3 (3DMake's ``orient``); none of its code.
    """
    if len(tri_corners) == 0:
        return None
    every = tri_corners if all_corners is None else all_corners
    scale = len(every) / len(tri_corners)
    v0, v1, v2 = tri_corners[:, 0], tri_corners[:, 1], tri_corners[:, 2]
    cross = np.cross(v1 - v0, v2 - v0)
    doubled = np.linalg.norm(cross, axis=1)
    area = doubled / 2 * scale
    usable = doubled / 2 >= DEGENERATE_AREA
    unit = np.zeros_like(cross)
    unit[usable] = cross[usable] / doubled[usable, None]
    total = float(area.sum())
    if total <= 0:
        return None

    flat_points = every.reshape(-1, 3)

    def stand(down):
        proj = flat_points @ down
        floor_s = float(proj.max())
        c, o, face = _score_way(down, tri_corners, unit, area, usable, floor_s)
        return c, o, floor_s - float(proj.min()), face

    asis = np.array([0.0, 0.0, -1.0])
    c0, o0, _, _ = stand(asis)
    if c0 >= MIN_FLAT_CONTACT:
        kind0 = "flat"
    else:
        low = flat_points[flat_points[:, 2] <= flat_points[:, 2].min() + FLOOR_TOLERANCE]
        kind0 = "point" if np.ptp(low[:, :2], axis=0).max() <= 1.0 else "edge"
    candidates = [np.array(a) for a, _ in AXIS_WAYS[1:]]
    candidates += _face_candidates(unit, area, total)

    best = None
    for down in candidates:
        c, o, h, face = stand(down)
        flat = c >= MIN_FLAT_CONTACT
        score = o - 0.3 * c + (0.0 if flat else total) + 1e-3 * h
        if best is None or score < best[0] - 1e-9:
            best = (score, down, c, o, face)
    _, down, c, o, face = best
    flat_now = c0 >= MIN_FLAT_CONTACT
    flat_then = c >= MIN_FLAT_CONTACT
    less_overhang = (flat_then and o <= 0.5 * o0
                     and o0 - o >= max(MIN_OVERHANG_GAIN, 0.05 * total)
                     and c >= 0.5 * c0)
    becomes_flat = (not flat_now and flat_then and c >= 10 * MIN_FLAT_CONTACT
                    and o <= o0 + 0.02 * total)
    if not (less_overhang or becomes_flat):
        return None
    return {"down": tuple(round(float(x), 6) for x in down),
            "words": _way_words(down),
            "face_width": face[0], "face_depth": face[1],
            "contact_area": c, "overhang_area": o, "overhang_share": o / total,
            "was_contact": kind0, "was_contact_area": c0,
            "was_overhang_area": o0, "was_overhang_share": o0 / total}


def _groups(pcs: Pieces) -> List[List[int]]:
    """Pieces whose boxes come within :data:`GROUP_MARGIN` of each other,
    grouped: they are turned together."""
    if pcs.count == 1:
        return [[0]]
    m = GROUP_MARGIN / 2
    lo, hi = pcs.lo - m, pcs.hi + m
    overlap = np.all((lo[:, None, :] <= hi[None, :, :])
                     & (hi[:, None, :] >= lo[None, :, :]), axis=2)
    a, b = np.nonzero(np.triu(overlap, 1))
    roots = _roots(pcs.count, a, b)
    groups: dict = {}
    for k, r in enumerate(roots):
        groups.setdefault(int(r), []).append(k)
    return list(groups.values())


def ways_up(mesh: Mesh, *, corners: Optional[np.ndarray] = None,
            pcs: Optional[Pieces] = None) -> Tuple[List[WayUp], List[str]]:
    """A better way up (:func:`way_up`) for each free piece, or group of
    pieces whose boxes touch (turned together), which is the whole model
    when it is one piece or one group.

    Returns ``(suggestions, notes)``; notes say when the check was limited:
    more than :data:`MAX_GROUPING_PIECES` pieces (none checked), more than
    :data:`MAX_WAY_UP_GROUPS` groups (the largest checked).
    """
    if corners is None:
        corners = mesh.vertices[mesh.triangles]
    if pcs is None:
        pcs = pieces(mesh, corners)
    notes: List[str] = []
    if pcs.count == 0:
        return [], notes
    if pcs.count > MAX_GROUPING_PIECES:
        return [], [f"No better way up was looked for: {pcs.count} separate "
                    "parts are too many to check one by one."]
    groups = _groups(pcs)
    if len(groups) > MAX_WAY_UP_GROUPS:
        boxes = np.array([float(np.prod(pcs.hi[g].max(axis=0) - pcs.lo[g].min(axis=0)))
                          for g in groups])
        chosen = np.argsort(-boxes, kind="stable")[:MAX_WAY_UP_GROUPS]
        notes.append(Note("way_up_capped", {"checked": MAX_WAY_UP_GROUPS,
                                            "total": len(groups)}))
        groups = [groups[i] for i in sorted(chosen)]
    whole = len(groups) == 1 and len(groups[0]) == pcs.count
    rng = np.random.default_rng(0)
    out: List[WayUp] = []
    for group in groups:
        idx = np.concatenate([pcs.triangles(k) for k in group])
        every = corners[idx]
        sample = every
        if len(idx) > WAY_UP_TRIANGLES:
            sample = every[_pick(len(idx), WAY_UP_TRIANGLES, rng)]
        found = way_up(sample, all_corners=every)
        if found is None:
            continue
        size = pcs.hi[group].max(axis=0) - pcs.lo[group].min(axis=0)
        out.append(WayUp(pieces=[int(k) for k in group], whole=whole,
                         width=float(size[0]), depth=float(size[1]),
                         height=float(size[2]), **found))
    return out, notes

