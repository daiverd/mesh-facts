# SPDX-License-Identifier: GPL-3.0-only
"""Compare our way-up check with AccessSlice's best side down, on real
files (reading only).

``best_down`` is AccessSlice's ``best_down_direction``
(github.com/Accessible3D-Edis/AccessSlice, app/geometry.py, GPL-3.0),
ported closely to numpy, so this file is GPL-3.0-only (MESH_FACTS_LIB_PLAN
D1). It is a research tool, not part of the library.

    uv run python tools/compare_ways_up.py ~/src/3d-experiments/stl ...
"""

import collections
import math
import sys
from pathlib import Path

import numpy as np

import mesh_facts as mf
from mesh_facts.orient import _way_words

SUFFIXES = {".stl", ".3mf", ".obj"}
MAX_BYTES = 20 * 1024 * 1024
COS45 = math.cos(math.radians(45))


def best_down(mesh, candidates=14):
    """AccessSlice's choice: the direction to point down, or None to keep."""
    corners = mesh.vertices[mesh.triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(cross, axis=1)
    keep = length > 1e-12
    unit = cross[keep] / length[keep, None]
    area = length[keep] / 2
    tris = mesh.triangles[keep]
    if not len(area):
        return None
    keys = np.round(unit, 2)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.reshape(-1)
    totals = np.bincount(group, weights=area)
    sums = np.zeros((len(totals), 3))
    np.add.at(sums, group, unit * area[:, None])
    order = np.argsort(-totals)[:candidates]
    cands = [sums[g] / np.linalg.norm(sums[g]) for g in order
             if np.linalg.norm(sums[g]) > 1e-9]
    total_area = area.sum()

    def score(n):
        proj = mesh.vertices @ n
        floor = proj.max()
        nz = -(unit @ n)
        touching = proj[tris].min(axis=1) > floor - 0.4
        bottom = area[(nz < -0.999) & touching].sum()
        hang = (nz < -COS45) & ~touching
        overhang = (area[hang] * (-nz[hang] - COS45) / (1 - COS45)).sum()
        return 3.0 * bottom - overhang, bottom

    down = np.array([0.0, 0.0, -1.0])
    current, cur_bottom = score(down)
    best_n, best_s = None, current
    for n in cands:
        s, _ = score(n)
        if s > best_s:
            best_n, best_s = n, s
    if best_n is None or np.dot(best_n, down) > 0.9999:
        return None
    lo, hi = mesh.bounds
    footprint = max(hi[0] - lo[0], 1e-9) * max(hi[1] - lo[1], 1e-9)
    stable = cur_bottom >= 0.02 * footprint
    margin = max(1.0, 0.10 * total_area) if stable else 1.0
    if best_s <= current + margin:
        return None
    snapped = np.where(np.abs(best_n) < 1e-3, 0.0, best_n)
    return snapped / np.linalg.norm(snapped)


def main(roots):
    tally = collections.Counter()
    examples = collections.defaultdict(list)
    for root in roots:
        for path in sorted(Path(root).rglob("*")):
            if path.suffix.lower() not in SUFFIXES or path.stat().st_size > MAX_BYTES:
                continue
            try:
                mesh = mf.load_mesh(path)
                facts = mf.measure(mesh, name=path.stem)
            except Exception:  # noqa: BLE001
                continue
            theirs = best_down(mesh)
            whole = [w for w in facts.ways_up if w.whole]
            ours = np.asarray(whole[0].down) if whole else None
            if ours is None and theirs is None:
                kind = "both keep"
            elif ours is None:
                kind = "only AccessSlice turns"
            elif theirs is None:
                kind = "only ours turns"
            elif np.dot(ours, theirs) > 0.99:
                kind = "both turn the same way"
            else:
                kind = "both turn, differently"
            tally[kind] += 1
            if kind != "both keep" and len(examples[kind]) < 8:
                words = lambda d: "keep" if d is None else _way_words(np.asarray(d))  # noqa: E731
                examples[kind].append(f"{path.name}: ours {words(ours)}, "
                                      f"AccessSlice {words(theirs)}")
    for kind, n in tally.most_common():
        print(f"{kind}: {n}")
        for e in examples[kind]:
            print("   ", e)


if __name__ == "__main__":
    main(sys.argv[1:])
