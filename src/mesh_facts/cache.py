# SPDX-License-Identifier: GPL-3.0-or-later
"""Facts as JSON, a file cache keyed to a mesh file, and facts at
another scale."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Mapping, Optional, Tuple, Union


from .checks import FlatSide
from .facts import DEFAULT_DENSITY, MeshFacts, Note
from .hidden import HiddenPiece
from .inplace import FirstLayer, PrintInPlace
from .measuring import measure
from .orient import WayUp
from .pieces import FloatingPiece

PathLike = Union[str, Path]
logger = logging.getLogger(__name__)


#: 8: the flattest overhang, the largest flat side, the lever rule, the
#: file's floor and centre (2026-12-01).
CACHE_VERSION = 8


def scaled(facts: MeshFacts, percent: float) -> MeshFacts:
    """``facts`` of a mesh printed at ``percent`` of its size (uniformly,
    100 = as the file is): lengths x s, areas x s squared, volume (so grams)
    x s cubed, shares and counts unchanged; ``scale`` records the percent.
    A copy: the cached facts (the file's) are never changed. The first
    layer's ``kind`` is the file's (its cross-section is not cut again)."""
    percent = float(percent)
    if abs(percent - float(facts.scale)) < 1e-9:
        return facts
    s = percent / float(facts.scale)
    a = s * s

    def lengths(obj, names, areas=()):
        return replace(obj, **{n: getattr(obj, n) * s for n in names},
                       **{n: getattr(obj, n) * a for n in areas})

    out = replace(
        facts, width=facts.width * s, depth=facts.depth * s,
        height=facts.height * s, volume=facts.volume * s * a,
        surface_area=facts.surface_area * a, contact_area=facts.contact_area * a,
        overhang_area=facts.overhang_area * a,
        overhang_bands=[(lo * s, hi * s) for lo, hi in facts.overhang_bands],
        floating=[lengths(f, ("width", "depth", "height", "z_from", "z_to", "x", "y"))
                  for f in facts.floating],
        ways_up=[lengths(w, ("width", "depth", "height", "face_width", "face_depth"),
                         ("contact_area", "overhang_area", "was_contact_area",
                          "was_overhang_area")) for w in facts.ways_up],
        print_in_place=(lengths(facts.print_in_place, ("gap_min", "gap_max"))
                        if facts.print_in_place is not None else None),
        first_layer=(lengths(facts.first_layer,
                             ("width", "length", "middle_width", "height"),
                             ("area", "middle_area"))
                     if facts.first_layer is not None else None),
        hidden=[lengths(h, ("width", "depth", "height", "outer_width", "outer_depth",
                            "outer_height")) for h in facts.hidden],
        piece_notes=list(facts.piece_notes), scale=percent,
        outline=[[round(x * s, 4), round(y * s, 4)] for x, y in facts.outline],
        # The lever ratio (height over the foot's width) does not change.
        largest_flat=(lengths(facts.largest_flat, ("width", "depth"), ("area",))
                      if facts.largest_flat is not None else None),
        floor_z=facts.floor_z * s, centre=[c * s for c in facts.centre])
    return out


def facts_to_dict(facts: MeshFacts) -> dict:
    """:class:`MeshFacts` as JSON-ready data (``source`` as a string)."""
    data = asdict(facts)
    data["source"] = str(facts.source) if facts.source else None
    data["overhang_bands"] = [list(b) for b in facts.overhang_bands]
    for way in data["ways_up"]:
        way["down"] = list(way["down"])
    return data


def facts_from_dict(data: Mapping[str, object]) -> MeshFacts:
    """The inverse of :func:`facts_to_dict`; unknown keys are ignored."""
    known = {f.name for f in fields(MeshFacts)}
    values = {k: v for k, v in data.items() if k in known}
    values["overhang_bands"] = [tuple(b) for b in values.get("overhang_bands") or []]
    if values.get("source"):
        values["source"] = Path(str(values["source"]))
    values["floating"] = [_known(FloatingPiece, f) for f in values.get("floating") or []]
    values["ways_up"] = [_known(WayUp, w) for w in values.get("ways_up") or []]
    for way in values["ways_up"]:
        way.down = tuple(way.down)
    values["piece_notes"] = [_known(Note, n) for n in values.get("piece_notes") or []
                            if isinstance(n, Mapping)]
    if values.get("print_in_place"):
        values["print_in_place"] = _known(PrintInPlace, values["print_in_place"])
    if values.get("first_layer"):
        values["first_layer"] = _known(FirstLayer, values["first_layer"])
    values["hidden"] = [_known(HiddenPiece, h) for h in values.get("hidden") or []]
    if values.get("largest_flat"):
        values["largest_flat"] = _known(FlatSide, values["largest_flat"])
        values["largest_flat"].normal = tuple(values["largest_flat"].normal)
    return MeshFacts(**values)


def _known(cls, data: Mapping[str, object]):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


def _stamp(path: Path) -> Tuple[int, float]:
    st = Path(path).stat()
    return st.st_size, st.st_mtime


def _read_cache(cache_file: Path) -> dict:
    try:
        data = json.loads(Path(cache_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
        return {}
    return dict(data.get("facts") or {})


def _write_cache(cache_file: Path, entries: dict) -> None:
    cache_file = Path(cache_file)
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(cache_file.suffix + ".tmp")
        tmp.write_text(json.dumps({"version": CACHE_VERSION, "facts": entries},
                                  indent=1) + "\n", encoding="utf-8")
        tmp.replace(cache_file)
    except OSError:
        pass                                    # a cache that cannot be written is no cache


def seed_facts(cache_file: PathLike, key: str, stl: PathLike, facts: MeshFacts) -> None:
    """Store ``facts`` for ``stl`` under ``key`` (already measured elsewhere:
    a preview, a library part copied onto a plate)."""
    size, mtime = _stamp(Path(stl))
    entries = _read_cache(Path(cache_file))
    entries[key] = {"size": size, "mtime": mtime, "facts": facts_to_dict(facts)}
    _write_cache(Path(cache_file), entries)


def cached_facts(stl: PathLike, cache_file: PathLike, key: Optional[str] = None, *,
                 name: Optional[str] = None,
                 density: Optional[float] = None) -> MeshFacts:
    """:func:`measure` ``stl``, remembered in ``cache_file`` (JSON) under
    ``key`` (default: the file name) while its size and mtime match.

    ``density`` only scales :attr:`MeshFacts.grams`, so a cached entry is
    reused for any filament. Raises what :func:`measure` raises (and
    ``OSError`` for a missing file); a broken cache is just measured again.
    """
    stl = Path(stl)
    key = key or stl.name
    size, mtime = _stamp(stl)
    entries = _read_cache(Path(cache_file))
    hit = entries.get(key)
    if isinstance(hit, dict) and hit.get("size") == size \
            and hit.get("mtime") == mtime:
        try:
            facts = facts_from_dict(hit["facts"])
        except (KeyError, TypeError, ValueError):
            facts = None
        if facts is not None:
            if name:
                facts.name = name
            facts.density = float(density) if density else DEFAULT_DENSITY
            return facts
    facts = measure(stl, name=name, density=density)
    entries[key] = {"size": size, "mtime": mtime, "facts": facts_to_dict(facts)}
    _write_cache(Path(cache_file), entries)
    return facts
