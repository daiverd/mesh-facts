# SPDX-License-Identifier: GPL-3.0-or-later
"""The facts in plain English: one fact per sentence, ASCII words."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List, Optional, Sequence, Union


from .checks import Clash, FlatSide
from .facts import MeshFacts, Note, OVERHANG_ANGLE
from .hidden import HiddenPiece
from .inplace import FirstLayer, PATCH_BRIM, PrintInPlace
from .orient import WayUp, _way_words
from .printer import Fit
from .pieces import FloatingPiece

PathLike = Union[str, Path]
logger = logging.getLogger(__name__)


def _mm(value: float) -> str:
    """A length or count in words: whole numbers from 100 up, else one decimal."""
    value = float(value)
    if abs(value) >= 100:
        return str(int(round(value)))
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


def _count(n: int, one: str, many: str) -> str:
    return f"{'One' if n == 1 else n} {one if n == 1 else many}"


def size_sentence(facts: MeshFacts) -> str:
    resized = (f", at {_mm(facts.scale)} percent of the file's size"
               if abs(float(facts.scale) - 100.0) > 1e-9 else "")
    return (f"{_mm(facts.width)} by {_mm(facts.depth)} by {_mm(facts.height)} mm "
            f"(width, depth, height){resized}.")


def fit_sentence(fit: Fit) -> str:
    if fit.fits:
        many = f"{fit.copies} copies use" if fit.copies > 1 else "uses"
        return (f"Fits on {fit.printer}: {many} {_mm(fit.used_width)} by "
                f"{_mm(fit.used_depth)} of its {_mm(fit.bed_width)} by "
                f"{_mm(fit.bed_depth)} mm bed.")
    return f"Does not fit on {fit.printer}: {'; '.join(fit.problems)}."



#: What each :class:`~mesh_facts.facts.Note` code says.
NOTE_WORDS = {
    "floating_capped": "Only the largest {checked} of {total} pieces that start above "
                       "the bed were checked for something under them.",
    "way_up_capped": "A better way up was looked for on the largest {checked} of "
                     "{total} pieces only.",
    "hidden_capped": "Only the largest {checked} of {total} pieces lying within another "
                     "were checked for being hidden in it.",
    "in_place_too_many_parts": "Moving parts were not looked for: {count} separate "
                               "parts are too many to check.",
    "in_place_too_many_pairs": "Moving parts were not looked for: {count} pairs of "
                               "pieces close together are too many to check.",
    "overhang_too_many_pieces": "With {count} separate pieces, overhangs were not "
                                "checked for a piece under them.",
}


def note_sentence(note: Note) -> str:
    """A limited check in words."""
    return NOTE_WORDS[note.code].format(**note.numbers)


def grams_text(facts: MeshFacts) -> str:
    grams = facts.grams
    amount = str(int(math.ceil(grams))) if grams >= 10 else _mm(max(grams, 0.1))
    return f"at most {amount} g solid; the slice gives the real figure"


def describe(facts: MeshFacts, fit: Optional[Fit] = None) -> List[str]:
    """One fact per sentence, in words, for a screen reader (and everyone)."""
    out = [size_sentence(facts)]
    if fit is not None:
        out.append(fit_sentence(fit))
    out.append(f"{_count(facts.parts, 'part', 'separate parts')}.")
    if facts.print_in_place is not None:
        out.append(print_in_place_sentence(facts.print_in_place))
    if facts.hidden:
        out.append(hidden_sentence(facts.hidden))
    cc = facts.volume / 1000.0
    volume = (f"{_mm(cc)} cubic centimetres" if cc >= 1
              else f"{_mm(facts.volume)} cubic mm")
    out.append(f"Volume {volume}: {grams_text(facts)}.")
    layer = facts.first_layer
    ways = way_up_sentences(facts.ways_up)
    if layer is not None and layer.kind:
        # Certain: this replaces the weaker contact sentence; a better way
        # up, when there is one, comes first.
        out += ways
        out.append(first_layer_sentence(layer, as_it_is=bool(ways)))
        ways = []
    elif facts.contact == "flat":
        out.append(f"Sits flat on the bed: {_mm(facts.contact_area)} square mm "
                   "touch it.")
    elif facts.contact == "point":
        out.append("Touches the bed at a point only: brim or supports may help.")
    else:
        out.append("Touches the bed along edges or at points only: brim or "
                   "supports may help.")
    if facts.overhang_area < 1.0:
        out.append(f"No overhangs steeper than {OVERHANG_ANGLE:g} degrees.")
    else:
        share = facts.overhang_share * 100
        percent = f"{share:.0f}" if share >= 1 else "under 1"
        where = ", ".join(_band(lo, hi) for lo, hi in facts.overhang_bands)
        out.append(f"Overhangs steeper than {OVERHANG_ANGLE:g} degrees: {percent} "
                   f"percent of the surface, at {where}; supports may help.")
        if facts.overhang_flattest is not None:
            out.append(flattest_sentence(facts.overhang_flattest))
    if facts.lever is not None:
        out.append(lever_sentence(facts))
    if facts.floating:
        out.append(floating_sentence(facts.floating))
    # The largest flat side is not said here: over 483 real files it mostly
    # contradicted the way-up check (keychains printed on edge on purpose).
    # It answers "lay this side down" when asked (flat_side_sentence).
    out += ways
    placed = placed_sentence(facts)
    if placed:
        out.append(placed)
    out += [note_sentence(note) for note in facts.piece_notes]
    out.append(mesh_sentence(facts))
    return out


def print_in_place_sentence(pip: PrintInPlace) -> str:
    """Moving parts printed in place, in words: "Print-in-place: 3 pieces
    interlock with gaps of 0.2 to 0.4 mm. Print it as it is, in one piece;
    do not split it."."""
    lo, hi = _mm(pip.gap_min), _mm(pip.gap_max)
    if len(pip.groups) == 1:
        gaps = f"a gap of {lo} mm" if lo == hi else f"gaps of {lo} to {hi} mm"
        return (f"Print-in-place: {pip.parts[0]} pieces interlock with {gaps}. "
                "Print it as it is, in one piece; do not split it.")
    gaps = f"gap {lo} mm" if lo == hi else f"gaps {lo} to {hi} mm"
    return (f"Print-in-place: {len(pip.groups)} groups of moving pieces, {gaps}. "
            "Print it as it is; do not split it.")


def first_layer_sentence(layer: FirstLayer, as_it_is: bool = False) -> str:
    """How little the first layer has to stick to, in words (only for a
    ``kind``); ``as_it_is`` when a better way up was said just before."""
    if layer.kind == "patch":
        head = "As it is, it stands" if as_it_is else "Stands"
        return (f"{head} on a small patch, about {_mm(layer.area)} square mm under a "
                f"model {_mm(layer.height)} mm tall: a brim (say {PATCH_BRIM} mm) "
                "helps it stay put.")
    where = "along an edge" if layer.kind == "edge" else "at a point"
    head = "As it is, it touches" if as_it_is else "Touches"
    text = (f"{head} the bed only {where}, about {_mm(layer.width)} by "
            f"{_mm(layer.length)} mm: it needs supports (From the bed only) or it "
            "will not stick")
    if layer.nothing_in_middle:
        text += "; PrusaSlicer refuses an object with nothing in its first layer"
    return text + "."


def _size_text(size: Sequence[float]) -> str:
    return " by ".join(_mm(v) for v in size)


def _percent(share: float) -> str:
    value = share * 100
    return f"{value:.0f}" if value >= 1 else "under 1"


def floating_text(floating: Sequence[FloatingPiece], limit: int = 3) -> str:
    """The floating pieces named, ``limit`` at most: "a 24 by 24 by 9 mm
    piece from 7.5 mm up, and ..."."""
    named = [f"a {_size_text(f.size)} mm piece from {_mm(f.z_from)} mm up"
             for f in floating[:limit]]
    rest = len(floating) - len(named)
    if rest:
        named.append(f"{rest} more")
    if len(named) == 1:
        return named[0]
    return ", ".join(named[:-1]) + ", and " + named[-1]


def floating_sentence(floating: Sequence[FloatingPiece]) -> str:
    """Pieces starting above the bed with nothing under them, in words."""
    n = len(floating)
    if n == 1:
        head = "One piece starts above the bed with nothing under it"
        they, them = "It", "it"
    else:
        head = f"{n} pieces start above the bed with nothing under them"
        they, them = "They", "them"
    return (f"{head}: {floating_text(floating)}. {they} would print in mid-air; "
            f"split {them} onto the bed in your slicer, or fix the file.")


def hidden_sentence(hidden: Sequence[HiddenPiece], limit: int = 3) -> str:
    """Pieces inside others, in words: "One piece sits inside another: a
    23.2 by 23.2 by 12 mm piece inside a 26.2 by 26.2 by 12 mm one. In one
    filament ..."."""
    named = [f"a {_size_text(h.size)} mm piece inside a {_size_text(h.outer_size)} "
             "mm one" for h in hidden[:limit]]
    if len(hidden) > limit:
        named.append(f"{len(hidden) - limit} more")
    listed = named[0] if len(named) == 1 else ", ".join(named[:-1]) + ", and " + named[-1]
    if len(hidden) == 1:
        head = "One piece sits inside another"
        tail = ("so it will not show; the file is probably made for more than one "
                "colour. Give that piece a filament of its own in a multi-colour "
                "slicer, or cut it into the model.")
    else:
        head = f"{len(hidden)} pieces sit inside others"
        tail = ("so they will not show; the file is probably made for more than one "
                "colour. Give those pieces a filament of their own in a multi-colour "
                "slicer, or cut them into the model.")
    return f"{head}: {listed}. In one filament the slicer merges them, {tail}"


def way_up_sentences(ways: Sequence[WayUp]) -> List[str]:
    """One sentence per suggestion, alike pieces said once: "The 24 by 24
    by 7.5 mm piece would print better upside down: a 24 by 24 mm flat face
    on the bed and no overhangs, instead of 17 percent overhang."."""
    alike: dict = {}
    for way in ways:
        key = (_size_text(way.size), way.words,
               _size_text((way.face_width, way.face_depth)),
               _percent(way.overhang_share) if way.overhang_area >= 1 else "",
               _percent(way.was_overhang_share), way.was_contact, way.whole,
               len(way.pieces) > 1)
        alike.setdefault(key, []).append(way)
    out = []
    for (size, words, face, _, _, _, whole, group), found in alike.items():
        way, n = found[0], len(found)
        if whole:
            subject = "The model"
        elif n > 1:
            subject = f"{n} {'groups' if group else 'pieces'} of {size} mm"
        elif group:
            subject = f"The {size} mm group of {len(way.pieces)} touching pieces"
        else:
            subject = f"The {size} mm piece"
        verb = "would each" if n > 1 and not whole else "would"
        gain = f"a {face} mm flat face on the bed"
        gain += (" and no overhangs" if way.overhang_area < 1 else
                 f" and {_percent(way.overhang_share)} percent overhang")
        was = []
        if way.was_contact == "point":
            was.append("touching the bed at a point only")
        elif way.was_contact == "edge":
            was.append("touching the bed along edges or at points only")
        if way.was_overhang_area >= 1:
            was.append(f"{_percent(way.was_overhang_share)} percent overhang")
        instead = f", instead of {' and '.join(was)}" if was else ""
        out.append(f"{subject} {verb} print better {words}: {gain}{instead}.")
    return out


def _band(lo: float, hi: float) -> str:
    a, b = _mm(lo), _mm(hi)
    return f"{a} mm high" if a == b else f"{a} to {b} mm high"


def mesh_sentence(facts: MeshFacts) -> str:
    problems = []
    if facts.open_edges:
        problems.append(f"not watertight ({_count(facts.open_edges, 'open edge', 'open edges').lower()})")
    if facts.nonmanifold_edges:
        problems.append(f"{_count(facts.nonmanifold_edges, 'edge', 'edges').lower()} "
                        "shared by more than two faces")
    if facts.degenerate_faces:
        problems.append(f"{_count(facts.degenerate_faces, 'empty face', 'empty faces').lower()}")
    if facts.inside_out and facts.watertight:
        problems.append("faces point inwards")
    if not problems:
        return "The mesh is watertight, with no empty faces."
    return f"Mesh problems: {'; '.join(problems)}. The slicer usually repairs these."


def headline(facts: MeshFacts, fit: Optional[Fit] = None) -> str:
    """One short line for an ``aria-live`` announcement."""
    size = f"{_mm(facts.width)} by {_mm(facts.depth)} by {_mm(facts.height)} mm"
    if fit is None:
        return size
    if fit.fits:
        return f"{size}, fits on {fit.printer}"
    first = "too tall" if fit.too_tall else fit.problems[0]
    return f"{size}, does not fit on {fit.printer}: {first}"


# --------------------------------------------------------------------------
# A cache beside the meshes (big STLs take seconds to read)
# --------------------------------------------------------------------------

#: Bumped when :class:`MeshFacts` or :func:`measure` change meaning.


#: A length in words: "12", "12.5", "0.25" (mm, unit left to the sentence).
mm = _mm


# --------------------------------------------------------------------------
# After AccessSlice (2026-12-01)
# --------------------------------------------------------------------------

#: A 3MF lying further than this (mm) above or below the bed is said.
PLACED_OFF_BED = 0.5


def flattest_sentence(degrees: float) -> str:
    """The flattest overhang: "The flattest overhang faces straight down."."""
    if degrees < 1.0:
        return "The flattest overhang faces straight down."
    return f"The flattest overhang is {degrees:.0f} degrees from flat."


def lever_sentence(facts: MeshFacts) -> str:
    """A tall part on a small foot (AccessSlice's lever rule)."""
    return (f"Tall for its foot: {_mm(facts.height)} mm high on "
            f"{_mm(facts.contact_area)} square mm, about {facts.lever:.0f} times "
            "taller than the foot is wide, so it can sway and snap off as the "
            "nozzle passes. A brim helps, and so does printing it slower.")


def flat_side_sentence(flat: FlatSide) -> str:
    """The largest flat side, and how the model would lie on it."""
    import numpy as np
    way = _way_words(np.asarray(flat.normal, dtype=float))
    return (f"Its largest flat side, {_mm(flat.width)} by {_mm(flat.depth)} mm, "
            f"would lie on the bed {way}.")


def placed_sentence(facts: MeshFacts) -> Optional[str]:
    """A 3MF that places its objects above or below the bed (a project
    edited elsewhere). Only for 3MF files: an STL or OBJ has no placing
    the slicer keeps."""
    source = facts.source
    if source is None or Path(source).suffix.lower() != ".3mf":
        return None
    z = float(facts.floor_z)
    if z > PLACED_OFF_BED:
        return (f"The file places it {_mm(z)} mm above the bed; most slicers "
                "set it down, but one that keeps the placing prints the first "
                "layers in the air.")
    if z < -PLACED_OFF_BED:
        return (f"The file sinks it {_mm(-z)} mm into the bed; a slicer that "
                "keeps the placing cuts off everything below the bed.")
    return None


def _names(names: Sequence[str]) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def clash_sentence(clash: Clash) -> str:
    """Printing one object at a time, what the printhead would hit."""
    limit = _mm(clash.limit)
    if clash.kind == "lid":
        return (f"{clash.names[0]} is {_mm(clash.heights[0])} mm tall: printing "
                f"one object at a time allows {limit} mm, the printhead's room "
                "under the lid. Print all objects together, layer by layer, or "
                "lay it down.")
    if clash.kind == "rod":
        a, b = clash.names
        return (f"{a} and {b} are both taller than the {limit} mm under the "
                f"gantry rod ({_mm(clash.heights[0])} and {_mm(clash.heights[1])} "
                "mm) and share a front-to-back band: printed one at a time, the "
                "rod hits whichever is finished first. Move them apart front to "
                "back, or print layer by layer.")
    if clash.kind == "rod_last":
        name = clash.names[0]
        return (f"{name} is {_mm(clash.heights[0])} mm tall, more than the "
                f"{limit} mm under the gantry rod: printed one at a time, the rod "
                f"hits it while printing {_names(clash.others)}, unless {name} "
                "is printed last. Move them apart front to back, print it last, "
                "or print layer by layer.")
    if clash.kind == "radius":
        a, b = clash.names
        apart = ("touch" if clash.gap < 0.5 else f"are {_mm(clash.gap)} mm apart")
        return (f"{a} and {b} {apart}; printed one at a time they need {limit} mm, "
                "the printhead's clearance, or it hits the finished one. Move "
                "them apart, or print layer by layer.")
    raise ValueError(f"no words for a {clash.kind!r} clash")


def shape_sentence(numbers: dict, what: str) -> str:
    """A flat shape (:func:`mesh_facts.shapes.shape_facts`) in words:
    "Seen from the top: one area, 40 by 20 mm, 650 square mm, with 2 holes."."""
    if not numbers["areas"]:
        return f"{what}: nothing."
    areas = "one area" if numbers["areas"] == 1 else f"{numbers['areas']} separate areas"
    holes = numbers["holes"]
    with_holes = ("" if not holes else
                  ", with one hole" if holes == 1 else f", with {holes} holes")
    span = "" if numbers["areas"] == 1 else " across"
    return (f"{what}: {areas}, {_mm(numbers['width'])} by {_mm(numbers['height'])} mm"
            f"{span}, {_mm(numbers['area'])} square mm{with_holes}.")
