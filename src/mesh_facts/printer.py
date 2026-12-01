# SPDX-License-Identifier: GPL-3.0-or-later
"""A printer described plainly, and whether one copy of a model fits on it.

Every field of :class:`Printer` but the bed is optional; a fact that needs
a missing field is not said. :func:`fits` is a bounding-box check of one
copy as the file lays it (no turning, no packing of several copies): a
program with a real arranger, such as a slicer, can do better.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union

from .facts import MeshFacts
from .mesh import Mesh


@dataclass
class Printer:
    """What the library needs to know about a printer, in mm."""

    bed_width: float
    bed_depth: float
    #: Tallest print it takes (None: not said).
    max_height: Optional[float] = None
    #: Nozzle diameter (None: not said).
    nozzle: Optional[float] = None
    #: Brim the user prints with, mm on each side (0: none).
    brim: float = 0.0
    #: How the printer is called in sentences ("sv08", "the printer").
    name: str = "the printer"
    #: Printing one object at a time (:func:`mesh_facts.checks.one_at_a_time`):
    #: the room under the lid, under the gantry rod, how far the rod's band
    #: reaches front to back beyond an object, and the clearance radius
    #: round the nozzle (mm; Orca's extruder_clearance_* settings).
    lid_clearance: Optional[float] = None
    rod_clearance: Optional[float] = None
    rod_distance: Optional[float] = None
    clearance_radius: Optional[float] = None


@dataclass
class Fit:
    """What :func:`fits_on` finds for one printer."""

    printer: str
    fits: bool
    #: Why not, in words (empty when it fits): "too tall: 360 of 345 mm".
    problems: List[str]
    bed_width: float
    bed_depth: float
    #: The arranged group's extent, brims included (0 when it does not fit).
    used_width: float
    used_depth: float
    #: The printer's ``max_print_height`` (None: no limit) and the tallest item.
    max_height: Optional[float]
    tallest: float
    copies: int
    #: The arranger's own reason when it refused (a caller's own arranger).
    reason: str = ""
    warnings: List[str] = field(default_factory=list)

    @property
    def too_tall(self) -> bool:
        return self.max_height is not None and self.tallest > self.max_height + 1e-6





def _mm(value: float) -> str:
    from .words import _mm as mm
    return mm(value)


def fits(thing: Union[MeshFacts, Mesh], printer: Printer) -> Fit:
    """Whether one copy of ``thing`` fits on ``printer``'s bed, with its brim,
    and under its height. Problems are worded: "too tall: 360 of 345 mm", "260 mm wide, the bed is 225"."""
    size = [float(v) for v in thing.size]
    brim = float(printer.brim or 0.0)
    problems: List[str] = []
    if printer.max_height is not None and size[2] > printer.max_height + 1e-6:
        problems.append(f"too tall: {_mm(size[2])} of {_mm(printer.max_height)} mm")
    with_brim = " with its brim" if brim > 0 else ""
    used = (size[0] + 2 * brim, size[1] + 2 * brim)
    for extent, room, word in ((used[0], printer.bed_width, "wide"),
                               (used[1], printer.bed_depth, "deep")):
        if extent > room + 1e-9:
            problems.append(f"{_mm(extent)} mm {word}{with_brim}, the bed is {_mm(room)}")
    ok = not problems
    return Fit(printer=printer.name, fits=ok, problems=problems,
               bed_width=float(printer.bed_width), bed_depth=float(printer.bed_depth),
               used_width=used[0] if ok else 0.0, used_depth=used[1] if ok else 0.0,
               max_height=printer.max_height, tallest=size[2], copies=1)
