# SPDX-License-Identifier: GPL-3.0-or-later
"""Facts about a 3D-printable object from its mesh, in numbers and in words.

    import mesh_facts
    facts = mesh_facts.measure("box.stl")
    mesh_facts.describe(facts)   # ["52 by 30 by 12 mm (width, depth, height).", ...]
    mesh_facts.headline(facts)   # "52 by 30 by 12 mm"

Made for blind makers first: everything a preview picture shows is said
as plain ASCII sentences a screen reader reads well. numpy only; silhouettes
and cuts need shapely (``[shapes]``), STEP files cascadio (``[step]``).
"""

from .checks import (Clash, FlatSide, OverhangReport, largest_flat_side, lever_ratio,
                     one_at_a_time, outline_area, outline_gap, overhang_report)
from .cache import (CACHE_VERSION, cached_facts, facts_from_dict, facts_to_dict,
                    scaled, seed_facts)
from .facts import DEFAULT_DENSITY, MeshFacts, Note, count_parts
from .hidden import HiddenPiece, hidden_pieces
from .inplace import FirstLayer, PrintInPlace, first_layer, print_in_place
from .measuring import measure
from .mesh import Mesh, box_mesh, convex_hull, merge_meshes, outline_of
from .orient import WayUp, way_up, ways_up
from .pieces import FloatingPiece, Pieces, floating_pieces, pieces, supported_faces
from .printer import Fit, Printer, fits
from .readers import (ObjFile, Volume, load_mesh, load_obj, obj_has_y_up, read_3mf,
                      read_mesh, read_obj, read_step, read_stl, up_reason, volumes,
                      write_stl, y_up_to_z_up)
from .shapes import (VIEWS, cross_section, extrude, shape_facts, silhouette,
                     silhouette_plate)
from .words import (clash_sentence, describe, flat_side_sentence, flattest_sentence,
                    lever_sentence, placed_sentence, shape_sentence, first_layer_sentence, fit_sentence, floating_sentence,
                    floating_text, grams_text, headline, hidden_sentence,
                    mesh_sentence, mm, note_sentence, print_in_place_sentence, size_sentence,
                    way_up_sentences)

__version__ = "0.1.0.dev0"

__all__ = [
    "Clash", "FlatSide", "OverhangReport", "VIEWS", "clash_sentence", "cross_section",
    "extrude", "flat_side_sentence", "flattest_sentence", "largest_flat_side",
    "lever_ratio", "lever_sentence", "one_at_a_time", "outline_area", "outline_gap",
    "overhang_report", "placed_sentence", "read_step", "shape_facts", "shape_sentence",
    "silhouette", "silhouette_plate",
    "CACHE_VERSION", "DEFAULT_DENSITY", "FirstLayer", "Fit", "FloatingPiece",
    "HiddenPiece", "Mesh", "MeshFacts", "Note", "ObjFile", "Pieces", "PrintInPlace",
    "Printer", "Volume", "WayUp", "box_mesh", "cached_facts", "convex_hull",
    "count_parts", "describe", "facts_from_dict", "facts_to_dict", "first_layer",
    "first_layer_sentence", "fit_sentence", "fits", "floating_pieces",
    "floating_sentence", "floating_text", "grams_text", "headline", "hidden_pieces",
    "hidden_sentence", "load_mesh", "load_obj", "measure", "merge_meshes",
    "mesh_sentence", "mm", "note_sentence", "obj_has_y_up", "outline_of", "pieces", "print_in_place",
    "print_in_place_sentence", "read_3mf", "read_mesh", "read_obj", "read_stl",
    "scaled", "seed_facts", "size_sentence", "supported_faces", "up_reason",
    "volumes", "way_up", "way_up_sentences", "ways_up", "write_stl", "y_up_to_z_up",
]
