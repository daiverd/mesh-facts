# SPDX-License-Identifier: GPL-3.0-or-later
"""mesh_facts: a model described in words, from the mesh.

Copied from fab's tests (fab/tests/test_mesh_facts.py); the printer fit
tests use the plain Printer, the slicer-warning ones are fab's own."""

import importlib
import math

import numpy as np
import pytest

import zipfile

import mesh_facts as mf
from mesh_facts import Mesh, merge_meshes, write_stl

SV08 = mf.Printer(350, 350, 345, nozzle=0.4, name="sv08")
ENDER = mf.Printer(220, 220, 250, nozzle=0.4, name="ender3-v2")


def said(notes):
    """Limited-check notes in words."""
    return [mf.note_sentence(note) for note in notes]


def write_3mf(path, meshes):
    """A minimal 3MF: one object and one build item per mesh, as placed."""
    objects, items = [], []
    for i, mesh in enumerate(meshes, start=1):
        verts = "".join(f'<vertex x="{float(x)!r}" y="{float(y)!r}" z="{float(z)!r}"/>' for x, y, z in mesh.vertices)
        tris = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in mesh.triangles)
        objects.append(f'<object id="{i}" type="model" name="object-{i}"><mesh>'
                       f'<vertices>{verts}</vertices><triangles>{tris}</triangles>'
                       f'</mesh></object>')
        items.append(f'<item objectid="{i}"/>')
    model = ('<?xml version="1.0" encoding="UTF-8"?>'
             '<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources>{"".join(objects)}</resources><build>{"".join(items)}</build></model>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("3D/3dmodel.model", model)
    return path


# --------------------------------------------------------------------------
# Synthetic meshes
# --------------------------------------------------------------------------

def prism(outline, caps, depth, y0=0.0):
    """A polygon in the (x, z) plane, counter-clockwise, extruded along y.

    ``caps`` triangulates the polygon by index (counter-clockwise too).
    """
    n = len(outline)
    front = [(x, y0, z) for x, z in outline]
    back = [(x, y0 + depth, z) for x, z in outline]
    vertices = np.array(front + back, dtype=float)
    triangles = [list(t) for t in caps]                       # front: normal -y
    triangles += [[n + t[0], n + t[2], n + t[1]] for t in caps]  # back: +y
    for i in range(n):
        j = (i + 1) % n
        triangles += [[i, n + i, j], [j, n + i, n + j]]
    return Mesh(vertices, np.array(triangles))


def box(w, d, h, x=0.0, y=0.0, z=0.0):
    mesh = prism([(0, 0), (w, 0), (w, h), (0, h)], [(0, 1, 2), (0, 2, 3)], d)
    return Mesh(mesh.vertices + [x, y, z], mesh.triangles)


def t_shape():
    """A stem 10 wide and 20 high under a bar 30 wide and 5 thick, 10 deep."""
    outline = [(10, 0), (20, 0), (20, 20), (30, 20), (30, 25), (0, 25),
               (0, 20), (10, 20)]
    caps = [(0, 1, 2), (0, 2, 7),                      # the stem
            (5, 6, 7), (5, 7, 2), (5, 2, 3), (5, 3, 4)]  # the bar, fanned
    return prism(outline, caps, 10)


def sphere(radius=10.0, stacks=24, slices=32):
    """A UV sphere resting on its south pole at z = 0."""
    vertices = [(0, 0, -radius)]
    for i in range(1, stacks):
        phi = -math.pi / 2 + math.pi * i / stacks
        for j in range(slices):
            theta = 2 * math.pi * j / slices
            vertices.append((radius * math.cos(phi) * math.cos(theta),
                             radius * math.cos(phi) * math.sin(theta),
                             radius * math.sin(phi)))
    vertices.append((0, 0, radius))
    top = len(vertices) - 1
    ring = lambda i, j: 1 + (i - 1) * slices + j % slices  # noqa: E731
    triangles = [[0, ring(1, j + 1), ring(1, j)] for j in range(slices)]
    for i in range(1, stacks - 1):
        for j in range(slices):
            a, b = ring(i, j), ring(i, j + 1)
            c, d = ring(i + 1, j), ring(i + 1, j + 1)
            triangles += [[a, b, d], [a, d, c]]
    triangles += [[top, ring(stacks - 1, j), ring(stacks - 1, j + 1)]
                  for j in range(slices)]
    v = np.array(vertices) + [0, 0, radius]
    return Mesh(v, np.array(triangles))


def ascii_only(lines):
    return all(ord(ch) < 128 for line in lines for ch in line)


# --------------------------------------------------------------------------
# measure
# --------------------------------------------------------------------------

def test_cube():
    facts = mf.measure(box(20, 20, 20), name="cube")
    assert facts.size == pytest.approx((20, 20, 20))
    assert facts.parts == 1
    assert facts.volume == pytest.approx(8000)
    assert not facts.inside_out
    assert facts.watertight and facts.open_edges == 0
    assert facts.degenerate_faces == 0
    assert facts.contact == "flat"
    assert facts.contact_area == pytest.approx(400)
    assert facts.overhang_area == 0 and facts.overhang_bands == []
    assert facts.surface_area == pytest.approx(2400)
    assert facts.grams == pytest.approx(8 * 1.24)


def test_two_separate_cubes_are_two_parts():
    mesh = merge_meshes([box(10, 10, 10), box(10, 10, 10, x=20)])
    facts = mf.measure(mesh)
    assert facts.parts == 2
    assert facts.width == pytest.approx(30)
    assert facts.volume == pytest.approx(2000)
    assert facts.watertight


def test_count_parts_ignores_unused_vertices():
    mesh = box(10, 10, 10)
    mesh = Mesh(np.vstack([mesh.vertices, [[99, 99, 99]]]), mesh.triangles)
    assert mf.count_parts(mesh) == 1


def test_count_parts_many_shells():
    mesh = merge_meshes([box(1, 1, 1, x=3 * i, y=3 * j)
                         for i in range(10) for j in range(10)])
    assert mf.count_parts(mesh) == 100


def test_t_shape_overhang_under_the_bar():
    facts = mf.measure(t_shape())
    assert facts.parts == 1 and facts.watertight
    assert facts.volume == pytest.approx((10 * 20 + 30 * 5) * 10)
    assert facts.contact == "flat"
    assert facts.contact_area == pytest.approx(100)
    # The bar's underside either side of the stem: 2 x 10 x 10.
    assert facts.overhang_area == pytest.approx(200)
    assert facts.overhang_bands == [pytest.approx((20, 20))]
    text = " ".join(mf.describe(facts))
    assert "at 20 mm high" in text
    assert "supports may help" in text


def test_open_box_is_not_watertight():
    mesh = box(10, 10, 10)
    # Drop the two triangles of the top face (all corners at z = 10).
    top = (mesh.vertices[mesh.triangles][:, :, 2] == 10).all(axis=1)
    facts = mf.measure(Mesh(mesh.vertices, mesh.triangles[~top]))
    assert not facts.watertight
    assert facts.open_edges == 4
    assert "not watertight (4 open edges)" in mf.mesh_sentence(facts)


def test_degenerate_faces_are_counted():
    mesh = box(10, 10, 10)
    sliver = np.array([[0, 1, 1]])            # two corners the same: no area
    facts = mf.measure(Mesh(mesh.vertices, np.vstack([mesh.triangles, sliver])))
    assert facts.degenerate_faces == 1
    assert "one empty face" in mf.mesh_sentence(facts)


def test_sphere_touches_at_a_point():
    facts = mf.measure(sphere())
    assert facts.watertight and facts.parts == 1
    assert facts.contact == "point"
    assert facts.contact_area == 0
    assert facts.volume == pytest.approx(4 / 3 * math.pi * 1000, rel=0.03)
    # The bottom cap below 45 degrees overhangs, above the floor.
    assert 0.05 < facts.overhang_share < 0.2
    lo, hi = facts.overhang_bands[0]
    assert len(facts.overhang_bands) == 1 and lo < 1 and 2 < hi < 4
    # Its first layer is a real disc (about 18 square mm at 0.3 mm), but
    # small under a 20 mm ball: the certain sentence replaces "at a point".
    assert facts.first_layer.kind == "patch"
    assert ("Stands on a small patch, about 17.7 square mm under a model 20 mm "
            "tall: a brim (say 5 mm) helps it stay put.") in mf.describe(facts)
    assert not any("at a point only" in s for s in mf.describe(facts))


def test_edge_contact():
    # A cube turned 45 degrees about y rests on one edge.
    mesh = box(10, 10, 10)
    c = math.sqrt(0.5)
    rot = np.array([[c, 0, c], [0, 1, 0], [-c, 0, c]])
    v = mesh.vertices @ rot.T
    v[:, 2] -= v[:, 2].min()
    facts = mf.measure(Mesh(v, mesh.triangles))
    assert facts.contact == "edge"
    assert facts.overhang_area == pytest.approx(0)   # its faces are at 45


def test_inside_out_is_noted():
    mesh = box(10, 10, 10)
    facts = mf.measure(Mesh(mesh.vertices, mesh.triangles[:, ::-1]))
    assert facts.inside_out and facts.volume == pytest.approx(1000)
    assert "faces point inwards" in mf.mesh_sentence(facts)


def test_measure_reads_an_stl(tmp_path):
    path = write_stl(tmp_path / "cube.stl", box(12, 8, 4))
    facts = mf.measure(path, density=1.26)
    assert facts.name == "cube" and facts.source == path
    assert facts.size == pytest.approx((12, 8, 4))
    assert facts.grams == pytest.approx(0.384 * 1.26)


def test_bands_merge_to_at_most_three():
    lo = np.array([1.0, 10, 20, 30, 40])
    area = np.ones(5)
    bands = mf.facts._bands(lo, lo + 0.5, area, gap=0.5)
    assert len(bands) == 3
    assert bands[0][0] == 1 and bands[-1][1] == 40.5


# --------------------------------------------------------------------------
# Words
# --------------------------------------------------------------------------

def test_describe_cube_sentences():
    facts = mf.measure(box(52, 30, 12), name="thing", density=1.24)
    fit = mf.fits(facts, SV08)
    lines = mf.describe(facts, fit)
    assert lines == [
        "52 by 30 by 12 mm (width, depth, height).",
        "Fits on sv08: uses 52 by 30 of its 350 by 350 mm bed.",
        "One part.",
        "Volume 18.7 cubic centimetres: at most 24 g solid; the slice gives "
        "the real figure.",
        "Sits flat on the bed: 1560 square mm touch it.",
        "No overhangs steeper than 45 degrees.",
        "The mesh is watertight, with no empty faces.",
    ]
    assert ascii_only(lines)


def test_describe_small_and_broken_is_ascii():
    mesh = merge_meshes([box(2, 2, 2), sphere(1.5, 8, 8)])
    top = (mesh.vertices[mesh.triangles][:, :, 2] == 2).all(axis=1)
    facts = mf.measure(Mesh(mesh.vertices, mesh.triangles[~top]))
    lines = mf.describe(facts, mf.fits(facts, ENDER))
    assert "2 separate parts." in lines
    assert any(line.startswith("Volume") and "cubic mm" in line for line in lines)
    assert any("Mesh problems" in line for line in lines)
    assert ascii_only(lines)


def test_headline_without_a_fit():
    assert mf.headline(mf.measure(box(4.26, 3, 1))) == "4.3 by 3 by 1 mm"


def test_cached_facts_round_trip_and_invalidate(tmp_path, monkeypatch):
    import os

    import mesh_facts
    threemf = mesh_facts

    def cube(s):
        return box(s, s, s)
    stl = threemf.write_stl(tmp_path / "c.stl", cube(10))
    cache = tmp_path / "facts.json"
    first = mesh_facts.cached_facts(stl, cache)
    calls = []
    real = mesh_facts.measure
    monkeypatch.setattr(mesh_facts.cache, "measure",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    again = mesh_facts.cached_facts(stl, cache, density=2.0)
    assert calls == [] and again.size == first.size and again.density == 2.0
    assert again.overhang_bands == first.overhang_bands
    assert mesh_facts.describe(again) [0] == mesh_facts.describe(first)[0]
    threemf.write_stl(stl, cube(20))
    os.utime(stl, (1, 1))
    bigger = mesh_facts.cached_facts(stl, cache)
    assert calls == [1] and bigger.width == 20
    cache.write_text("not json", encoding="utf-8")
    assert mesh_facts.cached_facts(stl, cache).width == 20


def test_seed_facts(tmp_path, monkeypatch):
    import mesh_facts
    threemf = mesh_facts

    def cube(s):
        return box(s, s, s)
    stl = threemf.write_stl(tmp_path / "c.stl", cube(10))
    facts = mesh_facts.measure(stl)
    mesh_facts.seed_facts(tmp_path / "f.json", "objects/c.stl", stl, facts)
    monkeypatch.setattr(mesh_facts.cache, "measure", lambda *a, **k: pytest.fail("measured"))
    assert mesh_facts.cached_facts(stl, tmp_path / "f.json", "objects/c.stl").width == 10


# --------------------------------------------------------------------------
# Pieces above the bed, and a better way up (C46)
# --------------------------------------------------------------------------

def cap(x=0.0, y=0.0, z=0.0):
    """A 24 by 24 by 7.5 cap open underneath (and at front and back): two
    1 mm legs under a 1 mm roof, the roof's underside an overhang."""
    outline = [(0, 0), (1, 0), (1, 6.5), (23, 6.5), (23, 0), (24, 0), (24, 7.5),
               (0, 7.5)]
    caps = [(0, 1, 2), (0, 2, 7), (7, 2, 3), (7, 3, 6), (3, 4, 5), (3, 5, 6)]
    mesh = prism(outline, caps, 24)
    return Mesh(mesh.vertices + [x, y, z], mesh.triangles)


def z_bracket():
    """A Z profile (arms 15 long, 5 thick, a 15 high web) extruded 10 deep,
    standing up: one arm always overhangs unless it lies on its face."""
    outline = [(0, 0), (15, 0), (15, 20), (25, 20), (25, 25), (10, 25), (10, 5),
               (0, 5)]
    caps = [(0, 1, 6), (0, 6, 7), (6, 1, 2), (6, 2, 5), (5, 2, 3), (5, 3, 4)]
    return prism(outline, caps, 10)


def tnt_kit():
    """The MakerWorld TNT clicker as exported, assembled: a box on the bed,
    16 thin tiles on the bed, a block floating 7.5 mm up with nothing under
    it and a cap floating 16.5 mm up."""
    parts = [box(24, 24, 21.5)]
    parts += [box(5, 5, 0.8, x=30 + 7 * (i % 4), y=7 * (i // 4)) for i in range(16)]
    parts.append(box(24, 24, 9, y=35, z=7.5))
    parts.append(cap(y=-40, z=16.5))
    return merge_meshes(parts)


TNT_FLOATING = ("2 pieces start above the bed with nothing under them: a 24 by 24 "
                "by 9 mm piece from 7.5 mm up, and a 24 by 24 by 7.5 mm piece from "
                "16.5 mm up. They would print in mid-air; split them onto the bed "
                "in your slicer, or fix the file.")


def test_pieces_groups_triangles_by_shell():
    p = mf.pieces(merge_meshes([box(10, 10, 10), box(5, 5, 5, x=20, z=3)]))
    assert p.count == 2
    assert sorted(len(p.triangles(k)) for k in range(2)) == [12, 12]
    assert p.lo[1].tolist() == [20, 0, 3] and p.hi[1].tolist() == [25, 5, 8]
    assert np.allclose(np.abs(p.volume), [1000, 125])


def test_tnt_kit_floating_pieces_and_way_up():
    facts = mf.measure(tnt_kit(), name="tnt")
    assert facts.parts == 19
    assert [(f.size, f.z_from, f.z_to) for f in facts.floating] == [
        ((24, 24, 9), 7.5, 16.5), ((24, 24, 7.5), 16.5, 24)]
    assert (facts.floating[0].x, facts.floating[0].y) == (12, 47)
    lines = mf.describe(facts)
    assert TNT_FLOATING in lines
    [way] = facts.ways_up
    assert way.words == "upside down" and way.down == (0.0, 0.0, 1.0)
    assert not way.whole and len(way.pieces) == 1
    assert (way.face_width, way.face_depth) == (24, 24)
    assert way.overhang_area == 0 and way.was_overhang_area == pytest.approx(22 * 24)
    percent = round(way.was_overhang_share * 100)
    assert (f"The 24 by 24 by 7.5 mm piece would print better upside down: a 24 by "
            f"24 mm flat face on the bed and no overhangs, instead of {percent} "
            "percent overhang.") in lines
    assert ascii_only(lines)


def test_one_floating_piece_is_said_in_the_singular():
    facts = mf.measure(merge_meshes([box(10, 10, 10), box(5, 5, 5, x=20, z=3)]))
    [line] = [s for s in mf.describe(facts) if "above the bed" in s]
    assert line == ("One piece starts above the bed with nothing under it: a 5 by 5 "
                    "by 5 mm piece from 3 mm up. It would print in mid-air; split it "
                    "onto the bed in your slicer, or fix the file.")


def test_many_floating_pieces_name_three():
    parts = [box(10, 10, 1)] + [box(2, 2, 2, x=20 + 5 * i, z=5 + i) for i in range(5)]
    facts = mf.measure(merge_meshes(parts))
    assert len(facts.floating) == 5
    text = mf.floating_text(facts.floating)
    assert text.endswith("from 7 mm up, and 2 more")


def test_raised_text_on_a_keychain_is_not_floating():
    tag = box(40, 20, 2)
    resting = box(3, 8, 1, x=5, y=6, z=2)            # standing on the top face
    sunk = box(3, 8, 1.4, x=12, y=6, z=1.6)          # sunk 0.4 mm into it
    near = box(3, 8, 1, x=20, y=6, z=2.2)            # 0.2 mm gap: still on it
    facts = mf.measure(merge_meshes([tag, resting, sunk, near]))
    assert facts.parts == 4
    assert facts.floating == []
    assert not any("above the bed" in s for s in mf.describe(facts))
    assert facts.ways_up == []                        # text and tag turn together


def test_a_cube_on_a_stand_is_supported_and_one_above_it_is_not():
    stand = box(10, 10, 20)
    on = box(20, 20, 20, x=-5, y=-5, z=20)
    assert mf.measure(merge_meshes([stand, on])).floating == []
    above = box(20, 20, 20, x=-5, y=-5, z=21)       # a 1 mm gap
    [found] = mf.measure(merge_meshes([stand, above])).floating
    assert found.z_from == 21


def test_a_piece_crossing_another_from_the_side_is_supported():
    post = box(10, 10, 30)
    arm = box(30, 4, 4, x=5, y=3, z=20)              # runs into the post's side
    assert mf.measure(merge_meshes([post, arm])).floating == []


def test_a_piece_starting_inside_the_first_layer_is_on_the_bed():
    facts = mf.measure(merge_meshes([box(10, 10, 5), box(5, 5, 5, x=20, z=0.1)]))
    assert facts.floating == []


def test_a_3mf_with_text_above_the_tag_does_not_warn(tmp_path):
    tag, text = box(40, 20, 3), box(10, 10, 1, x=5, y=5, z=3)
    path = write_3mf(tmp_path / "keychain.3mf", [tag, text])
    mesh = mf.load_mesh(path)
    assert mf.floating_pieces(mesh)[0] == []
    assert mf.floating_pieces(tnt_kit())[0]


# --- A piece hidden inside another (a second colour's part) ----------------

def two_colour_disc():
    """The Halloween pumpkin's centre, simplified: a 26 by 26 by 12 body and
    a face insert inside it, its top and bottom 0.01 mm proud."""
    return merge_meshes([box(26, 26, 12), box(10, 6, 12.02, x=8, y=10, z=-0.01)])


def test_a_part_showing_through_a_body_is_hidden_in_one_filament():
    facts = mf.measure(two_colour_disc())
    [hidden] = facts.hidden
    assert hidden.size == pytest.approx((10, 6, 12.02))
    assert hidden.outer_size == pytest.approx((26, 26, 12))
    sentence = mf.hidden_sentence(facts.hidden)
    assert sentence == (
        "One piece sits inside another: a 10 by 6 by 12 mm piece inside a 26 by 26 "
        "by 12 mm one. In one filament the slicer merges them, so it will not show; "
        "the file is probably made for more than one colour. Give that piece a "
        "filament of its own in a multi-colour slicer, or cut it into the model.")
    assert sentence in mf.describe(facts)
    # Flush with the top (no proud cap) counts too.
    flush = merge_meshes([box(26, 26, 12), box(10, 6, 12, x=8, y=10)])
    assert len(mf.measure(flush).hidden) == 1


def test_buried_slivers_sunk_text_and_separate_parts_are_not_hidden():
    body = box(26, 26, 12)
    # Buried whole: it looks the same in one colour.
    assert mf.measure(merge_meshes([body, box(5, 5, 5, x=10, y=10, z=3)])).hidden == []
    # A sliver thinner than a line (a map export's scrap).
    assert mf.measure(merge_meshes([body, box(5, 0.1, 12, x=10, y=10)])).hidden == []
    # Raised text sunk into a tag stands mostly above it.
    tag = box(40, 20, 2)
    assert mf.measure(merge_meshes([tag, box(3, 8, 1.4, x=5, y=6, z=1.6)])).hidden == []
    # Two parts side by side.
    assert mf.measure(merge_meshes([body, box(5, 5, 5, x=40)])).hidden == []
    assert mf.measure(body).hidden == []


def test_hidden_pieces_survive_the_cache(tmp_path):
    facts = mf.measure(two_colour_disc())
    again = mf.facts_from_dict(mf.facts_to_dict(facts))
    assert again.hidden == facts.hidden


# --- Overhangs on another piece are not overhangs -------------------------

def test_raised_text_resting_or_sunk_has_no_overhang():
    tag = box(40, 20, 2)
    resting = box(3, 8, 1, x=5, y=6, z=2)            # on the top face
    sunk = box(3, 8, 1.4, x=12, y=6, z=1.6)          # sunk 0.4 mm into it
    near = box(3, 8, 1, x=20, y=6, z=2.2)            # a 0.2 mm gap
    facts = mf.measure(merge_meshes([tag, resting, sunk, near]))
    assert facts.overhang_area == 0 and facts.overhang_bands == []
    assert "No overhangs steeper than 45 degrees." in mf.describe(facts)


def test_a_3mf_name_tag_has_no_overhang(tmp_path):
    tag, text = box(60, 20, 3), box(40, 10, 1, x=10, y=5, z=3)
    path = write_3mf(tmp_path / "name-tag.3mf", [tag, text])
    facts = mf.measure(path)
    assert facts.parts == 2 and facts.overhang_area == 0
    assert not any("supports may help" in s for s in mf.describe(facts))


def test_a_shelf_on_one_piece_still_overhangs():
    # The cap's roof bridges 22 mm between its legs: a real overhang, and
    # a single piece is never checked for another under it.
    facts = mf.measure(cap())
    assert facts.parts == 1
    assert facts.overhang_area == pytest.approx(22 * 24)


def test_a_piece_floating_over_another_still_overhangs():
    base = box(20, 20, 5)
    above = box(10, 10, 2, x=5, y=5, z=10)           # 5 mm of air under it
    facts = mf.measure(merge_meshes([base, above]))
    assert facts.overhang_area == pytest.approx(100)
    assert facts.overhang_bands == [pytest.approx((10, 10))]


def test_text_hanging_over_the_tag_edge_still_overhangs():
    tag = box(40, 20, 2)
    text = box(10, 8, 1, x=35, y=6, z=2)             # half of it past the edge
    facts = mf.measure(merge_meshes([tag, text]))
    assert 40 <= facts.overhang_area <= 80


def test_too_many_pieces_keep_their_overhangs_with_a_note(monkeypatch):
    monkeypatch.setattr(mf.measuring, "MAX_SUPPORT_PIECES", 1)
    monkeypatch.setattr(importlib.import_module("mesh_facts.pieces"), "MAX_SUPPORT_PIECES", 1)
    facts = mf.measure(merge_meshes([box(40, 20, 2), box(3, 8, 1, x=5, y=6, z=2)]))
    assert facts.overhang_area == pytest.approx(24)
    assert ("With 2 separate pieces, overhangs were not checked for a piece "
            "under them.") in said(facts.piece_notes)


def test_supported_faces_single_piece_costs_nothing():
    mesh = cap()
    corners = mesh.vertices[mesh.triangles]
    pcs = mf.pieces(mesh, corners)
    faces = np.arange(len(mesh.triangles))
    assert not mf.supported_faces(faces, corners=corners, pcs=pcs).any()


def test_floating_checks_are_capped(monkeypatch):
    monkeypatch.setattr(importlib.import_module("mesh_facts.pieces"), "MAX_FLOAT_CHECKS", 2)
    parts = [box(10, 10, 1)] + [box(2, 2, 1 + i, x=20 + 5 * i, z=5) for i in range(4)]
    found, notes = mf.floating_pieces(merge_meshes(parts))
    assert [f.height for f in found] == [3, 4]        # the largest two
    assert said(notes) == ["Only the largest 2 of 4 pieces that start above the bed were "
                     "checked for something under them."]


def test_an_upside_down_cap_would_print_better_upside_down():
    facts = mf.measure(cap(), name="cap")
    [way] = facts.ways_up
    assert way.whole and way.words == "upside down"
    assert way.contact_area == pytest.approx(24 * 24)
    assert way.was_contact_area == pytest.approx(2 * 24)
    [line] = mf.way_up_sentences(facts.ways_up)
    assert line.startswith("The model would print better upside down: a 24 by 24 mm "
                           "flat face on the bed and no overhangs, instead of ")


def test_a_z_bracket_standing_up_would_print_better_on_its_face():
    [way] = mf.measure(z_bracket()).ways_up
    assert way.words in ("on its front", "on its back")
    assert (way.face_width, way.face_depth) == (25, 25)
    assert way.overhang_area == 0 and way.was_overhang_area > 0


def test_the_t_shape_would_print_better_lying_on_its_face():
    [way] = mf.measure(t_shape()).ways_up
    assert way.words in ("on its front", "on its back")    # 350 square mm, not 300
    assert way.contact_area == pytest.approx(350) and way.overhang_area == 0


def test_no_suggestion_for_a_cube_a_sphere_or_a_tile():
    for mesh in (box(10, 10, 10), sphere(), box(30, 30, 0.8), box(5, 20, 40)):
        assert mf.measure(mesh).ways_up == []


def test_a_point_contact_becoming_flat_is_suggested_tilted():
    # A cube balanced on a corner: turned 45 degrees about y, then 30 about x,
    # so none of its faces is an axis face of the file.
    c = box(10, 10, 10, x=-5, y=-5, z=-5)
    a, b = math.radians(45), math.radians(30)
    about_y = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0],
                        [-math.sin(a), 0, math.cos(a)]])
    about_x = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)],
                        [0, math.sin(b), math.cos(b)]])
    v = c.vertices @ (about_x @ about_y).T
    mesh = Mesh(v - [0, 0, v[:, 2].min()], c.triangles)
    [way] = mf.measure(mesh).ways_up
    assert way.was_contact == "point"
    assert way.words.startswith("tilted ") and " degrees towards its " in way.words
    assert way.contact_area == pytest.approx(100)
    assert way.face_width == pytest.approx(10) and way.face_depth == pytest.approx(10)
    assert mf.way_up_sentences([way])[0].endswith(
        ": a 10 by 10 mm flat face on the bed and no overhangs, instead of touching "
        "the bed at a point only.")


def test_a_cube_on_an_edge_would_print_better_on_a_face():
    c = box(10, 10, 10, x=-5, z=-5)
    a = math.radians(45)
    turn = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0],
                     [-math.sin(a), 0, math.cos(a)]])
    v = c.vertices @ turn.T
    [way] = mf.measure(Mesh(v - [0, 0, v[:, 2].min()], c.triangles)).ways_up
    assert way.was_contact == "edge" and way.contact_area == pytest.approx(100)
    assert mf.way_up_sentences([way])[0].endswith(
        "instead of touching the bed along edges or at points only.")


def test_alike_suggestions_are_said_once():
    parts = [cap(x=40 * i) for i in range(3)]
    facts = mf.measure(merge_meshes(parts))
    assert len(facts.ways_up) == 3
    [line] = mf.way_up_sentences(facts.ways_up)
    assert line.startswith("3 pieces of 24 by 24 by 7.5 mm would each print better "
                           "upside down: ")


def test_way_up_groups_are_capped(monkeypatch):
    monkeypatch.setattr(mf.orient, "MAX_WAY_UP_GROUPS", 2)
    facts = mf.measure(merge_meshes([cap(x=40 * i) for i in range(3)]))
    assert len(facts.ways_up) == 2
    assert said(facts.piece_notes) == ["A better way up was looked for on the largest 2 of "
                                 "3 pieces only."]
    assert said(facts.piece_notes)[0] in mf.describe(facts)


def test_new_facts_survive_the_cache(tmp_path):
    import json

    threemf = mf
    stl = threemf.write_stl(tmp_path / "tnt.stl", tnt_kit())
    cache = tmp_path / "facts.json"
    first = mf.cached_facts(stl, cache)
    again = mf.cached_facts(stl, cache)
    assert again.floating == first.floating and again.ways_up == first.ways_up
    assert isinstance(again.ways_up[0].down, tuple)
    assert mf.describe(again) == mf.describe(first)
    # An entry written before the pieces were checked is measured again.
    data = json.loads(cache.read_text(encoding="utf-8"))
    assert data["version"] == mf.CACHE_VERSION == 7
    for entry in data["facts"].values():
        for key in ("floating", "ways_up", "piece_notes"):
            del entry["facts"][key]
    data["version"] = 1
    cache.write_text(json.dumps(data), encoding="utf-8")
    assert len(mf.cached_facts(stl, cache).floating) == 2


# --------------------------------------------------------------------------
# Print-in-place and what the first layer prints (C48)
# --------------------------------------------------------------------------

def tube(r_in, r_out, h, n=48, phase=0.0, x=0.0, y=0.0):
    """An annulus ``n``-gon (inner and outer radius at the corners) from
    z = 0 to ``h``; ``n = 4, phase = 45`` is a square frame."""
    a = np.radians(phase) + 2 * np.pi * np.arange(n) / n

    def ring(r, z):
        return np.stack([x + r * np.cos(a), y + r * np.sin(a), np.full(n, z)], axis=1)

    v = np.concatenate([ring(r_out, 0), ring(r_out, h), ring(r_in, 0), ring(r_in, h)])
    ob, ot, ib, it = 0, n, 2 * n, 3 * n
    t = []
    for i in range(n):
        j = (i + 1) % n
        t += [[ob + i, ob + j, ot + j], [ob + i, ot + j, ot + i]]      # outside
        t += [[ib + i, it + j, ib + j], [ib + i, it + i, it + j]]      # inside
        t += [[ot + i, ot + j, it + j], [ot + i, it + j, it + i]]      # top
        t += [[ob + i, ib + j, ob + j], [ob + i, ib + i, ib + j]]      # bottom
    return Mesh(v, np.array(t))


def cylinder(r, h, n=48, x=0.0, y=0.0):
    a = 2 * np.pi * np.arange(n) / n
    v = [(x + r * math.cos(t), y + r * math.sin(t), z) for z in (0, h) for t in a]
    v += [(x, y, 0), (x, y, h)]
    b, top = 2 * n, 2 * n + 1
    t = []
    for i in range(n):
        j = (i + 1) % n
        t += [[i, j, n + j], [i, n + j, n + i], [b, j, i], [top, n + i, n + j]]
    return Mesh(np.array(v, dtype=float), np.array(t))


def cone_on_its_tip(r=10.0, h=20.0, n=48):
    a = 2 * np.pi * np.arange(n) / n
    v = [(r * math.cos(t), r * math.sin(t), h) for t in a] + [(0, 0, 0), (0, 0, h)]
    tip, top = n, n + 1
    t = []
    for i in range(n):
        j = (i + 1) % n
        t += [[tip, j, i], [top, i, j]]
    return Mesh(np.array(v, dtype=float), np.array(t))


def ring_with_hub(x=0.0, gap=0.4):
    """A captive hub: a cylinder inside a ring 10 to 14 mm, 6 high."""
    return merge_meshes([tube(10, 14, 6, x=x), cylinder(10 - gap, 6, x=x)])


def chain_links():
    """A square link lying flat (hole 12 mm, bars 4 wide and 4 high) and an
    arch link standing through its hole over one bar, 0.4 mm clear of it."""
    flat = tube(6 * math.sqrt(2), 10 * math.sqrt(2), 4, n=4, phase=45)
    outline = [(4.5, 0), (5.6, 0), (5.6, 4.4), (14.4, 4.4), (14.4, 0), (15.5, 0),
               (15.5, 6), (4.5, 6)]
    caps = [(0, 1, 2), (0, 2, 7), (7, 2, 3), (7, 3, 6), (3, 4, 5), (3, 5, 6)]
    return merge_meshes([flat, prism(outline, caps, 2, y0=-1)])


def turned_about_y(mesh, degrees):
    a = math.radians(degrees)
    rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0],
                    [-math.sin(a), 0, math.cos(a)]])
    v = mesh.vertices @ rot.T
    return Mesh(v - [0, 0, v[:, 2].min()], mesh.triangles)


def test_a_ring_with_a_captive_hub_is_print_in_place():
    facts = mf.measure(ring_with_hub())
    pip = facts.print_in_place
    assert pip is not None and pip.parts == [2] and len(pip.groups) == 1
    assert pip.gap_min == pytest.approx(0.4, abs=0.03)
    lines = mf.describe(facts)
    assert ("Print-in-place: 2 pieces interlock with a gap of 0.4 mm. Print it as "
            "it is, in one piece; do not split it.") in lines
    assert lines.index("2 separate parts.") + 1 == lines.index(
        mf.print_in_place_sentence(pip))
    assert ascii_only(lines)


def test_chain_links_are_print_in_place():
    pip = mf.measure(chain_links()).print_in_place
    assert pip is not None and pip.parts == [2]
    assert pip.gap_min == pytest.approx(0.4, abs=0.03)


def test_two_groups_of_moving_pieces():
    facts = mf.measure(merge_meshes([ring_with_hub(), ring_with_hub(x=40)]))
    assert len(facts.print_in_place.groups) == 2
    assert ("Print-in-place: 2 groups of moving pieces, gap 0.4 mm. Print it as it "
            "is; do not split it.") in mf.describe(facts)


def test_close_but_not_entangled_or_touching_is_not_print_in_place():
    # Two cubes side by side, 0.3 mm apart: close, but nothing holds them.
    assert mf.measure(merge_meshes([box(10, 10, 10), box(10, 10, 10, x=10.3)])
                      ).print_in_place is None
    # A hub that touches its ring has no clearance: one part when printed.
    assert mf.measure(ring_with_hub(gap=0.0)).print_in_place is None
    # A hub sunk into its ring runs into it.
    assert mf.measure(ring_with_hub(gap=-0.3)).print_in_place is None


def test_text_on_a_plate_and_an_exploded_kit_are_not_print_in_place():
    plate = box(40, 20, 2)
    letters = [box(4, 8, 1, x=4 + 6 * i, y=6, z=2) for i in range(5)]
    assert mf.measure(merge_meshes([plate] + letters)).print_in_place is None
    sunk = [box(4, 8, 1.4, x=4 + 6 * i, y=6, z=1.6) for i in range(5)]
    assert mf.measure(merge_meshes([plate] + sunk)).print_in_place is None
    facts = mf.measure(tnt_kit())
    assert facts.floating and facts.print_in_place is None


def test_print_in_place_is_skipped_for_too_many_pieces(monkeypatch):
    monkeypatch.setattr(mf.inplace, "MAX_PIP_PIECES", 1)
    facts = mf.measure(ring_with_hub())
    assert facts.print_in_place is None
    assert said(facts.piece_notes) == ["Moving parts were not looked for: 2 separate parts "
                                 "are too many to check."]


def test_a_box_on_a_knife_edge_touches_along_an_edge():
    facts = mf.measure(turned_about_y(box(10, 10, 10), 45))
    layer = facts.first_layer
    assert layer.kind == "edge" and layer.islands == 1
    assert layer.width == pytest.approx(0.6, abs=0.01)
    assert layer.length == pytest.approx(10, abs=0.01)
    assert layer.area == pytest.approx(6, abs=0.1) and layer.nothing_in_middle
    lines = mf.describe(facts)
    edge = ("As it is, it touches the bed only along an edge, about 0.6 by 10 mm: it "
            "needs supports (From the bed only) or it will not stick; PrusaSlicer "
            "refuses an object with nothing in its first layer.")
    assert edge in lines
    # The better way up comes first, and the weaker sentence is gone.
    assert "would print better" in lines[lines.index(edge) - 1]
    assert not any("along edges or at points only: brim" in s for s in lines)
    assert ascii_only(lines)


def test_a_cone_on_its_tip_touches_at_a_point():
    facts = mf.measure(cone_on_its_tip())
    assert facts.first_layer.kind == "point"
    assert facts.first_layer.area < 0.1
    assert any("touches the bed only at a point, about 0.3 by 0.3 mm" in s.lower()
               for s in mf.describe(facts))


def test_a_cylinder_on_its_side_and_a_cube_say_nothing_new():
    # A cylinder lying down prints a strip 4.9 mm wide at 0.3 mm, a quarter
    # of its footprint: not certain, so the old sentence stays.
    lying = mf.measure(turned_about_y(cylinder(10, 30), 90))
    assert lying.first_layer.kind == ""
    assert lying.first_layer.share > 0.2
    assert any("along edges or at points only" in s for s in mf.describe(lying))
    cube = mf.measure(box(10, 10, 10))
    assert cube.first_layer.kind == "" and cube.first_layer.share == pytest.approx(1)
    assert cube.print_in_place is None


def test_a_tall_thing_on_a_small_patch_wants_a_brim():
    # A T: a stem 2 wide and 40 high under a bar 30 wide, 4 deep. The stem
    # stands on 8 square mm, under 7 percent of the 30 by 4 footprint.
    outline = [(14, 0), (16, 0), (16, 40), (30, 40), (30, 43), (0, 43), (0, 40),
               (14, 40)]
    caps = [(0, 1, 2), (0, 2, 7), (5, 6, 7), (5, 7, 2), (5, 2, 3), (5, 3, 4)]
    facts = mf.measure(prism(outline, caps, 4))
    assert facts.first_layer.kind == "patch"
    lines = mf.describe(facts)
    patch = ("As it is, it stands on a small patch, about 8 square mm under a model "
             "43 mm tall: a brim (say 5 mm) helps it stay put.")
    assert patch in lines
    assert "would print better" in lines[lines.index(patch) - 1]
    # A post the same size as the stem stands on all of its footprint.
    assert mf.measure(box(2, 4, 40)).first_layer.kind == ""


def test_print_in_place_and_first_layer_survive_the_cache(tmp_path):
    threemf = mf
    stl = threemf.write_stl(tmp_path / "ring.stl", ring_with_hub())
    cache = tmp_path / "facts.json"
    first = mf.cached_facts(stl, cache)
    again = mf.cached_facts(stl, cache)
    assert isinstance(again.print_in_place, mf.PrintInPlace)
    assert isinstance(again.first_layer, mf.FirstLayer)
    assert again.print_in_place == first.print_in_place
    assert mf.describe(again) == mf.describe(first)
