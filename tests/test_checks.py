# SPDX-License-Identifier: GPL-3.0-or-later
"""The facts after AccessSlice: the largest flat side, the flattest
overhang, the lever rule, outlines and the gap between them, a 3MF placed
off the bed, and printing one object at a time."""

import math
from pathlib import Path

import numpy as np
import pytest

import mesh_facts as mf
from mesh_facts.mesh import _index

DATA = Path(__file__).parent / "data"


def box(w, d, h, x=0.0, y=0.0, z=0.0):
    return mf.box_mesh((w, d, h)).moved([x, y, z])


def wedge(tilt_deg=30.0, w=20.0, d=10.0, h=20.0):
    """A block on a w-wide base whose left side leans out over the bed: its
    underside faces down at ``tilt_deg`` from flat."""
    reach = h / math.tan(math.radians(tilt_deg))
    return _prism([(0, 0), (w, 0), (w, h), (-reach, h)], d)


def _prism(profile, depth):
    from shapely import Polygon, constrained_delaunay_triangles, get_parts
    poly = Polygon(profile)
    soup = []
    for tri in get_parts(constrained_delaunay_triangles(poly)):
        c = np.asarray(tri.exterior.coords)[:3]
        e1, e2 = c[1] - c[0], c[2] - c[0]
        if e1[0] * e2[1] - e1[1] * e2[0] < 0:
            c = c[::-1]
        front = np.column_stack([c[:, 0], np.zeros(3), c[:, 1]])
        back = np.column_stack([c[:, 0], np.full(3, depth), c[:, 1]])
        soup += [front[::-1], back]
    ring = np.asarray(poly.exterior.coords)
    if Polygon(profile).exterior.is_ccw is False:
        ring = ring[::-1]
    for a, b in zip(ring[:-1], ring[1:]):
        a0, b0 = [a[0], 0, a[1]], [b[0], 0, b[1]]
        a1, b1 = [a[0], depth, a[1]], [b[0], depth, b[1]]
        soup += [[a0, b0, b1], [a0, b1, a1]]
    mesh = _index(np.asarray(soup, dtype=float))
    if mf.measure(mesh).inside_out:                  # wound the other way round
        mesh = mf.Mesh(mesh.vertices, mesh.triangles[:, ::-1])
    facts = mf.measure(mesh)
    assert facts.watertight and not facts.inside_out
    return mesh


# --- The largest flat side -------------------------------------------------

def test_a_plate_lying_flat_has_its_largest_side_on_the_bed():
    flat = mf.largest_flat_side(box(60, 40, 3))
    assert flat.on_bed and flat.area == pytest.approx(2400)
    assert {round(flat.width), round(flat.depth)} == {60, 40}


def test_a_plate_on_edge_names_its_largest_side():
    plate = box(60, 3, 40)                 # standing on a 60 by 3 edge
    facts = mf.measure(plate)
    assert not facts.largest_flat.on_bed
    assert facts.largest_flat.area == pytest.approx(2400)
    assert abs(facts.largest_flat.normal[1]) == pytest.approx(1)
    # Asked for, not volunteered: describe() leaves it to the way-up check.
    assert not any(s.startswith("Its largest flat side") for s in mf.describe(facts))


def test_the_flat_side_sentence_says_how_it_would_lie():
    flat = mf.FlatSide(area=2400, normal=(0.0, 0.0, 1.0), width=60, depth=40)
    assert mf.flat_side_sentence(flat) == ("Its largest flat side, 60 by 40 mm, "
                                           "would lie on the bed upside down.")


def test_a_flat_side_is_only_said_when_large_and_not_down():
    from mesh_facts.checks import flat_side_worth_saying
    side = mf.FlatSide(area=500, normal=(1.0, 0, 0), width=25, depth=20)
    assert flat_side_worth_saying(side, surface_area=3000, contact_area=100)
    assert not flat_side_worth_saying(side, surface_area=3000, contact_area=400)
    assert not flat_side_worth_saying(side, surface_area=30000, contact_area=10)
    side.on_bed = True
    assert not flat_side_worth_saying(side, surface_area=3000, contact_area=100)


# --- The flattest overhang ---------------------------------------------------

def test_a_t_shape_has_a_flat_overhang():
    t = mf.merge_meshes([box(10, 10, 20, x=10), box(30, 10, 5, z=20)])
    facts = mf.measure(t)
    assert facts.overhang_flattest == pytest.approx(0, abs=0.01)
    assert "The flattest overhang faces straight down." in mf.describe(facts)


def test_a_leaning_underside_is_said_in_degrees():
    facts = mf.measure(wedge(tilt_deg=30))
    assert facts.overhang_flattest == pytest.approx(30)
    assert mf.overhang_report(wedge(tilt_deg=30)).flattest == pytest.approx(30)
    assert "The flattest overhang is 30 degrees from flat." in mf.describe(facts)
    assert mf.flattest_sentence(30.4) == "The flattest overhang is 30 degrees from flat."


def test_no_overhang_no_flattest():
    facts = mf.measure(box(20, 20, 20))
    assert facts.overhang_flattest is None
    assert not any("flattest" in s for s in mf.describe(facts))


def test_overhang_report_at_a_slicers_threshold():
    # One connected T (the report knows no pieces, as AccessSlice's does not).
    t = _prism([(10, 0), (20, 0), (20, 20), (30, 20), (30, 25), (0, 25), (0, 20),
                (10, 20)], 10)
    report = mf.overhang_report(t, angle=45)
    assert report.area == pytest.approx(200)          # two 10 by 10 wings
    assert report.flattest == pytest.approx(0, abs=0.01)
    assert report.lowest == pytest.approx(20) and report.highest == pytest.approx(20)
    assert report.contact == pytest.approx(100)
    # At 0 degrees nothing counts: only faces flatter than flat would.
    assert mf.overhang_report(t, angle=0).area == 0


# --- The lever rule ----------------------------------------------------------

def test_a_tall_pillar_on_a_small_foot_breaks_the_lever_rule():
    facts = mf.measure(box(8, 8, 90))              # 90 / 8 = 11 times
    assert facts.lever == pytest.approx(90 / 8)
    sentence = next(s for s in mf.describe(facts) if s.startswith("Tall for its foot"))
    assert sentence.startswith("Tall for its foot: 90 mm high on 64 square mm, about 11 times")


def test_a_sturdy_block_and_a_short_one_say_nothing():
    assert mf.measure(box(20, 20, 60)).lever is None    # 3 times
    assert mf.measure(box(1, 1, 9)).lever is None       # under 10 mm
    assert mf.lever_ratio(80, 100) is None              # exactly 8: the rule's edge
    assert mf.lever_ratio(81, 100) == pytest.approx(8.1)


def test_the_lever_ratio_survives_scaling_and_the_cache(tmp_path):
    facts = mf.measure(box(8, 8, 90))
    assert mf.scaled(facts, 50).lever == pytest.approx(facts.lever)
    again = mf.facts_from_dict(mf.facts_to_dict(facts))
    assert again.lever == facts.lever
    assert again.largest_flat == facts.largest_flat
    assert again.centre == facts.centre and again.floor_z == facts.floor_z


# --- Where the file puts it --------------------------------------------------

def test_the_centre_and_floor_are_the_files():
    facts = mf.measure(box(10, 20, 30, x=5, y=-5, z=2))
    assert facts.centre == pytest.approx([10, 5, 17])
    assert facts.floor_z == pytest.approx(2)


def test_a_3mf_placed_above_the_bed_is_said(tmp_path):
    from test_mesh_facts import write_3mf
    up = write_3mf(tmp_path / "up.3mf", [box(10, 10, 10, z=3)])
    said = mf.describe(mf.measure(up))
    assert ("The file places it 3 mm above the bed; most slicers set it down, but "
            "one that keeps the placing prints the first layers in the air.") in said
    sunk = write_3mf(tmp_path / "sunk.3mf", [box(10, 10, 10, z=-2)])
    assert any(s.startswith("The file sinks it 2 mm into the bed")
               for s in mf.describe(mf.measure(sunk)))
    level = write_3mf(tmp_path / "level.3mf", [box(10, 10, 10, z=0.3)])
    assert not any(s.startswith("The file") for s in mf.describe(mf.measure(level)))


def test_an_stl_away_from_the_bed_says_nothing_of_it(tmp_path):
    path = mf.write_stl(tmp_path / "high.stl", box(10, 10, 10, z=50))
    assert not any(s.startswith("The file") for s in mf.describe(mf.measure(path)))


# --- Outlines from above -----------------------------------------------------

def test_outline_area_and_gaps():
    a, b = box(10, 10, 5), box(10, 10, 5, x=25)
    assert mf.outline_area(a) == pytest.approx(100)
    assert mf.outline_gap(a, b) == pytest.approx(15)
    assert mf.outline_gap(a, box(10, 10, 5, x=5)) == 0          # overlapping
    assert mf.outline_gap(a, box(2, 2, 5, x=4, y=4)) == 0       # inside
    # Corner to corner on the diagonal: the outlines, not the boxes.
    diamond = [[0, -5], [5, 0], [0, 5], [-5, 0]]
    far = [[20, 20], [25, 20], [25, 25], [20, 25]]
    assert mf.outline_gap(diamond, far) == pytest.approx(math.hypot(17.5, 17.5), abs=0.01)


def test_crossing_outlines_touch():
    bar = [[0, 4], [20, 4], [20, 6], [0, 6]]
    post = [[9, 0], [11, 0], [11, 10], [9, 10]]
    assert mf.outline_gap(bar, post) == 0


# --- One object at a time ----------------------------------------------------

PRINTER = mf.Printer(bed_width=256, bed_depth=256, max_height=250, name="x1c",
                     lid_clearance=120, rod_clearance=26, rod_distance=0,
                     clearance_radius=40)


def test_too_tall_for_the_lid():
    [clash] = mf.one_at_a_time([("vase", box(30, 30, 150))], PRINTER)
    assert clash.kind == "lid"
    assert mf.clash_sentence(clash).startswith(
        "vase is 150 mm tall: printing one object at a time allows 120 mm")


def test_two_tall_objects_in_one_band_hit_the_rod():
    items = [("a", box(20, 20, 40, x=0, y=0)), ("b", box(20, 20, 30, x=100, y=10))]
    clashes = mf.one_at_a_time(items, PRINTER)
    assert [c.kind for c in clashes] == ["rod"]
    assert mf.clash_sentence(clashes[0]).startswith(
        "a and b are both taller than the 26 mm under the gantry rod (40 and 30 mm)")


def test_a_tall_object_with_a_short_one_beside_it_prints_last():
    items = [("tower", box(20, 20, 40)), ("coin", box(20, 20, 3, x=100)),
             ("far", box(20, 20, 3, x=100, y=150))]
    [clash] = mf.one_at_a_time(items, PRINTER)
    assert clash.kind == "rod_last" and clash.others == ["coin"]
    assert "unless tower is printed last" in mf.clash_sentence(clash)


def test_objects_closer_than_the_clearance_radius():
    items = [("a", box(20, 20, 3)), ("b", box(20, 20, 3, x=30))]
    [clash] = mf.one_at_a_time(items, PRINTER)
    assert clash.kind == "radius" and clash.gap == pytest.approx(10)
    assert mf.clash_sentence(clash).startswith(
        "a and b are 10 mm apart; printed one at a time they need 40 mm")


def test_a_printer_without_clearances_checks_nothing():
    plain = mf.Printer(bed_width=256, bed_depth=256)
    assert mf.one_at_a_time([("a", box(20, 20, 300)), ("b", box(5, 5, 300, x=21))],
                            plain) == []
