# SPDX-License-Identifier: GPL-3.0-or-later
"""Silhouettes, cuts and the tactile plate (after 3DMake), and STEP files."""

from pathlib import Path

import numpy as np
import pytest

import mesh_facts as mf

pytest.importorskip("shapely")

DATA = Path(__file__).parent / "data"


def box(w, d, h, x=0.0, y=0.0, z=0.0):
    return mf.box_mesh((w, d, h)).moved([x, y, z])


def ring(outer=20.0, inner=10.0, h=5.0):
    """A square ring: four bars round a square hole."""
    t = (outer - inner) / 2
    return mf.merge_meshes([box(outer, t, h), box(outer, t, h, y=outer - t),
                            box(t, inner, h, y=t), box(t, inner, h, x=outer - t, y=t)])


def test_each_view_sees_the_right_sides():
    b = box(30, 20, 10)
    sizes = {v: mf.shape_facts(mf.silhouette(b, v)) for v in mf.VIEWS}
    assert (sizes["top"]["width"], sizes["top"]["height"]) == pytest.approx((30, 20))
    assert (sizes["front"]["width"], sizes["front"]["height"]) == pytest.approx((30, 10))
    assert (sizes["left"]["width"], sizes["left"]["height"]) == pytest.approx((20, 10))
    assert sizes["top"]["area"] == pytest.approx(600)


def test_a_ring_from_the_top_keeps_its_hole():
    numbers = mf.shape_facts(mf.silhouette(ring(), "top"))
    assert numbers["areas"] == 1 and numbers["holes"] == 1
    assert numbers["area"] == pytest.approx(400 - 100)
    assert mf.shape_sentence(numbers, "Seen from the top") == (
        "Seen from the top: one area, 20 by 20 mm, 300 square mm, with one hole.")
    # From the front the hole is hidden behind the front bar.
    assert mf.shape_facts(mf.silhouette(ring(), "front"))["holes"] == 0


def test_left_and_right_are_mirror_images():
    lop = mf.merge_meshes([box(10, 30, 5), box(10, 5, 20)])   # a post at the front
    left, right = mf.silhouette(lop, "left"), mf.silhouette(lop, "right")
    # Standing at the left, the front is on the right of the page.
    assert left.bounds[2] == pytest.approx(0) and right.bounds[0] == pytest.approx(0)


def test_an_unknown_view_is_refused():
    with pytest.raises(ValueError, match="no view called 'side'"):
        mf.silhouette(box(1, 1, 1), "side")


def test_a_cut_through_a_ring_has_a_hole():
    cut = mf.cross_section(ring(), z=2.5)
    numbers = mf.shape_facts(cut)
    assert numbers["holes"] == 1 and numbers["area"] == pytest.approx(300)
    assert mf.shape_sentence(numbers, "Cut 2.5 mm up").startswith("Cut 2.5 mm up: one area")


def test_a_cut_through_two_posts_is_two_areas_and_misses_above():
    posts = mf.merge_meshes([box(5, 5, 20), box(5, 5, 20, x=15)])
    numbers = mf.shape_facts(mf.cross_section(posts, z=10))
    assert numbers["areas"] == 2 and numbers["area"] == pytest.approx(50)
    assert numbers["width"] == pytest.approx(20)
    assert mf.shape_sentence(numbers, "Cut 10 mm up") == (
        "Cut 10 mm up: 2 separate areas, 20 by 5 mm across, 50 square mm.")
    assert mf.shape_facts(mf.cross_section(posts, z=30))["areas"] == 0
    assert mf.shape_sentence(mf.shape_facts(mf.cross_section(posts, z=30)),
                             "Cut 30 mm up") == "Cut 30 mm up: nothing."


def test_a_cut_through_any_plane():
    b = box(30, 20, 10)
    cut = mf.cross_section(b, origin=(15, 10, 5), normal=(1, 0, 0), right=(0, 1, 0))
    numbers = mf.shape_facts(cut)
    assert (numbers["width"], numbers["height"]) == pytest.approx((20, 10))


def test_the_tactile_plate_lays_out_three_silhouettes():
    b = box(30, 20, 10)
    plate = mf.silhouette_plate(b)
    facts = mf.measure(plate)
    assert facts.watertight and not facts.inside_out
    assert facts.height == pytest.approx(0.6)
    assert facts.parts == 3
    # Front 30 x 10 in the middle, left 20 x 10 to its left, top 30 x 20
    # above it, 10 mm apart: 20 + 10 + 30 wide, 10 + 10 + 20 deep.
    assert (facts.width, facts.depth) == pytest.approx((60, 40))
    assert facts.volume == pytest.approx((300 + 200 + 600) * 0.6)


def test_extrude_keeps_holes():
    solid = mf.extrude(mf.silhouette(ring(), "top"), 1.0)
    facts = mf.measure(solid)
    assert facts.watertight and facts.volume == pytest.approx(300)


def test_a_step_file_is_meshed():
    pytest.importorskip("cascadio")
    facts = mf.measure(DATA / "ours" / "box_with_hole-20x10x5.step")
    assert facts.size == pytest.approx((20, 10, 5))
    assert facts.watertight and facts.parts == 1
    assert facts.volume == pytest.approx(1000 - np.pi * 4 * 5, rel=0.01)


def test_a_missing_step_file_is_said(tmp_path):
    pytest.importorskip("cascadio")
    with pytest.raises(FileNotFoundError):
        mf.read_step(tmp_path / "none.step")
