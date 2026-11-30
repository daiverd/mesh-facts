# SPDX-License-Identifier: GPL-3.0-or-later
"""The plain Printer and fits(): a bounding-box check of one copy."""

from pathlib import Path

import numpy as np
import pytest

import mesh_facts as mf

DATA = Path(__file__).resolve().parent / "data"


def box(w, d, h):
    corners = np.array([[x, y, z] for z in (0, h) for y in (0, d) for x in (0, w)], float)
    faces = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4),
             (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
    return mf.Mesh(corners, np.array(faces))


ENDER = mf.Printer(220, 220, 250, nozzle=0.4, name="ender3-v2")


def test_fits_and_says_the_room_used():
    fit = mf.fits(mf.measure(box(52, 30, 12)), ENDER)
    assert fit.fits and fit.problems == []
    assert mf.fit_sentence(fit) == "Fits on ender3-v2: uses 52 by 30 of its 220 by 220 mm bed."


def test_too_wide_deep_and_tall_are_all_said():
    fit = mf.fits(box(300, 230, 260), ENDER)
    assert not fit.fits and fit.too_tall
    assert fit.problems == ["too tall: 260 of 250 mm", "300 mm wide, the bed is 220",
                            "230 mm deep, the bed is 220"]
    assert mf.headline(mf.measure(box(300, 230, 260)), fit) == (
        "300 by 230 by 260 mm, does not fit on ender3-v2: too tall")


def test_a_brim_counts_on_both_sides():
    with_brim = mf.Printer(100, 100, brim=5, name="small")
    assert mf.fits(box(90, 90, 10), with_brim).fits
    fit = mf.fits(box(95, 50, 10), with_brim)
    assert fit.problems == ["105 mm wide with its brim, the bed is 100"]


def test_no_height_given_means_no_height_check():
    assert mf.fits(box(10, 10, 999), mf.Printer(220, 220)).fits


def test_3dmakes_inverted_pyramid_is_turned_as_3dmake_turns_it():
    """3DMake's fixture comes with its Tweaker-3 result, the pyramid upside
    down; the library suggests the same turn."""
    facts = mf.measure(DATA / "3dmake" / "inverted_pyramid.stl")
    [way] = facts.ways_up
    assert way.words == "upside down"
    oriented = mf.measure(DATA / "3dmake" / "inverted_pyramid-oriented.stl")
    assert oriented.size == pytest.approx(facts.size)
    assert oriented.contact == "flat" and oriented.ways_up == []
