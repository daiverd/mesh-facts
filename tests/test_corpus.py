# SPDX-License-Identifier: GPL-3.0-or-later
"""Real meshes say what they said when expected.json was written (see
tests/data/README.md)."""

import json
from pathlib import Path

import pytest

import mesh_facts

DATA = Path(__file__).resolve().parent / "data"
EXPECTED = json.loads((DATA / "expected.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_says_the_same(name):
    path = DATA / name
    facts = mesh_facts.measure(path, name=path.stem)
    assert mesh_facts.describe(facts) == EXPECTED[name]["describe"]
    assert mesh_facts.headline(facts) == EXPECTED[name]["headline"]
    assert all(line.isascii() for line in EXPECTED[name]["describe"])
