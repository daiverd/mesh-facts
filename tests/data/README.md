# Test meshes

- `ours/`: models made by the generators of the 3d-experiments project
  (David Sexton): RabbetBox (`box_with_rabbet`, `lid`), CardBox, Heart,
  Star, VaseTray, MazePlate, PolyBox (`lid_with_8_sides-50`), Teardrop;
  `box_with_hole-20x10x5.step`, a CadQuery box with a 4 mm hole (STEP).
  GPL-3.0-or-later with this library.
- `3dmake/`: `hexagon.stl`, `inverted_pyramid.stl` (and its Tweaker-3 result
  `inverted_pyramid-oriented.stl`), `upright_T.stl` from
  3DMake's `test_fixtures` (https://github.com/tdeck/3dmake, commit
  396680a), by Troy Deck and contributors, GPL-3.0.

`expected.json` is what the library says about each file (its sentences
and headline). It was checked equal to fab's `mesh_facts` (the code this
library came from) with `tools/parity.py`. Regenerate it with
`uv run python tools/expected.py` only when a change in what is said is
intended, and say why in the commit.
