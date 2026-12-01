# mesh-facts

Facts about a 3D-printable object from its mesh, in numbers and in plain
words. Made for blind and low-vision makers first: everything a preview
picture shows is also said as short ASCII sentences a screen reader reads
well.

```python
import mesh_facts

facts = mesh_facts.measure("keychain.stl")
for sentence in mesh_facts.describe(facts):
    print(sentence)

printer = mesh_facts.Printer(bed_width=350, bed_depth=350, max_height=345, name="sv08")
print(mesh_facts.headline(facts, mesh_facts.fits(facts, printer)))
```

## What it says

- Size, volume, surface area, an upper bound on weight.
- Mesh problems: holes (open edges), non-manifold edges, empty faces,
  inside out.
- How many separate pieces, and any that start above the bed with nothing
  under them.
- A piece hidden inside another (a second colour's part, which one
  filament merges away).
- Print-in-place: pieces that interlock with a small gap, said only when
  certain.
- What the first layer actually prints: a flat base, a thin edge, a point,
  or a small patch under a tall model.
- Overhangs: how much and at what heights.
- A clearly better way up, in words ("upside down", "on its left side").
- The flattest overhang ("faces straight down", "30 degrees from flat"),
  and an overhang report at any slicer's support angle.
- A tall part on a small foot (the lever rule), and a 3MF that places its
  object above or below the bed.
- The largest flat side, the outline from above and its area, and the gap
  between two outlines.
- Whether it fits a printer, from a plain description of the printer, and
  what the printhead would hit printing objects one at a time (lid, gantry
  rod, clearance radius).
- Silhouettes from any side and cuts through it, in words ("one area, 20 by
  20 mm, with one hole"), and a printable tactile plate of silhouettes.

Several of these come from AccessSlice
(github.com/Accessible3D-Edis/AccessSlice) and 3DMake
(github.com/tdeck/3dmake), both GPL-3: their ideas and thresholds, our
code.

## Files it reads

STL (binary and ASCII), OBJ (stood upright when it was saved with Y up),
3MF (every object as the file places it, Bambu Studio, OrcaSlicer and
PrusaSlicer projects included; modifiers and support blockers left out),
and STEP (meshed by OpenCASCADE at the slicers' own tolerances).

## Install

```
pip install mesh-facts
```

numpy is the only dependency. Python 3.10 or newer. Extras:
`mesh-facts[shapes]` (shapely) for silhouettes and cuts,
`mesh-facts[step]` (cascadio) for STEP files, `mesh-facts[full]` for both.

## Status

Early. The code comes from the fab / rusty-razor print pipeline, where it
has been checked on hundreds of real files; it is being made into a
library of its own. Planned: thin walls, features too small to print,
tipping, holes and handles, bridges.

## Licence

GPL-3.0-or-later. See `LICENSE`.
