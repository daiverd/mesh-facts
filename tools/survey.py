# SPDX-License-Identifier: GPL-3.0-or-later
"""How often each kind of sentence is said over a folder of real files,
with a few examples of each (reading only):

    uv run python tools/survey.py ~/src/3d-experiments/stl ~/src/3d-experiments/library
"""

import collections
import sys
import time
from pathlib import Path

import mesh_facts as mf

SUFFIXES = {".stl", ".3mf", ".obj"}
MAX_BYTES = 20 * 1024 * 1024
KINDS = {"flattest": "The flattest overhang", "lever": "Tall for its foot",
         "flat side": "Its largest flat side", "placed": "The file places it",
         "sunk": "The file sinks it"}


def main(roots):
    counts, examples, files = collections.Counter(), collections.defaultdict(list), 0
    started = time.perf_counter()
    for root in roots:
        for path in sorted(Path(root).rglob("*")):
            if path.suffix.lower() not in SUFFIXES or path.stat().st_size > MAX_BYTES:
                continue
            try:
                said = mf.describe(mf.measure(path))
            except Exception:  # noqa: BLE001 - unreadable files are not counted
                continue
            files += 1
            for kind, start in KINDS.items():
                for s in said:
                    if s.startswith(start):
                        counts[kind] += 1
                        if len(examples[kind]) < 6:
                            examples[kind].append(f"{path.name}: {s}")
    print(f"{files} files, {time.perf_counter() - started:.0f} s")
    for kind in KINDS:
        print(f"{kind}: {counts[kind]}")
        for e in examples[kind]:
            print("   ", e)


if __name__ == "__main__":
    main(sys.argv[1:])
