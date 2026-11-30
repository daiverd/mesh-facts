# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare mesh_facts with fab.mesh_facts on real files (reading only).

Run from a checkout of 3d-experiments, with this library on the path:

    cd ~/src/3d-experiments
    PYTHONPATH=../mesh-facts/src uv run python ../mesh-facts/tools/parity.py stl library

Each file is measured by both; their facts (as JSON) and their sentences
must be equal. Prints one line per difference and a summary.
"""

import json
import sys
import time
from pathlib import Path

import mesh_facts as lib
from fab import mesh_facts as fab

SUFFIXES = {".stl", ".3mf", ".obj"}
MAX_BYTES = 20 * 1024 * 1024


def files(roots):
    for root in roots:
        for path in sorted(Path(root).rglob("*")):
            if path.suffix.lower() in SUFFIXES and path.stat().st_size <= MAX_BYTES:
                yield path


def main(roots):
    same = differ = failed = 0
    started = time.perf_counter()
    for path in files(roots):
        try:
            ours = fab.measure(path, name=path.stem)
        except Exception as exc:  # noqa: BLE001 - a file fab cannot read
            try:
                lib.measure(path, name=path.stem)
                print(f"DIFF {path}: fab fails ({exc}), the library does not")
                differ += 1
            except Exception:  # noqa: BLE001
                failed += 1
            continue
        theirs = lib.measure(path, name=path.stem)
        # Notes are codes here and English in fab: compared as sentences.
        a_dict, b_dict = fab.facts_to_dict(ours), lib.facts_to_dict(theirs)
        notes_a, notes_b = a_dict.pop("piece_notes"), b_dict.pop("piece_notes")
        a = json.dumps([a_dict, notes_a], sort_keys=True)
        del notes_b
        b = json.dumps([b_dict, [lib.note_sentence(n) for n in theirs.piece_notes]],
                       sort_keys=True)
        if a != b or fab.describe(ours) != lib.describe(theirs):
            print(f"DIFF {path}")
            differ += 1
        else:
            same += 1
    print(f"{same} same, {differ} different, {failed} unreadable by both, "
          f"{time.perf_counter() - started:.0f} s")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["stl"]))
