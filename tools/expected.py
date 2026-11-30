# SPDX-License-Identifier: GPL-3.0-or-later
"""Write tests/data/expected.json: what the library says about each test mesh."""

import json
from pathlib import Path

import mesh_facts

DATA = Path(__file__).resolve().parent.parent / "tests" / "data"


def said(path: Path) -> dict:
    facts = mesh_facts.measure(path, name=path.stem)
    return {"describe": mesh_facts.describe(facts), "headline": mesh_facts.headline(facts)}


def main():
    out = {p.relative_to(DATA).as_posix(): said(p)
           for p in sorted(DATA.rglob("*.stl"))}
    (DATA / "expected.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{len(out)} files")


if __name__ == "__main__":
    main()
