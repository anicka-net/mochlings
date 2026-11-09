#!/usr/bin/env python3
"""Package the assembled explanation document inside the Godot resource tree.

An exported Godot game can only read files that were imported into the project,
so the runtime registry cannot live only under `artifacts/`. This script copies
the authoritative document, byte for byte, to

    terrarium/art/guides/living-lab/explanation_events.json

and records the sha256 of both copies. It never edits the content: the rendered
strings have exactly one source (`assemble_fixture_events.py`), and the packaged
file is a verified copy rather than a second registry that could drift.

Usage:
    package_registry.py            # write the packaged copy
    package_registry.py --check    # fail if the packaged copy differs
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "explanation_events.json"
REPO = HERE.parents[2]
PACKAGED = REPO / "terrarium" / "art" / "guides" / "living-lab" / "explanation_events.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str]) -> int:
    check = "--check" in argv[1:]
    if not SOURCE.exists():
        print(f"missing {SOURCE}; run assemble_fixture_events.py first")
        return 1
    src = SOURCE.read_bytes()
    if check:
        if not PACKAGED.exists():
            print(f"MISSING packaged copy {PACKAGED}")
            return 1
        if PACKAGED.read_bytes() != src:
            print(f"DRIFT: packaged copy differs from {SOURCE}")
            print(f"  source   sha256 {_sha(SOURCE)}")
            print(f"  packaged sha256 {_sha(PACKAGED)}")
            return 1
        print(f"OK: packaged copy is byte-identical (sha256 {_sha(SOURCE)})")
        return 0
    PACKAGED.parent.mkdir(parents=True, exist_ok=True)
    PACKAGED.write_bytes(src)
    print(f"wrote {PACKAGED}")
    print(f"  sha256 {_sha(SOURCE)} (identical to {SOURCE.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
