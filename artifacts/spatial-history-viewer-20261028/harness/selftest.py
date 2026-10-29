#!/usr/bin/env python3
"""Self-test for the read-only spatial-history viewer.

Three kinds of check, kept apart on purpose:

1. **Real captures** — for each checked-in `.json.gz`, every layer the capture has content
   for must appear as a `<g data-group=...>` in the rendered page, and the number of marks
   in that group must equal the number of rows in the field it comes from.
2. **Provenance** — the page must carry the seed, the window epoch, the tick range and the
   dropped-event count from the capture, not values typed into the viewer.
3. **Ambiguity fixture** — a hand-built capture whose event rows use the recorder's own
   field names, containing one ambiguous meal and one unattributed disappearance. This is a
   *rendering test*, clearly labelled as such: no checked-in real capture contains an
   ambiguous event (three windows were searched and none did), so the mark is exercised here
   rather than pretended to have occurred in the world.

Usage:
    python selftest.py            # exits non-zero on any failure
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import spatial_viewer  # noqa: E402

CAPTURES = HERE.parent / "captures"


def capture_files() -> List[Path]:
    return sorted(CAPTURES.glob("*.json.gz"))


def marks_in_group(page: str, group: str) -> int:
    match = re.search(rf'<g data-group="{group}">(.*?)</g>', page, re.S)
    if match is None:
        return -1
    body = match.group(1)
    return body.count("<circle") + body.count("<line") + body.count("<rect") + body.count("<text")


def expected_marks(payload: Dict[str, Any], group: str) -> int:
    categories = payload["categories"]
    if group == "activity":
        return len(categories["actor_activity"]["cells"])
    if group == "routes":
        return len(payload.get("routes") or [])
    if group == "availability":
        # one ring + one count label per cell with an arrival
        return 2 * len(categories["resource_availability"]["cells"])
    if group == "use":
        # one disc + one count label per cell with consumption
        return 2 * len(categories["resource_use"]["cells"])
    if group == "objects":
        # arrivals and departures are single circles; each family cell is a square + a letter
        return (len(categories["object_history"]["arrived"])
                + len(categories["object_history"]["departed"])
                + 2 * len(categories["family"]["cells"]))
    if group == "caretaker":
        # one square + one letter per cell
        return 2 * len(categories["caretaker_activity"]["cells"])
    if group == "gathering":
        return 2 * len(payload.get("gathering") or [])
    if group == "ambiguity":
        ambiguous = [e for e in payload.get("events") or [] if e.get("ambiguous")]
        unattributed = [e for e in payload.get("events") or []
                        if e.get("actor_id") is None and e.get("kind") == "object_movement"
                        and e.get("cause") == "unattributed"]
        return len(ambiguous) + len(unattributed)
    raise AssertionError(f"unknown group {group}")


def check_real_capture(path: Path) -> List[str]:
    failures: List[str] = []
    payload = json.loads(gzip.decompress(path.read_bytes()).decode())
    page = spatial_viewer.render(payload, "selftest")
    window = payload["window"]

    # provenance must come from the capture itself
    for key, label in (("seed", "seed"), ("epoch", "window epoch")):
        value = window.get(key)
        if value is not None and str(value) not in page:
            failures.append(f"{path.name}: provenance {label}={value} missing from the page")
    for key in ("first_tick", "last_tick", "events_dropped"):
        value = window.get(key)
        if value is not None and str(value) not in page:
            failures.append(f"{path.name}: provenance {key}={value} missing from the page")

    for group, label in spatial_viewer.LAYERS:
        want = expected_marks(payload, group)
        got = marks_in_group(page, group)
        if want == 0:
            continue  # nothing in this capture uses the layer; the group may be empty
        if got != want:
            failures.append(f"{path.name}: layer {label} drew {got} marks, expected {want}")

    # a layer the capture has no content for must not invent marks
    for group, _ in spatial_viewer.LAYERS:
        if expected_marks(payload, group) == 0 and marks_in_group(page, group) > 0:
            failures.append(f"{path.name}: layer {group} drew marks for an empty field")
    return failures


def fixture_ambiguous() -> Dict[str, Any]:
    """A hand-built capture using the recorder's own field names (rendering test only)."""
    return {
        "schema": "mochi-spatial-history-v1",
        "grid": {"cell": 1.0},
        "window": {"epoch": 7, "seed": 0, "first_tick": 10, "last_tick": 20,
                   "events_recorded": 3, "events_retained": 3, "events_dropped": 0},
        "categories": {
            "actor_activity": {"cells": [{"cell": [3, 12], "centre": [3.5, 12.5],
                                          "count": 10, "distinct_actors": 2}]},
            "resource_availability": {"cells": []},
            "resource_use": {"cells": [{"cell": [3, 12], "centre": [3.5, 12.5],
                                        "count": 1, "distinct_actors": 2}],
                             "nutrition_consumed": 0.4},
            "object_history": {"arrived": [], "departed": []},
            "caretaker_activity": {"cells": []},
            "family": {"cells": []},
        },
        "routes": [],
        "gathering": [{"cell": [3, 12], "centre": [3.5, 12.5], "distinct_actors": 2,
                       "actor_decisions": 10, "actors": ["mochi-1", "mochi-2"]}],
        "events": [
            {"kind": "resource_use", "epoch": 7, "tick": 12, "cell": [3, 12],
             "position": {"x": 3.2, "y": 12.4}, "actor_id": None, "ambiguous": True,
             "candidate_actors": ["mochi-1", "mochi-2"], "subject_id": "red_berry_4",
             "nutrition": 0.4, "source": "ambiguous"},
            {"kind": "object_movement", "epoch": 7, "tick": 15, "cell": [4, 12],
             "position": {"x": 4.0, "y": 12.3}, "actor_id": None, "cause": "unattributed",
             "arrived": False, "departed": True, "subject_id": "green_herb"},
            {"kind": "actor_activity", "epoch": 7, "tick": 16, "cell": [3, 12],
             "position": {"x": 3.4, "y": 12.2}, "actor_id": "mochi-1", "verb": "approach"},
        ],
    }


def check_ambiguity_fixture() -> List[str]:
    failures: List[str] = []
    payload = fixture_ambiguous()
    page = spatial_viewer.render(payload, "ambiguity fixture")
    group_body = re.search(r'<g data-group="ambiguity">(.*?)</g>', page, re.S)
    if group_body is None:
        return ["ambiguity fixture: no ambiguity group rendered"]
    body = group_body.group(1)
    if "?" not in body:
        failures.append("ambiguity fixture: ambiguous meal is not marked with '?'")
    if "!" not in body:
        failures.append("ambiguity fixture: unattributed disappearance is not marked with '!'")
    # the ambiguous event must not be drawn as if it belonged to one creature
    if "mochi-1" in body or "mochi-2" in body:
        failures.append("ambiguity fixture: an ambiguous event was assigned to one actor")
    return failures


def check_no_writes() -> List[str]:
    """The viewer must not mention any command, spawn or mutation route."""
    source = (HERE / "spatial_viewer.py").read_text()
    forbidden = ("dispatch_command", "session.step", "spawn_entity", "hand_feed", "population")
    return [f"viewer source mentions {token!r}" for token in forbidden if token in source]


def main() -> int:
    failures: List[str] = []
    files = capture_files()
    if len(files) < 2:
        failures.append(f"expected at least two real captures, found {len(files)}")
    for path in files:
        failures.extend(check_real_capture(path))
    failures.extend(check_ambiguity_fixture())
    failures.extend(check_no_writes())

    if failures:
        print("FAIL")
        for failure in failures:
            print(" -", failure)
        return 1
    print(f"OK: {len(files)} real captures rendered, ambiguity fixture rendered, "
          f"no mutation routes in the viewer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
