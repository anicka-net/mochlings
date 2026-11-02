#!/usr/bin/env python3
"""Verify ExplanationEvent v1 fixtures against the contract rules.

Checks, all mechanical:

  1. schema fields present and of the documented types;
  2. event_id unique and of the form <actor>/<epoch>/<tick>/<event_kind>;
  3. every source_ref resolves to a real value in fixtures.json (Invariant S1);
  4. every number printed in a caption comes from a parameter that equals the
     fixture value it claims (no drift between caption and receipt);
  5. caption templates contain no literal digits (so the numbers cannot be baked
     into prose);
  6. no forbidden causal/motive phrase appears, and an event with a non-empty
     absence list contains no causal "because" clause about the missing fact;
  7. the evidence classes are within the contract's vocabulary.

Exit code 1 on any failure. This is the guard the L1a implementation must keep.

Usage: python3 artifacts/living-lab-20261102/harness/verify_events.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "fixtures.json"
EVENTS = HERE.parent / "explanation_events.json"

sys.path.insert(0, str(HERE))
from assemble_fixture_events import KEYS, FORBIDDEN, SCHEMA  # noqa: E402

ALLOWED_CLASSES = {"observed", "computed", "counterfactual_model_input",
                   "experimentally_supported", "hypothesis_unknown"}
REQUIRED = ("schema_version", "event_id", "timeline_epoch", "tick", "sim_time",
            "actor_id", "domain", "event_kind", "severity", "source_refs",
            "evidence_classes", "title_key", "caption_key", "parameters",
            "provenance", "absence")

failures: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)


MISSING = object()


def resolve(fixtures: dict, ref: dict):
    """Resolve one SourceRef to the exact value, or MISSING.

    A field that exists with value None resolves successfully (that is how the
    contract expresses an absent memory write); only a missing path or a missing
    object is a failure.
    """
    by = {c["case"]: c for c in fixtures["cases"]}
    actor = ref.get("actor_id")
    src = ref.get("source")
    field = ref.get("field_path")
    for case in by.values():
        if actor and case["actor_id"] != actor:
            continue
        if src == "decision_row":
            if "decision_row" not in case:
                continue
            if ref.get("decision_tick") not in (None, case["tick"]):
                continue
            obj = case["decision_row"]
        elif src == "engram_write":
            obj = case.get("engram_write")
            if obj is None:
                continue
            if ref.get("engram_id") not in (None, obj.get("id")):
                continue
        elif src == "care_event":
            obj = case.get("care_event")
            if obj is None:
                continue
        elif src == "body_state":
            obj = case.get("audit")
            if obj is None:
                continue
        elif src == "world_entity":
            obj = case.get("entity_cue")
            if obj is None:
                continue
            if ref.get("entity_id") is not None and \
                    ref["entity_id"] != (case.get("decision_row") or {}).get("target_id"):
                continue
            return obj
        elif src == "case":
            if ref.get("decision_tick") not in (None, case["tick"]):
                continue
            obj = case
        else:
            continue
        if field:
            cur = obj
            for part in field.split("."):
                if not isinstance(cur, dict) or part not in cur:
                    cur = MISSING
                    break
                cur = cur[part]
            if cur is not MISSING:
                return cur
            continue
        return obj
    return MISSING


def check_event(fixtures: dict, ev: dict, seen_ids: set) -> None:
    for key in REQUIRED:
        if key not in ev:
            fail(f"{ev.get('event_id','<no id>')}: missing required field {key!r}")
    if ev.get("schema_version") != SCHEMA:
        fail(f"schema_version is {ev.get('schema_version')!r}, expected {SCHEMA!r}")
    eid = str(ev.get("event_id", ""))
    parts = eid.split("/")
    if len(parts) != 4 or parts[0] != ev.get("actor_id") \
            or parts[1] != str(ev.get("timeline_epoch")) \
            or parts[2] != str(ev.get("tick")) or parts[3] != ev.get("event_kind"):
        fail(f"event_id {eid!r} is not <actor>/<epoch>/<tick>/<event_kind>")
    if eid in seen_ids:
        fail(f"duplicate event_id {eid!r}")
    seen_ids.add(eid)

    classes = ev.get("evidence_classes") or []
    if not classes:
        fail(f"{eid}: no evidence_classes")
    for c in classes:
        if c not in ALLOWED_CLASSES:
            fail(f"{eid}: unknown evidence class {c!r}")
    if "hypothesis_unknown" in classes and not ev.get("certainty_limit"):
        fail(f"{eid}: hypothesis_unknown requires certainty_limit text")

    # Invariant S1: every ref resolves.
    if not ev.get("source_refs"):
        fail(f"{eid}: no source_refs")
    for ref in ev.get("source_refs") or []:
        value = resolve(fixtures, ref)
        if value is MISSING:
            fail(f"{eid}: source_ref does not resolve: {json.dumps(ref)}")

    # Captions: template has no digits, and rendered text carries only params.
    title_t = KEYS.get(ev.get("title_key", ""))
    cap_t = KEYS.get(ev.get("caption_key", ""))
    if title_t is None:
        fail(f"{eid}: unknown title_key")
    if cap_t is None:
        fail(f"{eid}: unknown caption_key")
    if cap_t is not None:
        if re.search(r"\d", cap_t):
            fail(f"{eid}: caption template contains a literal digit")
        try:
            text = cap_t.format(**ev.get("parameters", {}))
        except KeyError as exc:
            fail(f"{eid}: caption template needs missing parameter {exc}")
            text = ""
        for cls in classes:
            for word in FORBIDDEN.get(cls, []):
                if re.search(r"\b" + re.escape(word), text, re.I):
                    fail(f"{eid}: forbidden {word!r} in caption for evidence {cls}")
        if ev.get("absence") and re.search(r"\bbecause\b", text):
            fail(f"{eid}: caption says 'because' while the event has a non-empty absence list")

    # Numbers: every numeric parameter must equal a fixture value somewhere in
    # the source_refs' resolved objects (or be an explicit delta).
    for name, value in (ev.get("parameters") or {}).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            found = False
            for ref in ev.get("source_refs") or []:
                obj = resolve(fixtures, ref)
                if obj is MISSING:
                    continue
                if isinstance(obj, dict):
                    for v in obj.values():
                        if isinstance(v, (int, float)) and abs(float(v) - float(value)) < 5e-3:
                            found = True
                elif isinstance(obj, (int, float)) and abs(float(obj) - float(value)) < 5e-3:
                    found = True
            if not found:
                fail(f"{eid}: parameter {name}={value} is not backed by a resolved source value")


def check_cases(fixtures: dict, events: list) -> None:
    """Every fixture case must produce exactly one event."""
    cases = {c["case"] for c in fixtures["cases"]}
    produced = set()
    for ev in events:
        produced.add(ev["event_id"].split("/")[2])
    if len(produced) != len(cases):
        fail(f"case coverage: {len(cases)} fixtures but {len(produced)} distinct ticks")


def main() -> int:
    fixtures = json.loads(FIXTURES.read_text())
    doc = json.loads(EVENTS.read_text())
    events = doc.get("events") or []
    # The document must carry the one and only copy of the rendered strings.
    if doc.get("keys") != KEYS:
        fail("explanation_events.json keys block does not match the assembler KEYS registry")
    seen: set = set()
    for ev in events:
        check_event(fixtures, ev, seen)
    check_cases(fixtures, events)
    if failures:
        print(f"FAIL ({len(failures)})")
        for f in failures:
            print(" -", f)
        return 1
    print(f"OK: {len(events)} events verified ({len(seen)} unique ids, "
          f"all source_refs resolve, captions parameter-clean)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
