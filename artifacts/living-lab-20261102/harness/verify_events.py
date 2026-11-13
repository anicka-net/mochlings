#!/usr/bin/env python3
"""Verify ExplanationEvent v1.1 (SourceRef v2) fixtures against the contract.

Checks, all mechanical:

  1. schema, ref-contract marker and field types;
  2. event_id unique and of the form <actor>/<epoch>/<tick>/<event_kind>;
  3. every source_ref resolves inside its OWN recorded session (Invariant S1):
     an id-only match is not enough, and a reference may not resolve to another
     case's record even when the local id and tick happen to agree;
  4. an event may not mix evidence from two recordings (all refs share the
     event's case_id/session_id, and provenance repeats it);
  5. every parameter is backed by the field it declares (no "some number
     somewhere in the case"), including derived claims (mask_equal,
     decisions_unchanged) and active-gate names;
  6. caption templates contain no literal digits;
  7. no forbidden causal/motive phrase appears, and an event with a non-empty
     absence list contains no causal "because" clause about the missing fact;
  8. fixture coverage is by case identity, not by unique tick values;
  9. care-event identity (session, actor, care_seq) is unique and stable, and
     engram identity (session, actor, engram_id) is unique;
 9b. the packaged in-tree copy (what an exported game reads) is byte-identical
     to the assembled document, so packaging cannot introduce a second registry;
 10. a reference that is genuinely absent must be marked optional and carry a
     `downgrade_for` naming the absence entry that declares it; an unresolved
     non-optional reference, or a parameter invented for an absent reference,
     is a failure. Missing evidence therefore either fails or is explicitly
     downgraded -- never filled in.

Exit code 1 on any failure. This is the guard the L1a implementation must keep.

Usage: python3 artifacts/living-lab-20261102/harness/verify_events.py [path]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "fixtures.json"
EVENTS = HERE.parent / "explanation_events.json"
REPO = HERE.parents[2]
PACKAGED = REPO / "terrarium" / "art" / "guides" / "living-lab" / "explanation_events.json"

sys.path.insert(0, str(HERE))
from assemble_fixture_events import KEYS, FORBIDDEN, SCHEMA, REF_CONTRACT, session_of  # noqa: E402

ALLOWED_CLASSES = {"observed", "computed", "counterfactual_model_input",
                   "experimentally_supported", "hypothesis_unknown"}
REQUIRED = ("schema_version", "event_id", "case_id", "session_id", "timeline_epoch",
            "tick", "sim_time", "actor_id", "domain", "event_kind", "severity",
            "source_refs", "evidence_classes", "title_key", "caption_key",
            "parameters", "provenance", "absence")

failures: list[str] = []
MISSING = object()


def fail(msg: str) -> None:
    failures.append(msg)


# ---------------------------------------------------------------------------
# Resolution. Exact case, exact session, exact object inside the case.
# ---------------------------------------------------------------------------
def _case_by_id(fixtures: dict, case_id) -> dict | None:
    for case in fixtures["cases"]:
        if case["case"] == case_id:
            return case
    return None


def _walk(obj, field_path: str):
    if not field_path:
        return obj
    cur = obj
    for part in field_path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return MISSING
        cur = cur[part]
    return cur


def resolve(fixtures: dict, ref: dict):
    """Resolve one SourceRef to the exact value, or MISSING.

    A field that exists with value None resolves successfully (that is how the
    contract expresses an absent memory write); a missing case, a mismatched
    session/actor/epoch/tick/engram/care sequence, or a missing path is MISSING.
    """
    case = _case_by_id(fixtures, ref.get("case_id"))
    if case is None:
        return MISSING
    ident = fixtures["identity"]
    if ref.get("session_id") != ident["sessions"].get(case["case"]):
        return MISSING
    if ref.get("actor_id") != case["actor_id"]:
        return MISSING
    if ref.get("timeline_epoch") is not None and \
            int(ref["timeline_epoch"]) != int(case["timeline_epoch"]):
        return MISSING

    src = ref.get("source")
    if src in ("decision_row", "case", "body_state"):
        if ref.get("decision_tick") is not None and \
                int(ref["decision_tick"]) != int(case["tick"]):
            return MISSING
    if src == "decision_row":
        obj = case.get("decision_row")
    elif src == "engram_write":
        obj = case.get("engram_write")
        if obj is None or ref.get("engram_id") != obj.get("id"):
            return MISSING
    elif src == "care_event":
        obj = case.get("care_event")
        if obj is None:
            return MISSING
        want = ident["care_seq"].get(case["case"])
        if ref.get("care_seq") is None or ref["care_seq"] != want:
            return MISSING
        if obj.get("mochling_id") != case["actor_id"]:
            return MISSING
    elif src == "case":
        obj = case
    elif src == "body_state":
        obj = case.get("audit")
    elif src == "world_entity":
        obj = case.get("entity_cue")
        row = case.get("decision_row") or {}
        allowed = {row.get("target_id"), case.get("nearest_entity_id")}
        if ref.get("entity_id") is not None and ref["entity_id"] not in allowed:
            return MISSING
    else:
        return MISSING
    if obj is None:
        return MISSING
    return _walk(obj, ref.get("field_path") or "")


# ---------------------------------------------------------------------------
# Parameter bindings and derived claims.
# ---------------------------------------------------------------------------
def _num_close(param: float, source: float, ref: dict) -> bool:
    tol = 0.5 * 10 ** (-int(ref["rounded_to"])) if ref.get("rounded_to") else 1e-9
    return abs(float(param) - float(source)) <= tol


def _derived_matches(kind: str, resolved: list, value) -> bool:
    if kind == "mask_equal":
        raw = [v for (r, v) in resolved if r.get("field_path") == "raw_verb_probs"]
        post = [v for (r, v) in resolved if r.get("field_path") == "post_mask_verb_probs"]
        if len(raw) != 1 or len(post) != 1:
            return False
        return bool(value) == (raw[0] == post[0])
    if kind == "decisions_unchanged":
        before = [v for (r, v) in resolved if r.get("field_path") == "decision_rows_before"]
        after = [v for (r, v) in resolved if r.get("field_path") == "decision_rows_after"]
        if len(before) != 1 or len(after) != 1:
            return False
        return bool(value) == (before[0] == after[0])
    return False


def _apply_binding(bind, ref: dict, obj, param_value) -> bool:
    """Does this binding back param_value from the resolved object?"""
    if isinstance(bind, str) and bind == "$value":
        if isinstance(param_value, bool) or isinstance(obj, bool):
            return bool(param_value) == bool(obj)
        if isinstance(param_value, (int, float)) and not isinstance(param_value, bool):
            return isinstance(obj, (int, float)) and _num_close(param_value, obj, ref)
        return param_value == obj
    if isinstance(bind, str):
        if not isinstance(obj, dict) or bind not in obj:
            return False
        src = obj[bind]
        if isinstance(param_value, (int, float)) and not isinstance(param_value, bool):
            return isinstance(src, (int, float)) and _num_close(param_value, src, ref)
        return param_value == src
    if isinstance(bind, dict) and "join" in bind:
        if not isinstance(obj, dict):
            return False
        parts = [obj.get(f) for f in bind["join"]]
        if any(p is None for p in parts):
            return False
        return str(param_value) == " ".join(str(p) for p in parts)
    if isinstance(bind, dict) and bind.get("$active_key"):
        if not isinstance(obj, dict):
            return False
        active = [k for k, v in obj.items()
                  if isinstance(v, dict) and v.get("active") is True]
        return param_value in active
    return False


def check_event(fixtures: dict, ev: dict, seen_ids: set, case_seen: dict) -> None:
    eid = str(ev.get("event_id", "<no id>"))
    for key in REQUIRED:
        if key not in ev:
            fail(f"{eid}: missing required field {key!r}")
            return
    if ev.get("schema_version") != SCHEMA:
        fail(f"schema_version is {ev.get('schema_version')!r}, expected {SCHEMA!r}")

    case = _case_by_id(fixtures, ev.get("case_id"))
    if case is None:
        fail(f"{eid}: unknown case_id {ev.get('case_id')!r}")
        return
    ident = fixtures["identity"]
    if ev.get("session_id") != ident["sessions"].get(case["case"]):
        fail(f"{eid}: session_id does not name this case's recording "
             f"({ev.get('session_id')!r})")
    for name, want in (("actor_id", case["actor_id"]),
                       ("timeline_epoch", int(case["timeline_epoch"])),
                       ("tick", int(case["tick"]))):
        got = ev.get(name)
        if got != want:
            fail(f"{eid}: {name} is {got!r} but the case records {want!r}")
    if abs(float(ev.get("sim_time", -1)) - round(float(case["sim_time"]), 3)) > 1e-9:
        fail(f"{eid}: sim_time does not match the case")
    prov = ev.get("provenance") or {}
    if prov.get("fixture_case") != ev.get("case_id"):
        fail(f"{eid}: provenance.fixture_case does not name the event's case")
    if prov.get("session_id") != ev.get("session_id"):
        fail(f"{eid}: provenance.session_id does not name the event's recording")

    parts = eid.split("/")
    if len(parts) != 4 or parts[0] != ev.get("actor_id") \
            or parts[1] != str(ev.get("timeline_epoch")) \
            or parts[2] != str(ev.get("tick")) or parts[3] != ev.get("event_kind"):
        fail(f"event_id {eid!r} is not <actor>/<epoch>/<tick>/<event_kind>")
    if eid in seen_ids:
        fail(f"duplicate event_id {eid!r}")
    seen_ids.add(eid)
    case_seen[ev.get("case_id")] = case_seen.get(ev.get("case_id"), 0) + 1

    classes = ev.get("evidence_classes") or []
    if not classes:
        fail(f"{eid}: no evidence_classes")
    for c in classes:
        if c not in ALLOWED_CLASSES:
            fail(f"{eid}: unknown evidence class {c!r}")
    if "hypothesis_unknown" in classes and not ev.get("certainty_limit"):
        fail(f"{eid}: hypothesis_unknown requires certainty_limit text")

    # Invariant S1: every ref resolves inside its own recording.
    refs = ev.get("source_refs") or []
    if not refs:
        fail(f"{eid}: no source_refs")
    absence_whats = {a.get("what") for a in (ev.get("absence") or [])}
    resolved: list = []
    optional_unresolved: list = []
    for ref in refs:
        if ref.get("case_id") != ev.get("case_id"):
            fail(f"{eid}: ref names case {ref.get('case_id')!r}, event names "
                 f"{ev.get('case_id')!r} (evidence from two recordings)")
        if ref.get("session_id") != ev.get("session_id"):
            fail(f"{eid}: ref names session {ref.get('session_id')!r}, event names "
                 f"{ev.get('session_id')!r}")
        value = resolve(fixtures, ref)
        if value is MISSING:
            if ref.get("optional"):
                if not ref.get("downgrade_for") or ref["downgrade_for"] not in absence_whats:
                    fail(f"{eid}: optional ref must name its absence via downgrade_for")
                optional_unresolved.append(ref)
            else:
                fail(f"{eid}: source_ref does not resolve: {json.dumps(ref)}")
        else:
            resolved.append((ref, value))

    # Parameters: every one is backed by the field it declares.
    params = ev.get("parameters") or {}
    bound: dict = {}
    for ref, obj in resolved:
        for pname, bind in (ref.get("binds") or {}).items():
            bound.setdefault(pname, []).append((ref, obj, bind))
    for pname, value in params.items():
        if pname not in bound:
            fail(f"{eid}: parameter {pname!r} has no declared source field")
            continue
        ok = False
        for ref, obj, bind in bound[pname]:
            if isinstance(bind, str) and bind.startswith("$derived:"):
                ok = ok or _derived_matches(bind.split(":", 1)[1], resolved, value)
            elif _apply_binding(bind, ref, obj, value):
                ok = True
        if not ok:
            fail(f"{eid}: parameter {pname}={value!r} does not equal the field it declares")
    for ref in optional_unresolved:
        for pname in (ref.get("binds") or {}):
            # an invented value is only detectable when the absent ref is the
            # parameter's sole declared source; a parameter may also be backed by
            # a *resolved* ref (e.g. the same name bound elsewhere)
            if pname in params and pname not in bound:
                fail(f"{eid}: absent evidence backs parameter {pname!r} anyway")

    for eid_entity in ev.get("related_entity_ids") or []:
        if eid_entity not in {r.get("entity_id") for r in refs}:
            fail(f"{eid}: related_entity_ids names {eid_entity!r} with no matching ref")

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
            text = cap_t.format(**params)
        except KeyError as exc:
            fail(f"{eid}: caption template needs missing parameter {exc}")
            text = ""
        for cls in classes:
            for word in FORBIDDEN.get(cls, []):
                if re.search(r"\b" + re.escape(word), text, re.I):
                    fail(f"{eid}: forbidden {word!r} in caption for evidence {cls}")
        if ev.get("absence") and re.search(r"\bbecause\b", text):
            fail(f"{eid}: caption says 'because' while the event has a non-empty absence list")


def check_identities(fixtures: dict) -> None:
    """Care and engram identities must be unique across recorded sessions."""
    ident = fixtures["identity"]
    care_ids, engram_ids = {}, {}
    for case in fixtures["cases"]:
        if case["case"] not in ident["sessions"]:
            fail(f"fixtures: case {case['case']!r} has no declared session_id")
        session = ident["sessions"][case["case"]]
        care = case.get("care_event")
        if care is not None:
            seq = ident["care_seq"].get(case["case"])
            if seq is None:
                fail(f"fixtures: care event in {case['case']!r} has no declared care_seq")
                continue
            if care.get("player_seq") != seq:
                fail(f"fixtures: {case['case']!r} care_event.player_seq "
                     f"{care.get('player_seq')!r} != declared care_seq {seq!r}")
            if care.get("tick") != case["tick"]:
                fail(f"fixtures: {case['case']!r} care_event tick disagrees with the case tick")
            key = (session, case["actor_id"], seq)
            if key in care_ids:
                fail(f"fixtures: duplicate care identity {key!r}")
            care_ids[key] = case["case"]
        eng = case.get("engram_write")
        if eng is not None:
            key = (session, case["actor_id"], eng.get("id"))
            if key in engram_ids:
                fail(f"fixtures: duplicate engram identity {key!r}")
            engram_ids[key] = case["case"]
    if not care_ids:
        fail("fixtures: no care event recorded, so care identity is untested")


def check_cases(fixtures: dict, events: list, case_seen: dict) -> None:
    """Every fixture case must produce exactly one event, identified by case."""
    cases = [c["case"] for c in fixtures["cases"]]
    missing = [c for c in cases if case_seen.get(c, 0) == 0]
    duplicated = [c for c, n in case_seen.items() if n > 1]
    if missing:
        fail(f"case coverage: no event for {missing}")
    if duplicated:
        fail(f"case coverage: more than one event for {duplicated}")
    unknown = [c for c in case_seen if c not in cases]
    if unknown:
        fail(f"case coverage: events name unknown cases {unknown}")


def verify(fixtures_path: Path = FIXTURES, events_path: Path = EVENTS) -> list[str]:
    """Run every check and return the failure list (empty means valid)."""
    global failures
    failures = []
    fixtures = json.loads(Path(fixtures_path).read_text())
    doc = json.loads(Path(events_path).read_text())
    events = doc.get("events") or []
    if doc.get("keys") != KEYS:
        fail("explanation_events.json keys block does not match the assembler KEYS registry")
    if doc.get("ref_contract") != REF_CONTRACT:
        fail(f"document ref_contract is {doc.get('ref_contract')!r}, expected {REF_CONTRACT!r}")
    if doc.get("fixture_set_id") != fixtures["identity"]["fixture_set_id"]:
        fail("document fixture_set_id does not name the fixture set it claims")
    if Path(events_path).resolve() == EVENTS.resolve() and PACKAGED.exists():
        if PACKAGED.read_bytes() != Path(EVENTS).read_bytes():
            fail("packaged resource-tree copy differs from the assembled document; "
                 "run harness/package_registry.py")
    elif Path(events_path).resolve() == EVENTS.resolve():
        fail("packaged resource-tree copy is missing; an exported game cannot read "
             "the registry from outside res://")
    check_identities(fixtures)
    seen: set = set()
    case_seen: dict = {}
    for ev in events:
        check_event(fixtures, ev, seen, case_seen)
    check_cases(fixtures, events, case_seen)
    return failures


def main(argv: list[str]) -> int:
    fixtures_path = Path(argv[1]) if len(argv) > 1 else FIXTURES
    events_path = Path(argv[2]) if len(argv) > 2 else EVENTS
    problems = verify(fixtures_path, events_path)
    if problems:
        print(f"FAIL ({len(problems)})")
        for f in problems:
            print(" -", f)
        return 1
    doc = json.loads(events_path.read_text())
    print(f"OK: {len(doc['events'])} events verified ({len(doc['events'])} unique ids, "
          f"all source_refs resolve inside their own recording, every parameter backed "
          f"by its declared field, captions parameter-clean)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
