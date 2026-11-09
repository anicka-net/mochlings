"""Adversarial tests for the Living Lab explanation evidence contract.

The contract's job is that an accepted ExplanationEvent's every clause is backed
by the *specific* recorded object it names. These tests are written as attacks:
each one takes a document that validates and breaks exactly one identity or
field binding, and asserts that verification fails.

Two of them are the defects that motivated the SourceRef v2 rewrite:

  - `eng_00000000` exists in both A_self_eat and F_rejected_eat for two
    different experiences. A reference that names only the local id can appear
    sourced while resolving to another creature's evidence.
  - a caption number used to pass if *any* number in the resolved case agreed
    with it, so a probability could be swapped for a different probability that
    happened to share its value, or for any unrelated field.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
HARNESS = REPO / "artifacts" / "living-lab-20261102" / "harness"
FIXTURES = REPO / "artifacts" / "living-lab-20261102" / "fixtures.json"
EVENTS = REPO / "artifacts" / "living-lab-20261102" / "explanation_events.json"

sys.path.insert(0, str(HARNESS))
import assemble_fixture_events as asm  # noqa: E402
import verify_events as ver  # noqa: E402


def _fixtures() -> dict:
    return json.loads(FIXTURES.read_text())


def _doc() -> dict:
    return copy.deepcopy(json.loads(EVENTS.read_text()))


def _event(doc: dict, tick: int) -> dict:
    for ev in doc["events"]:
        if ev["tick"] == tick:
            return ev
    raise AssertionError(f"no event at tick {tick}")


def _verify(tmp_path: Path, doc: dict) -> list[str]:
    path = tmp_path / "events.json"
    path.write_text(json.dumps(doc))
    return ver.verify(FIXTURES, path)


def test_committed_document_validates(tmp_path):
    assert _verify(tmp_path, _doc()) == []
    fixtures = _fixtures()
    rebuilt = asm.build(fixtures)
    assert rebuilt == _doc()["events"], "committed events drift from the assembler"


def test_every_fixture_case_produces_exactly_one_event(tmp_path):
    doc = _doc()
    cases = sorted(c["case"] for c in _fixtures()["cases"])
    assert sorted({ev["case_id"] for ev in doc["events"]}) == cases
    # two events for one case: coverage is by identity, not by unique ticks
    doc["events"].append(copy.deepcopy(_event(doc, 3)))
    failures = _verify(tmp_path, doc)
    assert any("more than one event for ['A_self_eat']" in f for f in failures)


def test_two_sessions_can_share_a_local_engram_id(tmp_path):
    """The ambiguity this contract exists for: same id, different experience."""
    fixtures = _fixtures()
    a = next(c for c in fixtures["cases"] if c["case"] == "A_self_eat")
    f = next(c for c in fixtures["cases"] if c["case"] == "F_rejected_eat")
    assert a["engram_write"]["id"] == f["engram_write"]["id"] == "eng_00000000"
    assert a["engram_write"]["cue"] != f["engram_write"]["cue"]

    ref = {"source": "engram_write", "case_id": "A_self_eat",
           "session_id": "fixture-20261102/A_self_eat", "actor_id": "mochi-1",
           "timeline_epoch": 1, "engram_id": "eng_00000000", "field_path": "cue"}
    assert ver.resolve(fixtures, ref) == a["engram_write"]["cue"]
    ref_f = dict(ref, case_id="F_rejected_eat", session_id="fixture-20261102/F_rejected_eat")
    assert ver.resolve(fixtures, ref_f) == f["engram_write"]["cue"]
    # an id-only reference is no longer resolvable at all
    id_only = {"source": "engram_write", "engram_id": "eng_00000000", "field_path": "cue"}
    assert ver.resolve(fixtures, id_only) is ver.MISSING


def test_ref_from_another_recording_fails(tmp_path):
    doc = _doc()
    ev = _event(doc, 4)
    eng_ref = next(r for r in ev["source_refs"] if r["source"] == "engram_write")
    eng_ref["case_id"] = "A_self_eat"          # a *different* experience
    eng_ref["session_id"] = "fixture-20261102/A_self_eat"
    failures = _verify(tmp_path, doc)
    assert any("evidence from two recordings" in f for f in failures)


@pytest.mark.parametrize("field,value", [
    ("actor_id", "mochi-2"),
    ("timeline_epoch", 2),
    ("session_id", "fixture-20261102/F_rejected_eat"),
    ("case_id", "F_rejected_eat"),
])
def test_swapped_event_identity_fails(tmp_path, field, value):
    doc = _doc()
    _event(doc, 4)[field] = value
    failures = _verify(tmp_path, doc)
    assert failures, f"mutating {field} was accepted"


def test_swapped_engram_id_fails(tmp_path):
    doc = _doc()
    ev = _event(doc, 4)
    for ref in ev["source_refs"]:
        if ref["source"] == "engram_write":
            ref["engram_id"] = "eng_99999999"
    failures = _verify(tmp_path, doc)
    assert any("does not resolve" in f for f in failures)


def test_swapped_entity_target_fails(tmp_path):
    doc = _doc()
    ev = _event(doc, 2)
    for ref in ev["source_refs"]:
        if ref["source"] == "world_entity":
            ref["entity_id"] = "red_berry"     # not this case's target
    failures = _verify(tmp_path, doc)
    assert any("does not resolve" in f for f in failures)


def test_numeric_parameter_must_match_its_declared_field(tmp_path):
    """A number that exists elsewhere in the same case is not evidence for this field."""
    doc = _doc()
    ev = _event(doc, 4)                        # D: raw approach 0.8949, raw eat 0.0997
    params = ev["parameters"]
    # post_approach is 0.0 and raw_approach is 0.8949; swap in a value that *does*
    # appear in the case (raw_eat) but is not the declared field.
    params["raw_approach"] = params["raw_eat"]
    failures = _verify(tmp_path, doc)
    assert any("raw_approach" in f and "does not equal the field" in f for f in failures)


def test_swapped_probability_field_fails(tmp_path):
    doc = _doc()
    ev = _event(doc, 4)
    for ref in ev["source_refs"]:
        if ref.get("field_path") == "raw_verb_probs" and ref.get("binds"):
            ref["binds"] = {"raw_approach": "eat", "raw_eat": "approach"}
    failures = _verify(tmp_path, doc)
    assert any("does not equal the field" in f for f in failures)


def test_parameter_without_declared_source_fails(tmp_path):
    doc = _doc()
    _event(doc, 3)["parameters"]["invented_number"] = 0.28
    failures = _verify(tmp_path, doc)
    assert any("no declared source field" in f for f in failures)


def test_care_sequence_swap_fails(tmp_path):
    doc = _doc()
    ev = _event(doc, 30)
    for ref in ev["source_refs"]:
        if ref["source"] == "care_event":
            ref["care_seq"] = 2
    failures = _verify(tmp_path, doc)
    assert any("does not resolve" in f for f in failures)


def test_decision_tick_swap_fails(tmp_path):
    doc = _doc()
    ev = _event(doc, 4)
    for ref in ev["source_refs"]:
        if ref.get("decision_tick") is not None:
            ref["decision_tick"] = 3
    failures = _verify(tmp_path, doc)
    assert any("does not resolve" in f for f in failures)


def test_absent_evidence_must_be_declared(tmp_path):
    """A reference to evidence that does not exist may not be silently dropped."""
    doc = _doc()
    ev = _event(doc, 4)
    ev["source_refs"].append({
        "source": "engram_write", "case_id": "D_mask_selected_eat",
        "session_id": "fixture-20261102/D_mask_selected_eat", "actor_id": "mochi-1",
        "timeline_epoch": 1, "engram_id": "eng_missing", "field_path": "cue",
    })
    failures = _verify(tmp_path, doc)
    assert any("does not resolve" in f for f in failures)


def test_optional_ref_without_downgrade_fails(tmp_path):
    doc = _doc()
    ev = _event(doc, 4)
    ev["source_refs"].append({
        "source": "engram_write", "case_id": "D_mask_selected_eat",
        "session_id": "fixture-20261102/D_mask_selected_eat", "actor_id": "mochi-1",
        "timeline_epoch": 1, "engram_id": "eng_missing", "field_path": "cue",
        "optional": True, "binds": {"engram_id": "id"},
    })
    failures = _verify(tmp_path, doc)
    assert any("downgrade_for" in f for f in failures)


def test_optional_ref_with_downgrade_is_accepted_only_without_a_parameter(tmp_path):
    doc = _doc()
    ev = _event(doc, 4)
    ev["source_refs"].append({
        "source": "engram_write", "case_id": "D_mask_selected_eat",
        "session_id": "fixture-20261102/D_mask_selected_eat", "actor_id": "mochi-1",
        "timeline_epoch": 1, "engram_id": "eng_missing", "field_path": "cue",
        "optional": True, "downgrade_for": "the engram id was not recorded",
        "binds": {"missing_cue": "cue"},
    })
    ev["absence"].append({"what": "the engram id was not recorded",
                         "why": "the write was not captured in this fixture"})
    assert _verify(tmp_path, doc) == []
    # ... but a parameter backed by the absent reference is an invention
    ev["parameters"]["missing_cue"] = "red circle"
    failures = _verify(tmp_path, doc)
    assert any("absent evidence backs parameter" in f for f in failures)


def test_quiet_caption_does_not_assert_unrecorded_absence(tmp_path):
    doc = _doc()
    ev = _event(doc, 48)
    text = asm.KEYS[ev["caption_key"]].format(**ev["parameters"])
    assert "body gate" not in text.lower()
    assert any("body gate fired on this tick" in a["what"] for a in ev["absence"])
    # the recorded fields ARE printed
    assert params_str(ev, "exploration") == "False"
    assert params_str(ev, "memory_written") == "None"


def params_str(ev: dict, key: str) -> str:
    return str(ev["parameters"][key])


def test_caption_may_not_contain_literal_digits(tmp_path, monkeypatch):
    doc = _doc()
    ev = _event(doc, 3)
    monkeypatch.setitem(asm.KEYS, ev["caption_key"],
                        asm.KEYS[ev["caption_key"]] + " within 1.0 units")
    failures = _verify(tmp_path, doc)
    assert any("literal digit" in f for f in failures)
