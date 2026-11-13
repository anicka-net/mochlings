"""L1a explanation contract: the live assembler reproduces the reference events.

The committed reference (``artifacts/living-lab-20261102/explanation_events.json``)
is the contract for ``living-lab-explain/1.1``. Every fixture case assembles
through the runtime assembler (``mochi.terrarium.explanation``) to the same
licensed event on every shared field. Fixture-only identity (``case_id``,
``session_id``, ``provenance.fixture_case``) and the fixture-harness
``source_refs`` (which resolve against the fixture bundle, not a live session)
are excluded by design; the reference events also predate the live
``actor_name`` field, which is asserted separately.
"""

from __future__ import annotations

import json
import copy
from pathlib import Path

import pytest

from mochi.terrarium import explanation as expl

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "artifacts" / "living-lab-20261102" / "fixtures.json"
EVENTS = REPO / "artifacts" / "living-lab-20261102" / "explanation_events.json"

# Fields the live runtime must produce identically to the reference.
# `event_id` and `timeline_epoch` are deliberately NOT shared: the live event
# identity is world-scoped (actor, tick, kind) and carries no session
# timeline epoch, so a save/load round trip cannot make the pinned event
# differ (the session epoch advances on every structural replacement).
SHARED_FIELDS = (
    "schema_version", "tick", "sim_time",
    "actor_id", "related_entity_ids", "domain", "event_kind", "severity",
    "proposed_action", "executed_action", "action_status", "execution_source",
    "body_gate", "observed_changes", "evidence_classes", "title_key",
    "caption_key", "parameters", "certainty_limit",
)


def _fixtures() -> dict:
    return json.loads(FIXTURES.read_text())


def _doc() -> dict:
    return json.loads(EVENTS.read_text())


def _case(name: str) -> dict:
    return next(c for c in _fixtures()["cases"] if c["case"] == name)


def _reference(name: str) -> dict:
    return next(e for e in _doc()["events"] if e["case_id"] == name)


def _tick_evidence(case: dict) -> dict:
    """Build the live evidence dictionary one fixture case stands for."""
    row = case["decision_row"]
    executed = row["executed_action"]
    status = row["action_status"]
    source = row["execution_source"]
    gate = None
    if source == "physiology":
        gates = (case.get("audit") or {}).get("body_gates") or {}
        if gates.get("exhaustion", {}).get("active"):
            gate = "exhaustion"
        else:
            gate = "fatigue_rest"
    elif status == "family_ceremony":
        gate = "family_ceremony"
    cue = None
    entity_cue = case.get("entity_cue")
    if entity_cue:
        cue = f"{entity_cue['color']} {entity_cue['shape']}"
    distance = (case.get("distance_to_target_before_step")
                if "distance_to_target_before_step" in case
                else case.get("distance_to_target_at_decision"))
    return {
        "actor_id": case["actor_id"],
        "actor_name": case["actor_name"],
        "timeline_epoch": case["timeline_epoch"],
        "tick": case["tick"],
        "sim_time": case["sim_time"],
        "proposed": {"verb": row["selected_verb"], "target_id": row["target_id"]},
        "executed": {"verb": executed["verb"], "target_id": executed.get("target_id")},
        "status": status,
        "source": source,
        "body_gate": gate,
        "gate_active": gate is not None,
        "raw_verb_probs": row["raw_verb_probs"],
        "post_mask_verb_probs": row["post_mask_verb_probs"],
        "exploration_fired": row["exploration_fired"],
        "engram_write": case.get("engram_write"),
        "body_after": case.get("frame_body") or (case.get("frame_flags") or {}).get("body"),
        "cue": cue,
        "distance": distance,
        "memory_written": row["memory_written"],
        "checkpoint_id": _fixtures()["checkpoint_id"],
        "care_profile": _fixtures()["profile"],
        "environment_profile": _fixtures()["profile"],
    }


def _care_evidence(case: dict) -> dict:
    return {
        "actor_id": case["actor_id"],
        "actor_name": case["actor_name"],
        "timeline_epoch": case["timeline_epoch"],
        "tick": case["tick"],
        "sim_time": case["sim_time"],
        "care_event": case["care_event"],
        "decisions_before": case["decision_rows_before"],
        "decisions_after": case["decision_rows_after"],
        "checkpoint_id": _fixtures()["checkpoint_id"],
        "care_profile": _fixtures()["profile"],
        "environment_profile": _fixtures()["profile"],
    }


def _assemble(case: dict):
    if case["case"] == "B_hand_feed":
        return expl.assemble_care_event(_care_evidence(case))
    include_quiet = case["case"] == "E_honest_negative"
    return expl.assemble_for_tick(_tick_evidence(case), include_quiet=include_quiet)


def _assert_shared(event: dict, reference: dict) -> None:
    for field in SHARED_FIELDS:
        assert event[field] == reference[field], f"{field} differs from the reference"
    # Provenance: shared keys only (fixture_case/session_id are fixture identity).
    for key in ("checkpoint_id", "care_profile", "environment_profile", "intervention_id"):
        assert event["provenance"][key] == reference["provenance"][key]
    # Absence: the declared not-recorded facts are the contract; the reference
    # itself varies the 'why' prose between cases A and D.
    assert [a["what"] for a in event["absence"]] == [a["what"] for a in reference["absence"]]
    for entry in event["absence"]:
        assert entry["why"], "an absence entry must say why the fact is not recorded"
    # The live event additionally carries the recorded display name (S0).
    assert event["actor_name"] == _case(reference["case_id"])["actor_name"]
    # The live event id is world-scoped and epoch-free.
    assert "timeline_epoch" not in event
    expected_id = f"{event['actor_id']}/{event['tick']}/{event['event_kind']}"
    assert event["event_id"] == expected_id
    # Every source ref names its source and its actor.
    for ref in event["source_refs"]:
        assert ref["source"] and ref["actor_id"] == event["actor_id"]
        assert "timeline_epoch" not in ref


def test_keys_registry_is_byte_identical_to_the_reference():
    assert expl.KEYS == _doc()["keys"]
    assert expl.EXPLANATION_SCHEMA_VERSION == _doc()["schema_version"]


def test_templates_carry_no_literal_digits():
    for key, template in expl.KEYS.items():
        assert not any(ch.isdigit() for ch in template), f"{key} embeds a number"


@pytest.mark.parametrize("name", [
    "A_self_eat", "B_hand_feed", "C_exhaustion",
    "D_mask_selected_eat", "E_honest_negative", "F_rejected_eat",
])
def test_fixture_case_assembles_the_reference_event(name):
    event = _assemble(_case(name))
    assert event is not None, f"{name} must produce exactly one event"
    _assert_shared(event, _reference(name))


@pytest.mark.parametrize("name", [
    "A_self_eat", "B_hand_feed", "C_exhaustion",
    "D_mask_selected_eat", "E_honest_negative", "F_rejected_eat",
])
def test_rendered_caption_is_the_licensed_text(name):
    event = _assemble(_case(name))
    reference = _reference(name)
    expected = expl.KEYS[reference["caption_key"]].format(**reference["parameters"])
    assert expl.render_caption(event) == expected
    assert not expl.caption_has_forbidden_phrase(event)


def test_assembly_is_deterministic():
    case = _case("A_self_eat")
    assert _assemble(case) == _assemble(copy.deepcopy(case))


def test_actor_isolation_case_c_is_mochi_2():
    event = _assemble(_case("C_exhaustion"))
    assert event["actor_id"] == "mochi-2"
    assert event["actor_name"] == "Maeni"
    assert event["event_id"].startswith("mochi-2/")
    # The same tick for another actor never collides: identity is (actor, tick, kind).
    other = _assemble(_case("A_self_eat"))
    assert other["actor_id"] == "mochi-1"
    assert other["event_id"] != event["event_id"]


def test_quiet_tick_pins_nothing_unless_explicitly_requested():
    evidence = _tick_evidence(_case("E_honest_negative"))
    assert expl.assemble_for_tick(evidence) is None
    assert expl.assemble_for_tick(evidence, include_quiet=True) is not None


def test_notable_tick_without_a_licensed_shape_returns_none():
    """A successful non-EAT action with an engram is notable but unlicensed."""
    evidence = _tick_evidence(_case("A_self_eat"))
    evidence["proposed"] = {"verb": "approach", "target_id": "red_berry"}
    evidence["executed"] = {"verb": "approach", "target_id": "red_berry"}
    assert expl.assemble_for_tick(evidence) is None


def test_missing_required_source_downgrades_to_hypothesis_unknown():
    evidence = _tick_evidence(_case("A_self_eat"))
    evidence["engram_write"] = None
    evidence["cue"] = None
    event = expl.assemble_for_tick(evidence)
    assert event["evidence_classes"] == ["hypothesis_unknown"]
    assert event["certainty_limit"] is not None
    whats = [a["what"] for a in event["absence"]]
    assert any("engram" in what for what in whats)
    assert any("cue" in what for what in whats)


def test_declared_not_recorded_fact_is_absence_without_downgrade():
    """The mask reason is declared not-recorded: absence, no class downgrade."""
    event = _assemble(_case("A_self_eat"))
    assert event["evidence_classes"] == ["observed", "computed"]
    assert any("masked" in a["what"] for a in event["absence"])


def test_forbidden_phrase_guard_trips_on_invented_motive_text():
    expl.KEYS["caption.test.invented"] = "The creature wanted the meal because it was hungry."
    try:
        event = {"title_key": "title.action.quiet", "caption_key": "caption.test.invented",
                 "parameters": {}, "evidence_classes": ["hypothesis_unknown"]}
        assert expl.caption_has_forbidden_phrase(event)
    finally:
        del expl.KEYS["caption.test.invented"]


def test_care_receipt_without_neural_action_declares_the_absence():
    """Pre-L1a care receipts (fixture B) cannot assert the skipped decision."""
    event = _assemble(_case("B_hand_feed"))
    assert any("neural decision" in a["what"] for a in event["absence"])
    # A live receipt records neural_action=none, so the absence disappears.
    evidence = _care_evidence(_case("B_hand_feed"))
    evidence["care_event"] = {**evidence["care_event"], "neural_action": "none",
                              "memory_written": None}
    live = expl.assemble_care_event(evidence)
    assert not any("neural decision" in a["what"] for a in live["absence"])
