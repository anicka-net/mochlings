"""Shared harness for the cetanā goal-persistence study (research-only).

Nothing in this package changes the organism: it drives the *existing* frozen
population runtime with the same commands a player would send, records the
per-decision audit the runtime already produces, and computes metrics from those
records. The controller, perception encoder, action selector, checkpoint and
action vocabulary are untouched.

Determinism: every session is constructed with an explicit integer seed; the
harness never re-seeds a global RNG and never mutates runtime state outside the
documented probe interventions (which are restored before the next decision).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from mochi.terrarium.day_cycle import CARE_PROFILE_COZY_V1, CARE_PROFILE_COZY_V2
from mochi.terrarium.population_session import PopulationSession

ARTIFACT_DIR = Path(__file__).resolve().parent.parent
HABITAT_PROFILE = "layered_habitat"
# PR #19's audit ran with cozy-v1 economics; cozy-v2 adds only the nonlethal
# exhaustion gate, which cannot fire while energy stays above zero. Every run
# asserts the gate never fired, so the body dynamics are identical either way.
BASELINE_PROFILE = CARE_PROFILE_COZY_V1
STUDY_PROFILE = CARE_PROFILE_COZY_V2
WARMUP_STEPS_AFTER_PAIRING = 22
WARMUP_DECISIONS = 3


def make_session(seed: int, *, care_profile: str = BASELINE_PROFILE,
                 count: int = 2) -> PopulationSession:
    """Build the prepared family and pin its care profile.

    `create_founders` hard-codes cozy-v2 for the family demo (post PR #20), so the
    profile is pinned here instead. This is a documented product configuration, not
    a change to the organism: both profiles are versioned care profiles in
    `mochi/terrarium/day_cycle.py`, the controller and its inputs are untouched, and
    the pin is asserted before the first decision.
    """
    from mochi.terrarium.day_cycle import CARE_PROFILES
    if care_profile not in CARE_PROFILES:
        raise ValueError(f"Unknown care profile {care_profile!r}")
    session = PopulationSession(seed=seed, count=count,
                                habitat_profile=HABITAT_PROFILE,
                                family_demo=True)
    session.runtime.family.care_profile = care_profile
    assert session.runtime.family.care_profile == care_profile
    return session


class ScenarioUnavailable(RuntimeError):
    """The authored scenario does not admit the fixed preparation sequence."""


def prepare_family(session: PopulationSession) -> dict[str, Any]:
    """Pause, settle two decisions, nest the founders, then wait for the child.

    Mirrors the sequence used by PR #19's audit harness so the reproduction is
    comparable, and returns the birth tick for provenance. If the authored pairing
    precondition is unmet after the fixed two-decision settle, the scenario is
    declared unavailable (protocol amendment A3) rather than repaired by extra
    steps, which would silently change the scenario across seeds.
    """
    seq = session.last_applied_player_seq

    def cmd(name: str, **fields: Any) -> None:
        nonlocal seq
        seq += 1
        ack = session.dispatch_command(dict(command=name, player_seq=seq, **fields))
        assert ack.get("status") == "ok", (name, ack)

    cmd("pause")
    for _ in range(2):
        cmd("step")
    ack = session.dispatch_command(dict(command="pair_mochlings", player_seq=seq + 1,
                                        parent_a="mochi-1", parent_b="mochi-2"))
    seq += 1
    if ack.get("status") != "ok":
        raise ScenarioUnavailable(str(ack.get("message", ack)))
    for _ in range(WARMUP_STEPS_AFTER_PAIRING):
        cmd("step")
    child_ids = [a.id for a in session.actors if a.id not in session.runtime.family.founder_ids]
    assert child_ids, "the paired founders produced no child"
    return {"birth_tick": session.habitat.tick, "child_ids": child_ids,
            "founder_ids": sorted(session.runtime.family.founder_ids)}


def decision_record(audit: dict[str, Any]) -> dict[str, Any]:
    """Flatten one audited decision into the fields the metrics need."""
    proposal = audit["proposed_action"]
    executed = audit["executed_action"]
    outcome = audit["outcome"]
    observation = audit["observation"]
    body = audit["body_state"]
    # Observable cues only. `entity_type`, `is_edible`, `is_movable` and
    # `is_inspectable` are simulator-semantic answer keys and are deliberately
    # NOT copied into the analysis records, so no metric can accidentally depend
    # on privileged affordance truth (AGENTS.md learning-integrity rule).
    entities = [
        {"id": e["id"], "distance": round(float(e["distance"]), 4),
         "rel_x": round(float(e.get("rel_x", 0.0)), 4),
         "rel_y": round(float(e.get("rel_y", 0.0)), 4),
         "shape": e.get("shape"), "color": e.get("color")}
        for e in observation.get("perceived_entities", [])
    ]
    actor_state = (audit.get("world_state", {}).get("actors") or {}).get(audit["mochling_id"], {})
    return {
        "tick": audit["tick"],
        "actor": audit["mochling_id"],
        "proposed_verb": proposal.get("verb"),
        "proposed_target": proposal.get("target_id"),
        "executed_verb": executed.get("verb"),
        "executed_target": executed.get("target_id"),
        "status": executed.get("status"),
        "source": executed.get("source"),
        "outcome_status": outcome.get("status"),
        "reward": round(float(outcome.get("reward", 0.0)), 6),
        "nutrition": round(float(outcome.get("nutrition_gained", 0.0)), 6),
        "displacement": round(float(outcome.get("displacement", 0.0)), 6),
        "energy": round(float(body.get("energy", 0.0)), 6),
        "hunger": round(float(body.get("hunger", 0.0)), 6),
        "fatigue": round(float(body.get("fatigue", 0.0)), 6),
        "curiosity": round(float(body.get("curiosity", 0.0)), 6),
        "entity_count": len(entities),
        "entities": entities,
        "body_gate": audit.get("body_gates", {}).get("exhaustion", {}).get("active", False)
        or audit.get("body_gates", {}).get("fatigue_rest", {}).get("active", False),
        "memory_written": outcome.get("memory_written"),
        "exploration_fired": bool(
            (audit.get("model_inputs") or {}).get("selection_telemetry", {})
            .get("exploration_fired", False)),
        "working_last_action": (observation.get("working_state") or {}).get("last_action"),
        "working_last_outcome": (observation.get("working_state") or {}).get("last_outcome_status"),
        "working_ticks_since_action": (observation.get("working_state") or {}).get("ticks_since_action"),
        "attended_target": observation.get("attended_target_id"),
        "memory_bank_size": len((audit.get("model_inputs") or {}).get("memories_retrieved") or []),
        "context_tokens": len((audit.get("model_inputs") or {}).get("context_tokens") or []),
        "position": dict(actor_state.get("position") or {}),
        "heading": float(actor_state.get("heading", 0.0) or 0.0),
        "motor_mode": actor_state.get("motor_mode"),
        "motor_target": actor_state.get("motor_target_id"),
        "waypoint_count": len(actor_state.get("current_waypoints") or []),
    }


def session_telemetry_flag(audit: dict[str, Any]) -> bool:
    """Exploration is recorded on the decision history, not the audit record."""
    inputs = audit.get("model_inputs") or {}
    return bool(inputs.get("exploration_fired", False))


def collect(session: PopulationSession, decisions: int,
            actor_ids: list[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Step the world `decisions` times, returning per-actor decision records."""
    out: dict[str, list[dict[str, Any]]] = {}
    for _ in range(decisions):
        session.step(force_step=True)
        for actor_id, audit in session.runtime.last_step_audits.items():
            if actor_ids is not None and actor_id not in actor_ids:
                continue
            out.setdefault(actor_id, []).append(decision_record(audit))
    return out


def exploration_flags(session: PopulationSession, actor_ids: list[str]) -> dict[str, list[bool]]:
    """Read the selector telemetry the runtime stores per actor."""
    flags: dict[str, list[bool]] = {}
    for actor in session.actors:
        if actor.id not in actor_ids:
            continue
        flags[actor.id] = [bool(d.get("exploration_fired"))
                           for d in actor.cognition.decision_history]
    return flags


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def seeded_rng(seed: int) -> random.Random:
    return random.Random(seed)
