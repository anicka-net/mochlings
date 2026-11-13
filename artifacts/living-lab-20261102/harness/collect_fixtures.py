"""Collect real explanation fixtures from the live runtime (L0 evidence base).

Nothing here invents text. For each case the harness records the actual telemetry
the client receives, prints the exact fields a caption would cite, and records
which fields are MISSING for a clean caption (the additive receipts L0 must add).

Cases:
  A  self-eating (real EAT success + engram write)
  B  caretaker hand-feeding (caretaker action, no neural EAT, no engram)
  C  exhaustion gate (brain proposed something; the body executed WAIT)
  D  mask-selected EAT (low raw preference, high post-mask preference)
  E  honest negative (no interpretable motive: flat/weak preferences)
  F  rejected EAT (attempt refused by the validator, with the world's reason)

Run with the frozen mvp-0.11 brain, CPU only:
    PYTHONPATH=. python artifacts/living-lab-20261102/harness/collect_fixtures.py
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from mochi.actions.schema import Action, ActionVerb                     # noqa: E402
from mochi.core.geometry import Vec2D                                   # noqa: E402
from mochi.terrarium.habitat import TerrariumHabitat                    # noqa: E402
from mochi.terrarium.session import TerrariumSession                    # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "fixtures.json"
FLAT = TerrariumHabitat.PROFILE_FLAT_DEBUG


def _row_for(frame_state: dict, tick: int) -> dict | None:
    """The decision row for one tick from the learning-plane history."""
    plane = (frame_state.get("learning_plane") or {})
    for row in reversed(plane.get("decision_history", [])):
        if int(row.get("tick", -1)) == int(tick):
            return copy.deepcopy(row)
    return None


def _actor_name(frame: dict, actor_id: str) -> str | None:
    """The actor's recorded display name, never an invented label."""
    inspected = frame.get("inspected_actor") or {}
    if inspected.get("id") == actor_id:
        return inspected.get("name")
    for env in frame.get("mochlings", []) or []:
        if env.get("id") == actor_id:
            return env.get("name")
    return None


def _frame(session) -> dict:
    return session.get_world_state().to_dict()


def _envelope(frame: dict, actor_id: str) -> dict | None:
    """The per-actor envelope. In a population frame the top-level learning_plane,
    mochling and debug_telemetry belong to the PRIMARY actor only; joining any other
    actor's audit against them is the classic wrong-actor bug."""
    for env in frame.get("mochlings", []) or []:
        if env.get("id") == actor_id:
            return env
    if actor_id == "mochi-1" and "learning_plane" in frame:
        return frame
    return None


def self_env(frame: dict, actor_id: str) -> dict:
    """Per-actor envelope normalised to the top-level shape.

    In a 1.5 population frame the envelope's state view is under `state`, not
    `mochling`; reading `env["mochling"]` silently returns None and is the same
    class of bug as reading the top-level primary copy for another actor.
    """
    env = _envelope(frame, actor_id) or {}
    if "mochlings" in frame:
        return {"mochling": env.get("state") or {}, "learning_plane": env.get("learning_plane") or {}}
    return env


def _row_for_actor(frame: dict, actor_id: str, tick: int) -> dict | None:
    env = _envelope(frame, actor_id)
    if env is None:
        return None
    plane = env.get("learning_plane") or {}
    for row in reversed(plane.get("decision_history", [])):
        if int(row.get("tick", -1)) == int(tick):
            return copy.deepcopy(row)
    return None


def _place(session, entity_id: str, *, offset=(0.6, 0.0), caretaker=None) -> None:
    """Fixture placement, recorded explicitly in every case that uses it.

    This is a *fixture* setup, not a foraging measurement: the creature is put next
    to a target so the recorded decision contains the case we need. No case claims
    the creature found the target autonomously, and the placement is written into
    the fixture so a reviewer can see it.
    """
    habitat = session.habitat
    target = habitat.entities[entity_id]
    habitat.primary_creature.position = Vec2D(target.position.x + offset[0],
                                             target.position.y + offset[1])
    if caretaker is not None:
        habitat.caretaker_pos = Vec2D(*caretaker)


def _distance_to(session, entity_id: str) -> float | None:
    creature = session.habitat.primary_creature
    ent = session.habitat.entities.get(entity_id)
    if ent is None:
        return None
    return round(((ent.position.x - creature.position.x) ** 2 +
                  (ent.position.y - creature.position.y) ** 2) ** 0.5, 4)


def _entity_cue(frame: dict, entity_id: str) -> dict | None:
    """The entity view the client draws: shape, colour, size, distance.

    This is the observable cue, not simulator truth. The world entity views do not
    carry is_edible/nutrition, so the cue is safe to show; the entity *id* is a
    world-truth name and must not become caption text.
    """
    for ent in frame.get("entities", []) or []:
        if ent.get("id") == entity_id:
            return copy.deepcopy({k: ent.get(k) for k in ("shape", "color", "size",
                                                          "distance_to_creature")})
    return None


def _nearest_entity(habitat) -> tuple[str, float] | tuple[None, None]:
    creature = habitat.primary_creature
    if not habitat.entities:
        return None, None
    eid, dist = min(
        ((eid, ((ent.position.x - creature.position.x) ** 2 +
                (ent.position.y - creature.position.y) ** 2) ** 0.5)
         for eid, ent in habitat.entities.items()),
        key=lambda pair: pair[1])
    return eid, round(dist, 4)


def _cue_from_habitat(habitat, entity_id: str) -> dict | None:
    """Observable cue (shape/colour/size/distance) straight from the habitat.

    Used for cases where the entity no longer exists after the step (an executed
    EAT consumes it). It deliberately excludes is_edible/nutrition and the id is
    kept separate from the caption text.
    """
    ent = habitat.entities.get(entity_id)
    if ent is None:
        return None
    creature = habitat.primary_creature
    return {
        "shape": getattr(ent.shape, "value", str(ent.shape)),
        "color": getattr(ent.color, "value", str(ent.color)),
        "size": float(getattr(ent, "radius", 0.5)),
        "distance_to_creature": round(((ent.position.x - creature.position.x) ** 2 +
                                       (ent.position.y - creature.position.y) ** 2) ** 0.5, 4),
    }


def case_self_eat() -> dict:
    """A real executed EAT with its engram write."""
    session = TerrariumSession(seed=42, device="cpu", habitat_profile=FLAT)
    berry = next((eid for eid in sorted(session.habitat.entities)
                  if eid.startswith("red_berry")), None)
    _place(session, berry, offset=(0.6, 0.0))
    for _ in range(400):
        prev_distance = _distance_to(session, berry)
        prev_cue = _cue_from_habitat(session.habitat, berry)
        prev_nearest = _nearest_entity(session.habitat)
        session.step()
        frame = _frame(session)
        state = frame["mochling"]
        row = (frame.get("learning_plane") or {}).get("decision_history", [])
        if not row:
            continue
        last = row[-1]
        if last.get("executed_action", {}).get("verb") == "eat" and \
                last.get("action_status") == "success":
            tick = int(last["tick"])
            return {
                "case": "A_self_eat",
                "placement": f"creature placed 0.6 units from {berry} (fixture setup)",
                "actor_id": "mochi-1",
                "actor_name": _actor_name(frame, "mochi-1"),
                "timeline_epoch": int(frame.get("timeline_epoch", 1)),
                "tick": tick,
                "sim_time": float(frame.get("sim_time", 0.0)),
                "decision_row": copy.deepcopy(last),
                "engram_write": copy.deepcopy(
                    (frame.get("learning_plane") or {}).get("last_engram_write")),
                "recent_engrams": copy.deepcopy(frame.get("recent_engrams", []))[-3:],
                "frame_body": copy.deepcopy(state.get("body", {})),
                "frame_execution_source": state.get("execution_source"),
                "care_events": copy.deepcopy((frame.get("care") or {}).get("events", [])),
                "distance_to_target_before_step": prev_distance,
                "entity_cue": prev_cue,
                "entity_consumed_by_decision": True,
                "nearest_entity_before_step": {"id": prev_nearest[0], "distance": prev_nearest[1]},
                "sources_present": [
                    "learning_plane.decision_history[tick]",
                    "learning_plane.last_engram_write",
                    "recent_engrams",
                    "mochling.body",
                ],
                "missing_for_clean_caption": [
                    "decision row does not carry sim_time",
                    "decision row does not carry timeline_epoch",
                    "decision row does not carry actor_id (implied by the envelope only)",
                    "engram cue is decoded text from perceptual_features, not a world-truth name",
                ],
            }
    raise RuntimeError("no self-eat happened within 400 decisions")


def case_hand_feed() -> dict:
    """Caretaker hand-feeding: real care event, no neural EAT, no engram."""
    session = TerrariumSession(seed=42, device="cpu", habitat_profile=FLAT)
    habitat = session.habitat
    for _ in range(30):
        session.step()
    berry = next((eid for eid in sorted(habitat.entities) if eid.startswith("red_berry")), None)
    target = habitat.entities[berry]
    habitat.primary_creature.position = copy.deepcopy(target.position)
    habitat.caretaker_pos = copy.deepcopy(target.position)
    before_count = len(session.memory_bank.engrams)
    rows_before = len((_frame(session).get("learning_plane") or {}).get("decision_history", []))
    last_row_before = copy.deepcopy(
        ((_frame(session).get("learning_plane") or {}).get("decision_history") or [None])[-1])
    from mochi.terrarium.protocol import HandFeedCommand
    # Through the real player-command path, so last_applied_player_seq moves.
    ack = session.dispatch_command(HandFeedCommand(entity_id=berry, mochling_id="mochi-1",
                                                   player_seq=1))
    result = {"status": ack.get("status"), "event": ack.get("event")}
    frame = _frame(session)
    rows_after = len((frame.get("learning_plane") or {}).get("decision_history", []))
    return {
        "case": "B_hand_feed",
        "actor_id": "mochi-1",
        "actor_name": _actor_name(frame, "mochi-1"),
        "timeline_epoch": int(frame.get("timeline_epoch", 1)),
        "tick": int(frame.get("tick", 0)),
        "sim_time": float(frame.get("sim_time", 0.0)),
        "care_event": copy.deepcopy(result.get("event")),
        "care_events_after": copy.deepcopy((frame.get("care") or {}).get("events", [])),
        "memory_bank_before": before_count,
        "memory_bank_after": len(session.memory_bank.engrams),
        "decision_rows_before": rows_before,
        "decision_rows_after": rows_after,
        "decision_count_unchanged": rows_before == rows_after,
        "last_decision_row_before_feed": last_row_before,
        "last_applied_player_seq": frame.get("player", {}).get("last_applied_player_seq"),
        "care_ack": copy.deepcopy(ack),
        "sources_present": ["care.events[hand_feed]", "mochling.body", "memory_bank_count"],
        "missing_for_clean_caption": [
            "care event has no stable event_id (it is a list position in a 24-item ring)",
            "care event does not record whether the fed entity is a garden plant or its "
            "remaining portions",
            "no explicit statement that no neural EAT occurred; the caption must derive that "
            "from the absence of a same-tick decision row, which is a negative lookup",
        ],
    }


def case_exhaustion() -> dict:
    """Body gate: brain proposed, physiology executed WAIT."""
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, care_profile="cozy-v2",
                                habitat_profile=FLAT)
    for _ in range(400):
        session.step()
        audits = session.runtime.last_step_audits or {}
        for actor_id, audit in audits.items():
            if audit.get("body_gates", {}).get("exhaustion", {}).get("active"):
                frame = _frame(session)
                tick = int(audit["tick"])
                return {
                    "case": "C_exhaustion",
                    "actor_id": actor_id,
                    "actor_name": _actor_name(frame, actor_id),
                    "timeline_epoch": int(audit.get("timeline_epoch", 1)),
                    "tick": tick,
                    "sim_time": float(frame.get("sim_time", 0.0)),
                    "audit": {
                        "proposed_action": copy.deepcopy(audit.get("proposed_action")),
                        "executed_action": copy.deepcopy(audit.get("executed_action")),
                        "body_gates": copy.deepcopy(audit.get("body_gates")),
                        "outcome": {k: copy.deepcopy(audit.get("outcome", {}).get(k))
                                    for k in ("status", "source", "reward",
                                              "nutrition_gained", "memory_written")},
                        "body_state_after": copy.deepcopy(
                            audit.get("outcome", {}).get("body_state_after")),
                    },
                    "decision_row": _row_for_actor(frame, actor_id, tick),
                    "row_source": "frame.mochlings[id=%s].learning_plane (per-actor envelope)"
                                  % actor_id,
                    "frame_flags": {
                        "is_exhausted": (self_env(frame, actor_id).get("mochling") or {}).get(
                            "is_exhausted"),
                        "execution_source": (self_env(frame, actor_id).get("mochling") or {}).get(
                            "execution_source"),
                        "body": copy.deepcopy((self_env(frame, actor_id).get("mochling") or {}).get("body")),
                    },
                    "sources_present": [
                        "runtime.last_step_audits[actor].body_gates (LAST STEP ONLY)",
                        "learning_plane.decision_history[tick].execution_source",
                        "mochling.is_exhausted (current frame only)",
                    ],
                    "missing_for_clean_caption": [
                        "decision rows do not carry body_gates, so after the next step the "
                        "'why' is gone; the card cannot say which gate fired",
                        "decision rows do not carry the proposal-vs-execution delta explicitly",
                        "body_gate provenance lives only in the volatile last_step_audits",
                    ],
                }
    raise RuntimeError("no exhaustion tick within 400 decisions")


def case_mask_selected_eat() -> dict:
    """Low raw EAT preference, high post-mask EAT preference, executed EAT."""
    session = TerrariumSession(seed=42, device="cpu", habitat_profile=FLAT)
    berry = next((eid for eid in sorted(session.habitat.entities)
                  if eid.startswith("red_berry")), None)
    _place(session, berry, offset=(0.9, 0.0))
    best = None
    for _ in range(500):
        prev_distance = _distance_to(session, berry)
        prev_cue = _cue_from_habitat(session.habitat, berry)
        prev_nearest = _nearest_entity(session.habitat)
        session.step()
        frame = _frame(session)
        rows = (frame.get("learning_plane") or {}).get("decision_history", [])
        if not rows:
            continue
        row = rows[-1]
        raw = row.get("raw_verb_probs", {}).get("eat", 0.0)
        post = row.get("post_mask_verb_probs", {}).get("eat", 0.0)
        if row.get("executed_action", {}).get("verb") == "eat" and row.get("action_status") == "success" \
                and post - raw > 0.15:
            best = {
                "case": "D_mask_selected_eat",
                "actor_name": _actor_name(frame, "mochi-1"),
                "placement": f"separate session; creature placed 0.9 units from {berry} "
                             "(fixture setup, not the same run as case A)",
                "distance_to_target_before_step": prev_distance,
                "entity_cue": prev_cue,
                "nearest_entity_before_step": {"id": prev_nearest[0], "distance": prev_nearest[1]},
                "actor_id": "mochi-1",
                "timeline_epoch": int(frame.get("timeline_epoch", 1)),
                "tick": int(row["tick"]),
                "sim_time": float(frame.get("sim_time", 0.0)),
                "decision_row": copy.deepcopy(row),
                "engram_write": copy.deepcopy(
                    (frame.get("learning_plane") or {}).get("last_engram_write")),
                "recent_engrams": copy.deepcopy(frame.get("recent_engrams", []))[-3:],
                "debug_telemetry": copy.deepcopy(frame.get("debug_telemetry", {})),
                "raw_minus_post": round(raw - post, 4),
                "sources_present": [
                    "learning_plane.decision_history[tick].raw_verb_probs",
                    "learning_plane.decision_history[tick].post_mask_verb_probs",
                    "debug_telemetry.valid_verb_mask",
                ],
                "missing_for_clean_caption": [
                    "the mask reason per verb is not stored per decision (only the boolean "
                    "mask of the CURRENT frame), so 'why EAT was allowed' is not retained",
                    "decision row does not carry the target-distance/contact evidence that "
                    "the mask was computed from",
                ],
            }
            break
    if best is None:
        raise RuntimeError("no mask-selected EAT found within 500 decisions")
    return best


def case_honest_negative() -> dict:
    """The boring case: nothing notable happened, and the record says so.

    Selected mechanically, with the two confounds that ruined the first attempt
    excluded: the executed verb must be the GREEDY post-mask argmax (so the choice
    was neither mask-forced nor exploration-sampled), the raw argmax must equal the
    executed verb (no mask changed the winner), no engram may be written, and the
    decision must have no target.
    """
    session = TerrariumSession(seed=42, device="cpu", habitat_profile=FLAT)
    session.habitat.primary_creature.position = Vec2D(14.0, 14.0)
    spreads = []
    for _ in range(500):
        session.step()
        frame = _frame(session)
        rows = (frame.get("learning_plane") or {}).get("decision_history", [])
        if not rows:
            continue
        row = rows[-1]
        raw = row.get("raw_verb_probs", {})
        post = row.get("post_mask_verb_probs", {})
        values = [float(v) for v in raw.values()]
        if values:
            spreads.append(round(max(values) - min(values), 4))
        executed = row.get("executed_action", {})
        verb = executed.get("verb")
        greedy = bool(post) and max(post, key=lambda k: float(post[k])) == verb
        raw_greedy = bool(raw) and max(raw, key=lambda k: float(raw[k])) == verb
        if verb in ("wait", "look") and not row.get("memory_written") \
                and row.get("execution_source") == "controller" \
                and not row.get("exploration_fired") \
                and greedy and raw_greedy \
                and row.get("target_id") is None:
            creature = session.habitat.primary_creature
            nearest = min(
                ((eid, ((ent.position.x - creature.position.x) ** 2 +
                        (ent.position.y - creature.position.y) ** 2) ** 0.5)
                 for eid, ent in session.habitat.entities.items()),
                key=lambda pair: pair[1])
            spreads.sort()
            return {
                "case": "E_honest_negative",
                "actor_name": _actor_name(frame, "mochi-1"),
                "placement": "creature starts at (14.0, 14.0), far from every target so "
                             "no entity is in reach; the selected tick is the first "
                             "decision meeting the boring criterion below",
                "selection_rule": "executed verb is the raw and post-mask argmax "
                                  "(greedy, unmasked), exploration_fired false, no "
                                  "target, no engram written, execution_source controller",
                "actor_id": "mochi-1",
                "timeline_epoch": int(frame.get("timeline_epoch", 1)),
                "tick": int(row["tick"]),
                "sim_time": float(frame.get("sim_time", 0.0)),
                "decision_row": copy.deepcopy(row),
                "body": copy.deepcopy((frame.get("mochling") or {}).get("body", {})),
                "distance_to_nearest_entity": round(nearest[1], 4),
                "nearest_entity_id": nearest[0],
                "raw_spread_this_decision": round(
                    max(values) - min(values), 4) if values else None,
                "raw_spread_median_over_run": spreads[len(spreads) // 2] if spreads else None,
                "sources_present": [
                    "learning_plane.decision_history[tick] (the negative itself)",
                    "mochling.body",
                    "habitat entity positions (distance evidence)",
                ],
                "missing_for_clean_caption": [
                    "no field states that the record does not support a motive; the caption "
                    "rule must make 'unknown' a first-class outcome rather than an absence",
                    "retrieval is recorded but its influence is not: the card must not "
                    "upgrade 'memories were retrieved' into 'they changed the choice'",
                    "an absent memory_written is a NEGATIVE lookup: the client must check "
                    "the tick, not merely whether the field exists",
                ],
            }
    raise RuntimeError("no boring decision found within 500 decisions")


def case_rejected_eat() -> dict:
    """An EAT attempt the validator refused, with the world's own reason."""
    session = TerrariumSession(seed=42, device="cpu", habitat_profile=FLAT)
    rock = next((eid for eid in sorted(session.habitat.entities)
                 if eid.startswith("yellow_rock")), None)
    _place(session, rock, offset=(0.6, 0.0))
    for _ in range(600):
        session.step()
        frame = _frame(session)
        rows = (frame.get("learning_plane") or {}).get("decision_history", [])
        if not rows:
            continue
        row = rows[-1]
        status = str(row.get("action_status", ""))
        if row.get("selected_verb") == "eat" and status.startswith("rejected"):
            return {
                "case": "F_rejected_eat",
                "actor_name": _actor_name(frame, "mochi-1"),
                "placement": f"creature placed 0.6 units from {rock} (fixture setup)",
                "actor_id": "mochi-1",
                "timeline_epoch": int(frame.get("timeline_epoch", 1)),
                "tick": int(row["tick"]),
                "sim_time": float(frame.get("sim_time", 0.0)),
                "decision_row": copy.deepcopy(row),
                "engram_write": copy.deepcopy(
                    (frame.get("learning_plane") or {}).get("last_engram_write")),
                "recent_engrams": copy.deepcopy(frame.get("recent_engrams", []))[-2:],
                "distance_to_target_at_decision": _distance_to(session, rock),
                "entity_cue": _entity_cue(frame, rock),
                "world_truth_note": "the entity id, EntityType.FOOD=False and the "
                                    "validator's reason are simulator truth; the "
                                    "observation shows only a cue (shape/colour)",
                "sources_present": [
                    "learning_plane.decision_history[tick].action_status",
                    "learning_plane.decision_history[tick].executed_action",
                    "learning_plane.last_engram_write (rejection wrote an engram)",
                ],
                "missing_for_clean_caption": [
                    "decision row carries the status enum but NOT the validator's human "
                    "reason string (ActionOutcome.message), so 'too far' vs 'not edible' must "
                    "be re-derived, which L0 forbids",
                    "rejection distance/affordance evidence is not retained per decision",
                ],
            }
    raise RuntimeError("no rejected EAT found within 600 decisions")


def main() -> int:
    cases = [case_self_eat(), case_hand_feed(), case_exhaustion(),
             case_mask_selected_eat(), case_honest_negative(), case_rejected_eat()]
    OUT.write_text(json.dumps({"checkpoint_id": "mvp-0.11", "seed": 42,
                               "profile": FLAT, "cases": cases}, indent=2) + "\n")
    for case in cases:
        print(f"\n=== {case['case']}  actor={case['actor_id']} tick={case['tick']} "
              f"sim_t={case['sim_time']}")
        print(json.dumps({k: case[k] for k in case
                          if k in ("raw_minus_post", "raw_spread")}, indent=2))
        print("missing:", *[f"    - {m}" for m in case["missing_for_clean_caption"]],
              sep="\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
