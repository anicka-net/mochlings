"""Population save format 1.5: one shared world plus every actor's own state.

The save reuses the canonical single-creature 1.4 serialization verbatim for
the shared world and the primary actor (entities, ecology, day clock, ambient
and world RNG, primary brain context/selector RNG, primary memory bank). The
`population` section then adds the primary's bounded cognition presentation
buffers, the shared touch target, and one record per NON-primary actor —
physical state (body, motor, sleep, novelty), cognition state (cadence
offset, utterances, counters, presentation buffers), memory bank, rolling
context tokens, selector RNG and appearance. Nothing but small actor-owned
state is duplicated; the shared world is stored exactly once.

The OPTIONAL top-level `family` block (1.5) adds the founder reset scenario,
per-actor life/genome records for every saved actor, the pending birth's
stable identity, the family event ring, counters, cooldown and the private
birth RNG state. A 1.5 save without the block is an older family-less save:
it restores exactly as before and gets neutral life metadata derived from the
restored appearance, with saved body parameters left untouched.

Restore semantics:
- 1.2-1.4 saves restore the shared world and exactly ONE real primary; a
  legacy save carries no second actor and none is invented (extra live
  actors are dropped, not fabricated).
- 1.5 saves restore actor IDs and count exactly. Missing non-primary actor
  owners are constructed fresh from the SAME trained checkpoint (separate
  brain context, selector RNG, memory bank and appearance; no random or
  untrained fallback), then overwritten with the saved per-actor state.
  Continuation is exact, including the shared partial-frame cognition
  offset. All validation happens on staged objects; a failure anywhere
  leaves the live runtime and the ambient Python/Torch RNG untouched.
- 1.5 saves with a family block additionally restore family state; any
  inconsistency between the genome records and the saved appearance/body
  state rejects the whole save atomically. Post-birth saves restore the
  child as a genuine third owner and never repeat the birth.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional

import torch

from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import Engram
from mochi.perception.working_state import WorkingInteractionState
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.day_cycle import (
    CARE_PROFILE_LEGACY, CARE_PROFILES, profile_has_energy_exhaustion)
from mochi.terrarium.devices import DeviceGraph
from mochi.terrarium.genetics import (
    ALL_LOCI,
    LOCUS_DEFAULTS,
    REQUIRED_LOCI,
    Genome,
    LifeRecord,
    check_expressed_consistency,
    neutral_life,
    plausible_mutation,
)
from mochi.terrarium.persistence import (
    SUPPORTED_SAVE_FORMAT_VERSIONS,
    TerrariumSaveManager,
    _runtime_configuration,
)

POPULATION_SAVE_FORMAT_VERSION = "1.5"


def _serialize_brain_state(brain) -> Dict[str, Any]:
    """Full identity/config plus restorable rolling state of one brain."""
    selector_state = brain.action_selector.rng.getstate()
    record: Dict[str, Any] = {
        "checkpoint_identity": dict(brain.checkpoint_identity),
        "model_name": getattr(brain, "model_name", ""),
        "ancestor_revision": getattr(brain, "ancestor_revision", None),
        "ancestor_hash": brain.get_ancestor_hash() if hasattr(brain, "get_ancestor_hash") else "",
        "runtime_configuration": _runtime_configuration(brain),
        "context_tokens": list(brain.context.token_ids),
        "selector_rng": [selector_state[0], list(selector_state[1]), selector_state[2]],
    }
    if getattr(brain, "last_selection_telemetry", None) is not None:
        record["last_selection_telemetry"] = brain.last_selection_telemetry.to_dict()
    return record


def _serialize_cognition_extras(cognition) -> Dict[str, Any]:
    """Bounded presentation buffers the canonical 1.4 bundle does not carry."""
    return {
        "latest_written_engram_id": cognition.latest_written_engram_id,
        "last_sleep_consolidation_audit": copy.deepcopy(cognition.last_sleep_consolidation_audit),
        "decision_history": copy.deepcopy(cognition.decision_history),
        "last_engram_write": copy.deepcopy(cognition.last_engram_write),
        "consolidation_events": copy.deepcopy(cognition.consolidation_events),
        "last_decision_latency_ms": cognition.last_decision_latency_ms,
        "last_paired_prob_deltas": copy.deepcopy(cognition.last_paired_prob_deltas),
        "last_memory_state": copy.deepcopy(cognition.brain.get_last_memory_state()),
        "last_explanation": copy.deepcopy(cognition.last_explanation),
    }


def _serialize_actor_record(actor) -> Dict[str, Any]:
    """Serialize one non-primary actor's own physical and cognitive state."""
    state, cognition = actor.state, actor.cognition
    return {
        "id": actor.id,
        "name": actor.name,
        "physical": {
            "position": {"x": state.position.x, "y": state.position.y},
            "heading": state.heading,
            "body_state": state.body_state.to_dict(),
            "working_state": state.working_state.to_dict(),
            "physiology": dict(vars(state.physiology)),
            "motor_mode": state.motor_mode,
            "motor_target_id": state.motor_target_id,
            "motor_velocity": {"x": state.motor_velocity.x, "y": state.motor_velocity.y},
            "current_waypoints": [
                [surf_id, [pt.x, pt.y]] for surf_id, pt in state.current_waypoints
            ],
            "current_waypoint_idx": int(state.current_waypoint_idx),
            "seen_entity_ids": sorted(state.seen_entity_ids),
            "inspected_entity_ids": sorted(state.inspected_entity_ids),
            "sleep_ticks": int(state.sleep_ticks),
            "sleep_episode_count": int(state.sleep_episode_count),
            "is_sleeping": bool(state.is_sleeping),
            "sleep_consolidation_due": bool(state.sleep_consolidation_due),
            "is_resting": bool(state.is_resting),
            "rest_ticks": int(state.rest_ticks),
            "is_exhausted": bool(state.is_exhausted),
            "exhausted_ticks": int(state.exhausted_ticks),
        },
        "cognition": {
            "cognition_interval": cognition.cognition_interval,
            "time_since_last_cognition": cognition.time_since_last_cognition,
            "last_caretaker_utterance": cognition.last_caretaker_utterance,
            "last_mochi_utterance": cognition.last_mochi_utterance,
            "last_mochi_utterance_seq": cognition.last_mochi_utterance_seq,
            "action_event_seq": cognition.action_event_seq,
            "sleep_consolidation_count": cognition.sleep_consolidation_count,
            "appearance": cognition.appearance.to_dict(),
            "memory_bank": {
                "capacity": cognition.memory_bank.capacity,
                "reinforcement_rate": cognition.memory_bank.reinforcement_rate,
                "next_id": getattr(cognition.memory_bank, "_next_id", len(cognition.memory_bank.engrams)),
                "engrams": copy.deepcopy([eng.to_dict() for eng in cognition.memory_bank.engrams]),
            },
            "brain": _serialize_brain_state(cognition.brain),
            **_serialize_cognition_extras(cognition),
        },
    }


def _stage_brain(brain):
    """Copyable brain shell: shared frozen weights, private mutable state."""
    staged = copy.copy(brain)
    staged.context = copy.deepcopy(brain.context)
    staged.action_selector = copy.deepcopy(brain.action_selector)
    staged.last_selection_telemetry = None
    return staged


def _validate_brain_identity(saved: Dict[str, Any], brain, actor_label: str) -> None:
    """Full checkpoint/config preflight for one actor before any mutation."""
    checks = {
        "checkpoint_identity": getattr(brain, "checkpoint_identity", None),
        "model_name": getattr(brain, "model_name", ""),
        "ancestor_revision": getattr(brain, "ancestor_revision", None),
        "runtime_configuration": _runtime_configuration(brain),
    }
    if hasattr(brain, "get_ancestor_hash"):
        checks["ancestor_hash"] = brain.get_ancestor_hash()
    for key, live_value in checks.items():
        if saved.get(key) != live_value:
            raise ValueError(
                f"Actor {actor_label} saved brain {key} mismatch; live session unchanged")
    if not checks["checkpoint_identity"] or not saved.get("checkpoint_identity"):
        raise ValueError(f"Actor {actor_label} save lacks verified checkpoint identity")


def _restore_cognition_extras(cognition, data: Dict[str, Any]) -> None:
    """Restore bounded presentation buffers (deep copies, never live lists)."""
    history = data.get("decision_history", [])
    events = data.get("consolidation_events", [])
    if not isinstance(history, list) or not isinstance(events, list):
        raise ValueError("Cognition presentation buffers must be lists")
    if len(history) > 32 or len(events) > 8 or any(
            not isinstance(item, dict) for item in history + events):
        raise ValueError("Invalid bounded cognition presentation buffers")
    cognition.latest_written_engram_id = data.get("latest_written_engram_id")
    cognition.last_sleep_consolidation_audit = copy.deepcopy(
        data.get("last_sleep_consolidation_audit"))
    cognition.decision_history = copy.deepcopy(history)
    cognition.last_engram_write = copy.deepcopy(data.get("last_engram_write"))
    cognition.consolidation_events = copy.deepcopy(events)
    try:
        latency = float(data.get("last_decision_latency_ms", 0.0))
    except (ValueError, TypeError):
        raise ValueError("last_decision_latency_ms must be numeric")
    if not math.isfinite(latency) or latency < 0:
        raise ValueError("last_decision_latency_ms must be finite and non-negative")
    cognition.last_decision_latency_ms = latency
    cognition.last_paired_prob_deltas = copy.deepcopy(data.get("last_paired_prob_deltas"))
    memory_state = data.get("last_memory_state")
    if memory_state is not None and not isinstance(memory_state, dict):
        raise ValueError("last_memory_state must be an object or null")
    cognition.brain.last_memory_state = copy.deepcopy(memory_state)
    explanation = data.get("last_explanation")
    if explanation is not None and not isinstance(explanation, dict):
        raise ValueError("last_explanation must be an object or null")
    cognition.last_explanation = copy.deepcopy(explanation)


def _restore_actor_record(record: Dict[str, Any], state: CreatureState,
                          bank: EngramMemoryBank, brain,
                          topology) -> None:
    """Validate and restore one non-primary actor record onto staged objects.

    Raises ValueError on any invalid field; the caller discards all staged
    mutations, so a failure never touches live state.
    """
    label = repr(record.get("id"))
    physical = record.get("physical")
    cognition_data = record.get("cognition")
    if not isinstance(physical, dict) or not isinstance(cognition_data, dict):
        raise ValueError(f"Actor {label} record requires 'physical' and 'cognition' objects")

    position = physical.get("position")
    if not isinstance(position, dict):
        raise ValueError(f"Actor {label} position must be a dict")
    try:
        px, py = float(position["x"]), float(position["y"])
    except (KeyError, ValueError, TypeError):
        raise ValueError(f"Actor {label} position must be numeric")
    if not math.isfinite(px) or not math.isfinite(py):
        raise ValueError(f"Actor {label} position must be finite")
    state.position = Vec2D(px, py)

    try:
        state.heading = float(physical.get("heading", 0.0))
    except (ValueError, TypeError):
        raise ValueError(f"Actor {label} heading must be numeric")
    if not math.isfinite(state.heading):
        raise ValueError(f"Actor {label} heading must be finite")

    body_data = physical.get("body_state", {})
    if not isinstance(body_data, dict):
        raise ValueError(f"Actor {label} body_state must be an object")
    state.body_state = BodyState.from_dict(body_data)
    if not all(math.isfinite(v) for v in vars(state.body_state).values()):
        raise ValueError(f"Actor {label} body_state values must be finite")

    state.working_state = WorkingInteractionState.from_dict(physical.get("working_state", {}))

    physiology_params = physical.get("physiology")
    if not isinstance(physiology_params, dict):
        raise ValueError(f"Actor {label} physiology parameters must be an object")
    for key in vars(state.physiology):
        if key not in physiology_params:
            raise ValueError(f"Actor {label} missing physiology parameter {key}")
        try:
            value = float(physiology_params[key])
        except (ValueError, TypeError):
            raise ValueError(f"Actor {label} physiology parameter {key} must be numeric")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Actor {label} invalid physiology parameter {key}")
        setattr(state.physiology, key, value)

    state.motor_mode = str(physical.get("motor_mode", "stopped"))
    # Peer motor targets are actor IDs; a non-string would corrupt the
    # combined target lookup, so it is rejected before any restore mutation.
    motor_target = physical.get("motor_target_id")
    if motor_target is not None and not isinstance(motor_target, str):
        raise ValueError(f"Actor {label} motor_target_id must be a string or null")
    state.motor_target_id = motor_target
    motor_velocity = physical.get("motor_velocity", {})
    if not isinstance(motor_velocity, dict):
        raise ValueError(f"Actor {label} motor_velocity must be a dict")
    try:
        state.motor_velocity = Vec2D(float(motor_velocity.get("x", 0.0)),
                                     float(motor_velocity.get("y", 0.0)))
    except (ValueError, TypeError):
        raise ValueError(f"Actor {label} motor_velocity must be numeric")

    saved_waypoints = physical.get("current_waypoints", [])
    if not isinstance(saved_waypoints, list):
        raise ValueError(f"Actor {label} current_waypoints must be a list")
    raw_idx = physical.get("current_waypoint_idx", 0)
    if not isinstance(raw_idx, int) or isinstance(raw_idx, bool):
        raise ValueError(f"Actor {label} current_waypoint_idx must be an integer")
    restored_waypoints = []
    for item in saved_waypoints:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Actor {label} invalid waypoint item {item!r}")
        surf_id, pt = item
        if not isinstance(surf_id, str):
            raise ValueError(f"Actor {label} waypoint surface ID must be a string")
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"Actor {label} waypoint coordinates must be a pair")
        try:
            wx, wy = float(pt[0]), float(pt[1])
        except (ValueError, TypeError):
            raise ValueError(f"Actor {label} waypoint coordinates must be numeric")
        if not math.isfinite(wx) or not math.isfinite(wy):
            raise ValueError(f"Actor {label} waypoint coordinates must be finite")
        if topology is None:
            raise ValueError(
                f"Actor {label} has saved waypoints but the restored habitat has no topology")
        if surf_id not in topology.surfaces:
            raise ValueError(f"Actor {label} unknown surface ID in waypoint: {surf_id!r}")
        vec_pt = Vec2D(wx, wy)
        if topology.surfaces[surf_id].distance_to_point(vec_pt) > 0.05:
            raise ValueError(
                f"Actor {label} waypoint {vec_pt} does not lie on surface {surf_id!r}")
        restored_waypoints.append((surf_id, vec_pt))
    if not 0 <= raw_idx <= len(restored_waypoints):
        raise ValueError(f"Actor {label} waypoint index out of bounds")
    state.current_waypoints = restored_waypoints
    state.current_waypoint_idx = raw_idx

    seen = physical.get("seen_entity_ids", [])
    inspected = physical.get("inspected_entity_ids", [])
    if not isinstance(seen, list) or not isinstance(inspected, list):
        raise ValueError(f"Actor {label} novelty sets must be lists")
    state.seen_entity_ids = set(seen)
    state.inspected_entity_ids = set(inspected)

    for key in ("sleep_ticks", "sleep_episode_count", "rest_ticks"):
        raw = physical.get(key, 0)
        if not isinstance(raw, int) or isinstance(raw, bool) or raw < 0:
            raise ValueError(f"Actor {label} {key} must be a non-negative integer")
        setattr(state, key, raw)
    state.is_sleeping = bool(physical.get("is_sleeping", False))
    state.sleep_consolidation_due = bool(physical.get("sleep_consolidation_due", False))
    # Body fatigue rest state: strict types, staged before the commit, so a
    # malformed record rejects the whole save without touching live actors.
    raw_resting = physical.get("is_resting", False)
    if not isinstance(raw_resting, bool):
        raise ValueError(f"Actor {label} is_resting must be a boolean")
    state.is_resting = raw_resting
    if not state.is_resting and state.rest_ticks != 0:
        raise ValueError(f'Actor {label} inactive body rest must have zero rest_ticks')

    # Nonlethal energy exhaustion state: strict types and internal consistency,
    # staged before the commit so a malformed record rejects the whole save
    # without touching live actors.
    raw_exhausted = physical.get("is_exhausted", False)
    if not isinstance(raw_exhausted, bool):
        raise ValueError(f"Actor {label} is_exhausted must be a boolean")
    state.is_exhausted = raw_exhausted
    raw_exhausted_ticks = physical.get("exhausted_ticks", 0)
    if (not isinstance(raw_exhausted_ticks, int) or isinstance(raw_exhausted_ticks, bool)
            or raw_exhausted_ticks < 0):
        raise ValueError(f"Actor {label} exhausted_ticks must be a non-negative integer")
    state.exhausted_ticks = raw_exhausted_ticks
    if not state.is_exhausted and state.exhausted_ticks != 0:
        raise ValueError(f'Actor {label} inactive body exhaustion must have zero exhausted_ticks')

    # Cognition: cadence/scheduling, utterances, counters, memory, brain.
    try:
        interval = float(cognition_data.get("cognition_interval"))
        ts = float(cognition_data.get("time_since_last_cognition"))
    except (ValueError, TypeError):
        raise ValueError(f"Actor {label} cadence/offset must be numeric")
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError(f"Actor {label} invalid cognition_interval")
    if not math.isfinite(ts) or not 0 <= ts < interval:
        raise ValueError(f"Actor {label} invalid time_since_last_cognition")

    mb_data = cognition_data.get("memory_bank", {})
    if not isinstance(mb_data, dict):
        raise ValueError(f"Actor {label} memory_bank must be an object")
    try:
        bank.capacity = int(mb_data["capacity"])
        bank.reinforcement_rate = float(mb_data["reinforcement_rate"])
    except (KeyError, ValueError, TypeError):
        raise ValueError(f"Actor {label} invalid memory bank parameters")
    engrams = mb_data.get("engrams", [])
    if not isinstance(engrams, list) or bank.capacity < 1 or len(engrams) > bank.capacity:
        raise ValueError(f"Actor {label} invalid saved memory capacity")
    bank.clear()
    for eng_dict in engrams:
        bank.insert(Engram.from_dict(eng_dict))
    if "next_id" in mb_data:
        bank._next_id = int(mb_data["next_id"])

    brain_data = cognition_data.get("brain", {})
    if not isinstance(brain_data, dict):
        raise ValueError(f"Actor {label} brain record must be an object")
    saved_selector = brain_data.get("selector_rng")
    if not isinstance(saved_selector, list) or len(saved_selector) != 3:
        raise ValueError(f"Actor {label} missing selector RNG state")
    brain.context.token_ids = list(brain_data.get("context_tokens", []))
    brain.action_selector.rng.setstate(
        (saved_selector[0], tuple(saved_selector[1]), saved_selector[2]))
    if "last_selection_telemetry" in brain_data and hasattr(brain, "last_selection_telemetry"):
        from mochi.brain.selection import SelectionTelemetry
        brain.last_selection_telemetry = SelectionTelemetry.from_dict(
            brain_data["last_selection_telemetry"])


def _apply_record_cognition(cognition, record: Dict[str, Any], interval: float,
                            shared_offset: float) -> None:
    """Commit one record's cognition metadata onto a live cognition owner."""
    cognition_data = record["cognition"]
    cognition.cognition_interval = interval
    cognition.time_since_last_cognition = shared_offset
    cognition.last_caretaker_utterance = cognition_data.get("last_caretaker_utterance")
    cognition.last_mochi_utterance = cognition_data.get("last_mochi_utterance")
    cognition.last_mochi_utterance_seq = int(cognition_data.get("last_mochi_utterance_seq", 0))
    cognition.action_event_seq = int(cognition_data.get("action_event_seq", 0))
    cognition.sleep_consolidation_count = int(cognition_data.get("sleep_consolidation_count", 0))
    if "appearance" in cognition_data:
        cognition.appearance = MochlingAppearance.from_dict(cognition_data["appearance"])
    _restore_cognition_extras(cognition, cognition_data)


FAMILY_EVENT_KINDS = ("pairing", "birth")


def _serialize_family(runtime) -> Dict[str, Any]:
    """Serialize the runtime-owned family state (optional additive block)."""
    fam = runtime.family
    rng_state = fam.birth_rng.getstate()
    pending = fam.pending
    return {
        "scenario": {
            "seed": int(fam.scenario_seed),
            "founder_ids": list(fam.founder_ids),
            "founder_genomes": {fid: fam.founder_genomes[fid].to_dict()
                                for fid in fam.founder_ids},
            "checkpoint_path": fam.checkpoint_path,
            "ancestor_name": fam.ancestor_name,
            "family_demo": fam.family_demo,
            "care_profile": fam.care_profile,
            "starter_food": bool(fam.starter_food),
            "birth_scenario": (None if fam.birth_scenario is None else
                               {"name": fam.birth_scenario.name,
                                "offset": list(fam.birth_scenario.offset),
                                "food": fam.birth_scenario.food,
                                "food_offset": list(fam.birth_scenario.food_offset),
                                "rooted": bool(fam.birth_scenario.rooted),
                                "entity_prefix": fam.birth_scenario.entity_prefix}),
        },
        "actor_records": {**{aid: copy.deepcopy(entry['life']) for aid, entry in runtime.archive.items()},
                          **{actor.id: actor.life.to_dict() for actor in runtime.actors}},
        "pending": None if pending is None else {
            "id": pending["id"],
            "parent_ids": list(pending["parent_ids"]),
            "due_at_sim": float(pending["due_at_sim"]),
            "ceremony": pending.get("ceremony", False),
        },
        "events": copy.deepcopy(fam.events),
        "birth_counter": int(fam.birth_counter),
        "next_actor_number": int(fam.next_actor_number),
        "max_creatures": int(fam.max_creatures),
        "cooldown_until_sim": float(fam.cooldown_until_sim),
        "parent_cooldowns": {str(pid): float(until)
                             for pid, until in fam.parent_cooldowns.items()},
        "birth_rng": [rng_state[0], list(rng_state[1]), rng_state[2]],
    }


def _parse_family_block(family_data: Any, primary_id: str,
                        saved_ids: List[str],
                        primary_appearance_data: Dict[str, Any],
                        primary_physiology: Dict[str, Any],
                        population_records_by_id: Dict[str, Dict[str, Any]],
                        archived_records: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Strictly validate and parse the family block BEFORE any live mutation.

    Raises ValueError on malformed data; nothing is mutated and no shared RNG
    is consumed (the birth RNG state is only probed on a scratch stream).
    """
    if not isinstance(family_data, dict):
        raise ValueError("Format 1.5 'family' block must be an object")
    scenario = family_data.get("scenario")
    if not isinstance(scenario, dict):
        raise ValueError("Family block requires a 'scenario' object")
    seed = scenario.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Family scenario seed must be an integer")
    founder_ids = scenario.get("founder_ids")
    if (not isinstance(founder_ids, list) or not founder_ids
            or not all(isinstance(f, str) and f.strip() for f in founder_ids)
            or len(set(founder_ids)) != len(founder_ids)):
        raise ValueError("Family scenario founder_ids must be unique nonempty strings")
    founder_genomes_data = scenario.get("founder_genomes")
    if not isinstance(founder_genomes_data, dict) or set(founder_genomes_data) != set(founder_ids):
        raise ValueError("Family scenario must carry one genome per founder")
    founder_genomes: Dict[str, Genome] = {}
    for fid in founder_ids:
        genome = Genome.from_dict(founder_genomes_data[fid])
        for name in ALL_LOCI:
            for allele in genome.locus(name):
                if allele.origin_parent_id is not None:
                    raise ValueError(f"Founder {fid!r} genome carries parental provenance")
        founder_genomes[fid] = genome
    checkpoint_path = scenario.get("checkpoint_path")
    if checkpoint_path is not None and not isinstance(checkpoint_path, str):
        raise ValueError("Family scenario checkpoint_path must be a string or null")
    ancestor_name = scenario.get("ancestor_name")
    if not isinstance(ancestor_name, str) or not ancestor_name.strip():
        raise ValueError("Family scenario ancestor_name must be a nonempty string")
    family_demo = scenario.get('family_demo', False)
    if not isinstance(family_demo, bool) or (family_demo and len(founder_ids) != 2):
        raise ValueError('Prepared family scenario requires two founders')
    # Care pacing profile. ANY older save that predates the profile field
    # restores 'legacy' — even when it carries family_demo=True — so the
    # committed pre-profile saved-state diagnostics reproduce unchanged. An
    # explicitly present but unknown profile is corruption and rejects the
    # whole save atomically.
    care_profile = scenario.get('care_profile', CARE_PROFILE_LEGACY)
    if care_profile not in CARE_PROFILES:
        raise ValueError(f"Family scenario care_profile {care_profile!r} is unknown")
    # Scenario option (off by default). A save that predates the field restores
    # the default, so old worlds reproduce unchanged; an explicitly present but
    # non-boolean value is corruption.
    starter_food = scenario.get('starter_food', False)
    if not isinstance(starter_food, bool):
        raise ValueError('Family scenario starter_food must be a boolean')
    # Explicitly named research birth scenario. Absent on every save that predates
    # it, which restores None (plain nest birth, no authored food).
    raw_scenario = scenario.get('birth_scenario')
    birth_scenario = None
    if raw_scenario is not None:
        from mochi.terrarium.population import BirthScenario
        if not isinstance(raw_scenario, dict):
            raise ValueError('Family scenario birth_scenario must be an object or null')
        name = raw_scenario.get('name')
        if not isinstance(name, str) or not name:
            raise ValueError('Birth scenario name must be a nonempty string')
        def _pair(key: str):
            value = raw_scenario.get(key, [0.0, 0.0])
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f'Birth scenario {key} must be a pair')
            return (float(value[0]), float(value[1]))
        food = raw_scenario.get('food', 'none')
        rooted = raw_scenario.get('rooted', False)
        if type(rooted) is not bool:
            raise ValueError('Birth scenario rooted must be a boolean')
        prefix = raw_scenario.get('entity_prefix', 'birth_food_')
        if not isinstance(prefix, str) or not prefix:
            raise ValueError('Birth scenario entity_prefix must be a nonempty string')
        try:
            birth_scenario = BirthScenario(name=name, offset=_pair('offset'), food=food,
                                           food_offset=_pair('food_offset'), rooted=rooted,
                                           entity_prefix=prefix)
        except ValueError as exc:
            raise ValueError(f'Birth scenario is invalid: {exc}')

    active_ids = [primary_id, *saved_ids]
    archived_records = archived_records or {}
    record_ids = active_ids + list(archived_records)
    population_records_by_id = {**population_records_by_id,
                                **{aid: entry['record'] for aid, entry in archived_records.items()}}
    actor_records = family_data.get("actor_records")
    if not isinstance(actor_records, dict) or set(actor_records) != set(record_ids):
        raise ValueError("Family actor_records must cover exactly the saved actors")
    lives: Dict[str, LifeRecord] = {}
    for actor_id in record_ids:
        lives[actor_id] = LifeRecord.from_dict(actor_records[actor_id])

    # Lineage and provenance cross-checks between the per-actor records.
    for actor_id in record_ids:
        life = lives[actor_id]
        if life.generation == 0:
            if life.parent_ids:
                raise ValueError(f"Founder {actor_id!r} record carries parent ids")
            for name in ALL_LOCI:
                for allele in life.genome.locus(name):
                    if allele.origin_parent_id is not None:
                        raise ValueError(f"Founder {actor_id!r} alleles carry provenance")
            if actor_id not in founder_genomes:
                raise ValueError(f"Founder {actor_id!r} is not in the reset scenario")
            if life.genome.to_dict() != founder_genomes[actor_id].to_dict():
                raise ValueError("Founder genome disagrees with its reset scenario")
        else:
            if len(life.parent_ids) != 2 or len(set(life.parent_ids)) != 2:
                raise ValueError(f"Child {actor_id!r} record requires two distinct parents")
            for parent_id in life.parent_ids:
                if parent_id not in lives:
                    raise ValueError(f"Child {actor_id!r} cites unknown parent {parent_id!r}")
                if lives[parent_id].generation >= life.generation:
                    raise ValueError(
                        f"Child {actor_id!r} generation does not follow its parents")
            if life.generation != max(
                    lives[p].generation for p in life.parent_ids) + 1:
                raise ValueError(f"Child {actor_id!r} generation is inconsistent")
            for name in ALL_LOCI:
                alleles = life.genome.locus(name)
                # The original four loci always recombine one allele from each
                # parent. Optional morphology/personality loci may predate an
                # older save; without provenance they must be the safe default.
                if name in REQUIRED_LOCI:
                    if {a.origin_parent_id for a in alleles} != set(life.parent_ids):
                        raise ValueError("Each child locus must inherit one allele from each parent")
                for allele in alleles:
                    if allele.origin_parent_id is None:
                        if name not in REQUIRED_LOCI and allele.value == LOCUS_DEFAULTS[name]:
                            continue
                        raise ValueError(
                            f"Child {actor_id!r} allele provenance must cite a parent")
                    if allele.origin_parent_id not in life.parent_ids:
                        raise ValueError(
                            f"Child {actor_id!r} allele provenance cites a non-parent")
                    parent_genome = lives[allele.origin_parent_id].genome
                    origin = parent_genome.locus(name)[allele.origin_allele_index]
                    if allele.value != origin.value:
                        # A controlled deterministic mutation may differ from
                        # the parental origin allele, but only by one authored
                        # mutation step; anything else is tampering.
                        if allele.mutated and plausible_mutation(
                                name, origin.value, allele.value):
                            continue
                        raise ValueError(
                            f"Child {actor_id!r} allele value does not match its "
                            "parental origin allele")

    if set(founder_ids) != {aid for aid, life in lives.items() if life.generation == 0}:
        raise ValueError("Reset founders must be exactly the saved founder actors")
    if lives[primary_id].generation != 0:
        raise ValueError("The primary actor must remain a founder")
    # The canonical configuration stores the primary's physiology too.
    primary_life = lives[primary_id]
    check_expressed_consistency(
        primary_life, MochlingAppearance.from_dict(primary_appearance_data), primary_physiology)
    for record_id in [*saved_ids, *archived_records]:
        population_record = population_records_by_id.get(record_id)
        if not isinstance(population_record, dict):
            raise ValueError(f"Save lacks the population record for {record_id!r}")
        appearance_data = population_record.get("cognition", {}).get("appearance", {})
        physiology_params = population_record.get("physical", {}).get("physiology")
        if not isinstance(appearance_data, dict) or not isinstance(physiology_params, dict):
            raise ValueError(f"Actor {record_id!r} record lacks appearance/physiology state")
        check_expressed_consistency(
            lives[record_id], MochlingAppearance.from_dict(appearance_data),
            physiology_params)

    pending_data = family_data.get("pending")
    pending = None
    if pending_data is not None:
        if not isinstance(pending_data, dict):
            raise ValueError("Family pending birth must be an object or null")
        pending_id = pending_data.get("id")
        parent_ids = pending_data.get("parent_ids")
        due = pending_data.get("due_at_sim")
        if not isinstance(pending_id, str) or not pending_id.strip():
            raise ValueError("Pending birth id must be a nonempty string")
        if (not isinstance(parent_ids, list) or len(parent_ids) != 2
                or not all(isinstance(p, str) and p in active_ids for p in parent_ids)
                or len(set(parent_ids)) != 2):
            raise ValueError("Pending birth parents must be two saved actors")
        if isinstance(due, bool) or not isinstance(due, (int, float)) \
                or not math.isfinite(due):
            raise ValueError("Pending birth due time must be finite")
        if len(active_ids) >= 3:
            raise ValueError("Pending birth in an already-full family is malformed")
        pending = {"id": pending_id, "parent_ids": tuple(parent_ids),
                   "due_at_sim": float(due)}
        ceremony = pending_data.get('ceremony', False)
        if not isinstance(ceremony, bool):
            raise ValueError('Pending ceremony flag must be boolean')
        pending['ceremony'] = ceremony

    events = family_data.get("events")
    if not isinstance(events, list) or len(events) > 24:
        raise ValueError("Family events must be a list of at most 24 entries")
    parsed_events = []
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Family events must be objects")
        kind = event.get("kind")
        child_id = event.get("child_id")
        parent_ids = event.get("parent_ids")
        sim_time = event.get("sim_time")
        if not isinstance(event.get("id"), str) or not event["id"].strip():
            raise ValueError("Family event id must be a nonempty string")
        if kind not in FAMILY_EVENT_KINDS:
            raise ValueError(f"Unknown family event kind {kind!r}")
        if (not isinstance(parent_ids, list) or len(parent_ids) != 2
                or not all(isinstance(p, str) and p.strip() for p in parent_ids)):
            raise ValueError("Family event parent_ids must be two strings")
        if isinstance(sim_time, bool) or not isinstance(sim_time, (int, float)) \
                or not math.isfinite(sim_time) or sim_time < 0:
            raise ValueError("Family event sim_time must be finite and non-negative")
        if kind == "birth":
            if not isinstance(child_id, str) or child_id not in lives:
                raise ValueError("Birth event child_id must be a saved actor")
        elif child_id is not None:
            raise ValueError("Pairing events carry no child id")
        parsed_events.append(copy.deepcopy(event))

    counter = family_data.get("birth_counter")
    if isinstance(counter, bool) or not isinstance(counter, int) or counter < 0:
        raise ValueError("Family birth_counter must be a non-negative integer")
    if counter != sum(life.generation > 0 for life in lives.values()):
        raise ValueError("Birth counter disagrees with the saved offspring")
    if pending is not None and pending['id'] != f'birth-{counter + 1}':
        raise ValueError("Pending birth identity disagrees with the birth counter")
    next_number = family_data.get("next_actor_number")
    if (isinstance(next_number, bool) or not isinstance(next_number, int)
            or next_number < 1 or f"mochi-{next_number}" in lives):
        raise ValueError("Family next_actor_number is invalid or collides with saved actors")
    cooldown = family_data.get("cooldown_until_sim")
    if isinstance(cooldown, bool) or not isinstance(cooldown, (int, float)) \
            or not math.isfinite(cooldown) or cooldown < 0:
        raise ValueError("Family cooldown must be finite and non-negative")

    # Per-parent breeding cooldowns; older saves default to an empty mapping
    # and fall back to the legacy global `cooldown_until_sim`.
    parent_cooldowns: Dict[str, float] = {}
    raw_parent_cooldowns = family_data.get("parent_cooldowns")
    if raw_parent_cooldowns is not None:
        if not isinstance(raw_parent_cooldowns, dict):
            raise ValueError("Family parent_cooldowns must be an object")
        for pid, until in raw_parent_cooldowns.items():
            if not isinstance(pid, str) or not pid:
                raise ValueError("Family parent_cooldowns keys must be actor ids")
            if isinstance(until, bool) or not isinstance(until, (int, float)) \
                    or not math.isfinite(until) or until < 0:
                raise ValueError(
                    "Family parent_cooldowns must map ids to finite non-negative numbers")
            parent_cooldowns[pid] = float(until)

    rng_data = family_data.get("birth_rng")
    if (not isinstance(rng_data, list) or len(rng_data) != 3
            or rng_data[0] != 3 or not isinstance(rng_data[1], list)
            or not all(isinstance(v, int) and not isinstance(v, bool)
                       and 0 <= v < 2 ** 32 for v in rng_data[1])):
        raise ValueError("Family birth RNG state is malformed")
    birth_rng = random.Random()
    try:
        birth_rng.setstate((rng_data[0], tuple(rng_data[1]), rng_data[2]))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Family birth RNG state is not restorable: {exc}")

    return {
        "scenario": {"seed": seed, "founder_ids": tuple(founder_ids),
                     "founder_genomes": founder_genomes,
                     "checkpoint_path": checkpoint_path,
                     "ancestor_name": ancestor_name, "family_demo": family_demo,
                     "care_profile": care_profile, "starter_food": starter_food,
                     "birth_scenario": birth_scenario},
        "lives": lives,
        "pending": pending,
        "events": parsed_events,
        "birth_counter": counter,
        "next_actor_number": next_number,
        "max_creatures": _parse_max_creatures(family_data.get("max_creatures")),
        "cooldown_until_sim": float(cooldown),
        "parent_cooldowns": parent_cooldowns,
        "birth_rng": birth_rng,
    }


def _parse_max_creatures(raw: Any) -> int:
    from mochi.terrarium.population import FAMILY_CAP, MIN_FAMILY_CAP, MAX_FAMILY_CAP
    if raw is None:
        return FAMILY_CAP
    if isinstance(raw, bool) or not isinstance(raw, int) or not (MIN_FAMILY_CAP <= raw <= MAX_FAMILY_CAP):
        raise ValueError(f"Family max_creatures must be an integer in [{MIN_FAMILY_CAP}, {MAX_FAMILY_CAP}]")
    return raw


def _commit_family(runtime, fam_parsed: Dict[str, Any]) -> None:
    """Commit the validated family block onto the live runtime."""
    from mochi.terrarium.population import FamilyState
    scenario = fam_parsed["scenario"]
    runtime.family = FamilyState(
        scenario_seed=scenario["seed"],
        founder_ids=scenario["founder_ids"],
        founder_genomes=scenario["founder_genomes"],
        ancestor_name=scenario["ancestor_name"],
        checkpoint_path=scenario["checkpoint_path"],
        birth_rng=fam_parsed["birth_rng"],
        pending=fam_parsed["pending"],
        events=fam_parsed["events"],
        birth_counter=fam_parsed["birth_counter"],
        cooldown_until_sim=fam_parsed["cooldown_until_sim"],
        parent_cooldowns=dict(fam_parsed["parent_cooldowns"]),
        next_actor_number=fam_parsed["next_actor_number"],
        max_creatures=fam_parsed["max_creatures"],
        family_demo=scenario['family_demo'],
        care_profile=scenario['care_profile'],
        starter_food=scenario['starter_food'],
        birth_scenario=scenario['birth_scenario'],
    )
    for actor in runtime.actors:
        object.__setattr__(actor, "life", copy.deepcopy(fam_parsed["lives"][actor.id]))
    runtime._sync_memory_lab_channels()


def _reset_family_metadata(runtime) -> None:
    """A save without family metadata: neutral life records, no body overwrite.

    Legacy saves keep their restored appearance and body parameters exactly as
    saved; the life/genome records are neutral metadata derived from the
    actual restored appearance. Dynamic family state describes a family-less
    world, so pending births, events, counters and cooldown are cleared.
    """
    from mochi.terrarium.population import FamilyState
    checkpoint = runtime.family.checkpoint_path
    for actor in runtime.actors:
        object.__setattr__(actor, "life", neutral_life(
            actor.cognition.appearance, legacy_phenotype=True))
    runtime.family = FamilyState(
        scenario_seed=int(runtime.habitat.seed or 0),
        founder_ids=tuple(a.id for a in runtime.actors),
        founder_genomes={a.id: copy.deepcopy(a.life.genome) for a in runtime.actors},
        checkpoint_path=checkpoint,
        ancestor_name=getattr(runtime.actors[0].cognition.brain, 'model_name', '')
            or 'qyxu1994/instanton-childes-heavy',
        next_actor_number=len(runtime.actors) + 1)
    runtime.family.fresh_birth_rng()
    runtime._sync_memory_lab_channels()


class PopulationSaveManager:
    """Saves and restores shared-world populations without duplicating the world."""

    @staticmethod
    def save_to_dict(runtime, *, seed: int, simulation_time: float, is_paused: bool,
                     speed_multiplier: float, last_applied_player_seq: int,
                     devices: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Serialize shared world + primary via the canonical 1.4 path, plus population records.

        ``devices`` is the OPTIONAL additive causal-sandbox block (the world-side
        DeviceGraph bundle). None keeps the save byte-identical to the previous
        format; a provided block is validated through ``DeviceGraph.from_dict``
        before it is written, so a save can never carry an unrestorable graph.
        """
        primary = runtime.actors[0]
        cognition = primary.cognition
        bundle = TerrariumSaveManager.save_to_dict(
            habitat=runtime.habitat,
            memory_bank=cognition.memory_bank,
            appearance=cognition.appearance,
            checkpoint_id=str(cognition.brain.checkpoint_identity["checkpoint_id"]),
            seed=seed,
            brain=cognition.brain,
            simulation_time=simulation_time,
            is_paused=is_paused,
            speed_multiplier=speed_multiplier,
            time_since_last_cognition=cognition.time_since_last_cognition,
            last_caretaker_utterance=cognition.last_caretaker_utterance,
            last_mochi_utterance=cognition.last_mochi_utterance,
            last_mochi_utterance_seq=cognition.last_mochi_utterance_seq,
            action_event_seq=cognition.action_event_seq,
            last_applied_player_seq=last_applied_player_seq,
            sleep_consolidation_count=cognition.sleep_consolidation_count,
        )
        bundle["format_version"] = POPULATION_SAVE_FORMAT_VERSION
        touch_target = runtime.habitat.touch_target_creature
        touch_target_id = None
        if touch_target is not None:
            touch_target_id = next(
                (a.id for a in runtime.actors if a.state is touch_target), None)
        bundle["population"] = {
            "primary": {"id": primary.id, "name": primary.name},
            "primary_cognition": _serialize_cognition_extras(cognition),
            "touch_target_actor_id": touch_target_id,
            "actors": [_serialize_actor_record(actor) for actor in runtime.actors[1:]],
        }
        bundle["family"] = _serialize_family(runtime)
        if runtime.archive:
            bundle["archive"] = copy.deepcopy(list(runtime.archive.values()))
        if devices is not None:
            # Validate before writing: a save may never carry a device graph
            # that cannot be restored.
            DeviceGraph.from_dict(devices)
            bundle["devices"] = copy.deepcopy(devices)
        return bundle

    @classmethod
    def save_to_file(cls, filepath: str | Path, runtime, **session_fields) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = cls.save_to_dict(runtime, **session_fields)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(bundle, f, indent=2)
        return path

    @classmethod
    def load_from_file(cls, filepath: str | Path, runtime,
                       checkpoint_path: Optional[str | Path] = None) -> Dict[str, Any]:
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Save file not found at {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.restore_population(data, runtime, checkpoint_path=checkpoint_path)

    @classmethod
    def restore_population(cls, data: Dict[str, Any], runtime,
                            checkpoint_path: Optional[str | Path] = None) -> Dict[str, Any]:
        """Restore a save into a live shared-world runtime, atomically.

        1.2-1.4 saves restore the shared world and ONE real primary (extra
        live actors are dropped, never invented). 1.5 saves additionally
        restore every non-primary actor and the shared partial-frame schedule
        offset. Any validation failure leaves the live runtime untouched.
        """
        # WS-B causal construction sandbox: the optional additive `devices`
        # block. It is fully validated on a scratch graph BEFORE any staging
        # or mutation, so a malformed block rejects the whole save atomically;
        # an absent block is an older save and restores as None (the session
        # then applies the empty-graph legacy default).
        raw_devices = data.get("devices")
        if raw_devices is not None:
            DeviceGraph.from_dict(raw_devices)
        version = data.get("format_version")
        if version == POPULATION_SAVE_FORMAT_VERSION:
            meta = cls._restore_population_1_5(data, runtime, checkpoint_path)
            meta["population_format"] = POPULATION_SAVE_FORMAT_VERSION
            meta["actor_count"] = len(runtime.actors)
            meta["devices"] = raw_devices
            return meta
        if version in SUPPORTED_SAVE_FORMAT_VERSIONS:
            meta = cls._restore_legacy(data, runtime)
            meta["population_format"] = "legacy"
            meta["actor_count"] = len(runtime.actors)
            meta["devices"] = raw_devices
            return meta
        raise ValueError(
            f"Unsupported save format version {version!r}; supported: "
            f"{sorted(SUPPORTED_SAVE_FORMAT_VERSIONS | {POPULATION_SAVE_FORMAT_VERSION})})")

    @classmethod
    def _restore_legacy(cls, data: Dict[str, Any], runtime) -> Dict[str, Any]:
        """Restore a 1.2-1.4 single-creature save: ONE real primary, no inventions."""
        primary = runtime.actors[0]
        # Actor identities double as derived peer target IDs; a saved world
        # object colliding with the primary ID would make perception and
        # motor resolution ambiguous, so it fails before any mutation.
        saved_entities = data.get("entities", {})
        if isinstance(saved_entities, dict) and primary.id in saved_entities:
            raise ValueError(
                f"Saved world object identity {primary.id!r} collides with the primary actor ID")
        # Atomic staged restore of the shared world + primary (canonical path).
        meta = TerrariumSaveManager.restore_from_dict(
            data, habitat=runtime.habitat,
            memory_bank=primary.cognition.memory_bank,
            brain=primary.cognition.brain)
        # The canonical commit replaced habitat.primary_creature with the
        # restored staged object; rebind the primary actor to it.
        object.__setattr__(primary, "state", runtime.habitat.primary_creature)
        primary.cognition.appearance = meta['appearance']
        # A legacy save describes exactly one creature. Drop extra actors
        # rather than inventing a continuation the save never had.
        runtime.actors = (primary,)
        runtime.archive = {}
        # A legacy save carries no family metadata and no fabricated child
        # history: the primary keeps a neutral life record derived from its
        # actual restored appearance, with saved body parameters untouched.
        _reset_family_metadata(runtime)
        return meta

    @staticmethod
    def _construct_actor(record: Dict[str, Any], runtime,
                         checkpoint_path: Optional[str | Path]):
        """Construct one fresh actor owner with the SAME trained checkpoint.

        The new brain shares nothing mutable with existing actors (fresh
        context, selector RNG, memory bank, appearance); construction happens
        under forked Torch RNG so the ambient stream is preserved. Any random
        or untrained fallback is forbidden: the checkpoint must resolve.
        """
        from mochi.brain.causal import MochiCausalBrain
        from mochi.terrarium.cognition import CognitionState
        from mochi.terrarium.population import CreatureActor
        if checkpoint_path is None:
            raise ValueError(
                f"Cannot restore actor {record.get('id')!r} without the session "
                "checkpoint path; construct the session with checkpoint_path")
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {path}")
        model_name = getattr(runtime.actors[0].cognition.brain, "model_name",
                              "qyxu1994/instanton-childes-heavy")
        seed = (runtime.habitat.seed if runtime.habitat.seed is not None else 0) + 1009
        with torch.random.fork_rng(devices=[]):
            brain = MochiCausalBrain(model_name, device="cpu", seed=seed)
            brain.load_bridge_checkpoint(path)
            speech_adapter = getattr(runtime, "speech_adapter_path", None)
            if speech_adapter:
                brain.load_speech_adapter(speech_adapter)
            motor_adapter = getattr(runtime, "motor_adapter_path", None)
            if motor_adapter:
                brain.load_motor_adapter(motor_adapter)
        bank = EngramMemoryBank(capacity=50)
        brain.attach_memory_bank(bank)
        cognition = CognitionState(brain, bank, MochlingAppearance(pattern_seed=seed))
        return CreatureActor(str(record["id"]), str(record["name"]), CreatureState(), cognition)

    @classmethod
    def _restore_population_1_5(cls, data: Dict[str, Any], runtime,
                                checkpoint_path: Optional[str | Path]) -> Dict[str, Any]:
        population = data.get("population")
        if not isinstance(population, dict):
            raise ValueError("Format 1.5 save requires a 'population' object")
        primary_info = population.get("primary")
        primary_cog_data = population.get("primary_cognition", {})
        touch_target_id = population.get("touch_target_actor_id")
        actor_records = population.get("actors")
        if not isinstance(primary_info, dict) or not isinstance(actor_records, list):
            raise ValueError("Format 1.5 save requires 'primary' and 'actors' entries")
        if not isinstance(primary_cog_data, dict):
            raise ValueError("Format 1.5 save 'primary_cognition' must be an object")
        if touch_target_id is not None and not isinstance(touch_target_id, str):
            raise ValueError("Format 1.5 save 'touch_target_actor_id' must be a string or null")
        actors = runtime.actors
        primary = actors[0]
        if primary_info.get("id") != primary.id:
            raise ValueError(
                f"Save primary {primary_info.get('id')!r} does not match live primary {primary.id!r}")
        if not isinstance(primary_info.get("name"), str) or not primary_info["name"].strip():
            raise ValueError("Primary actor name must be a nonempty string")
        from mochi.terrarium.population import MAX_FAMILY_CAP
        max_non_primary = MAX_FAMILY_CAP - 1
        if len(actor_records) > max_non_primary:
            raise ValueError(f"Population saves carry at most {max_non_primary} non-primary actors")

        # ID/name validation for every record.
        saved_ids: List[str] = []
        for record in actor_records:
            if not isinstance(record, dict):
                raise ValueError("Actor records must be objects")
            record_id, name = record.get("id"), record.get("name")
            if (not isinstance(record_id, str) or not record_id.strip()
                    or record_id in saved_ids or record_id == primary.id):
                raise ValueError(f"Invalid or duplicate actor ID {record_id!r} in save")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Actor {record_id!r} name must be a nonempty string")
            saved_ids.append(record_id)

        # Actor identities double as derived peer target IDs; a saved world
        # object colliding with any saved actor ID would make perception and
        # motor resolution ambiguous, so it fails before any mutation.
        saved_entity_ids = data.get("entities", {})
        if isinstance(saved_entity_ids, dict):
            collisions = sorted(
                rid for rid in [primary.id, *saved_ids] if rid in saved_entity_ids)
            if collisions:
                raise ValueError(
                    f"Saved actor IDs collide with shared world object IDs: {collisions}")

        from mochi.terrarium.collection import validate_archive
        family_data = data.get('family')
        if family_data is not None and (not isinstance(family_data, dict) or not isinstance(family_data.get('scenario'), dict)):
            raise ValueError('Family requires a scenario object')
        family_profile = (family_data or {}).get('scenario', {}).get('care_profile', CARE_PROFILE_LEGACY)
        archives = validate_archive(
            data.get('archive', []), runtime, {primary.id, *saved_ids}, None,
            sim_time=float(data.get('simulation_time', 0)), tick=data.get('tick', 0), care_profile=family_profile)
        if archives and data.get('family') is None:
            raise ValueError('Creature archives require family lineage metadata')
        if isinstance(saved_entity_ids, dict) and set(archives) & set(saved_entity_ids):
            raise ValueError('Archived actor IDs collide with world objects')

        # Optional family block: fully validated (structure, lineage,
        # provenance and appearance/body agreement) before any staging or
        # mutation; a malformed block rejects the whole save atomically.
        family_data = data.get("family")
        fam_parsed = None
        if family_data is not None:
            primary_appearance = data.get("creature", {}).get("appearance", {})
            if not isinstance(primary_appearance, dict):
                raise ValueError("Save lacks primary appearance for family validation")
            fam_parsed = _parse_family_block(
                family_data, primary.id, saved_ids, primary_appearance,
                data.get('habitat_configuration', {}).get('physiology', {}),
                {record["id"]: record for record in actor_records}, archives)
            for aid, entry in archives.items():
                if entry['life'] != fam_parsed['lives'][aid].to_dict():
                    raise ValueError('Archived lineage differs from family history')
            expected_model = getattr(primary.cognition.brain, 'model_name', '') or 'qyxu1994/instanton-childes-heavy'
            if fam_parsed['scenario']['ancestor_name'] != expected_model:
                raise ValueError("Family ancestor must match the active trained controller")
            if data.get('seed') is not None and fam_parsed['scenario']['seed'] != data['seed']:
                raise ValueError("Family seed must match the saved world seed")
            # A saved local path is only provenance. Births use the currently
            # verified checkpoint, so moving a save between machines is safe.
            active_checkpoint = checkpoint_path or runtime.family.checkpoint_path
            fam_parsed['scenario']['checkpoint_path'] = str(active_checkpoint) if active_checkpoint else None

        # Cadence/timing validation: one common cadence and one shared offset.
        interval = runtime.interval
        offsets = []
        for record in actor_records:
            cognition_data = record.get("cognition", {})
            if not isinstance(cognition_data, dict):
                raise ValueError(f"Actor {record.get('id')!r} cognition must be an object")
            try:
                saved_interval = float(cognition_data.get("cognition_interval"))
                saved_offset = float(cognition_data.get("time_since_last_cognition"))
            except (ValueError, TypeError):
                raise ValueError(f"Actor {record.get('id')!r} cadence/offset must be numeric")
            if not math.isfinite(saved_interval) or saved_interval != interval:
                raise ValueError(
                    f"Actor {record.get('id')!r} saved cadence {saved_interval} does not "
                    f"match the runtime cadence {interval}")
            if not math.isfinite(saved_offset) or not 0 <= saved_offset < interval:
                raise ValueError(f"Actor {record.get('id')!r} invalid shared cognition offset")
            offsets.append(saved_offset)
        primary_offset = float(data.get("time_since_last_cognition", 0.0))
        if offsets and set(offsets) != {primary_offset}:
            raise ValueError(
                "Saved actors disagree on the shared cognition offset; "
                "asynchronous cadences are unsupported")

        # Plan: reuse live actors whose IDs match; construct fresh owners for
        # saved actors the live runtime no longer has (e.g. after a legacy
        # load reduced the population to one).
        live_by_id = {a.id: a for a in actors[1:]}
        reused = [(record, live_by_id[record["id"]]) for record in actor_records
                  if record["id"] in live_by_id]
        fresh_records = [record for record in actor_records if record["id"] not in live_by_id]

        # Full identity/config preflight for every actor, before any mutation.
        for record, actor in reused:
            _validate_brain_identity(
                record.get("cognition", {}).get("brain", {}), actor.cognition.brain, actor.id)
        for record in fresh_records:
            _validate_brain_identity(
                record.get("cognition", {}).get("brain", {}), primary.cognition.brain,
                f"{record['id']} (fresh construction)")
        known_ids = {primary.id} | set(saved_ids)
        if touch_target_id is not None and touch_target_id not in known_ids:
            raise ValueError(f"Saved touch target {touch_target_id!r} is not a saved actor")

        # Staging: shared world + primary reuse the canonical staged restore
        # (on a staged habitat copy, with the 1.5 header presented as 1.4 to
        # the canonical validator); non-primary actors stage here. Nothing
        # live is touched until every staged restore has succeeded.
        ambient_python, ambient_torch = random.getstate(), torch.get_rng_state()
        staged_habitat = copy.deepcopy(runtime.habitat)
        try:
            canonical = dict(data)
            canonical["format_version"] = "1.4"
            staged_primary_bank = copy.deepcopy(primary.cognition.memory_bank)
            staged_primary_brain = _stage_brain(primary.cognition.brain)
            meta = TerrariumSaveManager.restore_from_dict(
                canonical, habitat=staged_habitat,
                memory_bank=staged_primary_bank, brain=staged_primary_brain,
                allow_body_rest=True)
            if fam_parsed is not None and fam_parsed["pending"] is not None \
                    and fam_parsed["pending"]["due_at_sim"] <= staged_habitat.sim_clock + 1e-12:
                raise ValueError(
                    "Saved pending birth is not due in the restored future; "
                    "refusing to fire a duplicate or stale birth")
            if archives:
                validate_archive(list(archives.values()), runtime, {primary.id, *saved_ids}, staged_habitat.topology,
                                 sim_time=staged_habitat.sim_clock, tick=staged_habitat.tick, care_profile=family_profile)
            staged_primary_cognition = copy.copy(primary.cognition)
            staged_primary_cognition.brain = staged_primary_brain
            _restore_cognition_extras(staged_primary_cognition, primary_cog_data)

            staged_reused = []
            for record, actor in reused:
                staged_state = copy.deepcopy(actor.state)
                staged_bank = copy.deepcopy(actor.cognition.memory_bank)
                staged_brain = _stage_brain(actor.cognition.brain)
                _restore_actor_record(record, staged_state, staged_bank, staged_brain,
                                      staged_habitat.topology)
                staged_cognition = copy.copy(actor.cognition)
                staged_cognition.brain = staged_brain
                _apply_record_cognition(staged_cognition, record, interval, primary_offset)
                staged_reused.append((record, actor, staged_state, staged_bank, staged_brain))

            fresh_actors = []
            for record in fresh_records:
                actor = cls._construct_actor(record, runtime, checkpoint_path)
                _validate_brain_identity(record["cognition"]["brain"],
                                         actor.cognition.brain, actor.id)
                _restore_actor_record(record, actor.state, actor.cognition.memory_bank,
                                      actor.cognition.brain, staged_habitat.topology)
                _apply_record_cognition(actor.cognition, record, interval, primary_offset)
                fresh_actors.append(actor)
            care_profile = fam_parsed['scenario']['care_profile'] if fam_parsed else CARE_PROFILE_LEGACY
            staged_states = [staged_habitat.primary_creature]
            staged_states.extend(item[2] for item in staged_reused)
            staged_states.extend(a.state for a in fresh_actors)
            for state in staged_states:
                if state.is_resting and care_profile == CARE_PROFILE_LEGACY:
                    raise ValueError('Legacy care profile cannot have active body rest')
                if state.rest_ticks > staged_habitat.tick:
                    raise ValueError('Rest counter cannot exceed world ticks')
                if state.is_resting and (state.motor_mode != 'stopped' or state.motor_velocity.norm() > 0
                                         or state.current_waypoints):
                    raise ValueError('A resting body must have a stopped motor and no route')
                if state.is_exhausted and not profile_has_energy_exhaustion(care_profile):
                    raise ValueError('Only a profile with the energy exhaustion gate can '
                                     'have exhaustion state')
                # The counter measures the CURRENT episode, not world age: an
                # exhausted descendant carried through a world reset legitimately
                # holds more ticks than the fresh world has. Requiring at least
                # one tick is the real invariant (an active gate has fired).
                if state.is_exhausted and state.exhausted_ticks < 1:
                    raise ValueError('An exhausted body must have at least one gated tick')
                if state.is_exhausted and (state.motor_mode != 'stopped' or state.motor_velocity.norm() > 0
                                           or state.current_waypoints):
                    raise ValueError('An exhausted body must have a stopped motor and no route')
                if state.is_exhausted and state.is_resting:
                    raise ValueError('Exhaustion supersedes body rest; both cannot be active')
        except Exception:
            random.setstate(ambient_python)
            torch.set_rng_state(ambient_torch)
            raise

        # Commit. Shared world first; re-alias the live primary creature
        # object so habitat properties and the actor tuple share one instance.
        live_primary_state = primary.state
        live_primary_state.__dict__.update(staged_habitat.primary_creature.__dict__)
        staged_habitat.primary_creature = live_primary_state
        runtime.habitat.__dict__.update(staged_habitat.__dict__)
        primary_cognition = primary.cognition
        primary_cognition.memory_bank.__dict__.update(staged_primary_bank.__dict__)
        primary_cognition.brain.context = staged_primary_brain.context
        primary_cognition.brain.action_selector = staged_primary_brain.action_selector
        primary_cognition.brain.last_selection_telemetry = staged_primary_brain.last_selection_telemetry
        primary_cognition.time_since_last_cognition = primary_offset
        _restore_cognition_extras(primary_cognition, primary_cog_data)
        object.__setattr__(primary, "name", primary_info["name"])

        for record, actor, staged_state, staged_bank, staged_brain in staged_reused:
            actor.state.__dict__.update(staged_state.__dict__)
            cognition = actor.cognition
            cognition.memory_bank.__dict__.update(staged_bank.__dict__)
            cognition.brain.context = staged_brain.context
            cognition.brain.action_selector = staged_brain.action_selector
            cognition.brain.last_selection_telemetry = staged_brain.last_selection_telemetry
            _apply_record_cognition(cognition, record, interval, primary_offset)
            object.__setattr__(actor, "name", record["name"])

        # Rebuild the actor tuple in the save's order: primary first, then
        # the saved records (reused live actors keep their objects; missing
        # ones are the freshly constructed owners, whose physical/bank/brain
        # state was restored during staging and whose cognition metadata is
        # committed here).
        fresh_by_id = {a.id: a for a in fresh_actors}
        for record, actor in zip(fresh_records, fresh_actors):
            _apply_record_cognition(actor.cognition, record, interval, primary_offset)
        ordered = [primary]
        for record in actor_records:
            rid = record["id"]
            ordered.append(fresh_by_id[rid] if rid in fresh_by_id else live_by_id[rid])
        runtime.actors = tuple(ordered)
        runtime.archive = archives

        # Restore the shared touch target for exact continuation.
        if touch_target_id is None:
            runtime.habitat.touch_target_creature = None
        else:
            runtime.habitat.touch_target_creature = next(
                a.state for a in runtime.actors if a.id == touch_target_id)

        # Family state: committed last, after every actor owner is final. A
        # validated block restores pending identity, counters, cooldown, the
        # private birth RNG and per-actor life/genome records; an absent
        # block means an older family-less save (neutral metadata only).
        if fam_parsed is not None:
            primary.cognition.appearance = meta['appearance']
            _commit_family(runtime, fam_parsed)
        else:
            primary.cognition.appearance = meta['appearance']
            _reset_family_metadata(runtime)
        return meta
