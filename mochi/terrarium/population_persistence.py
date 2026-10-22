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

    for key in ("sleep_ticks", "sleep_episode_count"):
        raw = physical.get(key, 0)
        if not isinstance(raw, int) or isinstance(raw, bool) or raw < 0:
            raise ValueError(f"Actor {label} {key} must be a non-negative integer")
        setattr(state, key, raw)
    state.is_sleeping = bool(physical.get("is_sleeping", False))
    state.sleep_consolidation_due = bool(physical.get("sleep_consolidation_due", False))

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


class PopulationSaveManager:
    """Saves and restores shared-world populations without duplicating the world."""

    @staticmethod
    def save_to_dict(runtime, *, seed: int, simulation_time: float, is_paused: bool,
                     speed_multiplier: float, last_applied_player_seq: int) -> Dict[str, Any]:
        """Serialize shared world + primary via the canonical 1.4 path, plus population records."""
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
        version = data.get("format_version")
        if version == POPULATION_SAVE_FORMAT_VERSION:
            meta = cls._restore_population_1_5(data, runtime, checkpoint_path)
            meta["population_format"] = POPULATION_SAVE_FORMAT_VERSION
            meta["actor_count"] = len(runtime.actors)
            return meta
        if version in SUPPORTED_SAVE_FORMAT_VERSIONS:
            meta = cls._restore_legacy(data, runtime)
            meta["population_format"] = "legacy"
            meta["actor_count"] = len(runtime.actors)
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
        # A legacy save describes exactly one creature. Drop extra actors
        # rather than inventing a continuation the save never had.
        runtime.actors = (primary,)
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
        if len(actor_records) > 2:
            raise ValueError("Population saves carry at most two non-primary actors")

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
                memory_bank=staged_primary_bank, brain=staged_primary_brain)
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

        # Restore the shared touch target for exact continuation.
        if touch_target_id is None:
            runtime.habitat.touch_target_creature = None
        else:
            runtime.habitat.touch_target_creature = next(
                a.state for a in runtime.actors if a.id == touch_target_id)
        return meta
