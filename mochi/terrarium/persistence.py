"""Save and load persistence for Project Mochi terrarium sessions."""

from __future__ import annotations

import json
import copy
import math
import random
from pathlib import Path
import time
from typing import Any, Dict, Optional
import torch

from mochi.core.entities import Affordance, ColorType, Entity, EntityType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import Engram
from mochi.perception.working_state import WorkingInteractionState
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.habitat import (
    CaretakerGesture,
    TerrariumHabitat,
    WEATHER_KINDS,
    weather_rng_seed,
)


SAVE_FORMAT_VERSION = "1.4"
SUPPORTED_SAVE_FORMAT_VERSIONS = {"1.2", "1.3", "1.4"}


def _runtime_configuration(brain):
    return {
        "memory_enabled": brain.memory_enabled,
        "memory_min_similarity": brain.memory_min_similarity,
        "max_retrieved_memories": brain.max_retrieved_memories,
        "context_max_tokens": brain.context.max_tokens,
        "supported_verbs": [v.value for v in brain.supported_verbs],
        "selector": {k: getattr(brain.action_selector, k) for k in (
            "contact_threshold", "reach_distance", "p_base", "w_curiosity", "w_hunger", "w_harmful", "p_max")},
    }


class TerrariumSaveManager:
    """Manages serialization and deserialization of terrarium world, physiology, and memory."""

    @staticmethod
    def save_to_dict(
        habitat: TerrariumHabitat,
        memory_bank: EngramMemoryBank,
        appearance: MochlingAppearance,
        checkpoint_id: str,
        seed: Optional[int] = None,
        brain: Optional[Any] = None,
        simulation_time: float = 0.0,
        is_paused: bool = False,
        speed_multiplier: float = 1.0,
        time_since_last_cognition: float = 0.0,
        last_caretaker_utterance: Optional[str] = None,
        last_mochi_utterance: Optional[str] = None,
        last_mochi_utterance_seq: int = 0,
        action_event_seq: int = 0,
        last_applied_player_seq: int = 0,
        sleep_consolidation_count: int = 0,
        mochling_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Serialize current session into a comprehensive dictionary bundle for exact continuation."""
        # 1. Serialize engrams
        serialized_engrams = copy.deepcopy([eng.to_dict() for eng in memory_bank.engrams])

        # 2. Serialize entities with exact affordances (no lossy approximation)
        entities_dict = {}
        for eid, ent in habitat.entities.items():
            entities_dict[eid] = {
                "id": ent.id,
                "name": ent.name,
                "kind": ent.entity_type.value,
                "shape": ent.shape.value,
                "color": ent.color.value,
                "x": ent.position.x,
                "y": ent.position.y,
                "radius": ent.radius,
                "nutrition": ent.affordances.nutrition,
                "is_edible": ent.affordances.is_edible,
                "is_movable": ent.affordances.is_movable,
                "is_inspectable": ent.affordances.is_inspectable,
                "regrows": bool(getattr(ent, "regrows", True)),
                "authored": bool(getattr(ent, "authored", False)),
            }

        # 3. Serialize RNG states (Python, NumPy/Random, Torch)
        rng_state = {}
        if hasattr(habitat, "rng") and habitat.rng is not None:
            s = habitat.rng.getstate()
            rng_state["habitat"] = [s[0], list(s[1]), s[2]]
        if brain is not None and hasattr(brain, "action_selector") and hasattr(brain.action_selector, "rng"):
            bs = brain.action_selector.rng.getstate()
            rng_state["action_selector"] = [bs[0], list(bs[1]), bs[2]]
        ps = random.getstate()
        rng_state["python_random"] = [ps[0], list(ps[1]), ps[2]]
        try:
            rng_state["torch"] = torch.get_rng_state().tolist()
        except Exception:
            pass

        # 4. Serialize brain metadata and context
        brain_data: Dict[str, Any] = {}
        if brain is not None:
            identity = getattr(brain, "checkpoint_identity", None)
            if not identity:
                raise ValueError("Cannot save exact continuation without verified checkpoint identity")
            brain_data["checkpoint_identity"] = dict(identity)
            checkpoint_id = identity["checkpoint_id"]
            brain_data["model_name"] = getattr(brain, "model_name", "")
            brain_data["ancestor_revision"] = getattr(brain, "ancestor_revision", None)
            brain_data["runtime_configuration"] = _runtime_configuration(brain)
            if hasattr(brain, "get_ancestor_hash"):
                brain_data["ancestor_hash"] = brain.get_ancestor_hash()
            if hasattr(brain, "context") and hasattr(brain.context, "token_ids"):
                brain_data["context_tokens"] = list(brain.context.token_ids)
            if hasattr(brain, "last_selection_telemetry") and brain.last_selection_telemetry is not None:
                brain_data["last_selection_telemetry"] = brain.last_selection_telemetry.to_dict()

        return {
            "format_version": SAVE_FORMAT_VERSION,
            "timestamp": time.time(),
            "checkpoint_id": checkpoint_id,
            "seed": seed if seed is not None else habitat.seed,
            "tick": habitat.tick,
            "simulation_time": simulation_time,
            "time_since_last_cognition": time_since_last_cognition,
            "is_paused": is_paused,
            "mochling_name": mochling_name,
            "speed_multiplier": speed_multiplier,
            "creature": {
                "position": {"x": habitat.creature_pos.x, "y": habitat.creature_pos.y},
                "heading": habitat.creature_heading,
                "body_state": habitat.body_state.to_dict(),
                "working_state": habitat.working_state.to_dict(),
                "appearance": appearance.to_dict(),
                "motor_mode": getattr(habitat, "motor_mode", "stopped"),
                "motor_target_id": getattr(habitat, "motor_target_id", None),
                "motor_velocity": {
                    "x": habitat.motor_velocity.x if hasattr(habitat, "motor_velocity") else 0.0,
                    "y": habitat.motor_velocity.y if hasattr(habitat, "motor_velocity") else 0.0,
                },
                "current_waypoints": [
                    [surf_id, [pt.x, pt.y]]
                    for surf_id, pt in getattr(habitat, "current_waypoints", [])
                ] if hasattr(habitat, "current_waypoints") and habitat.current_waypoints is not None else [],
                "current_waypoint_idx": int(getattr(habitat, "current_waypoint_idx", 0)),
            },
            "bounds": {"width": habitat.width, "height": habitat.height},
            "habitat_configuration": {
                "habitat_profile": getattr(habitat, "profile", "flat_debug"),
                "parameters": {k: getattr(habitat, k) for k in (
                    "view_distance", "reach_distance", "move_speed", "walk_speed", "dt", "contact_distance", "nest_radius")},
                "nest_pos": {"x": habitat.nest_pos.x, "y": habitat.nest_pos.y},
                "physiology": dict(vars(habitat.physiology)),
                **(
                    {
                        "picnic_layout": bool(getattr(habitat, "picnic_layout", False)),
                        "picnic_patch_origins": {
                            str(k): [float(v[0]), float(v[1])]
                            for k, v in getattr(habitat, "picnic_patch_origins", {}).items()
                        },
                    }
                    if getattr(habitat, "picnic_layout", False) or getattr(habitat, "picnic_patch_origins", {})
                    else {}
                ),
            },
            "caretaker_pos": {"x": habitat.caretaker_pos.x, "y": habitat.caretaker_pos.y},
            "entities": entities_dict,
            "memory_bank": {
                "capacity": memory_bank.capacity,
                "reinforcement_rate": memory_bank.reinforcement_rate,
                "next_id": getattr(memory_bank, "_next_id", len(memory_bank.engrams)),
                "engrams": serialized_engrams,
            },
            "seen_entity_ids": sorted(list(getattr(habitat, "seen_entity_ids", set()))),
            "inspected_entity_ids": sorted(list(getattr(habitat, "inspected_entity_ids", set()))),
            "mote_velocity": {
                "x": habitat.mote_velocity.x if hasattr(habitat, "mote_velocity") else 0.25,
                "y": habitat.mote_velocity.y if hasattr(habitat, "mote_velocity") else 0.18,
            },
            "replenishment_queue": copy.deepcopy(getattr(habitat, "replenishment_queue", [])),
            "replenishment_counter": getattr(habitat, "replenishment_counter", 0),
            # Persistent garden (opt-in). `None` in the legacy world, so old-format
            # bundles and legacy saves stay byte-identical in structure.
            "garden": (habitat.garden.to_dict()
                       if getattr(habitat, "garden", None) is not None else None),
            "care_events": copy.deepcopy(habitat.care_events),
            # Monotonic hand-feed receipt counter (L1a). Restored so a loaded
            # world never reuses a receipt number; absent in legacy saves.
            "care_seq": int(getattr(habitat, "care_seq", 0)),
            "held_entity_id": getattr(habitat, "held_entity_id", None),
            "pointed_entity_id": getattr(habitat, "pointed_entity_id", None),
            "caretaker_gesture": getattr(habitat, "caretaker_gesture", CaretakerGesture.NONE).value if hasattr(getattr(habitat, "caretaker_gesture", None), "value") else str(getattr(habitat, "caretaker_gesture", "none")),
            "is_caretaker_touching": getattr(habitat, "is_caretaker_touching", False),
            "last_applied_player_seq": last_applied_player_seq or getattr(habitat, "last_applied_player_seq", 0),
            "last_caretaker_utterance": last_caretaker_utterance,
            "last_mochi_utterance": last_mochi_utterance,
            "last_mochi_utterance_seq": last_mochi_utterance_seq,
            "action_event_seq": action_event_seq,
            "day_cycle": {
                "day_length": float(getattr(habitat, "day_length", 240.0)),
                "sim_clock": float(getattr(habitat, "sim_clock", 0.0)),
                "sleep_ticks": int(getattr(habitat, "sleep_ticks", 0)),
                "sleep_episode_count": int(getattr(habitat, "sleep_episode_count", 0)),
                "sleep_consolidation_due": bool(getattr(habitat, "sleep_consolidation_due", False)),
                "rest_ticks": int(getattr(habitat, "rest_ticks", 0)),
                "is_resting": bool(getattr(habitat, "is_resting", False)),
                "is_exhausted": bool(getattr(habitat, "is_exhausted", False)),
                "exhausted_ticks": int(getattr(habitat, "exhausted_ticks", 0)),
            },
            "sleep_consolidation_count": int(sleep_consolidation_count),
            # Gentle deterministic weather (world presentation state + its
            # private RNG stream). Bundles without it restore the calm default.
            "weather": TerrariumSaveManager._weather_block(habitat),
            "rng_state": rng_state,
            "brain": brain_data,
        }

    @staticmethod
    def _weather_block(habitat: TerrariumHabitat) -> Dict[str, Any]:
        """Serialize the gentle deterministic weather state, including its private RNG.

        The weather stream is restored verbatim so a loaded world continues
        the exact weather schedule it was saved in.
        """
        ws = getattr(habitat, "_weather_rng", None)
        rng_state = None
        if ws is not None:
            s = ws.getstate()
            rng_state = [s[0], list(s[1]), s[2]]
        return {
            "kind": str(getattr(habitat, "weather_kind", "clear")),
            "intensity": float(getattr(habitat, "weather_intensity", 0.0)),
            "remaining_s": float(getattr(habitat, "weather_remaining_s",
                                        TerrariumHabitat.WEATHER_INITIAL_REMAINING_S)),
            "rng_state": rng_state,
        }

    @classmethod
    def save_to_file(
        cls,
        filepath: str | Path,
        habitat: TerrariumHabitat,
        memory_bank: EngramMemoryBank,
        appearance: MochlingAppearance,
        checkpoint_id: str,
        seed: Optional[int] = None,
        brain: Optional[Any] = None,
        simulation_time: float = 0.0,
        is_paused: bool = False,
        speed_multiplier: float = 1.0,
        time_since_last_cognition: float = 0.0,
        last_caretaker_utterance: Optional[str] = None,
        last_mochi_utterance: Optional[str] = None,
        last_mochi_utterance_seq: int = 0,
        action_event_seq: int = 0,
        last_applied_player_seq: int = 0,
        sleep_consolidation_count: int = 0,
        mochling_name: Optional[str] = None,
    ) -> Path:
        """Save session state to a JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = cls.save_to_dict(
            habitat=habitat,
            memory_bank=memory_bank,
            appearance=appearance,
            checkpoint_id=checkpoint_id,
            seed=seed,
            brain=brain,
            simulation_time=simulation_time,
            is_paused=is_paused,
            speed_multiplier=speed_multiplier,
            time_since_last_cognition=time_since_last_cognition,
            last_caretaker_utterance=last_caretaker_utterance,
            last_mochi_utterance=last_mochi_utterance,
            last_mochi_utterance_seq=last_mochi_utterance_seq,
            action_event_seq=action_event_seq,
            last_applied_player_seq=last_applied_player_seq,
            sleep_consolidation_count=sleep_consolidation_count,
            mochling_name=mochling_name,
        )
        with open(path, "w", encoding="utf-8") as f:
            json.dump(bundle, f, indent=2)
        return path

    @classmethod
    def load_from_file(
        cls,
        filepath: str | Path,
        habitat: Optional[TerrariumHabitat] = None,
        memory_bank: Optional[EngramMemoryBank] = None,
        brain: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Load session state from file and restore habitat, memory bank, and brain."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Save file not found at {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return cls.restore_from_dict(data, habitat=habitat, memory_bank=memory_bank, brain=brain)

    @classmethod
    def restore_from_dict(
        cls,
        data: Dict[str, Any],
        habitat: Optional[TerrariumHabitat] = None,
        memory_bank: Optional[EngramMemoryBank] = None,
        brain: Optional[Any] = None,
        *, allow_body_rest: bool = False,
    ) -> Dict[str, Any]:
        """Preflight identity/schema, stage decoding, then commit complete state."""
        from mochi.terrarium.names import generated_name, validate_name
        saved_name = data.get("mochling_name")
        if saved_name is not None:
            validate_name(saved_name)
        else:
            saved_name = generated_name(data.get("seed", 42), "mochi-1")
        version = data.get("format_version")
        if version not in SUPPORTED_SAVE_FORMAT_VERSIONS:
            raise ValueError(f"Unsupported save format version {version!r}; supported: {sorted(SUPPORTED_SAVE_FORMAT_VERSIONS)}")
        if brain is not None:
            saved = data.get("brain", {})
            checks = {
                "checkpoint_identity": getattr(brain, "checkpoint_identity", None),
                "model_name": brain.model_name,
                "ancestor_hash": brain.get_ancestor_hash(),
                "ancestor_revision": brain.ancestor_revision,
                "runtime_configuration": _runtime_configuration(brain),
            }
            if not checks["checkpoint_identity"] or any(saved.get(k) != v for k,v in checks.items()):
                raise ValueError("Save brain identity/configuration mismatch; live session unchanged")
            if data.get("checkpoint_id") != checks["checkpoint_identity"]["checkpoint_id"]:
                raise ValueError("Save checkpoint identity mismatch")
        for key in ("simulation_time", "time_since_last_cognition", "speed_multiplier"):
            value = float(data[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid save timing: {key}")
        if not .25 <= float(data["speed_multiplier"]) <= 8 or not 0 <= float(data["time_since_last_cognition"]) < .4:
            raise ValueError("Invalid save speed/cognition remainder")
        staged_habitat = copy.deepcopy(habitat)
        staged_bank = copy.deepcopy(memory_bank)
        staged_brain = copy.copy(brain) if brain is not None else None
        if staged_brain is not None:
            staged_brain.context = copy.deepcopy(brain.context)
            staged_brain.action_selector = copy.deepcopy(brain.action_selector)
        python_rng, torch_rng = random.getstate(), torch.get_rng_state()
        try:
            meta = cls._restore_decoded(data, staged_habitat, staged_bank, staged_brain)
            if staged_habitat is not None and staged_habitat.is_resting and not allow_body_rest:
                raise ValueError('Body rest requires a cozy population care profile')
            if staged_habitat is not None and staged_habitat.is_exhausted and not allow_body_rest:
                raise ValueError('Body exhaustion requires a cozy-v2 population care profile')
            restored_python, restored_torch = random.getstate(), torch.get_rng_state()
        finally:
            random.setstate(python_rng)
            torch.set_rng_state(torch_rng)
        if habitat is not None:
            habitat.__dict__.update(staged_habitat.__dict__)
        if memory_bank is not None:
            memory_bank.__dict__.update(staged_bank.__dict__)
        if brain is not None:
            brain.context = staged_brain.context
            brain.action_selector = staged_brain.action_selector
            brain.last_selection_telemetry = staged_brain.last_selection_telemetry
        random.setstate(restored_python)
        torch.set_rng_state(restored_torch)
        meta["mochling_name"] = saved_name
        return meta

    @classmethod
    def _restore_decoded(cls, data, habitat, memory_bank, brain):
        """Decode on staged objects. Exceptions discard all staged mutations."""
        version = str(data.get("format_version", "1.2"))

        # 1. Restore appearance
        appearance_dict = data.get("creature", {}).get("appearance", {})
        appearance = MochlingAppearance.from_dict(appearance_dict)

        # 2. Restore habitat if provided
        if habitat is not None:
            # Atomically clear destination habitat route state
            habitat.current_waypoints = []
            habitat.current_waypoint_idx = 0

            try:
                habitat.seed = int(data["seed"])
            except (KeyError, ValueError, TypeError):
                raise ValueError("Missing or invalid 'seed' in save data")
            # Re-seed the dedicated ambient micro-event stream from the loaded
            # world seed so save/load across different initial seeds reconciles
            # identically (firefly events are a pure function of (seed, sim_clock)).
            habitat._ambient_rng = random.Random(f"mochi-ambient-{habitat.seed}")
            habitat._ambient_events = []
            habitat.ambient_motes = {}

            bounds = data.get("bounds")
            if not isinstance(bounds, dict):
                raise ValueError("Missing or invalid 'bounds' in save data")
            try:
                bw = float(bounds["width"])
                bh = float(bounds["height"])
            except (KeyError, ValueError, TypeError):
                raise ValueError("Bounds width and height must be numeric")
            if not math.isfinite(bw) or not math.isfinite(bh) or bw <= 0 or bh <= 0:
                raise ValueError(f"Invalid habitat bounds: width={bw}, height={bh}")
            habitat.width = bw
            habitat.height = bh

            c_pos_raw = data.get("caretaker_pos")
            if not isinstance(c_pos_raw, dict):
                raise ValueError("Missing or invalid 'caretaker_pos' in save data")
            try:
                cpx = float(c_pos_raw["x"])
                cpy = float(c_pos_raw["y"])
            except (KeyError, ValueError, TypeError):
                raise ValueError("caretaker_pos coordinates must be numeric")
            if not math.isfinite(cpx) or not math.isfinite(cpy):
                raise ValueError("caretaker_pos coordinates must be finite")
            habitat.caretaker_pos = Vec2D(cpx, cpy)

            configuration = data.get("habitat_configuration")
            if not isinstance(configuration, dict):
                raise ValueError("Missing or invalid 'habitat_configuration' in save data")

            # Format 1.4 is a strict superset of 1.3: the route and profile
            # requirements introduced in 1.3 remain mandatory.
            if version in ("1.3", "1.4"):
                if "habitat_profile" not in configuration:
                    raise ValueError("Format 1.3 save requires 'habitat_profile' in habitat_configuration")
                habitat.profile = str(configuration["habitat_profile"])
                if habitat.profile not in TerrariumHabitat.KNOWN_PROFILES:
                    raise ValueError(f"Invalid saved habitat profile {habitat.profile}")
                habitat.topology = TerrariumHabitat.topology_for_profile(
                    habitat.profile, habitat.width, habitat.height
                )
            else:
                if "habitat_profile" in configuration:
                    habitat.profile = str(configuration["habitat_profile"])
                    if habitat.profile not in TerrariumHabitat.KNOWN_PROFILES:
                        raise ValueError(f"Invalid saved habitat profile {habitat.profile}")
                    habitat.topology = TerrariumHabitat.topology_for_profile(
                        habitat.profile, habitat.width, habitat.height
                    )
                else:
                    # Pre-profile format-1.2 saves default to flat_debug
                    habitat.profile = "flat_debug"
                    habitat.topology = None

            # Validate and restore opt-in picnic layout metadata together before mutating habitat.
            saved_picnic_layout = configuration.get("picnic_layout", False)
            if not isinstance(saved_picnic_layout, bool):
                raise ValueError("Invalid 'picnic_layout' flag in habitat_configuration")
            raw_origins = configuration.get("picnic_patch_origins", {})
            if not isinstance(raw_origins, dict):
                raise ValueError("Invalid 'picnic_patch_origins' in habitat_configuration")
            validated_origins: Dict[str, tuple[float, float]] = {}
            for eid, coords in raw_origins.items():
                if (not isinstance(eid, str) or not isinstance(coords, (list, tuple)) or len(coords) != 2):
                    raise ValueError(f"Invalid picnic patch origin for {eid!r}")
                ox, oy = coords[0], coords[1]
                if (not isinstance(ox, (int, float)) or not isinstance(oy, (int, float))
                        or not math.isfinite(ox) or not math.isfinite(oy)
                        or not (0.0 <= float(ox) <= habitat.width)
                        or not (0.0 <= float(oy) <= habitat.height)):
                    raise ValueError(f"Out-of-bounds picnic patch origin for {eid!r}")
                validated_origins[eid] = (float(ox), float(oy))
            habitat.picnic_layout = saved_picnic_layout
            habitat.picnic_patch_origins = validated_origins

            params = configuration.get("parameters")
            if not isinstance(params, dict):
                raise ValueError("Missing or invalid 'parameters' in habitat_configuration")
            for key in ("view_distance", "reach_distance", "move_speed", "walk_speed", "dt", "contact_distance", "nest_radius"):
                if key not in params:
                    raise ValueError(f"Missing habitat parameter {key}")
                try:
                    value = float(params[key])
                except (ValueError, TypeError):
                    raise ValueError(f"Habitat parameter {key} must be numeric")
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid saved habitat parameter {key}")
                setattr(habitat, key, value)

            nest_pos_raw = configuration.get("nest_pos")
            if not isinstance(nest_pos_raw, dict):
                raise ValueError("Missing or invalid 'nest_pos' in habitat_configuration")
            try:
                npx = float(nest_pos_raw["x"])
                npy = float(nest_pos_raw["y"])
            except (KeyError, ValueError, TypeError):
                raise ValueError("nest_pos coordinates must be numeric")
            if not math.isfinite(npx) or not math.isfinite(npy):
                raise ValueError("nest_pos coordinates must be finite")
            habitat.nest_pos = Vec2D(npx, npy)

            phys_dict = configuration.get("physiology")
            if not isinstance(phys_dict, dict):
                raise ValueError("Missing or invalid 'physiology' in habitat_configuration")
            for key in vars(habitat.physiology):
                if key not in phys_dict:
                    raise ValueError(f"Missing physiology parameter {key}")
                try:
                    value = float(phys_dict[key])
                except (ValueError, TypeError):
                    raise ValueError(f"Physiology parameter {key} must be numeric")
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid saved physiology parameter {key}")
                setattr(habitat.physiology, key, value)

            try:
                habitat.tick = int(data.get("tick", 0))
            except (ValueError, TypeError):
                raise ValueError("tick must be an integer")

            c_data = data.get("creature")
            if not isinstance(c_data, dict):
                raise ValueError("Missing or invalid creature data")

            c_pos = c_data.get("position", {"x": 3.5, "y": 3.5})
            if not isinstance(c_pos, dict):
                raise ValueError("creature position must be a dict")
            try:
                cx = float(c_pos.get("x", 3.5))
                cy = float(c_pos.get("y", 3.5))
            except (ValueError, TypeError):
                raise ValueError("creature position coordinates must be numeric")
            if not math.isfinite(cx) or not math.isfinite(cy):
                raise ValueError("creature position coordinates must be finite")
            habitat.creature_pos = Vec2D(cx, cy)

            try:
                ch = float(c_data.get("heading", 0.0))
            except (ValueError, TypeError):
                raise ValueError("creature heading must be numeric")
            if not math.isfinite(ch):
                raise ValueError("creature heading must be finite")
            habitat.creature_heading = ch

            # Motor state restoration
            if "motor_mode" in c_data:
                habitat.motor_mode = str(c_data["motor_mode"])
            if "motor_target_id" in c_data:
                habitat.motor_target_id = c_data["motor_target_id"]
            if "motor_velocity" in c_data:
                mv = c_data["motor_velocity"]
                if not isinstance(mv, dict):
                    raise ValueError("motor_velocity must be a dict")
                try:
                    vx = float(mv.get("x", 0.0))
                    vy = float(mv.get("y", 0.0))
                except (ValueError, TypeError):
                    raise ValueError("motor_velocity components must be numeric")
                if not math.isfinite(vx) or not math.isfinite(vy):
                    raise ValueError("motor_velocity components must be finite")
                habitat.motor_velocity = Vec2D(vx, vy)

            # Route restoration: version-gated and strictly validated
            # (1.4, like 1.3, always carries explicit route state).
            if version in ("1.3", "1.4"):
                if "current_waypoints" not in c_data:
                    raise ValueError("Format 1.3 save requires 'current_waypoints' in creature")
                if "current_waypoint_idx" not in c_data:
                    raise ValueError("Format 1.3 save requires 'current_waypoint_idx' in creature")

            if "current_waypoints" in c_data:
                saved_wps = c_data["current_waypoints"]
                if not isinstance(saved_wps, list):
                    raise ValueError("current_waypoints must be a list")

                raw_idx = c_data.get("current_waypoint_idx", 0)
                if not isinstance(raw_idx, int) or isinstance(raw_idx, bool):
                    raise ValueError(f"current_waypoint_idx must be an integer, got {type(raw_idx).__name__}")
                saved_idx = int(raw_idx)

                if saved_wps:
                    if habitat.topology is None:
                        raise ValueError(f"Saved waypoints present but habitat profile {habitat.profile} has no topology")

                    restored_wps = []
                    for item in saved_wps:
                        if not isinstance(item, (list, tuple)) or len(item) != 2:
                            raise ValueError(f"Invalid waypoint item format: {item!r}")
                        surf_id, pt = item
                        if not isinstance(surf_id, str):
                            raise ValueError(f"Waypoint surface ID must be a string, got {type(surf_id).__name__}")
                        if surf_id not in habitat.topology.surfaces:
                            raise ValueError(f"Unknown surface ID in waypoint: {surf_id!r}")

                        if isinstance(pt, dict) and "x" in pt and "y" in pt:
                            raw_x, raw_y = pt["x"], pt["y"]
                        elif isinstance(pt, (list, tuple)) and len(pt) == 2:
                            raw_x, raw_y = pt[0], pt[1]
                        elif isinstance(pt, Vec2D):
                            raw_x, raw_y = pt.x, pt.y
                        else:
                            raise ValueError(f"Invalid coordinate format for waypoint on surface {surf_id}: {pt!r}")

                        try:
                            x_val = float(raw_x)
                            y_val = float(raw_y)
                        except (ValueError, TypeError):
                            raise ValueError(f"Non-numeric coordinate in waypoint: {raw_x!r}, {raw_y!r}")
                        if not math.isfinite(x_val) or not math.isfinite(y_val):
                            raise ValueError(f"Non-finite coordinate in waypoint: x={x_val}, y={y_val}")

                        vec_pt = Vec2D(x_val, y_val)
                        surf = habitat.topology.surfaces[surf_id]
                        dist = surf.distance_to_point(vec_pt)
                        if dist > 0.05:
                            raise ValueError(
                                f"Waypoint {vec_pt} does not lie on surface {surf_id} (distance={dist:.4f} > 0.05)"
                            )
                        restored_wps.append((surf_id, vec_pt))

                    if not (0 <= saved_idx <= len(restored_wps)):
                        raise ValueError(f"current_waypoint_idx {saved_idx} out of bounds for route length {len(restored_wps)}")
                    habitat.current_waypoints = restored_wps
                    habitat.current_waypoint_idx = saved_idx
                else:
                    if saved_idx != 0:
                        raise ValueError(f"current_waypoint_idx {saved_idx} out of bounds for empty route")
                    habitat.current_waypoints = []
                    habitat.current_waypoint_idx = 0
            else:
                habitat.current_waypoints = []
                habitat.current_waypoint_idx = 0

            b_data = c_data.get("body_state", {})
            habitat.body_state = BodyState.from_dict(b_data)

            w_data = c_data.get("working_state", {})
            habitat.working_state = WorkingInteractionState.from_dict(w_data)

            # Stimuli and replenishment restoration
            care_events = copy.deepcopy(data.get('care_events', []))
            if not isinstance(care_events, list) or len(care_events) > 24:
                raise ValueError('Invalid caretaker event history')
            for event in care_events:
                if (not isinstance(event, dict) or event.get('source') != 'caretaker'
                        or event.get('kind') != 'hand_feed'
                        or not all(isinstance(event.get(k), str) and event[k]
                                   for k in ('mochling_id', 'entity_id'))):
                    raise ValueError('Invalid caretaker feeding event')
                for key in ('tick', 'player_seq'):
                    if type(event.get(key)) is not int or event[key] < 0:
                        raise ValueError('Invalid caretaker feeding event sequence')
                for key in ('sim_time', 'nutrition'):
                    if type(event.get(key)) not in (int, float) or not math.isfinite(event[key]) or event[key] < 0:
                        raise ValueError('Invalid caretaker feeding event value')
                for key in ('body_before', 'body_after'):
                    body = event.get(key)
                    if (not isinstance(body, dict) or set(body) != {'energy', 'hunger', 'fatigue', 'curiosity'}
                            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                                   for v in body.values())):
                        raise ValueError('Invalid caretaker feeding body record')
            habitat.care_events = care_events
            # Restore the monotonic receipt counter when the save carries it;
            # otherwise keep the live counter (legacy saves predate receipts).
            if "care_seq" in data:
                if type(data["care_seq"]) is not int or data["care_seq"] < 0:
                    raise ValueError("Invalid caretaker receipt counter")
                habitat.care_seq = data["care_seq"]
            if "seen_entity_ids" in data:
                habitat.seen_entity_ids = set(data["seen_entity_ids"])
            if "inspected_entity_ids" in data:
                habitat.inspected_entity_ids = set(data["inspected_entity_ids"])
            if "mote_velocity" in data:
                mv = data["mote_velocity"]
                habitat.mote_velocity = Vec2D(float(mv.get("x", 0.25)), float(mv.get("y", 0.18)))
            if "replenishment_queue" in data:
                queue = copy.deepcopy(data["replenishment_queue"])
                for item in queue:
                    if "position" in item:
                        position = item["position"]
                        if (not isinstance(position, dict) or any(
                                not isinstance(position.get(key), (int, float))
                                or not math.isfinite(position[key])
                                or not 0 <= position[key] <= limit
                                for key, limit in (("x", habitat.width), ("y", habitat.height)))):
                            raise ValueError("Invalid replenishment origin")
                    if "patch_origin" in item:
                        po = item["patch_origin"]
                        if (not isinstance(po, (list, tuple)) or len(po) != 2
                                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in po)
                                or not (0.0 <= float(po[0]) <= habitat.width)
                                or not (0.0 <= float(po[1]) <= habitat.height)):
                            raise ValueError("Invalid replenishment patch_origin")
                habitat.replenishment_queue = queue
            if "replenishment_counter" in data:
                habitat.replenishment_counter = int(data["replenishment_counter"])
            if "held_entity_id" in data:
                habitat.held_entity_id = data["held_entity_id"]
            if "pointed_entity_id" in data:
                habitat.pointed_entity_id = data["pointed_entity_id"]
            if "is_caretaker_touching" in data:
                habitat.is_caretaker_touching = bool(data["is_caretaker_touching"])
            if "last_applied_player_seq" in data:
                habitat.last_applied_player_seq = int(data["last_applied_player_seq"])
            if "caretaker_gesture" in data:
                habitat.caretaker_gesture = CaretakerGesture(data["caretaker_gesture"])

            # Old saves start at noon even when loaded into an existing world.
            # Current saves must carry their exact continuation state.
            if version == "1.4" and "day_cycle" not in data:
                raise ValueError("Format 1.4 save requires 'day_cycle'")
            if "day_cycle" in data:
                dc = data["day_cycle"]
                if not isinstance(dc, dict):
                    raise ValueError("day_cycle must be a dictionary")
                try:
                    day_length = float(dc["day_length"])
                    sim_clock = float(dc["sim_clock"])
                    sleep_ticks = int(dc["sleep_ticks"])
                    sleep_episode_count = int(dc["sleep_episode_count"])
                    sleep_due = bool(dc["sleep_consolidation_due"])
                except (KeyError, ValueError, TypeError) as err:
                    raise ValueError(f"Invalid day_cycle save data: {err}")
                if not math.isfinite(day_length) or day_length <= 0:
                    raise ValueError(f"Invalid day_cycle day_length: {day_length}")
                if not math.isfinite(sim_clock) or sim_clock < 0:
                    raise ValueError(f"Invalid day_cycle sim_clock: {sim_clock}")
                if sleep_ticks < 0 or sleep_episode_count < 0:
                    raise ValueError("day_cycle sleep counters must be non-negative")
                # Body fatigue rest state (care pacing). Old saves carry no
                # rest keys and restore the legacy defaults (False/0); a
                # present value is validated strictly so a malformed record
                # rejects the whole restore before any mutation.
                if "rest_ticks" in dc:
                    rest_ticks = dc["rest_ticks"]
                    if type(rest_ticks) is not int or rest_ticks < 0:
                        raise ValueError("day_cycle rest_ticks must be a non-negative integer")
                else:
                    rest_ticks = 0
                if "is_resting" in dc:
                    is_resting = dc["is_resting"]
                    if type(is_resting) is not bool:
                        raise ValueError("day_cycle is_resting must be a boolean")
                else:
                    is_resting = False
                if not is_resting and rest_ticks != 0:
                    raise ValueError('Inactive body rest must have zero rest_ticks')
                # Nonlethal energy exhaustion (cozy-v2 only). Old saves and every
                # single-creature legacy save carry no exhaustion keys and restore
                # the defaults; a present value is validated strictly, and the
                # population loader below rejects it for non-cozy-v2 profiles.
                if "exhausted_ticks" in dc:
                    exhausted_ticks = dc["exhausted_ticks"]
                    if type(exhausted_ticks) is not int or exhausted_ticks < 0:
                        raise ValueError(
                            "day_cycle exhausted_ticks must be a non-negative integer")
                else:
                    exhausted_ticks = 0
                if "is_exhausted" in dc:
                    is_exhausted = dc["is_exhausted"]
                    if type(is_exhausted) is not bool:
                        raise ValueError("day_cycle is_exhausted must be a boolean")
                else:
                    is_exhausted = False
                if not is_exhausted and exhausted_ticks != 0:
                    raise ValueError('Inactive body exhaustion must have zero exhausted_ticks')
                if is_exhausted and is_resting:
                    raise ValueError('Exhaustion supersedes body rest')
                habitat.day_length = day_length
                habitat.sim_clock = sim_clock
                habitat.sleep_ticks = sleep_ticks
                habitat.sleep_episode_count = sleep_episode_count
                habitat.sleep_consolidation_due = sleep_due
                # The streak is positive exactly while circadian rest is active.
                habitat.is_sleeping = sleep_ticks > 0
                habitat.rest_ticks = rest_ticks
                habitat.is_resting = is_resting
                habitat.exhausted_ticks = exhausted_ticks
                habitat.is_exhausted = is_exhausted
            else:
                habitat.sim_clock = 0.0
                # A supported historical save without day_cycle must not inherit
                # the LIVE destination's body-gate state; the staged habitat is a
                # deep copy of it, so every gate field needs an explicit default.
                habitat.is_exhausted = False
                habitat.exhausted_ticks = 0
                habitat.is_resting = False
                habitat.rest_ticks = 0
                habitat.sleep_ticks = 0
                habitat.sleep_episode_count = 0
                habitat.sleep_consolidation_due = False
                habitat.is_sleeping = False

            # Gentle deterministic weather. An absent block (older saves)
            # restores the calm default with the stream re-derived from the
            # loaded seed; a present block is validated strictly so a
            # malformed record rejects the whole restore before any mutation.
            weather_data = data.get("weather")
            if weather_data is not None:
                if not isinstance(weather_data, dict):
                    raise ValueError("weather must be a dictionary")
                kind = weather_data.get("kind")
                if kind not in WEATHER_KINDS:
                    raise ValueError(f"Invalid weather kind {kind!r}")
                try:
                    w_intensity = float(weather_data["intensity"])
                    w_remaining = float(weather_data["remaining_s"])
                except (KeyError, ValueError, TypeError):
                    raise ValueError("weather intensity/remaining_s must be numeric")
                if not math.isfinite(w_intensity) or not 0.0 <= w_intensity <= 1.0:
                    raise ValueError(f"Invalid weather intensity: {w_intensity}")
                if not math.isfinite(w_remaining) or w_remaining < 0.0:
                    raise ValueError(f"Invalid weather remaining_s: {w_remaining}")
                if kind == "clear" and w_intensity != 0.0:
                    raise ValueError("Clear weather must have zero intensity")
                wr = weather_data.get("rng_state")
                if wr is not None:
                    try:
                        w_state = (wr[0], tuple(wr[1]), wr[2])
                    except (TypeError, IndexError, KeyError):
                        raise ValueError("Invalid weather rng_state")
                    habitat._weather_rng.setstate(w_state)
                else:
                    habitat._weather_rng = random.Random(weather_rng_seed(habitat.seed))
                habitat.weather_kind = kind
                habitat.weather_intensity = w_intensity
                habitat.weather_remaining_s = w_remaining
            else:
                # The staged habitat is a deep copy of the LIVE destination,
                # so mid-rain weather must never leak into a weatherless save.
                habitat._weather_rng = random.Random(weather_rng_seed(habitat.seed))
                habitat.weather_kind = "clear"
                habitat.weather_intensity = 0.0
                habitat.weather_remaining_s = TerrariumHabitat.WEATHER_INITIAL_REMAINING_S

            # Restore entities with exact affordances (no lossy defaults)
            habitat.entities.clear()
            entities_dict = data.get("entities", {})
            if not isinstance(entities_dict, dict):
                raise ValueError("entities must be a dictionary")
            for eid, edata in entities_dict.items():
                if not isinstance(edata, dict):
                    raise ValueError(f"Entity {eid} data must be a dict")
                try:
                    ex = float(edata["x"])
                    ey = float(edata["y"])
                except (ValueError, TypeError, KeyError):
                    raise ValueError(f"Entity {eid} must have numeric coordinates")
                if not math.isfinite(ex) or not math.isfinite(ey):
                    raise ValueError(f"Entity {eid} coordinates must be finite")

                try:
                    rad = float(edata.get("radius", 0.5))
                    nut = float(edata.get("nutrition", 0.0))
                except (ValueError, TypeError):
                    raise ValueError(f"Entity {eid} radius and nutrition must be numeric")
                if not math.isfinite(rad) or not math.isfinite(nut) or rad <= 0:
                    raise ValueError(f"Entity {eid} invalid radius or nutrition")

                aff = Affordance(
                    is_edible=bool(edata.get("is_edible", False)),
                    is_movable=bool(edata.get("is_movable", True)),
                    is_inspectable=bool(edata.get("is_inspectable", True)),
                    nutrition=nut,
                )
                regrows = edata.get("regrows", True)
                if type(regrows) is not bool:
                    raise ValueError(f"Entity {eid} regrows must be a boolean")
                # A save written before scenario food existed carries no marker, and
                # every entity in it belongs to the baseline population.
                authored = edata.get("authored", False)
                if type(authored) is not bool:
                    raise ValueError(f"Entity {eid} authored must be a boolean")
                ent = Entity(
                    id=str(eid),
                    name=str(edata.get("name", eid)),
                    entity_type=EntityType(edata["kind"]),
                    shape=ShapeType(edata["shape"]),
                    color=ColorType(edata["color"]),
                    position=Vec2D(ex, ey),
                    affordances=aff,
                    radius=rad,
                    regrows=regrows,
                    authored=authored,
                )
                habitat.entities[str(eid)] = ent

        # 2b. Restore the persistent garden, if this bundle had one. Entities were
        # restored above with their saved shape/colour/affordances; re-applying the
        # plant appearance makes the entity and the plant state agree even if a bundle
        # was hand-edited, and reconstructs `garden_config` so a later reset rebuilds
        # the same garden. Bundles without a garden key stay legacy.
        garden_data = data.get("garden")
        if habitat is not None and garden_data:
            from mochi.terrarium.garden import GardenState
            state = GardenState.from_dict(garden_data)
            state.restore_appearance(habitat)
            habitat.garden = state
            habitat.garden_config = {
                "species": state.species[sorted(state.species)[0]],
                "observation_mode": state.observation_mode,
                "positions": {entity_id: (habitat.entities[entity_id].position.x,
                                          habitat.entities[entity_id].position.y)
                              for entity_id in sorted(state.plants)},
            }
        elif habitat is not None:
            habitat.garden = None
            habitat.garden_config = None

        # 3. Restore RNG states (Python, NumPy/Random, Torch)
        rng_data = data.get("rng_state", {})
        if habitat is not None and "habitat" in rng_data:
            hs = rng_data["habitat"]
            habitat.rng.setstate((hs[0], tuple(hs[1]), hs[2]))
        if brain is not None and hasattr(brain, "action_selector") and "action_selector" in rng_data:
            bs = rng_data["action_selector"]
            brain.action_selector.rng.setstate((bs[0], tuple(bs[1]), bs[2]))
        if "python_random" in rng_data:
            ps = rng_data["python_random"]
            random.setstate((ps[0], tuple(ps[1]), ps[2]))
        if "torch" in rng_data:
            torch.set_rng_state(torch.tensor(rng_data["torch"], dtype=torch.uint8))

        # 4. Restore memory bank if provided
        if memory_bank is not None:
            memory_bank.clear()
            mb_data = data.get("memory_bank", {})
            memory_bank.capacity = int(mb_data["capacity"])
            memory_bank.reinforcement_rate = float(mb_data["reinforcement_rate"])
            if memory_bank.capacity < 1 or len(mb_data["engrams"]) > memory_bank.capacity:
                raise ValueError("Invalid saved memory capacity")
            for eng_dict in mb_data.get("engrams", []):
                memory_bank.insert(Engram.from_dict(eng_dict))
            if "next_id" in mb_data:
                memory_bank._next_id = int(mb_data["next_id"])

        # 5. Restore brain rolling context and selection telemetry if provided
        if brain is not None and "brain" in data:
            b_info = data["brain"]
            if "context_tokens" in b_info and hasattr(brain, "context"):
                brain.context.token_ids = list(b_info["context_tokens"])
            if "last_selection_telemetry" in b_info and hasattr(brain, "last_selection_telemetry"):
                from mochi.brain.selection import SelectionTelemetry
                brain.last_selection_telemetry = SelectionTelemetry.from_dict(b_info["last_selection_telemetry"])

        return {
            "checkpoint_id": data.get("checkpoint_id", ""),
            "ancestor_name": data.get("brain", {}).get("model_name", ""),
            "ancestor_hash": data.get("brain", {}).get("ancestor_hash", ""),
            "seed": data.get("seed"),
            "tick": data.get("tick", 0),
            "simulation_time": float(data.get("simulation_time", data.get("tick", 0) * 1.0)),
            "time_since_last_cognition": float(data.get("time_since_last_cognition", 0.0)),
            "is_paused": bool(data.get("is_paused", False)),
            "speed_multiplier": float(data.get("speed_multiplier", 1.0)),
            "appearance": appearance,
            "last_applied_player_seq": int(data.get("last_applied_player_seq", 0)),
            "last_caretaker_utterance": data.get("last_caretaker_utterance"),
            "last_mochi_utterance": data.get("last_mochi_utterance"),
            "last_mochi_utterance_seq": int(data.get("last_mochi_utterance_seq", 0)),
            "action_event_seq": int(data.get("action_event_seq", 0)),
            "sleep_consolidation_count": int(data.get("sleep_consolidation_count", 0)),
        }
