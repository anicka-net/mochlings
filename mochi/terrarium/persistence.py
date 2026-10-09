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
from mochi.terrarium.habitat import TerrariumHabitat, CaretakerGesture


SAVE_FORMAT_VERSION = "1.3"
SUPPORTED_SAVE_FORMAT_VERSIONS = {"1.2", "1.3"}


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
        last_applied_player_seq: int = 0,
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
            "held_entity_id": getattr(habitat, "held_entity_id", None),
            "pointed_entity_id": getattr(habitat, "pointed_entity_id", None),
            "caretaker_gesture": getattr(habitat, "caretaker_gesture", CaretakerGesture.NONE).value if hasattr(getattr(habitat, "caretaker_gesture", None), "value") else str(getattr(habitat, "caretaker_gesture", "none")),
            "is_caretaker_touching": getattr(habitat, "is_caretaker_touching", False),
            "last_applied_player_seq": last_applied_player_seq or getattr(habitat, "last_applied_player_seq", 0),
            "last_caretaker_utterance": last_caretaker_utterance,
            "last_mochi_utterance": last_mochi_utterance,
            "rng_state": rng_state,
            "brain": brain_data,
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
        last_applied_player_seq: int = 0,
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
            last_applied_player_seq=last_applied_player_seq,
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
    ) -> Dict[str, Any]:
        """Preflight identity/schema, stage decoding, then commit complete state."""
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
        return meta

    @classmethod
    def _restore_decoded(cls, data, habitat, memory_bank, brain):
        """Decode on staged objects. Exceptions discard all staged mutations."""

        # 1. Restore appearance
        appearance_dict = data.get("creature", {}).get("appearance", {})
        appearance = MochlingAppearance.from_dict(appearance_dict)

        # 2. Restore habitat if provided
        if habitat is not None:
            # Atomically clear destination habitat route state
            habitat.current_waypoints = []
            habitat.current_waypoint_idx = 0

            habitat.seed = int(data["seed"])
            habitat.width = float(data["bounds"]["width"])
            habitat.height = float(data["bounds"]["height"])
            habitat.caretaker_pos = Vec2D(**data["caretaker_pos"])
            configuration = data["habitat_configuration"]
            if "habitat_profile" in configuration:
                habitat.profile = str(configuration["habitat_profile"])
                if habitat.profile not in TerrariumHabitat.KNOWN_PROFILES:
                    raise ValueError(f"Invalid saved habitat profile {habitat.profile}")
                if habitat.profile == "layered_habitat":
                    from mochi.terrarium.topology import create_default_layered_topology
                    habitat.topology = create_default_layered_topology(habitat.width, habitat.height)
                else:
                    habitat.topology = None
            else:
                # Pre-profile format-1.2 saves default to flat_debug
                habitat.profile = "flat_debug"
                habitat.topology = None
            for key in ("view_distance", "reach_distance", "move_speed", "walk_speed", "dt", "contact_distance", "nest_radius"):
                value = float(configuration["parameters"][key])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid saved habitat parameter {key}")
                setattr(habitat, key, value)
            habitat.nest_pos = Vec2D(**configuration["nest_pos"])
            for key in vars(habitat.physiology):
                value = float(configuration["physiology"][key])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid saved physiology parameter {key}")
                setattr(habitat.physiology, key, value)
            habitat.tick = int(data.get("tick", 0))
            c_pos = data.get("creature", {}).get("position", {"x": 3.5, "y": 3.5})
            habitat.creature_pos = Vec2D(float(c_pos["x"]), float(c_pos["y"]))
            habitat.creature_heading = float(data.get("creature", {}).get("heading", 0.0))

            # Motor state restoration
            c_data = data.get("creature", {})
            if "motor_mode" in c_data:
                habitat.motor_mode = str(c_data["motor_mode"])
            if "motor_target_id" in c_data:
                habitat.motor_target_id = c_data["motor_target_id"]
            if "motor_velocity" in c_data:
                mv = c_data["motor_velocity"]
                habitat.motor_velocity = Vec2D(float(mv.get("x", 0.0)), float(mv.get("y", 0.0)))
            if "current_waypoints" in c_data:
                saved_wps = c_data["current_waypoints"]
                saved_idx = int(c_data.get("current_waypoint_idx", 0))
                if habitat.topology is not None and isinstance(saved_wps, list) and saved_wps:
                    restored_wps = []
                    valid = True
                    for item in saved_wps:
                        if isinstance(item, (list, tuple)) and len(item) == 2:
                            surf_id, pt = item
                            if surf_id not in habitat.topology.surfaces:
                                valid = False
                                break
                            if isinstance(pt, dict) and "x" in pt and "y" in pt:
                                restored_wps.append((str(surf_id), Vec2D(float(pt["x"]), float(pt["y"]))))
                            elif isinstance(pt, (list, tuple)) and len(pt) == 2:
                                restored_wps.append((str(surf_id), Vec2D(float(pt[0]), float(pt[1]))))
                            elif isinstance(pt, Vec2D):
                                restored_wps.append((str(surf_id), pt))
                            else:
                                valid = False
                                break
                        else:
                            valid = False
                            break
                    if valid and 0 <= saved_idx <= len(restored_wps):
                        habitat.current_waypoints = restored_wps
                        habitat.current_waypoint_idx = saved_idx

            b_data = c_data.get("body_state", {})
            habitat.body_state = BodyState.from_dict(b_data)

            w_data = c_data.get("working_state", {})
            habitat.working_state = WorkingInteractionState.from_dict(w_data)

            # Stimuli and replenishment restoration
            if "seen_entity_ids" in data:
                habitat.seen_entity_ids = set(data["seen_entity_ids"])
            if "inspected_entity_ids" in data:
                habitat.inspected_entity_ids = set(data["inspected_entity_ids"])
            if "mote_velocity" in data:
                mv = data["mote_velocity"]
                habitat.mote_velocity = Vec2D(float(mv.get("x", 0.25)), float(mv.get("y", 0.18)))
            if "replenishment_queue" in data:
                habitat.replenishment_queue = list(data["replenishment_queue"])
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

            # Restore entities with exact affordances (no lossy defaults)
            habitat.entities.clear()
            for eid, edata in data.get("entities", {}).items():
                aff = Affordance(
                    is_edible=bool(edata.get("is_edible", False)),
                    is_movable=bool(edata.get("is_movable", True)),
                    is_inspectable=bool(edata.get("is_inspectable", True)),
                    nutrition=float(edata.get("nutrition", 0.0)),
                )
                ent = Entity(
                    id=eid,
                    name=str(edata.get("name", eid)),
                    entity_type=EntityType(edata["kind"]),
                    shape=ShapeType(edata["shape"]),
                    color=ColorType(edata["color"]),
                    position=Vec2D(float(edata["x"]), float(edata["y"])),
                    affordances=aff,
                    radius=float(edata.get("radius", 0.5)),
                )
                habitat.entities[eid] = ent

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
        }
