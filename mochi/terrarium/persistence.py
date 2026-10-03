"""Save and load persistence for Project Mochi terrarium sessions."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, Optional

from mochi.core.entities import Affordance, ColorType, Entity, EntityType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import Engram
from mochi.perception.working_state import WorkingInteractionState
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.habitat import TerrariumHabitat


SAVE_FORMAT_VERSION = "1.0"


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
    ) -> Dict[str, Any]:
        """Serialize current session into a comprehensive dictionary bundle."""
        # 1. Serialize engrams
        serialized_engrams = [eng.to_dict() for eng in memory_bank.engrams]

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

        # 3. Serialize RNG state (Option A: Exact Continuation)
        rng_state = {}
        if hasattr(habitat, "rng") and habitat.rng is not None:
            s = habitat.rng.getstate()
            rng_state["habitat"] = [s[0], list(s[1]), s[2]]
        if brain is not None and hasattr(brain, "action_selector") and hasattr(brain.action_selector, "rng"):
            bs = brain.action_selector.rng.getstate()
            rng_state["action_selector"] = [bs[0], list(bs[1]), bs[2]]

        # 4. Serialize brain metadata and context
        brain_data: Dict[str, Any] = {}
        if brain is not None:
            brain_data["model_name"] = getattr(brain, "model_name", "")
            if hasattr(brain, "get_ancestor_hash"):
                brain_data["ancestor_hash"] = brain.get_ancestor_hash()
            if hasattr(brain, "context") and hasattr(brain.context, "token_ids"):
                brain_data["context_tokens"] = list(brain.context.token_ids)

        return {
            "format_version": SAVE_FORMAT_VERSION,
            "timestamp": time.time(),
            "checkpoint_id": checkpoint_id,
            "seed": seed if seed is not None else habitat.seed,
            "tick": habitat.tick,
            "simulation_time": simulation_time,
            "is_paused": is_paused,
            "speed_multiplier": speed_multiplier,
            "creature": {
                "position": {"x": habitat.creature_pos.x, "y": habitat.creature_pos.y},
                "heading": habitat.creature_heading,
                "body_state": habitat.body_state.to_dict(),
                "working_state": habitat.working_state.to_dict(),
                "appearance": appearance.to_dict(),
            },
            "bounds": {"width": habitat.width, "height": habitat.height},
            "entities": entities_dict,
            "memory_bank": {
                "capacity": memory_bank.capacity,
                "reinforcement_rate": memory_bank.reinforcement_rate,
                "next_id": getattr(memory_bank, "_next_id", len(memory_bank.engrams)),
                "engrams": serialized_engrams,
            },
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
        """Restore session from dictionary bundle with exact fidelity."""
        version = data.get("format_version", "1.0")
        if version != SAVE_FORMAT_VERSION:
            pass  # Forward compatible

        # 1. Restore appearance
        appearance_dict = data.get("creature", {}).get("appearance", {})
        appearance = MochlingAppearance.from_dict(appearance_dict)

        # 2. Restore habitat if provided
        if habitat is not None:
            habitat.tick = int(data.get("tick", 0))
            c_pos = data.get("creature", {}).get("position", {"x": 3.5, "y": 3.5})
            habitat.creature_pos = Vec2D(float(c_pos["x"]), float(c_pos["y"]))
            habitat.creature_heading = float(data.get("creature", {}).get("heading", 0.0))

            b_data = data.get("creature", {}).get("body_state", {})
            habitat.body_state = BodyState.from_dict(b_data)

            w_data = data.get("creature", {}).get("working_state", {})
            habitat.working_state = WorkingInteractionState.from_dict(w_data)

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

        # 3. Restore RNG states (Option A: Exact Continuation)
        rng_data = data.get("rng_state", {})
        if habitat is not None and "habitat" in rng_data:
            hs = rng_data["habitat"]
            habitat.rng.setstate((hs[0], tuple(hs[1]), hs[2]))
        if brain is not None and hasattr(brain, "action_selector") and "action_selector" in rng_data:
            bs = rng_data["action_selector"]
            brain.action_selector.rng.setstate((bs[0], tuple(bs[1]), bs[2]))

        # 4. Restore memory bank if provided
        if memory_bank is not None:
            memory_bank.clear()
            mb_data = data.get("memory_bank", {})
            for eng_dict in mb_data.get("engrams", []):
                memory_bank.insert(Engram.from_dict(eng_dict))
            if "next_id" in mb_data:
                memory_bank._next_id = int(mb_data["next_id"])

        # 5. Restore brain rolling context if provided
        if brain is not None and "brain" in data:
            b_info = data["brain"]
            if "context_tokens" in b_info and hasattr(brain, "context"):
                brain.context.token_ids = list(b_info["context_tokens"])

        return {
            "checkpoint_id": data.get("checkpoint_id", ""),
            "ancestor_name": data.get("brain", {}).get("model_name", ""),
            "ancestor_hash": data.get("brain", {}).get("ancestor_hash", ""),
            "seed": data.get("seed"),
            "tick": data.get("tick", 0),
            "simulation_time": float(data.get("simulation_time", data.get("tick", 0) * 1.0)),
            "is_paused": bool(data.get("is_paused", False)),
            "speed_multiplier": float(data.get("speed_multiplier", 1.0)),
            "appearance": appearance,
        }
