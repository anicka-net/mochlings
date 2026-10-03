"""Save and load persistence for Project Mochi terrarium sessions."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, Optional

from mochi.core.entities import ColorType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import ConsolidationState, Engram, EngramContent, EngramMetadata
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
    ) -> Dict[str, Any]:
        """Serialize current session into a comprehensive dictionary bundle."""
        # Serialize engrams
        serialized_engrams = [eng.to_dict() for eng in memory_bank.engrams]

        # Serialize entities
        entities_dict = {}
        for eid, ent in habitat.entities.items():
            entities_dict[eid] = {
                "id": ent.id,
                "kind": ent.entity_type.value,
                "shape": ent.shape.value,
                "color": ent.color.value,
                "x": ent.position.x,
                "y": ent.position.y,
                "name": ent.name,
                "nutrition": ent.affordances.nutrition,
                "is_edible": ent.affordances.is_edible,
                "is_movable": ent.affordances.is_movable,
                "is_inspectable": ent.affordances.is_inspectable,
            }

        return {
            "format_version": SAVE_FORMAT_VERSION,
            "timestamp": time.time(),
            "checkpoint_id": checkpoint_id,
            "seed": seed or habitat.seed,
            "tick": habitat.tick,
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
                "engrams": serialized_engrams,
            },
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
    ) -> Path:
        """Save session state to a JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = cls.save_to_dict(habitat, memory_bank, appearance, checkpoint_id, seed=seed)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(bundle, f, indent=2)
        return path

    @classmethod
    def load_from_file(
        cls,
        filepath: str | Path,
        habitat: Optional[TerrariumHabitat] = None,
        memory_bank: Optional[EngramMemoryBank] = None,
    ) -> Dict[str, Any]:
        """Load session state from file and restore habitat and memory bank."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Save file not found at {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return cls.restore_from_dict(data, habitat=habitat, memory_bank=memory_bank)

    @classmethod
    def restore_from_dict(
        cls,
        data: Dict[str, Any],
        habitat: Optional[TerrariumHabitat] = None,
        memory_bank: Optional[EngramMemoryBank] = None,
    ) -> Dict[str, Any]:
        """Restore session from dictionary bundle."""
        version = data.get("format_version", "1.0")
        if version != SAVE_FORMAT_VERSION:
            pass  # Forward compatible

        # Restore appearance
        appearance_dict = data.get("creature", {}).get("appearance", {})
        appearance = MochlingAppearance.from_dict(appearance_dict)

        # Restore habitat if provided
        if habitat is not None:
            habitat.tick = int(data.get("tick", 0))
            c_pos = data.get("creature", {}).get("position", {"x": 3.5, "y": 3.5})
            habitat.creature_pos = Vec2D(float(c_pos["x"]), float(c_pos["y"]))
            habitat.creature_heading = float(data.get("creature", {}).get("heading", 0.0))

            b_data = data.get("creature", {}).get("body_state", {})
            habitat.body_state = BodyState.from_dict(b_data)

            w_data = data.get("creature", {}).get("working_state", {})
            habitat.working_state = WorkingInteractionState.from_dict(w_data)

            # Restore entities
            habitat.entities.clear()
            for eid, edata in data.get("entities", {}).items():
                habitat.spawn_entity(
                    kind=edata["kind"],
                    shape=edata["shape"],
                    color=edata["color"],
                    x=edata["x"],
                    y=edata["y"],
                    entity_id=eid,
                )

        # Restore memory bank if provided
        if memory_bank is not None:
            memory_bank.clear()
            for eng_dict in data.get("memory_bank", {}).get("engrams", []):
                memory_bank.insert(Engram.from_dict(eng_dict))

        return {
            "checkpoint_id": data.get("checkpoint_id", ""),
            "seed": data.get("seed"),
            "tick": data.get("tick", 0),
            "appearance": appearance,
        }
