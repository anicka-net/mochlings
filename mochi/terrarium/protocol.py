"""Structured network and IPC protocol definitions for the playable terrarium."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Dict, List, Optional, Union


PROTOCOL_VERSION = "1.0"


def decode_perceptual_features(features: Any) -> str:
    """Decode raw 11-dimensional perceptual features into observable cue text.

    Observables only: e.g. 'red circle', 'yellow square', 'blue star'.
    Contains zero privileged simulator semantics (no 'food', 'obstacle', 'edible').
    """
    if features is None:
        return "ambient"
    vec = list(features)
    if len(vec) < 8:
        return "object"

    shapes = ["circle", "square", "triangle", "star"]
    colors = ["red", "blue", "green", "yellow"]

    shape_name = ""
    for idx, s in enumerate(shapes):
        if idx < len(vec) and vec[idx] > 0.5:
            shape_name = s
            break

    color_name = ""
    for idx, c in enumerate(colors):
        c_idx = 4 + idx
        if c_idx < len(vec) and vec[c_idx] > 0.5:
            color_name = c
            break

    if color_name and shape_name:
        return f"{color_name} {shape_name}"
    elif shape_name:
        return shape_name
    elif color_name:
        return f"{color_name} object"
    return "object"


@dataclass
class EntityView:
    """Frontend-facing representation of a world entity (strictly observable features)."""

    id: str
    position: Dict[str, float]  # {"x": float, "y": float}
    shape: str  # "circle", "square", "triangle", "star"
    color: str  # "red", "blue", "green", "yellow"
    size: float = 0.5
    is_movable: bool = True
    is_held: bool = False
    distance_to_creature: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MochlingStateView:
    """Frontend-facing view of the Mochling's observable embodied state."""

    position: Dict[str, float]  # {"x": float, "y": float}
    heading: float
    action: Dict[str, Any]  # {"verb": str, "target_id": Optional[str]}
    action_status: str
    body: Dict[str, float]  # {"energy": float, "hunger": float, "fatigue": float, "curiosity": float}
    working_state: Dict[str, Any]
    appearance: Dict[str, Any]
    retrieved_memories: List[Dict[str, Any]] = field(default_factory=list)
    memory_bank_count: int = 0
    latest_memory_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CaretakerView:
    """Representation of the player's diegetic presence reaching into the habitat."""

    cursor_pos: Dict[str, float] = field(default_factory=lambda: {"x": 8.0, "y": 6.0})
    is_touching: bool = False
    pointed_entity_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DebugTelemetryView:
    """Science telemetry overlay for developer inspection."""

    raw_verb_probs: Dict[str, float] = field(default_factory=dict)
    valid_verb_mask: Dict[str, bool] = field(default_factory=dict)
    post_mask_verb_probs: Dict[str, float] = field(default_factory=dict)
    target_probabilities: List[float] = field(default_factory=list)
    exploration_probability: float = 0.0
    exploration_fired: bool = False
    decision_latency_ms: float = 0.0
    model_name: str = ""
    ancestor_hash: str = ""
    trainable_parameters: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorldState:
    """Complete synchronized state emitted by the backend simulation."""

    tick: int
    sim_time: float
    is_paused: bool
    speed_multiplier: float
    bounds: Dict[str, float]  # {"width": float, "height": float}
    nest: Dict[str, float]  # {"x": float, "y": float, "radius": float}
    entities: List[EntityView]
    mochling: MochlingStateView
    player: CaretakerView
    debug_telemetry: Optional[DebugTelemetryView] = None
    recent_engrams: List[Dict[str, Any]] = field(default_factory=list)
    protocol_version: str = PROTOCOL_VERSION

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> WorldState:
        return cls(
            tick=int(data["tick"]),
            sim_time=float(data["sim_time"]),
            is_paused=bool(data["is_paused"]),
            speed_multiplier=float(data["speed_multiplier"]),
            bounds=data["bounds"],
            nest=data["nest"],
            entities=[EntityView(**e) for e in data["entities"]],
            mochling=MochlingStateView(**data["mochling"]),
            player=CaretakerView(**data["player"]),
            debug_telemetry=DebugTelemetryView(**data["debug_telemetry"]) if data.get("debug_telemetry") else None,
            recent_engrams=data.get("recent_engrams", []),
            protocol_version=str(data.get("protocol_version", PROTOCOL_VERSION)),
        )


# --- Player Commands ---

@dataclass
class PointAtCommand:
    entity_id: Optional[str] = None
    command: str = "point_at"


@dataclass
class TouchMochlingCommand:
    is_touching: bool = False
    command: str = "touch_mochling"


@dataclass
class MoveObjectCommand:
    entity_id: str
    x: float
    y: float
    command: str = "move_object"


@dataclass
class MovePointerCommand:
    x: float
    y: float
    command: str = "move_pointer"


@dataclass
class SpawnObjectCommand:
    kind: str  # "food", "obstacle", "toy"
    shape: str  # "circle", "square", "triangle", "star"
    color: str  # "red", "blue", "green", "yellow"
    x: float
    y: float
    command: str = "spawn_object"


@dataclass
class PauseCommand:
    command: str = "pause"


@dataclass
class ResumeCommand:
    command: str = "resume"


@dataclass
class StepCommand:
    command: str = "step"


@dataclass
class SetSpeedCommand:
    speed: float = 1.0
    command: str = "set_speed"


@dataclass
class SaveWorldCommand:
    filepath: Optional[str] = None
    command: str = "save_world"


@dataclass
class LoadWorldCommand:
    filepath: Optional[str] = None
    command: str = "load_world"


@dataclass
class ResetWorldCommand:
    seed: Optional[int] = None
    command: str = "reset_world"


PlayerCommand = Union[
    PointAtCommand,
    TouchMochlingCommand,
    MoveObjectCommand,
    MovePointerCommand,
    SpawnObjectCommand,
    PauseCommand,
    ResumeCommand,
    StepCommand,
    SetSpeedCommand,
    SaveWorldCommand,
    LoadWorldCommand,
    ResetWorldCommand,
]


def parse_player_command(raw: Union[str, Dict[str, Any]]) -> PlayerCommand:
    """Parse and validate incoming player command from JSON or dictionary.
    
    Raises ValueError on malformed or unsupported commands.
    """
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as err:
            raise ValueError(f"Invalid JSON string: {err}") from err
    elif isinstance(raw, dict):
        data = raw
    else:
        raise ValueError(f"Expected str or dict, got {type(raw)}")

    if not isinstance(data, dict) or "command" not in data:
        raise ValueError("Command payload must be a JSON object containing a 'command' key")

    cmd = data["command"]

    if cmd == "point_at":
        return PointAtCommand(entity_id=data.get("entity_id"))
    elif cmd == "touch_mochling":
        return TouchMochlingCommand(is_touching=bool(data.get("is_touching", False)))
    elif cmd == "move_object":
        if "entity_id" not in data or "x" not in data or "y" not in data:
            raise ValueError("move_object requires 'entity_id', 'x', and 'y'")
        return MoveObjectCommand(
            entity_id=str(data["entity_id"]),
            x=float(data["x"]),
            y=float(data["y"]),
        )
    elif cmd == "move_pointer":
        if "x" not in data or "y" not in data:
            raise ValueError("move_pointer requires 'x' and 'y'")
        return MovePointerCommand(x=float(data["x"]), y=float(data["y"]))
    elif cmd == "spawn_object":
        for k in ["kind", "shape", "color", "x", "y"]:
            if k not in data:
                raise ValueError(f"spawn_object requires '{k}'")
        return SpawnObjectCommand(
            kind=str(data["kind"]),
            shape=str(data["shape"]),
            color=str(data["color"]),
            x=float(data["x"]),
            y=float(data["y"]),
        )
    elif cmd == "pause":
        return PauseCommand()
    elif cmd == "resume":
        return ResumeCommand()
    elif cmd == "step":
        return StepCommand()
    elif cmd == "set_speed":
        return SetSpeedCommand(speed=float(data.get("speed", 1.0)))
    elif cmd == "save_world":
        return SaveWorldCommand(filepath=data.get("filepath"))
    elif cmd == "load_world":
        return LoadWorldCommand(filepath=data.get("filepath"))
    elif cmd == "reset_world":
        seed = int(data["seed"]) if data.get("seed") is not None else None
        return ResetWorldCommand(seed=seed)
    else:
        raise ValueError(f"Unknown command: '{cmd}'")
