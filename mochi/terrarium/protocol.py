"""Structured network and IPC protocol definitions for the playable terrarium."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any, Dict, List, Optional, Union

from mochi.terrarium.garden import GARDEN_MODE_TO_OBSERVATION


PROTOCOL_VERSION = "1.4"
# October 28 demo shared-world transport: population WorldStates add the
# ordered `mochlings` actor envelopes. The single-creature session keeps
# advertising 1.4; only population sessions emit 1.5.
POPULATION_PROTOCOL_VERSION = "1.5"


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
    # Persistent-garden presentation, absent for ordinary entities. This is the
    # renderer's view of the world's own state -- it is NOT a neural input. The
    # `world_state.garden.observation_mode` block says whether the *organism* can
    # perceive ripeness, so the interface can state the epistemic difference instead
    # of silently showing the player more than the creature knows.
    plant: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.plant is None:
            d.pop("plant", None)
        return d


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
    velocity: Dict[str, float] = field(default_factory=lambda: {"x": 0.0, "y": 0.0})
    motor_mode: str = "stopped"
    motor_route: List[str] = field(default_factory=list)
    last_utterance: Optional[str] = None
    last_utterance_seq: int = 0
    action_event_seq: int = 0
    timeline_epoch: int = 1
    presentation_sync: bool = False
    is_sleeping: bool = False
    # Additive care-pacing fields (contract, 22 October 2026). `action` above
    # remains the ACTUAL brain proposal; `executed_action` is what the world
    # really executed ('controller' rows repeat the validated action, body
    # rest rows carry the typed WAIT). Startup/non-data defaults preserve old
    # frames.
    is_resting: bool = False
    rest_ticks: int = 0
    # Additive nonlethal energy exhaustion fields (cozy-v2). `action` above is
    # still the ACTUAL brain proposal; an exhausted row repeats the typed WAIT in
    # `executed_action` with execution_source == 'physiology'.
    is_exhausted: bool = False
    exhausted_ticks: int = 0
    # Additive: the PREVIOUS decision was executed by the exhaustion gate while
    # this frame is no longer gated, i.e. the body was released. Authoritative
    # (derived from the audited decision history), so the panel never has to
    # guess "recovering" from a low energy number alone.
    recovered_from_exhaustion: bool = False
    execution_source: str = "controller"
    executed_action: Optional[Dict[str, Any]] = None
    # Live H2 ablation state (L1a experiment commands): whether this actor's
    # neural memory retrieval is currently enabled. Additive like is_resting;
    # the brain's own flag is the authority, this mirrors it for the UI.
    memory_enabled: bool = True
    # Experiment identity: the world tick of this actor's latest attributed
    # decision (0 when no decision has been recorded yet).
    decision_tick: int = 0
    # WS-3 benign taste discovery: presentation-only flavour outcome of this
    # actor's latest successful EAT (e.g. 'tart'), so audio/animation can play
    # a playful reaction. Strictly frontend state — it is never a neural input
    # and is omitted from frames while None, keeping legacy frames identical.
    taste_outcome: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.taste_outcome is None:
            d.pop("taste_outcome", None)
        return d


@dataclass
class CaretakerView:
    """Representation of the player's diegetic presence reaching into the habitat."""

    cursor_pos: Dict[str, float] = field(default_factory=lambda: {"x": 8.0, "y": 6.0})
    is_touching: bool = False
    touch_contact: bool = False
    pointed_entity_id: Optional[str] = None
    held_entity_id: Optional[str] = None
    gesture: str = "none"
    last_applied_player_seq: int = 0
    last_utterance: Optional[str] = None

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
    last_caretaker_utterance: Optional[str] = None
    last_mochi_utterance: Optional[str] = None
    last_mochi_utterance_seq: int = 0
    context_token_count: int = 0
    paired_prob_deltas: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DayCycleView:
    """Observable day/night cycle state (world-level visual phenomenon only)."""

    sim_time: float
    day_length: float
    phase: float
    illumination: float
    is_night: bool
    sleep_ticks: int = 0
    is_sleeping: bool = False
    sleep_episodes: int = 0
    consolidations: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LearningPlaneView:
    """Read-only learning telemetry: what the brain and memory actually did."""

    decision_history: List[Dict[str, Any]] = field(default_factory=list)
    last_engram_write: Optional[Dict[str, Any]] = None
    consolidation_events: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MochlingEnvelope:
    """One actor's complete frontend view inside a shared-world population.

    IPC 1.5 shape: ``{id, name, state, debug_telemetry, recent_engrams,
    learning_plane, lineage?}`` where ``state`` is the existing ``MochlingStateView``.
    The top-level WorldState fields remain the PRIMARY actor's compatibility
    views; this list is ordered (mochi-1 first) and never a frontend selection.
    """

    id: str
    name: str
    state: MochlingStateView
    debug_telemetry: Optional[DebugTelemetryView] = None
    recent_engrams: List[Dict[str, Any]] = field(default_factory=list)
    learning_plane: Optional[LearningPlaneView] = None
    lineage: Optional[Dict[str, Any]] = None
    # L1a pinned explanation event for this actor's latest notable tick
    # (living-lab-explain/1.1). Absent on quiet frames.
    explanation: Optional[Dict[str, Any]] = None
    # Playable Control Lab view for this actor (steering availability, body
    # override state, last preview / execution diff). Absent on legacy frames.
    control_lab: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.explanation is None:
            d.pop("explanation", None)
        if self.control_lab is None:
            d.pop("control_lab", None)
        # `asdict` recurses past the nested view's own to_dict, so the
        # presentation-only taste field must be omitted here as well to keep
        # legacy frames byte-identical while it is unused.
        if self.state.taste_outcome is None:
            d["state"].pop("taste_outcome", None)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MochlingEnvelope:
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            state=MochlingStateView(**data["state"]),
            debug_telemetry=DebugTelemetryView(**data["debug_telemetry"]) if data.get("debug_telemetry") else None,
            recent_engrams=list(data.get("recent_engrams", [])),
            learning_plane=LearningPlaneView(**data["learning_plane"]) if data.get("learning_plane") else None,
            lineage=data.get("lineage"),
            explanation=data.get("explanation"),
            control_lab=data.get("control_lab"),
        )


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
    last_applied_player_seq: int = 0
    type: str = "world_state"
    debug_telemetry: Optional[DebugTelemetryView] = None
    recent_engrams: List[Dict[str, Any]] = field(default_factory=list)
    protocol_version: str = PROTOCOL_VERSION
    habitat_profile: str = "flat_debug"
    topology: Optional[Dict[str, Any]] = None
    checkpoint_identity: Optional[Dict[str, Any]] = None
    timeline_epoch: int = 1
    # Experiment identity: which world instance produced this frame. Rotated
    # on world reset/load so clients can tell timelines apart.
    world_id: str = ""
    presentation_sync: bool = False
    day_cycle: Optional[DayCycleView] = None
    learning_plane: Optional[LearningPlaneView] = None
    # Population transport 1.5: ordered per-actor envelopes. Empty for the
    # single-creature 1.4 session; the primary actor is always envelopes[0].
    mochlings: List[MochlingEnvelope] = field(default_factory=list)
    ecology: Optional[Dict[str, Any]] = None
    family: Optional[Dict[str, Any]] = None
    care: Optional[Dict[str, Any]] = None
    # Persistent-garden summary: observation mode, whether the organism can perceive
    # ripeness, and per-plant portions. Absent in the legacy world.
    garden: Optional[Dict[str, Any]] = None
    inspected_actor: Optional[Dict[str, str]] = None
    # L1a pinned explanation event (living-lab-explain/1.1) for the primary
    # actor's latest notable tick. Absent on quiet frames and in legacy saves.
    explanation: Optional[Dict[str, Any]] = None
    # Playable Control Lab view (primary actor). Omitted when None so legacy
    # frames keep their exact shape.
    control_lab: Optional[Dict[str, Any]] = None
    # Experiment snapshot summary (capture_experiment_snapshot), world-level.
    # Omitted when None so legacy frames keep their exact shape.
    experiment_snapshot: Optional[Dict[str, Any]] = None
    # Causal Construction Sandbox view (world-side devices, wiring and the
    # player-visible stock/cooldown/signal state). Omitted when None so
    # legacy frames keep their exact shape; never a neural input.
    devices: Optional[Dict[str, Any]] = None
    # Gentle deterministic weather snapshot (kind/intensity/remaining_s).
    # World-level presentation state only -- never a neural input. Omitted
    # when None so legacy frames keep their exact shape.
    weather: Optional[Dict[str, Any]] = None
    # Bramblebounce arch state (world-side presentation marker only).
    # Omitted when no bramblebounce component exists, keeping legacy frames
    # unchanged; never a neural input.
    bramblebounce: Optional[Dict[str, Any]] = None
    # Optional world-side Moon Pavilion Daughter NPC state (never a neural input).
    daughter: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # `dataclasses.asdict` recurses into nested dataclasses, so per-view omissions
        # (e.g. EntityView.plant) must be applied explicitly to keep legacy frames
        # byte-identical and the wire format honest.
        if d.get("entities"):
            d["entities"] = [entity.to_dict() for entity in self.entities]
        if self.mochling.taste_outcome is None:
            d.get("mochling", {}).pop("taste_outcome", None)
        for envelope in d.get("mochlings", []) or []:
            if envelope.get("state", {}).get("taste_outcome", None) is None:
                envelope["state"].pop("taste_outcome", None)
        if self.inspected_actor is None:
            d.pop("inspected_actor", None)
        if self.explanation is None:
            d.pop("explanation", None)
        # Legacy 1.4 single-creature frames must not carry a `mochlings` key:
        # an explicit (possibly empty) list means "population selection may
        # change"; an absent key means "legacy frame, render the primary creature".
        if self.protocol_version != POPULATION_PROTOCOL_VERSION:
            d.pop("mochlings", None)
        if self.ecology is None:
            d.pop("ecology", None)
        if self.family is None:
            d.pop("family", None)
        if self.care is None:
            d.pop("care", None)
        if self.garden is None:
            d.pop("garden", None)
        if self.control_lab is None:
            d.pop("control_lab", None)
        if self.experiment_snapshot is None:
            d.pop("experiment_snapshot", None)
        if self.devices is None:
            d.pop("devices", None)
        if self.weather is None:
            d.pop("weather", None)
        if self.bramblebounce is None:
            d.pop("bramblebounce", None)
        if self.daughter is None:
            d.pop("daughter", None)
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
            last_applied_player_seq=int(data.get("last_applied_player_seq", 0)),
            type=str(data.get("type", "world_state")),
            debug_telemetry=DebugTelemetryView(**data["debug_telemetry"]) if data.get("debug_telemetry") else None,
            recent_engrams=data.get("recent_engrams", []),
            protocol_version=str(data.get("protocol_version", PROTOCOL_VERSION)),
            habitat_profile=str(data.get("habitat_profile", "flat_debug")),
            topology=data.get("topology"),
            checkpoint_identity=data.get("checkpoint_identity"),
            timeline_epoch=int(data.get("timeline_epoch", 1)),
            world_id=str(data.get("world_id", "")),
            presentation_sync=bool(data.get("presentation_sync", False)),
            day_cycle=DayCycleView(**data["day_cycle"]) if data.get("day_cycle") else None,
            learning_plane=LearningPlaneView(**data["learning_plane"]) if data.get("learning_plane") else None,
            mochlings=[MochlingEnvelope.from_dict(m) for m in data.get("mochlings", [])],
            ecology=data.get("ecology"),
            family=data.get("family"),
            care=data.get("care"),
            inspected_actor=data.get("inspected_actor"),
            explanation=data.get("explanation"),
            control_lab=data.get("control_lab"),
            experiment_snapshot=data.get("experiment_snapshot"),
            devices=data.get("devices"),
            weather=data.get("weather"),
            bramblebounce=data.get("bramblebounce"),
            daughter=data.get("daughter"),
        )


@dataclass
class PlayerAck:
    """Acknowledgement of an applied player interaction command."""

    last_applied_player_seq: int
    type: str = "player_ack"
    status: str = "ok"
    command: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


# --- Player Commands ---

@dataclass
class PointAtCommand:
    entity_id: Optional[str] = None
    player_seq: int = 0
    command: str = "point_at"


@dataclass
class TouchMochlingCommand:
    is_touching: bool = False
    player_seq: int = 0
    command: str = "touch_mochling"
    # Population transport: optional actor target. None means the primary
    # actor; an explicit unknown ID must be rejected by the session.
    mochling_id: Optional[str] = None


@dataclass
class MoveObjectCommand:
    entity_id: str
    x: float
    y: float
    player_seq: int = 0
    command: str = "move_object"


@dataclass
class MovePointerCommand:
    x: float
    y: float
    player_seq: int = 0
    command: str = "move_pointer"


@dataclass
class MoveHandCommand:
    x: float
    y: float
    player_seq: int = 0
    command: str = "move_hand"


@dataclass
class BeginGrabCommand:
    entity_id: str
    player_seq: int = 0
    command: str = "begin_grab"
    x: Optional[float] = None
    y: Optional[float] = None


@dataclass
class MoveGrabbedCommand:
    entity_id: str
    x: float
    y: float
    player_seq: int = 0
    command: str = "move_grabbed"


@dataclass
class EndGrabCommand:
    entity_id: str
    x: float
    y: float
    player_seq: int = 0
    command: str = "end_grab"
    # Optional horizontal flick-toss velocity (m/s) for a released ball toy.
    vx: float = 0.0


@dataclass
class SpawnObjectCommand:
    kind: str  # "food", "obstacle", "toy"
    shape: str  # "circle", "square", "triangle", "star"
    color: str  # "red", "blue", "green", "yellow"
    x: float
    y: float
    player_seq: int = 0
    command: str = "spawn_object"


@dataclass
class SayCommand:
    text: str
    player_seq: int = 0
    command: str = "say"
    # Population transport: optional actor target for the utterance. None
    # means the primary actor; sessions reject explicit unknown IDs.
    mochling_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PauseCommand:
    player_seq: int = 0
    command: str = "pause"


@dataclass
class ResumeCommand:
    player_seq: int = 0
    command: str = "resume"


@dataclass
class StepCommand:
    player_seq: int = 0
    command: str = "step"
    # Optional actor target for the attributed step ACK (population sessions);
    # None means the primary actor.
    mochling_id: Optional[str] = None


@dataclass
class SetSpeedCommand:
    speed: float = 1.0
    player_seq: int = 0
    command: str = "set_speed"


@dataclass
class SaveWorldCommand:
    filepath: Optional[str] = None
    player_seq: int = 0
    command: str = "save_world"


@dataclass
class LoadWorldCommand:
    filepath: Optional[str] = None
    player_seq: int = 0
    command: str = "load_world"


@dataclass
class ListSavesCommand:
    player_seq: int = 0
    command: str = "list_saves"


@dataclass
class ResetWorldCommand:
    seed: Optional[int] = None
    player_seq: int = 0
    command: str = "reset_world"


@dataclass(frozen=True)
class SetMaxCreaturesCommand:
    """World-level live population cap adjustment (2..12)."""

    max_creatures: int
    player_seq: int = 0
    command: str = field(default="set_max_creatures", init=False)

    def __post_init__(self) -> None:
        if isinstance(self.max_creatures, bool) or not isinstance(self.max_creatures, int):
            raise ValueError("max_creatures must be an integer")
        if not (2 <= self.max_creatures <= 12):
            raise ValueError("max_creatures must be between 2 and 12")


@dataclass(frozen=True)
class PairMochlingsCommand:
    """World-level pairing request; child traits are owned by the simulation."""

    parent_a: str
    parent_b: str
    player_seq: int = 0
    command: str = field(default="pair_mochlings", init=False)

    def __post_init__(self) -> None:
        for parent in (self.parent_a, self.parent_b):
            if not isinstance(parent, str) or not parent or parent.strip() != parent:
                raise ValueError("Parent IDs must be nonempty strings without surrounding spaces")
        if self.parent_a == self.parent_b:
            raise ValueError("Pairing requires two distinct parents")
        if isinstance(self.player_seq, bool) or not isinstance(self.player_seq, int) or self.player_seq < 0:
            raise ValueError("player_seq must be a nonnegative integer")


@dataclass(frozen=True)
class ArchiveMochlingCommand:
    mochling_id: str
    player_seq: int = 0
    command: str = "archive_mochling"

    def __post_init__(self):
        if not isinstance(self.mochling_id, str) or not self.mochling_id or self.mochling_id.strip() != self.mochling_id:
            raise ValueError("Collection actions require an actor ID")
        if self.command not in ('archive_mochling', 'restore_mochling'):
            raise ValueError("Unknown collection action")
        if isinstance(self.player_seq, bool) or not isinstance(self.player_seq, int) or self.player_seq < 0:
            raise ValueError("player_seq must be a nonnegative integer")


@dataclass(frozen=True)
class RenameMochlingCommand:
    name: str
    mochling_id: str
    player_seq: int = 0
    command: str = field(default="rename_mochling", init=False)

    def __post_init__(self):
        from mochi.terrarium.names import validate_name
        validate_name(self.name)
        if not isinstance(self.mochling_id, str) or not self.mochling_id or self.mochling_id.strip() != self.mochling_id:
            raise ValueError("Renaming requires an actor ID")
        if isinstance(self.player_seq, bool) or not isinstance(self.player_seq, int) or self.player_seq < 0:
            raise ValueError("player_seq must be a nonnegative integer")


@dataclass(frozen=True)
class HandFeedCommand:
    entity_id: str
    mochling_id: Optional[str] = None
    player_seq: int = 0
    command: str = field(default="hand_feed", init=False)

    def __post_init__(self):
        for value in (self.entity_id,) + (() if self.mochling_id is None else (self.mochling_id,)):
            if not isinstance(value, str) or not value or value.strip() != value:
                raise ValueError('Feeding requires nonempty entity and actor IDs')
        if isinstance(self.player_seq, bool) or not isinstance(self.player_seq, int) or self.player_seq < 0:
            raise ValueError('player_seq must be a nonnegative integer')


@dataclass(frozen=True)
class SetMemoryEnabledCommand:
    """Live H2 ablation toggle: enable/disable an actor's neural memory retrieval.

    ``mochling_id`` None means the primary actor in single-creature sessions and
    every actor in population sessions (a global ablation); an explicit ID
    targets one actor. The change is live: the very next decision runs with the
    new flag, and the actor's state view mirrors it as ``memory_enabled``.
    """

    enabled: bool
    mochling_id: Optional[str] = None
    player_seq: int = 0
    command: str = field(default="set_memory_enabled", init=False)

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("set_memory_enabled requires a boolean 'enabled'")
        if self.mochling_id is not None and (not isinstance(self.mochling_id, str)
                                             or not self.mochling_id
                                             or self.mochling_id.strip() != self.mochling_id):
            raise ValueError("set_memory_enabled requires a nonempty actor ID when provided")
        if isinstance(self.player_seq, bool) or not isinstance(self.player_seq, int) or self.player_seq < 0:
            raise ValueError("player_seq must be a nonnegative integer")


@dataclass(frozen=True)
class GuideToNestCommand:
    """Explicit caretaker assistance guiding Mochling(s) toward the nest.

    Unlike autonomous mating intent, this is an explicit player-requested
    caretaker movement intervention; physiology gates still bind and no fake
    mating motivation or memory is written.
    """

    mochling_id: Optional[str] = None
    player_seq: int = 0
    command: str = field(default="guide_to_nest", init=False)

    def __post_init__(self):
        if self.mochling_id is not None and (
            not isinstance(self.mochling_id, str)
            or not self.mochling_id
            or self.mochling_id.strip() != self.mochling_id
        ):
            raise ValueError("guide_to_nest requires a nonempty actor ID when provided")
        if isinstance(self.player_seq, bool) or not isinstance(self.player_seq, int) or self.player_seq < 0:
            raise ValueError("player_seq must be a nonnegative integer")


@dataclass(frozen=True)
class SetGardenModeCommand:
    """Live g1/g2 epistemic toggle for the persistent garden.

    ``mode`` is the normalized observation mode (``g1_visible`` or
    ``g2_hidden``); the parser accepts the CLI short names ``g1``/``g2``.
    Only meaningful when the habitat has a garden enabled.
    """

    mode: str
    player_seq: int = 0
    command: str = field(default="set_garden_mode", init=False)

    def __post_init__(self):
        if self.mode not in ("g1_visible", "g2_hidden"):
            raise ValueError("set_garden_mode requires mode 'g1_visible' or 'g2_hidden'")
        if isinstance(self.player_seq, bool) or not isinstance(self.player_seq, int) or self.player_seq < 0:
            raise ValueError("player_seq must be a nonnegative integer")


def _validate_control_lab_drive(name: str, value: Any) -> float:
    """Validate one body-drive override: a finite float in [0.0, 1.0], never a bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number in [0.0, 1.0], got {value!r}")
    v = float(value)
    if not math.isfinite(v) or not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}")
    return v


def _validate_actor_id(value: Any, cmd: str) -> None:
    if value is not None and (not isinstance(value, str) or not value or value.strip() != value):
        raise ValueError(f"{cmd} requires a nonempty actor ID when mochling_id is provided")


def _validate_player_seq(player_seq: Any) -> None:
    if isinstance(player_seq, bool) or not isinstance(player_seq, int) or player_seq < 0:
        raise ValueError("player_seq must be a nonnegative integer")


@dataclass(frozen=True)
class SetBodyStateCommand:
    """Physiology experiment override for one actor's BodyState.

    Optional drives (hunger/energy/fatigue/curiosity) must each be a finite
    float in [0.0, 1.0] (bools rejected); at least one must be provided. The
    override never writes an episodic engram for the artificial state.
    """

    mochling_id: Optional[str] = None
    hunger: Optional[float] = None
    energy: Optional[float] = None
    fatigue: Optional[float] = None
    curiosity: Optional[float] = None
    player_seq: int = 0
    command: str = field(default="set_body_state", init=False)

    def __post_init__(self):
        _validate_actor_id(self.mochling_id, "set_body_state")
        provided = {
            name: value
            for name, value in (("hunger", self.hunger), ("energy", self.energy),
                                ("fatigue", self.fatigue), ("curiosity", self.curiosity))
            if value is not None
        }
        if not provided:
            raise ValueError("set_body_state requires at least one of hunger/energy/fatigue/curiosity")
        for name, value in provided.items():
            object.__setattr__(self, name, _validate_control_lab_drive(name, value))
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class RestoreBodyBaselineCommand:
    """Restore the auto-captured body baseline of one actor."""

    mochling_id: Optional[str] = None
    player_seq: int = 0
    command: str = field(default="restore_body_baseline", init=False)

    def __post_init__(self):
        _validate_actor_id(self.mochling_id, "restore_body_baseline")
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class SetSteeringCommand:
    """Select/enable a validated Control Lab steering direction for one actor.

    `direction_id` must come from the frozen Control Lab catalog (never a
    path); `alpha` is bounded by MAX_ABS_ALPHA; `mode` is 'continuous' or
    'one_shot' (auto-cleared after exactly one cognitive step).
    """

    mochling_id: Optional[str] = None
    direction_id: str = "satiety_action_query"
    enabled: bool = False
    alpha: float = 0.0
    mode: str = "continuous"
    preview: bool = True
    player_seq: int = 0
    command: str = field(default="set_steering", init=False)

    def __post_init__(self):
        from mochi.brain.steering import MAX_ABS_ALPHA
        _validate_actor_id(self.mochling_id, "set_steering")
        if not isinstance(self.direction_id, str) or not self.direction_id:
            raise ValueError("set_steering requires a nonempty string direction_id")
        if not isinstance(self.enabled, bool):
            raise ValueError("set_steering requires a boolean 'enabled'")
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)) \
                or not math.isfinite(self.alpha) or abs(float(self.alpha)) > MAX_ABS_ALPHA:
            raise ValueError(f"set_steering alpha must be a finite number with |alpha| <= {MAX_ABS_ALPHA}")
        object.__setattr__(self, "alpha", float(self.alpha))
        if self.mode not in ("continuous", "one_shot"):
            raise ValueError("set_steering mode must be 'continuous' or 'one_shot'")
        if not isinstance(self.preview, bool):
            raise ValueError("set_steering 'preview' must be a boolean")
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class PreviewControlLabCommand:
    """Non-mutating counterfactual preview; optional fields override the actor's current selection."""

    mochling_id: Optional[str] = None
    direction_id: Optional[str] = None
    alpha: Optional[float] = None
    enabled: Optional[bool] = None
    player_seq: int = 0
    command: str = field(default="preview_control_lab", init=False)

    def __post_init__(self):
        from mochi.brain.steering import MAX_ABS_ALPHA
        _validate_actor_id(self.mochling_id, "preview_control_lab")
        if self.direction_id is not None and (not isinstance(self.direction_id, str) or not self.direction_id):
            raise ValueError("preview_control_lab direction_id must be a nonempty string when provided")
        if self.enabled is not None and not isinstance(self.enabled, bool):
            raise ValueError("preview_control_lab 'enabled' must be a boolean when provided")
        if self.alpha is not None:
            if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)) \
                    or not math.isfinite(self.alpha) or abs(float(self.alpha)) > MAX_ABS_ALPHA:
                raise ValueError(f"preview_control_lab alpha must be finite with |alpha| <= {MAX_ABS_ALPHA}")
            object.__setattr__(self, "alpha", float(self.alpha))
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class CaptureExperimentSnapshotCommand:
    """Capture an in-memory experiment snapshot of the whole world."""

    player_seq: int = 0
    command: str = field(default="capture_experiment_snapshot", init=False)

    def __post_init__(self):
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class RestoreExperimentSnapshotCommand:
    """Restore the most recently captured in-memory experiment snapshot."""

    player_seq: int = 0
    command: str = field(default="restore_experiment_snapshot", init=False)

    def __post_init__(self):
        _validate_player_seq(self.player_seq)


# --- Causal Construction Sandbox commands (world-side devices) ---

def _validate_device_xy(cmd: str, x: Any, y: Any) -> None:
    for name, value in (("x", x), ("y", y)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{cmd} requires numeric '{name}', got {value!r}")
        if not math.isfinite(float(value)):
            raise ValueError(f"{cmd} requires finite '{name}', got {value!r}")


def _validate_device_id(value: Any, cmd: str) -> None:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{cmd} requires a nonempty device ID without surrounding spaces")


@dataclass(frozen=True)
class PlaceDeviceCommand:
    """Place one causal sandbox device (pressure_plate | berry_dispenser)."""

    kind: str
    x: float
    y: float
    player_seq: int = 0
    command: str = field(default="place_device", init=False)

    def __post_init__(self):
        from mochi.terrarium.devices import DEVICE_KINDS
        if self.kind not in DEVICE_KINDS:
            raise ValueError(f"place_device kind must be one of {list(DEVICE_KINDS)}")
        _validate_device_xy("place_device", self.x, self.y)
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class MoveDeviceCommand:
    """Move one placed device to a new position."""

    device_id: str
    x: float
    y: float
    player_seq: int = 0
    command: str = field(default="move_device", init=False)

    def __post_init__(self):
        _validate_device_id(self.device_id, "move_device")
        _validate_device_xy("move_device", self.x, self.y)
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class RemoveDeviceCommand:
    """Remove one device and its attached wiring (cascade)."""

    device_id: str
    player_seq: int = 0
    command: str = field(default="remove_device", init=False)

    def __post_init__(self):
        _validate_device_id(self.device_id, "remove_device")
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class ConnectDevicesCommand:
    """Wire one pressure plate's signal to one berry dispenser."""

    source_id: str
    target_id: str
    player_seq: int = 0
    command: str = field(default="connect_devices", init=False)

    def __post_init__(self):
        _validate_device_id(self.source_id, "connect_devices")
        _validate_device_id(self.target_id, "connect_devices")
        if self.source_id == self.target_id:
            raise ValueError("connect_devices cannot wire a device to itself")
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class DisconnectDevicesCommand:
    """Remove one wiring link, addressed by link id or by both endpoints."""

    link_id: Optional[str] = None
    source_id: Optional[str] = None
    target_id: Optional[str] = None
    player_seq: int = 0
    command: str = field(default="disconnect_devices", init=False)

    def __post_init__(self):
        if self.link_id is not None:
            _validate_device_id(self.link_id, "disconnect_devices")
            if self.source_id is not None or self.target_id is not None:
                raise ValueError("disconnect_devices accepts a link_id OR endpoints, not both")
        else:
            _validate_device_id(self.source_id, "disconnect_devices")
            _validate_device_id(self.target_id, "disconnect_devices")
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class TestDeviceCommand:
    """Caretaker manual test of one device signal (honestly attributed)."""

    device_id: str
    player_seq: int = 0
    command: str = field(default="test_device", init=False)

    def __post_init__(self):
        _validate_device_id(self.device_id, "test_device")
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class LoadDevicePresetCommand:
    """Load one ready-to-edit example contraption."""

    preset: str = "starter_contraption"
    player_seq: int = 0
    command: str = field(default="load_device_preset", init=False)

    def __post_init__(self):
        from mochi.terrarium.devices import DEVICE_PRESETS
        if self.preset not in DEVICE_PRESETS:
            raise ValueError(f"load_device_preset must be one of {list(DEVICE_PRESETS)}")
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class ClearDevicesCommand:
    """Remove every device and wiring link."""

    player_seq: int = 0
    command: str = field(default="clear_devices", init=False)

    def __post_init__(self):
        _validate_player_seq(self.player_seq)


@dataclass(frozen=True)
class PlaceBrambleCommand:
    """Place/move the Bramblebounce arch at world x (None disables it)."""

    x: Optional[float] = None
    player_seq: int = 0
    command: str = field(default="place_bramble", init=False)

    def __post_init__(self):
        if self.x is not None:
            if isinstance(self.x, bool) or not isinstance(self.x, (int, float)):
                raise ValueError(f"place_bramble requires numeric 'x' or null, got {self.x!r}")
            value = float(self.x)
            if not math.isfinite(value):
                raise ValueError(f"place_bramble requires finite 'x', got {self.x!r}")
            object.__setattr__(self, "x", value)
        _validate_player_seq(self.player_seq)


@dataclass
class DaughterReciteCommand:
    """Ask the optional Moon Pavilion Daughter (花兒) NPC to sample a poem."""

    prompt: Optional[str] = None
    player_seq: int = 0
    command: str = field(default="daughter_recite", init=False)

    def __post_init__(self):
        if self.prompt is not None:
            s = str(self.prompt).strip()[:48]
            object.__setattr__(self, "prompt", s or None)
        _validate_player_seq(self.player_seq)


@dataclass
class DaughterInstallCommand:
    """Opt-in user-triggered download of Daughter's weights into local data dir."""

    player_seq: int = 0
    command: str = field(default="daughter_install", init=False)

    def __post_init__(self):
        _validate_player_seq(self.player_seq)


PlayerCommand = Union[
    ArchiveMochlingCommand,
    RenameMochlingCommand,
    HandFeedCommand,
    SetMemoryEnabledCommand,
    SetGardenModeCommand,
    SetBodyStateCommand,
    RestoreBodyBaselineCommand,
    SetSteeringCommand,
    PreviewControlLabCommand,
    CaptureExperimentSnapshotCommand,
    RestoreExperimentSnapshotCommand,
    PlaceDeviceCommand,
    MoveDeviceCommand,
    RemoveDeviceCommand,
    ConnectDevicesCommand,
    DisconnectDevicesCommand,
    TestDeviceCommand,
    LoadDevicePresetCommand,
    ClearDevicesCommand,
    PlaceBrambleCommand,
    DaughterReciteCommand,
    DaughterInstallCommand,
    PairMochlingsCommand,
    GuideToNestCommand,
    PointAtCommand,
    TouchMochlingCommand,
    MoveObjectCommand,
    MovePointerCommand,
    MoveHandCommand,
    BeginGrabCommand,
    MoveGrabbedCommand,
    EndGrabCommand,
    SpawnObjectCommand,
    SayCommand,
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
    seq = int(data.get("player_seq", 0))

    # Population transport: mochling_id is only meaningful for the actor-
    # targeted commands. Wrong types or unsupported usage are rejected here,
    # before any session-side mutation can occur.
    raw_mochling_id = data.get("mochling_id")
    if raw_mochling_id is not None and not isinstance(raw_mochling_id, str):
        raise ValueError("mochling_id must be a string when provided")
    if raw_mochling_id is not None and cmd not in (
        "say", "touch_mochling", "touch", "release_touch", "hand_feed", "rename_mochling", "archive_mochling", "restore_mochling",
        "set_memory_enabled", "guide_to_nest", "step",
        "set_body_state", "restore_body_baseline", "set_steering", "preview_control_lab",
    ):
        raise ValueError(f"Command '{cmd}' does not support mochling_id")

    if cmd in ('archive_mochling', 'restore_mochling'):
        if set(data) - {'command', 'mochling_id', 'player_seq'}:
            raise ValueError('Collection actions accept only actor ID and player_seq')
        return ArchiveMochlingCommand(raw_mochling_id, data.get('player_seq', 0), cmd)
    elif cmd == 'rename_mochling':
        if set(data) - {'command', 'name', 'mochling_id', 'player_seq'}:
            raise ValueError('Renaming accepts only name, actor ID and player_seq')
        return RenameMochlingCommand(data.get('name'), raw_mochling_id, data.get('player_seq', 0))
    elif cmd == 'hand_feed':
        if set(data) - {'command', 'entity_id', 'mochling_id', 'player_seq'}:
            raise ValueError('Feeding accepts only food/actor IDs and player_seq')
        return HandFeedCommand(data.get('entity_id'), raw_mochling_id, data.get('player_seq', 0))
    elif cmd == 'set_memory_enabled':
        # Actor targeting accepts both spellings: `mochling_id` (protocol
        # convention) and `actor_id` (experiment-command spelling). Giving two
        # different IDs is ambiguous and rejected.
        if set(data) - {'command', 'enabled', 'mochling_id', 'actor_id', 'player_seq'}:
            raise ValueError('set_memory_enabled accepts only enabled, an actor ID and player_seq')
        actor_id = raw_mochling_id if raw_mochling_id is not None else data.get('actor_id')
        if (raw_mochling_id is not None and data.get('actor_id') is not None
                and raw_mochling_id != data.get('actor_id')):
            raise ValueError('set_memory_enabled received conflicting mochling_id and actor_id')
        if not isinstance(data.get('enabled'), bool):
            raise ValueError("set_memory_enabled requires a boolean 'enabled'")
        return SetMemoryEnabledCommand(enabled=data['enabled'], mochling_id=actor_id,
                                       player_seq=data.get('player_seq', 0))
    elif cmd == 'set_garden_mode':
        if set(data) - {'command', 'mode', 'player_seq'}:
            raise ValueError('set_garden_mode accepts only mode and player_seq')
        raw_mode = data.get('mode')
        if not isinstance(raw_mode, str):
            raise ValueError("set_garden_mode requires a string 'mode'")
        mode = GARDEN_MODE_TO_OBSERVATION.get(raw_mode, raw_mode)
        if mode not in ('g1_visible', 'g2_hidden'):
            raise ValueError("set_garden_mode requires mode 'g1_visible' or 'g2_hidden'")
        return SetGardenModeCommand(mode=mode, player_seq=data.get('player_seq', 0))
    elif cmd == "set_max_creatures":
        allowed = {"command", "max_creatures", "player_seq"}
        if set(data) - allowed:
            raise ValueError("set_max_creatures accepts only max_creatures and player_seq")
        return SetMaxCreaturesCommand(
            max_creatures=data.get("max_creatures"),
            player_seq=data.get("player_seq", 0),
        )
    elif cmd == "pair_mochlings":
        allowed = {"command", "parent_a", "parent_b", "player_seq"}
        if set(data) - allowed:
            raise ValueError("Pairing accepts only parent IDs and player_seq")
        return PairMochlingsCommand(parent_a=data.get("parent_a"), parent_b=data.get("parent_b"),
                                    player_seq=data.get("player_seq", 0))
    elif cmd == "guide_to_nest":
        allowed = {"command", "mochling_id", "player_seq"}
        if set(data) - allowed:
            raise ValueError("guide_to_nest accepts only mochling_id and player_seq")
        return GuideToNestCommand(mochling_id=raw_mochling_id, player_seq=data.get("player_seq", 0))
    elif cmd == "set_body_state":
        allowed = {"command", "mochling_id", "hunger", "energy", "fatigue", "curiosity", "player_seq"}
        if set(data) - allowed:
            raise ValueError("set_body_state accepts only mochling_id, drive values and player_seq")
        return SetBodyStateCommand(
            mochling_id=raw_mochling_id,
            hunger=data.get("hunger"), energy=data.get("energy"),
            fatigue=data.get("fatigue"), curiosity=data.get("curiosity"),
            player_seq=data.get("player_seq", 0),
        )
    elif cmd == "restore_body_baseline":
        allowed = {"command", "mochling_id", "player_seq"}
        if set(data) - allowed:
            raise ValueError("restore_body_baseline accepts only mochling_id and player_seq")
        return RestoreBodyBaselineCommand(mochling_id=raw_mochling_id, player_seq=data.get("player_seq", 0))
    elif cmd == "set_steering":
        allowed = {"command", "mochling_id", "direction_id", "enabled", "alpha", "mode", "preview", "player_seq"}
        if set(data) - allowed:
            raise ValueError("set_steering accepts only mochling_id, direction_id, enabled, alpha, mode, preview and player_seq")
        return SetSteeringCommand(
            mochling_id=raw_mochling_id,
            direction_id=data.get("direction_id", "satiety_action_query"),
            enabled=data.get("enabled", False),
            alpha=data.get("alpha", 0.0),
            mode=data.get("mode", "continuous"),
            preview=data.get("preview", True),
            player_seq=data.get("player_seq", 0),
        )
    elif cmd == "preview_control_lab":
        allowed = {"command", "mochling_id", "direction_id", "alpha", "enabled", "player_seq"}
        if set(data) - allowed:
            raise ValueError("preview_control_lab accepts only mochling_id, direction_id, alpha, enabled and player_seq")
        return PreviewControlLabCommand(
            mochling_id=raw_mochling_id,
            direction_id=data.get("direction_id"),
            alpha=data.get("alpha"),
            enabled=data.get("enabled"),
            player_seq=data.get("player_seq", 0),
        )
    elif cmd == "capture_experiment_snapshot":
        allowed = {"command", "player_seq"}
        if set(data) - allowed:
            raise ValueError("capture_experiment_snapshot accepts only player_seq")
        return CaptureExperimentSnapshotCommand(player_seq=data.get("player_seq", 0))
    elif cmd == "restore_experiment_snapshot":
        allowed = {"command", "player_seq"}
        if set(data) - allowed:
            raise ValueError("restore_experiment_snapshot accepts only player_seq")
        return RestoreExperimentSnapshotCommand(player_seq=data.get("player_seq", 0))
    elif cmd == "place_device":
        allowed = {"command", "kind", "x", "y", "player_seq"}
        if set(data) - allowed:
            raise ValueError("place_device accepts only kind, x, y and player_seq")
        for key in ("kind", "x", "y"):
            if key not in data:
                raise ValueError(f"place_device requires '{key}'")
        return PlaceDeviceCommand(kind=data["kind"], x=data["x"], y=data["y"],
                                  player_seq=data.get("player_seq", 0))
    elif cmd == "move_device":
        allowed = {"command", "device_id", "x", "y", "player_seq"}
        if set(data) - allowed:
            raise ValueError("move_device accepts only device_id, x, y and player_seq")
        for key in ("device_id", "x", "y"):
            if key not in data:
                raise ValueError(f"move_device requires '{key}'")
        return MoveDeviceCommand(device_id=data["device_id"], x=data["x"], y=data["y"],
                                 player_seq=data.get("player_seq", 0))
    elif cmd == "remove_device":
        allowed = {"command", "device_id", "player_seq"}
        if set(data) - allowed:
            raise ValueError("remove_device accepts only device_id and player_seq")
        if "device_id" not in data:
            raise ValueError("remove_device requires 'device_id'")
        return RemoveDeviceCommand(device_id=data["device_id"],
                                   player_seq=data.get("player_seq", 0))
    elif cmd == "connect_devices":
        allowed = {"command", "source_id", "target_id", "player_seq"}
        if set(data) - allowed:
            raise ValueError("connect_devices accepts only source_id, target_id and player_seq")
        for key in ("source_id", "target_id"):
            if key not in data:
                raise ValueError(f"connect_devices requires '{key}'")
        return ConnectDevicesCommand(source_id=data["source_id"],
                                     target_id=data["target_id"],
                                     player_seq=data.get("player_seq", 0))
    elif cmd == "disconnect_devices":
        allowed = {"command", "link_id", "source_id", "target_id", "player_seq"}
        if set(data) - allowed:
            raise ValueError("disconnect_devices accepts only link_id or endpoint ids, and player_seq")
        provided = [key for key in ("link_id", "source_id", "target_id") if key in data]
        if "link_id" not in provided and not {"source_id", "target_id"} <= set(data):
            raise ValueError("disconnect_devices requires link_id or both source_id and target_id")
        return DisconnectDevicesCommand(link_id=data.get("link_id"),
                                        source_id=data.get("source_id"),
                                        target_id=data.get("target_id"),
                                        player_seq=data.get("player_seq", 0))
    elif cmd == "test_device":
        allowed = {"command", "device_id", "player_seq"}
        if set(data) - allowed:
            raise ValueError("test_device accepts only device_id and player_seq")
        if "device_id" not in data:
            raise ValueError("test_device requires 'device_id'")
        return TestDeviceCommand(device_id=data["device_id"],
                                 player_seq=data.get("player_seq", 0))
    elif cmd == "load_device_preset":
        allowed = {"command", "preset", "player_seq"}
        if set(data) - allowed:
            raise ValueError("load_device_preset accepts only preset and player_seq")
        return LoadDevicePresetCommand(preset=data.get("preset", "starter_contraption"),
                                       player_seq=data.get("player_seq", 0))
    elif cmd == "clear_devices":
        allowed = {"command", "player_seq"}
        if set(data) - allowed:
            raise ValueError("clear_devices accepts only player_seq")
        return ClearDevicesCommand(player_seq=data.get("player_seq", 0))
    elif cmd == "place_bramble":
        allowed = {"command", "x", "player_seq"}
        if set(data) - allowed:
            raise ValueError("place_bramble accepts only x and player_seq")
        if "x" not in data:
            raise ValueError("place_bramble requires 'x'")
        return PlaceBrambleCommand(x=data["x"], player_seq=data.get("player_seq", 0))
    elif cmd == "daughter_recite":
        return DaughterReciteCommand(prompt=data.get("prompt"), player_seq=seq)
    elif cmd == "daughter_install":
        return DaughterInstallCommand(player_seq=seq)
    elif cmd == "say":
        raw_text = str(data.get("text", "")).strip()[:128]
        return SayCommand(text=raw_text, player_seq=seq, mochling_id=raw_mochling_id)
    elif cmd in ("point_at", "point"):
        return PointAtCommand(entity_id=data.get("entity_id"), player_seq=seq)
    elif cmd in ("touch_mochling", "touch"):
        is_t = data.get("is_touching", True) if cmd == "touch" else bool(data.get("is_touching", False))
        return TouchMochlingCommand(is_touching=bool(is_t), player_seq=seq, mochling_id=raw_mochling_id)
    elif cmd == "release_touch":
        return TouchMochlingCommand(is_touching=False, player_seq=seq, mochling_id=raw_mochling_id)
    elif cmd == "begin_grab":
        if "entity_id" not in data:
            raise ValueError("begin_grab requires 'entity_id'")
        x_val = float(data["x"]) if "x" in data and data["x"] is not None else None
        y_val = float(data["y"]) if "y" in data and data["y"] is not None else None
        return BeginGrabCommand(entity_id=str(data["entity_id"]), player_seq=seq, x=x_val, y=y_val)
    elif cmd == "move_grabbed":
        if "entity_id" not in data or "x" not in data or "y" not in data:
            raise ValueError("move_grabbed requires 'entity_id', 'x', and 'y'")
        return MoveGrabbedCommand(
            entity_id=str(data["entity_id"]),
            x=float(data["x"]),
            y=float(data["y"]),
            player_seq=seq,
        )
    elif cmd == "end_grab":
        if "entity_id" not in data or "x" not in data or "y" not in data:
            raise ValueError("end_grab requires 'entity_id', 'x', and 'y'")
        vx_raw = data.get("vx")
        if vx_raw is None:
            vx = 0.0
        else:
            vx = float(vx_raw)
            if not math.isfinite(vx):
                raise ValueError("end_grab 'vx' must be a finite float")
        return EndGrabCommand(
            entity_id=str(data["entity_id"]),
            x=float(data["x"]),
            y=float(data["y"]),
            player_seq=seq,
            vx=vx,
        )
    elif cmd == "move_hand":
        if "x" not in data or "y" not in data:
            raise ValueError("move_hand requires 'x' and 'y'")
        return MoveHandCommand(x=float(data["x"]), y=float(data["y"]), player_seq=seq)
    elif cmd == "move_object":
        if "entity_id" not in data or "x" not in data or "y" not in data:
            raise ValueError("move_object requires 'entity_id', 'x', and 'y'")
        return MoveObjectCommand(
            entity_id=str(data["entity_id"]),
            x=float(data["x"]),
            y=float(data["y"]),
            player_seq=seq,
        )
    elif cmd == "move_pointer":
        if "x" not in data or "y" not in data:
            raise ValueError("move_pointer requires 'x' and 'y'")
        return MovePointerCommand(x=float(data["x"]), y=float(data["y"]), player_seq=seq)
    elif cmd in ("spawn_object", "spawn_entity"):
        for k in ["kind", "shape", "color", "x", "y"]:
            if k not in data:
                raise ValueError(f"{cmd} requires '{k}'")
        return SpawnObjectCommand(
            kind=str(data["kind"]),
            shape=str(data["shape"]),
            color=str(data["color"]),
            x=float(data["x"]),
            y=float(data["y"]),
            player_seq=seq,
        )
    elif cmd == "pause":
        return PauseCommand(player_seq=seq)
    elif cmd == "resume":
        return ResumeCommand(player_seq=seq)
    elif cmd == "step":
        return StepCommand(player_seq=seq, mochling_id=raw_mochling_id)
    elif cmd == "set_speed":
        return SetSpeedCommand(speed=float(data.get("speed", 1.0)), player_seq=seq)
    elif cmd == "save_world":
        return SaveWorldCommand(filepath=data.get("filepath"), player_seq=seq)
    elif cmd == "load_world":
        return LoadWorldCommand(filepath=data.get("filepath"), player_seq=seq)
    elif cmd == "list_saves":
        return ListSavesCommand(player_seq=seq)
    elif cmd == "reset_world":
        seed = int(data["seed"]) if data.get("seed") is not None else None
        return ResetWorldCommand(seed=seed, player_seq=seq)
    else:
        raise ValueError(f"Unknown command: '{cmd}'")
