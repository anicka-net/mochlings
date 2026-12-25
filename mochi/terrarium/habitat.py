"""Cozy terrarium habitat simulation environment for Project Mochi organisms."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from typing import Any, Dict, List, Optional, Set, Tuple

from mochi.actions.schema import Action, ActionOutcome, ActionStatus, ActionVerb
from mochi.actions.validator import ActionValidator, within_contact
from mochi.core.entities import (
    ColorType,
    Entity,
    EntityType,
    ShapeType,
    create_food,
    create_obstacle,
    create_toy,
)
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState, PhysiologyEngine
from mochi.perception.observation import CaretakerGesture, CaretakerPercept, Observation, PerceivedEntity
from mochi.perception.working_state import WorkingInteractionState, update_working_state
from mochi.sim.world import ToyWorld
from mochi.terrarium.bramblebounce import Bramblebounce
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.garden import (
    BERRY_BUSH,
    DEFAULT_OBSERVATION_MODE,
    GARDEN_OBSERVATION_MODES,
    GardenPlant,
    GardenSpecies,
    GardenState,
)
from mochi.terrarium.day_cycle import (
    DAY_LENGTH_SECONDS,
    SLEEP_CONSOLIDATION_TICKS,
    SLEEP_RECOVERY_NIGHT_BONUS,
    is_night,
)
from mochi.terrarium.topology import (
    HabitatTopology,
    create_default_layered_topology,
    create_multibiome_topology,
)


#: Gentle deterministic weather kinds (world state / presentation only; never
#: a neural `Observation` field).
WEATHER_KINDS = ("clear", "sunbeams", "light_rain", "warm_breeze")


def weather_rng_seed(seed: Optional[int]) -> int:
    """Derive the private weather RNG seed from the world seed.

    `seed is None` is treated as 0, matching the ambient stream convention, so
    the weather schedule stays a pure function of the integer seed.
    """
    return (seed if seed is not None else 0) * 1000003 + 911


class TerrariumHabitat(ToyWorld):
    """Interactive terrarium habitat supporting flat debug arena and layered side-view topology.

    Profiles:
      - 'flat_debug': 16x12 flat arena (legacy test/benchmark compatibility).
      - 'layered_habitat': 36x14 multi-level side-view habitat with 3 levels,
        7 distinct zones, walkable ledges, ramps, and surface navigation.
      - 'multi_biome': 60x14 spacious 4-biome habitat (greenhouse, meadow,
        forest, beach) with solid boundary margins and full navigation.
    """

    DEFAULT_WIDTH: float = 16.0
    DEFAULT_HEIGHT: float = 12.0
    DEFAULT_NEST_POS: Vec2D = Vec2D(2.5, 2.5)
    DEFAULT_NEST_RADIUS: float = 1.8

    LAYERED_WIDTH: float = 36.0
    LAYERED_HEIGHT: float = 14.0
    LAYERED_NEST_POS: Vec2D = Vec2D(3.5, 12.2)
    LAYERED_NEST_RADIUS: float = 2.0
    LAYERED_CREATURE_START: Vec2D = Vec2D(4.5, 12.2)

    PROFILE_FLAT_DEBUG: str = "flat_debug"
    PROFILE_LAYERED_HABITAT: str = "layered_habitat"
    PROFILE_MULTI_BIOME: str = "multi_biome"
    KNOWN_PROFILES: Tuple[str, ...] = (
        PROFILE_FLAT_DEBUG,
        PROFILE_LAYERED_HABITAT,
        PROFILE_MULTI_BIOME,
    )

    MULTI_BIOME_WIDTH: float = 60.0
    MULTI_BIOME_HEIGHT: float = 14.0
    MULTI_BIOME_NEST_POS: Vec2D = Vec2D(4.0, 12.2)
    MULTI_BIOME_NEST_RADIUS: float = 2.0
    MULTI_BIOME_CREATURE_START: Vec2D = Vec2D(5.0, 12.2)
    # Solid boundary margins for the multi-biome world: creatures and world
    # objects are clamped inside this walkable x-range so nothing ever clips
    # into the end walls (all surfaces already lie within [1.5, width - 2.0]).
    MULTI_BIOME_MIN_X: float = 1.2
    MULTI_BIOME_MAX_MARGIN_X: float = 1.5

    # Garden plants replace the ordinary berries that stood at these positions, in the
    # same spot and with the same radius, so the opt-in garden changes the *lifecycle*
    # of those two food sources and nothing else about the geometry. The baseline
    # population stays at eight entities, which keeps the perception slot count and the
    # replenishment population cap exactly as they are in the legacy world.
    GARDEN_REPLACED_ENTITIES: Dict[str, Tuple[str, ...]] = {
        PROFILE_LAYERED_HABITAT: ("red_berry", "red_berry_2"),
        PROFILE_FLAT_DEBUG: ("red_berry", "red_berry_2"),
        PROFILE_MULTI_BIOME: ("red_berry", "red_berry_2"),
    }
    GARDEN_POSITIONS: Dict[str, Dict[str, Tuple[float, float]]] = {
        PROFILE_LAYERED_HABITAT: {"bush_terrace": (20.0, 3.5), "bush_terrace_2": (28.0, 3.5)},
        PROFILE_FLAT_DEBUG: {"bush_meadow": (10.5, 6.5), "bush_meadow_2": (13.0, 8.5)},
        PROFILE_MULTI_BIOME: {"bush_greenhouse": (10.0, 12.5), "bush_meadow": (24.0, 12.5)},
    }

    @classmethod
    def topology_for_profile(
        cls, profile: str, width: float, height: float
    ) -> Optional[HabitatTopology]:
        """The authoritative topology graph for a habitat profile, or None.

        Single wiring point for profile -> topology construction. Integrations
        (e.g. save restoration) should call this instead of hard-coding
        `create_default_layered_topology`, so a saved profile always restores
        its own world geometry.
        """
        if profile == cls.PROFILE_LAYERED_HABITAT:
            return create_default_layered_topology(width, height)
        if profile == cls.PROFILE_MULTI_BIOME:
            return create_multibiome_topology(width, height)
        return None

    # --- WS-3 playful objects, taste discovery & ambient micro-events ------
    # All play/taste semantics below are keyed on the same observable cues the
    # creature perceives (shape + color + affordance physics). They are world
    # state only: nothing here ever adds a privileged label, taste tag, toy
    # kind or nutrition number to `Observation` (AGENTS.md §2.2).
    PLAY_TOY_KINDS: Dict[Tuple[str, str], str] = {
        ("circle", "blue"): "ball",     # Bouncy Ball: elastic rolling toy
        ("star", "blue"): "chime",      # Wind Chime: rings when nudged
        ("square", "green"): "cushion", # Cozy Cushion: soft rest pad
    }
    # Tray-spawnable taste-discovery food: catalog nutrition and presentation
    # taste tags for cues with no historical default. Unknown cue combinations
    # keep the historical 0.40 default and no tag.
    TASTE_DISCOVERY_FOOD: Dict[Tuple[str, str], Tuple[float, str]] = {
        ("triangle", "green"): (0.25, "mint"),  # Energizing Mint Herb
        ("square", "yellow"): (0.05, "tart"),   # Tart Yellow Pod (benign, zero harm)
    }
    BALL_RESTITUTION: float = 0.65
    BALL_PUSH_SPEED: float = 2.4
    BALL_ROLL_FRICTION_PER_S: float = 0.55
    BALL_REST_SPEED: float = 0.05
    BALL_PUSH_DISPLACEMENT: float = 0.3
    BALL_GRAVITY: float = 6.5
    BALL_MAX_SPEED: float = 6.0
    PLAY_PUSH_ENGAGEMENT_REWARD: float = 0.50
    PLAY_CURIOSITY_RELIEF: float = 0.06
    MINT_ENERGY_BOOST: float = 0.10
    CUSHION_REST_RADIUS: float = 1.2
    CUSHION_REST_BONUS: float = 0.15
    # Deterministic drifting firefly / sun-mote ambient micro-events.
    FIREFLY_MIN_INTERVAL_S: float = 45.0
    FIREFLY_MAX_INTERVAL_S: float = 75.0
    FIREFLY_LIFETIME_S: float = 12.0
    AMBIENT_MOTE_ID_PREFIX: str = "firefly_mote_"

    # --- Gentle deterministic weather & ecological regrowth ----------------
    # World-level presentation/telemetry state only: weather never enters the
    # neural `Observation` (no privileged-label leakage, AGENTS.md §2.2).
    # Transition draws come exclusively from `self._weather_rng`, a private
    # stream that never consumes `self.rng` or any controller RNG, so the
    # ecology and controller random sequences are bit-identical with and
    # without weather. Honest ecological effect: light rain multiplies the
    # depleted-food replenishment and garden regrowth time step by 1.5.
    WEATHER_KIND_WEIGHTS: Dict[str, float] = {
        "clear": 0.40,
        "sunbeams": 0.25,
        "light_rain": 0.20,
        "warm_breeze": 0.15,
    }
    WEATHER_INTENSITY_RANGE: Tuple[float, float] = (0.45, 0.90)
    WEATHER_DURATION_RANGE: Tuple[float, float] = (35.0, 75.0)
    WEATHER_INITIAL_REMAINING_S: float = 45.0
    RAIN_REGROWTH_MULTIPLIER: float = 1.5

    # --- Per-creature state forwarding (ownership extraction) -----------
    # All embodied state below belongs to `self.primary_creature`, a
    # CreatureState container (position/heading/body/physiology/motor/
    # working/novelty/sleep). These explicit read/write properties keep
    # every historical single-creature attribute name working for session,
    # persistence, telemetry and tests without any global "current creature"
    # swapping. Shared world state (entities, topology, day clock,
    # replenishment, caretaker coordinates) remains owned by the habitat.
    # Mutable collections (working_state, waypoints, novelty sets) are
    # returned as the live per-creature objects, so in-place mutation and
    # reassignment are both consistent.

    @property
    def creature_pos(self) -> Vec2D:
        return self.primary_creature.position

    @creature_pos.setter
    def creature_pos(self, value: Vec2D) -> None:
        self.primary_creature.position = value

    @property
    def creature_heading(self) -> float:
        return self.primary_creature.heading

    @creature_heading.setter
    def creature_heading(self, value: float) -> None:
        self.primary_creature.heading = value

    @property
    def body_state(self) -> BodyState:
        return self.primary_creature.body_state

    @body_state.setter
    def body_state(self, value: BodyState) -> None:
        self.primary_creature.body_state = value

    @property
    def physiology(self) -> PhysiologyEngine:
        return self.primary_creature.physiology

    @physiology.setter
    def physiology(self, value: PhysiologyEngine) -> None:
        self.primary_creature.physiology = value

    @property
    def working_state(self) -> WorkingInteractionState:
        return self.primary_creature.working_state

    @working_state.setter
    def working_state(self, value: WorkingInteractionState) -> None:
        self.primary_creature.working_state = value

    @property
    def motor_mode(self) -> str:
        return self.primary_creature.motor_mode

    @motor_mode.setter
    def motor_mode(self, value: str) -> None:
        self.primary_creature.motor_mode = value

    @property
    def motor_target_id(self) -> Optional[str]:
        return self.primary_creature.motor_target_id

    @motor_target_id.setter
    def motor_target_id(self, value: Optional[str]) -> None:
        self.primary_creature.motor_target_id = value

    @property
    def motor_velocity(self) -> Vec2D:
        return self.primary_creature.motor_velocity

    @motor_velocity.setter
    def motor_velocity(self, value: Vec2D) -> None:
        self.primary_creature.motor_velocity = value

    @property
    def current_waypoints(self) -> List[Tuple[str, Vec2D]]:
        return self.primary_creature.current_waypoints

    @current_waypoints.setter
    def current_waypoints(self, value: List[Tuple[str, Vec2D]]) -> None:
        self.primary_creature.current_waypoints = value

    @property
    def current_waypoint_idx(self) -> int:
        return self.primary_creature.current_waypoint_idx

    @current_waypoint_idx.setter
    def current_waypoint_idx(self, value: int) -> None:
        self.primary_creature.current_waypoint_idx = value

    @property
    def seen_entity_ids(self) -> set[str]:
        return self.primary_creature.seen_entity_ids

    @seen_entity_ids.setter
    def seen_entity_ids(self, value: set[str]) -> None:
        self.primary_creature.seen_entity_ids = value

    @property
    def inspected_entity_ids(self) -> set[str]:
        return self.primary_creature.inspected_entity_ids

    @inspected_entity_ids.setter
    def inspected_entity_ids(self, value: set[str]) -> None:
        self.primary_creature.inspected_entity_ids = value

    @property
    def sleep_ticks(self) -> int:
        return self.primary_creature.sleep_ticks

    @sleep_ticks.setter
    def sleep_ticks(self, value: int) -> None:
        self.primary_creature.sleep_ticks = value

    @property
    def sleep_episode_count(self) -> int:
        return self.primary_creature.sleep_episode_count

    @sleep_episode_count.setter
    def sleep_episode_count(self, value: int) -> None:
        self.primary_creature.sleep_episode_count = value

    @property
    def is_sleeping(self) -> bool:
        return self.primary_creature.is_sleeping

    @is_sleeping.setter
    def is_sleeping(self, value: bool) -> None:
        self.primary_creature.is_sleeping = value

    @property
    def sleep_consolidation_due(self) -> bool:
        return self.primary_creature.sleep_consolidation_due

    @sleep_consolidation_due.setter
    def sleep_consolidation_due(self, value: bool) -> None:
        self.primary_creature.sleep_consolidation_due = value

    @property
    def is_resting(self) -> bool:
        return self.primary_creature.is_resting

    @is_resting.setter
    def is_resting(self, value: bool) -> None:
        self.primary_creature.is_resting = value

    @property
    def rest_ticks(self) -> int:
        return self.primary_creature.rest_ticks

    @rest_ticks.setter
    def rest_ticks(self, value: int) -> None:
        self.primary_creature.rest_ticks = value

    @property
    def is_exhausted(self) -> bool:
        return self.primary_creature.is_exhausted

    @is_exhausted.setter
    def is_exhausted(self, value: bool) -> None:
        self.primary_creature.is_exhausted = value

    @property
    def exhausted_ticks(self) -> int:
        return self.primary_creature.exhausted_ticks

    @exhausted_ticks.setter
    def exhausted_ticks(self, value: int) -> None:
        self.primary_creature.exhausted_ticks = value

    # Opt-in Bramblebounce picnic layout constants (flat unobstructed Meadow clearing).
    PICNIC_LANE_X: float = 22.5
    PICNIC_BALL_POS: Tuple[float, float] = (22.5, 12.5)
    PICNIC_BERRY_LEFT_POS: Tuple[float, float] = (17.0, 12.5)
    PICNIC_BERRY_RIGHT_POS: Tuple[float, float] = (28.0, 12.5)
    PICNIC_FOUNDER_XS: Tuple[float, float] = (19.8, 25.2)
    PICNIC_PATCH_DELAY: float = 12.0

    def __init__(
        self,
        width: Optional[float] = None,
        height: Optional[float] = None,
        view_distance: float = 12.0,
        reach_distance: float = 1.0,
        move_speed: float = 1.5,
        walk_speed: float = 0.8,
        dt: float = 1.0,
        seed: Optional[int] = None,
        profile: str = PROFILE_FLAT_DEBUG,
        day_length: float = DAY_LENGTH_SECONDS,
        ambient_events: Optional[bool] = None,
        picnic_layout: bool = False,
    ) -> None:
        if profile not in self.KNOWN_PROFILES:
            raise ValueError(
                f"Unknown habitat profile '{profile}'. Known profiles: {self.KNOWN_PROFILES}"
            )
        self.profile = profile
        self.picnic_layout: bool = bool(picnic_layout)
        self.picnic_patch_origins: Dict[str, Tuple[float, float]] = {}

        # Per-creature embodied state container. Must exist before any of
        # the forwarding properties above are read or written (including
        # from ToyWorld.__init__/reset). World-level state stays below.
        self.primary_creature = CreatureState()

        if not math.isfinite(day_length) or day_length <= 0.0:
            raise ValueError(f"day_length must be a positive finite number, got {day_length!r}")
        self.day_length: float = float(day_length)
        self.sim_clock: float = 0.0
        self.sleep_ticks: int = 0
        self.sleep_episode_count: int = 0
        self.sleep_consolidation_due: bool = False
        self.is_sleeping: bool = False
        self.is_resting: bool = False
        self.rest_ticks: int = 0

        if profile == self.PROFILE_MULTI_BIOME:
            eff_width = width if width is not None else self.MULTI_BIOME_WIDTH
            eff_height = height if height is not None else self.MULTI_BIOME_HEIGHT
            self.topology: Optional[HabitatTopology] = create_multibiome_topology(eff_width, eff_height)
            self.nest_pos = Vec2D(self.MULTI_BIOME_NEST_POS.x, self.MULTI_BIOME_NEST_POS.y)
            self.nest_radius = self.MULTI_BIOME_NEST_RADIUS
            self.creature_pos = Vec2D(self.MULTI_BIOME_CREATURE_START.x, self.MULTI_BIOME_CREATURE_START.y)
        elif profile == self.PROFILE_LAYERED_HABITAT:
            eff_width = width if width is not None else self.LAYERED_WIDTH
            eff_height = height if height is not None else self.LAYERED_HEIGHT
            self.topology: Optional[HabitatTopology] = create_default_layered_topology(eff_width, eff_height)
            self.nest_pos = Vec2D(self.LAYERED_NEST_POS.x, self.LAYERED_NEST_POS.y)
            self.nest_radius = self.LAYERED_NEST_RADIUS
            self.creature_pos = Vec2D(self.LAYERED_CREATURE_START.x, self.LAYERED_CREATURE_START.y)
        else:
            eff_width = width if width is not None else self.DEFAULT_WIDTH
            eff_height = height if height is not None else self.DEFAULT_HEIGHT
            self.topology = None
            self.nest_pos = Vec2D(self.DEFAULT_NEST_POS.x, self.DEFAULT_NEST_POS.y)
            self.nest_radius = self.DEFAULT_NEST_RADIUS
            self.creature_pos = Vec2D(3.5, 3.5)

        # Transient Bramblebounce marker/crossing state (world-side play only).
        self.bramblebounce = Bramblebounce(width=eff_width)

        # Caretaker presence state
        self.caretaker_pos = Vec2D(eff_width / 2.0, eff_height / 2.0)
        self.is_caretaker_touching: bool = False
        # Population transport: the creature the caretaker is actually
        # touching. None preserves the legacy single-creature semantics
        # (the primary is the implicit target); population sessions always
        # set an explicit target so touch contact/soothing is actor-specific.
        self.touch_target_creature: Optional[CreatureState] = None
        self.pointed_entity_id: Optional[str] = None
        self.held_entity_id: Optional[str] = None
        self.caretaker_gesture: CaretakerGesture = CaretakerGesture.NONE
        self.last_applied_player_seq: int = 0
        self.working_state = WorkingInteractionState()

        # Locomotion & motor parameters
        self.walk_speed: float = walk_speed
        self.motor_mode: str = "stopped"  # "stopped", "walking", "retreating"
        self.motor_target_id: Optional[str] = None
        self.motor_velocity: Vec2D = Vec2D(0.0, 0.0)
        self.contact_distance: float = 0.25
        self.current_waypoints: List[Tuple[str, Vec2D]] = []
        self.current_waypoint_idx: int = 0

        # Replenishment ecology
        self.replenishment_queue: List[Dict[str, Any]] = []
        self.care_events: List[Dict[str, Any]] = []
        self.replenishment_counter: int = 0
        # Monotonic hand-feed receipt counter (L1a care receipts). Unlike
        # player_seq it survives world resets: a receipt number must never be
        # reused inside one habitat instance's lifetime.
        self.care_seq: int = 0

        # Opt-in persistent garden. `None` means the legacy world: ordinary berries,
        # delete-on-eat, replenishment queue. When enabled, these two food sources are
        # replaced by plants whose lifecycle is owned by `mochi.terrarium.garden`.
        self.garden: Optional[GardenState] = None
        self.garden_config: Optional[Dict[str, Any]] = None

        # Event-based curiosity and moving stimulus dynamics
        self.seen_entity_ids: set[str] = set()
        self.use_line_of_sight: bool = False
        self.use_cozy_world_features: bool = False
        self.mote_velocity: Vec2D = Vec2D(0.25, 0.18)

        # WS-3 play & taste state. All of it is world-side: toy velocities are
        # physical state, taste tags/outcome and chime pulses are presentation
        # records for the frontend. None of it enters `Observation`.
        self.toy_velocities: Dict[str, Vec2D] = {}
        self.taste_tags: Dict[str, str] = {}
        self.taste_outcome: Optional[str] = None
        self.last_chime_pulse: Optional[Dict[str, Any]] = None
        # Deterministic ambient micro-events (drifting firefly motes). The
        # event stream is a pure function of (seed, sim_clock), drawn from a
        # dedicated stream that never touches `self.rng`: identical seeds
        # reproduce identical events, the ecology RNG sequence is identical
        # with and without ambient events, and a save/load mid-flight
        # reconciles exactly (no unpersisted countdown state exists).
        # Default: enabled in the non-debug layered habitat, off in the flat
        # debug arena; `ambient_events` forces it.
        self.ambient_events_enabled: bool = (
            profile in (self.PROFILE_LAYERED_HABITAT, self.PROFILE_MULTI_BIOME)
            if ambient_events is None
            else bool(ambient_events)
        )
        self.ambient_motes: Dict[str, Dict[str, float]] = {}
        self.conch_tide_motes: Dict[str, Dict[str, float]] = {}
        self._conch_mote_seq: int = 0
        self._last_conch_mote_sim: float = -999.0
        self._ambient_rng = random.Random(f"mochi-ambient-{seed if seed is not None else 0}")
        self._ambient_events: List[Dict[str, float]] = []

        # Gentle deterministic weather. The private RNG stream is derived from
        # the world seed and never touches `self.rng` or any controller RNG.
        self._weather_rng = random.Random(weather_rng_seed(seed))
        self.weather_kind: str = "clear"
        self.weather_intensity: float = 0.0
        self.weather_remaining_s: float = self.WEATHER_INITIAL_REMAINING_S

        super().__init__(
            width=eff_width,
            height=eff_height,
            view_distance=view_distance,
            reach_distance=reach_distance,
            move_speed=move_speed,
            dt=dt,
            seed=seed,
        )

    def reset(self, seed: Optional[int] = None) -> Observation:
        """Reset terrarium to a fresh initial state."""
        if seed is not None:
            self.seed = seed
        if self.seed is not None:
            self.rng = random.Random(self.seed)

        self.sim_clock = 0.0
        self.sleep_ticks = 0
        self.sleep_episode_count = 0
        self.sleep_consolidation_due = False
        self.is_sleeping = False
        self.is_resting = False
        self.rest_ticks = 0
        self.picnic_patch_origins = {}
        self.is_exhausted = False
        self.exhausted_ticks = 0

        self.tick = 0
        if self.profile == self.PROFILE_MULTI_BIOME:
            self.creature_pos = Vec2D(self.MULTI_BIOME_CREATURE_START.x, self.MULTI_BIOME_CREATURE_START.y)
            self.caretaker_pos = Vec2D(self.width / 2.0, self.height / 2.0)
        elif self.profile == self.PROFILE_LAYERED_HABITAT:
            self.creature_pos = Vec2D(self.LAYERED_CREATURE_START.x, self.LAYERED_CREATURE_START.y)
            self.caretaker_pos = Vec2D(self.width / 2.0, self.height / 2.0)
        else:
            self.creature_pos = Vec2D(3.5, 3.5)
            self.caretaker_pos = Vec2D(self.width / 2.0, self.height / 2.0)

        self.creature_heading = 0.0
        self.body_state = BodyState(energy=0.55, hunger=0.75, fatigue=0.15, curiosity=0.60)
        self.entities.clear()
        self.inspected_entity_ids.clear()
        self.seen_entity_ids.clear()
        self.mote_velocity = Vec2D(0.25, 0.18)
        self.toy_velocities = {}
        self.bramblebounce.set_bounds(self.width)
        self.bramblebounce.reset()
        self.taste_tags = {}
        self.taste_outcome = None
        self.last_chime_pulse = None
        self.ambient_motes = {}
        self.conch_tide_motes = {}
        self._conch_mote_seq = 0
        self._last_conch_mote_sim = -999.0
        self._ambient_rng = random.Random(
            f"mochi-ambient-{self.seed if self.seed is not None else 0}")
        self._ambient_events = []
        # Weather resets cleanly to the initial calm state, re-seeded from the
        # (possibly updated) world seed via the same private-stream derivation
        # as the constructor.
        self._weather_rng = random.Random(weather_rng_seed(self.seed))
        self.weather_kind = "clear"
        self.weather_intensity = 0.0
        self.weather_remaining_s = self.WEATHER_INITIAL_REMAINING_S
        self.working_state = WorkingInteractionState()
        self.is_caretaker_touching = False
        self.touch_target_creature = None
        self.pointed_entity_id = None
        self.held_entity_id = None
        self.caretaker_gesture = CaretakerGesture.NONE
        self.last_applied_player_seq = 0

        self.motor_mode = "stopped"
        self.motor_target_id = None
        self.motor_velocity = Vec2D(0.0, 0.0)
        self.current_waypoints = []
        self.current_waypoint_idx = 0
        self.replenishment_queue.clear()
        self.care_events.clear()
        self.replenishment_counter = 0

        if self.profile == self.PROFILE_MULTI_BIOME:
            self._spawn_multibiome_entities()
        elif self.profile == self.PROFILE_LAYERED_HABITAT:
            self._spawn_layered_entities()
        else:
            self._spawn_default_entities()
        # A reset must reproduce the world's configuration, including an enabled garden.
        # `garden_config` is None in the legacy world, which keeps this a no-op there.
        self.garden = None
        if self.garden_config is not None:
            self.enable_garden(**self.garden_config)
        return self.get_observation()

    def _drop_entity_references(self, entity_ids: Set[str]) -> None:
        """Forget every reference the world itself holds to entities being removed.

        Only aim is dropped, not history: `seen_entity_ids`/`inspected_entity_ids` are a
        record that the creature once encountered the entity, and deleting a plant does not
        un-happen that. What must not survive is a pointer at something that no longer
        exists — a held or pointed caretaker target, a queued spawn, a motor target or a
        waypoint.
        """
        if not entity_ids:
            return
        if self.held_entity_id in entity_ids:
            self.held_entity_id = None
        if self.pointed_entity_id in entity_ids:
            self.pointed_entity_id = None
        # A queued replenishment for a removed entity would spawn a stray food item later.
        self.replenishment_queue = [
            item for item in self.replenishment_queue
            if item.get("prefix") not in entity_ids
        ]
        creature = self.primary_creature
        if creature.motor_target_id in entity_ids:
            creature.motor_target_id = None
            creature.motor_mode = "stopped"
            creature.motor_velocity = Vec2D(0.0, 0.0)
        creature.current_waypoints = [
            waypoint for waypoint in creature.current_waypoints
            if waypoint[0] not in entity_ids
        ]
        # WS-3 play/taste/ambient state must never point at removed objects.
        for entity_id in entity_ids:
            self.bramblebounce.forget_entity(entity_id)
            self.toy_velocities.pop(entity_id, None)
            self.taste_tags.pop(entity_id, None)
            self.ambient_motes.pop(entity_id, None)

    def enable_garden(
        self,
        *,
        species: GardenSpecies = BERRY_BUSH,
        observation_mode: str = DEFAULT_OBSERVATION_MODE,
        positions: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> GardenState:
        """Turn the ordinary standing berries into persistent plants, or reconfigure them.

        Semantics (documented and tested):

        * **Same configuration** — species, observation mode and placement all equal to
          the active garden — is a genuine no-op: the existing `GardenState` is returned
          unchanged, so plants keep their identity, their remaining fruit and their running
          regrowth timers. Repeating startup wiring is therefore harmless.
        * **Different configuration** — the previous garden is removed first (its entities,
          its state, and everything in the world that pointed at them), then the new garden
          is built fresh at full capacity, deterministically. A reconfiguration is a reset
          of the garden, not a migration: fruit and timers do not carry across a change of
          species, mode or placement.
        * **Collision** — a new plant may take over an ordinary berry's id (that is what the
          garden is for) or a previous plant's id, but never the id of an unrelated entity
          such as the rock or the mote. That raises instead of silently deleting world
          content.

        `observation_mode` decides only whether ripeness is perceptible; the lifecycle is
        identical in both modes. The legacy world is untouched: while `self.garden is None`
        no plant id exists and the ordinary berries keep delete-on-eat replenishment.
        """
        if observation_mode not in GARDEN_OBSERVATION_MODES:
            raise ValueError(f"unknown garden observation mode {observation_mode!r}")
        if positions is None:
            # Default placement is "where the two ordinary food sources actually are":
            # a plant takes over the berry's current position, so the garden changes the
            # lifecycle of that food source and nothing else about the geometry. The
            # class table is only a fallback for a world that no longer has the berry
            # (for example a custom world, or a save written after a manual move).
            #
            # This matters because an authored founder scenario relocates `red_berry`
            # and `red_berry_2` next to the founders (`prepare_founder_scenario`). Placing
            # the plants at the static table instead would delete the nest-side meals and
            # plant the bushes far away, which is a playability regression: measured in
            # `artifacts/garden-20261031/food-budget.json`, the frozen model harvested
            # 0 garden portions in 240 s and 600 s while standing 6-9 units away.
            table = self.GARDEN_POSITIONS[self.profile]
            replaced_ids = self.GARDEN_REPLACED_ENTITIES[self.profile]
            placement = {}
            for plant_id, replaced_id in zip(table, replaced_ids):
                existing = self.entities.get(replaced_id)
                if existing is not None:
                    placement[plant_id] = (float(existing.position.x),
                                           float(existing.position.y))
                else:
                    fallback = table[plant_id]
                    placement[plant_id] = (float(fallback[0]), float(fallback[1]))
        else:
            placement = {
                entity_id: (float(xy[0]), float(xy[1]))
                for entity_id, xy in positions.items()
            }
        config = {"species": species, "observation_mode": observation_mode,
                  "positions": placement}
        if self.garden is not None and self.garden_config == config:
            return self.garden

        previous = set(self.garden.plants) if self.garden is not None else set()
        replaced = set(self.GARDEN_REPLACED_ENTITIES[self.profile])

        # Validate before mutating anything: a refused call must leave the world exactly as
        # it was, including the garden that was already there.
        prospective = set(self.entities) - previous - replaced
        conflicts = sorted(set(placement) & prospective)
        if conflicts:
            raise ValueError(
                f"garden placement collides with existing entities {conflicts}; "
                f"a plant may only replace an ordinary berry or another plant"
            )

        # Remove the previous garden before building the replacement, so a reconfiguration
        # can never leave two plants on one id or a stale plant-state entry.
        if previous:
            self._drop_entity_references(previous)
            for entity_id in previous:
                self.entities.pop(entity_id, None)
            self.garden = None
            self.garden_config = None

        self._drop_entity_references(replaced)
        for entity_id in replaced:
            self.entities.pop(entity_id, None)

        state = GardenState(observation_mode=observation_mode)
        for entity_id, (x, y) in placement.items():
            position = Vec2D(x, y)
            if self._surface_navigable():
                position = self.topology.settle_position(position)
            state.add_plant(self, species, entity_id, position)
        self.garden = state
        self.garden_config = config
        return state

    def garden_plants(self) -> Dict[str, GardenPlant]:
        """The plants, or an empty mapping in the legacy world."""
        return {} if self.garden is None else dict(self.garden.plants)

    def is_garden_plant(self, entity_id: str) -> bool:
        return self.garden is not None and entity_id in self.garden.plants

    def _spawn_default_entities(self) -> None:
        """Populate the compact terrarium with 6 distinct interactable items."""
        # 1. Primary nutritious food: Red Sweet Berry
        self.entities["red_berry"] = create_food(
            entity_id="red_berry",
            position=Vec2D(10.5, 6.5),
            color=ColorType.RED,
            shape=ShapeType.CIRCLE,
            nutrition=0.45,
            name="red_berry",
        )
        # 2. Secondary food: Red Sweet Berry 2
        self.entities["red_berry_2"] = create_food(
            entity_id="red_berry_2",
            position=Vec2D(13.0, 8.5),
            color=ColorType.RED,
            shape=ShapeType.CIRCLE,
            nutrition=0.40,
            name="red_berry_2",
        )
        # 3. Inedible obstacle: Yellow Rock / Wooden Block
        self.entities["yellow_rock"] = create_obstacle(
            entity_id="yellow_rock",
            position=Vec2D(6.5, 4.5),
            color=ColorType.YELLOW,
            shape=ShapeType.SQUARE,
            name="yellow_rock",
        )
        # 4. Inedible obstacle: Yellow Rock 2
        self.entities["yellow_rock_2"] = create_obstacle(
            entity_id="yellow_rock_2",
            position=Vec2D(9.0, 2.5),
            color=ColorType.YELLOW,
            shape=ShapeType.SQUARE,
            name="yellow_rock_2",
        )
        # 5. Movable toy: Blue Sparkle Star
        self.entities["blue_star"] = create_toy(
            entity_id="blue_star",
            position=Vec2D(12.5, 3.5),
            color=ColorType.BLUE,
            shape=ShapeType.STAR,
            name="blue_star",
        )
        # 6. Secondary food: Crisp Green Herb
        self.entities["green_herb"] = create_food(
            entity_id="green_herb",
            position=Vec2D(4.5, 9.0),
            color=ColorType.GREEN,
            shape=ShapeType.TRIANGLE,
            nutrition=0.35,
            name="green_herb",
        )
        # 7. Slow moving environmental stimulus: Wandering Star Mote
        self.entities["wandering_mote"] = create_toy(
            entity_id="wandering_mote",
            position=Vec2D(7.5, 8.5),
            color=ColorType.BLUE,
            shape=ShapeType.STAR,
            name="wandering_mote",
        )
        # 8. Nest region environmental anchor
        self.entities["nest"] = create_obstacle(
            entity_id="nest",
            position=Vec2D(self.DEFAULT_NEST_POS.x, self.DEFAULT_NEST_POS.y),
            color=ColorType.YELLOW,
            shape=ShapeType.CIRCLE,
            name="nest",
        )

    def _spawn_layered_entities(self) -> None:
        """Populate the 3-level layered habitat with 8 distinct entities on valid surfaces."""
        # 1. Primary nutritious food: Red Sweet Berry in Greenhouse Terrace (Upper Level, y=3.5)
        self.entities["red_berry"] = create_food(
            entity_id="red_berry",
            position=Vec2D(20.0, 3.5),
            color=ColorType.RED,
            shape=ShapeType.CIRCLE,
            nutrition=0.45,
            name="red_berry",
        )
        # 2. Secondary food: Red Sweet Berry 2 in Greenhouse Terrace (Upper Level, y=3.5)
        self.entities["red_berry_2"] = create_food(
            entity_id="red_berry_2",
            position=Vec2D(28.0, 3.5),
            color=ColorType.RED,
            shape=ShapeType.CIRCLE,
            nutrition=0.40,
            name="red_berry_2",
        )
        # 3. Inedible obstacle: Yellow Rock in Quiet Alcove (Lower Level, y=12.2)
        self.entities["yellow_rock"] = create_obstacle(
            entity_id="yellow_rock",
            position=Vec2D(31.0, 12.2),
            color=ColorType.YELLOW,
            shape=ShapeType.SQUARE,
            name="yellow_rock",
        )
        # 4. Inedible obstacle: Yellow Rock 2 on Common Floor (Lower Level, y=12.5)
        self.entities["yellow_rock_2"] = create_obstacle(
            entity_id="yellow_rock_2",
            position=Vec2D(18.0, 12.5),
            color=ColorType.YELLOW,
            shape=ShapeType.SQUARE,
            name="yellow_rock_2",
        )
        # 5. Movable toy: Blue Sparkle Star on Toy Nursery Ledge (Middle Level, y=8.0)
        self.entities["blue_star"] = create_toy(
            entity_id="blue_star",
            position=Vec2D(7.0, 8.0),
            color=ColorType.BLUE,
            shape=ShapeType.STAR,
            name="blue_star",
        )
        # 6. Secondary food: Crisp Green Herb on Common Floor (Lower Level, y=12.5)
        self.entities["green_herb"] = create_food(
            entity_id="green_herb",
            position=Vec2D(10.0, 12.5),
            color=ColorType.GREEN,
            shape=ShapeType.TRIANGLE,
            nutrition=0.35,
            name="green_herb",
        )
        # 7. Slow moving environmental stimulus: Wandering Star Mote (drifting in central air)
        self.entities["wandering_mote"] = create_toy(
            entity_id="wandering_mote",
            position=Vec2D(15.0, 6.0),
            color=ColorType.BLUE,
            shape=ShapeType.STAR,
            name="wandering_mote",
        )
        # 8. Nest region environmental anchor in Nest Nook (Lower Level)
        self.entities["nest"] = create_obstacle(
            entity_id="nest",
            position=Vec2D(self.nest_pos.x, self.nest_pos.y),
            color=ColorType.YELLOW,
            shape=ShapeType.CIRCLE,
            name="nest",
        )

    def _spawn_multibiome_entities(self) -> None:
        """Populate the 4-biome habitat with natural entities on valid surfaces.

        All entities are ordinary world objects with zero privileged-label
        leakage: edible items are cue-consistent food (red circle berries,
        green triangle mint herbs, benign yellow square tart pod) and the
        play objects reuse the WS-3 toy cues (blue circle ball, blue star
        chime, green square cushion). Taste tags are presentation-only world
        state, never Observation fields.
        """
        # Greenhouse: primary sweet red berry on the greenhouse floor
        self.entities["red_berry"] = create_food(
            entity_id="red_berry",
            position=Vec2D(10.0, 12.5),
            color=ColorType.RED,
            shape=ShapeType.CIRCLE,
            nutrition=0.45,
            name="red_berry",
        )
        # Meadow: second sweet red berry on the sunlit meadow floor
        self.entities["red_berry_2"] = create_food(
            entity_id="red_berry_2",
            position=Vec2D(24.0, 12.5),
            color=ColorType.RED,
            shape=ShapeType.CIRCLE,
            nutrition=0.40,
            name="red_berry_2",
        )
        # Forest: energizing mint herb (green triangle) on the glade floor
        self.entities["green_herb"] = create_food(
            entity_id="green_herb",
            position=Vec2D(36.0, 12.2),
            color=ColorType.GREEN,
            shape=ShapeType.TRIANGLE,
            nutrition=0.35,
            name="green_herb",
        )
        self.taste_tags["green_herb"] = "mint"
        # Beach: benign tart yellow pod on the pebble shore
        self.entities["tart_pod"] = create_food(
            entity_id="tart_pod",
            position=Vec2D(52.5, 12.4),
            color=ColorType.YELLOW,
            shape=ShapeType.SQUARE,
            nutrition=0.05,
            name="tart_pod",
        )
        self.taste_tags["tart_pod"] = "tart"
        # Meadow: bouncy ball (blue circle) on the meadow floor
        self.entities["bouncy_ball"] = create_toy(
            entity_id="bouncy_ball",
            position=Vec2D(27.0, 12.5),
            color=ColorType.BLUE,
            shape=ShapeType.CIRCLE,
            name="bouncy_ball",
        )
        # Forest: wind chime (blue star) on the forest canopy ledge
        self.entities["wind_chime"] = create_toy(
            entity_id="wind_chime",
            position=Vec2D(40.0, 7.8),
            color=ColorType.BLUE,
            shape=ShapeType.STAR,
            name="wind_chime",
        )
        # Greenhouse: cozy cushion (green square) beside the nest
        self.entities["cozy_cushion"] = create_toy(
            entity_id="cozy_cushion",
            position=Vec2D(3.0, 12.2),
            color=ColorType.GREEN,
            shape=ShapeType.SQUARE,
            name="cozy_cushion",
        )
        # Nest region environmental anchor in the Mossy Greenhouse Nest
        self.entities["nest"] = create_obstacle(
            entity_id="nest",
            position=Vec2D(self.nest_pos.x, self.nest_pos.y),
            color=ColorType.YELLOW,
            shape=ShapeType.CIRCLE,
            name="nest",
        )

    def _surface_navigable(self) -> bool:
        """True when surface-constrained navigation and settling apply.

        Exactly the profiles that own an `HabitatTopology` (layered_habitat,
        multi_biome); the flat debug arena stays a free 2D arena.
        """
        return self.topology is not None

    def _clamp_walkable_x(self, x: float) -> float:
        """Clamp an x coordinate inside the profile's solid boundary margin."""
        if self.profile == self.PROFILE_MULTI_BIOME:
            return max(self.MULTI_BIOME_MIN_X,
                       min(self.width - self.MULTI_BIOME_MAX_MARGIN_X, x))
        return max(1.0, min(self.width - 1.0, x))

    def move_entity(self, entity_id: str, new_x: float, new_y: float) -> bool:
        """Reposition an existing entity (settling onto valid surface in layered habitat)."""
        if entity_id not in self.entities:
            return False

        if self._surface_navigable() and entity_id != "wandering_mote":
            clamped_x = self._clamp_walkable_x(new_x)
            settled = self.topology.settle_position(Vec2D(clamped_x, new_y))
            self.entities[entity_id].position = settled
        else:
            clamped_x = max(0.5, min(self.width - 0.5, new_x))
            clamped_y = max(0.5, min(self.height - 0.5, new_y))
            self.entities[entity_id].position = Vec2D(clamped_x, clamped_y)
        self.bramblebounce.cancel_entity(entity_id)
        return True

    def spawn_entity(
        self,
        kind: str,
        shape: ShapeType | str,
        color: ColorType | str,
        x: float,
        y: float,
        entity_id: Optional[str] = None,
        nutrition: Optional[float] = None,
        regrows: bool = True,
        movable: Optional[bool] = None,
        authored: bool = False,
        taste: Optional[str] = None,
    ) -> str:
        """Spawn a new entity into the terrarium.

        WS-3 taste discovery: when a food's nutrition is not given explicitly,
        tray-spawnable taste-discovery cues (green triangle, yellow square)
        receive their catalog nutrition and presentation-only taste tag
        (`self.taste_tags`, never an `Observation` field). Every other cue
        combination keeps the historical 0.40 default.
        """
        s_enum = ShapeType(shape) if isinstance(shape, str) else shape
        c_enum = ColorType(color) if isinstance(color, str) else color

        if self._surface_navigable() and kind not in ("mote", "stimulus"):
            clamped_pos = self.topology.settle_position(
                Vec2D(self._clamp_walkable_x(x), y))
        else:
            clamped_pos = Vec2D(
                max(0.5, min(self.width - 0.5, x)),
                max(0.5, min(self.height - 0.5, y)),
            )

        if entity_id is not None:
            if entity_id in self.entities:
                raise ValueError("Spawn identity already exists")
            eid = entity_id
        else:
            # Reuse the saved generation counter: population size can shrink,
            # while novelty and caretaker aliases track identities over time.
            while True:
                self.replenishment_counter += 1
                eid = f"{kind}_spawn_{self.replenishment_counter}"
                if eid not in self.entities and eid not in self.seen_entity_ids:
                    break
        if kind == "food":
            food_nutrition = nutrition
            if nutrition is None and taste is None:
                catalog = self.TASTE_DISCOVERY_FOOD.get((s_enum.value, c_enum.value))
                if catalog is not None:
                    food_nutrition = catalog[0]
                    taste = catalog[1]
            ent = create_food(
                entity_id=eid,
                position=clamped_pos,
                color=c_enum,
                shape=s_enum,
                nutrition=food_nutrition if food_nutrition is not None else 0.40,
                name=eid,
            )
        elif kind == "obstacle":
            ent = create_obstacle(
                entity_id=eid,
                position=clamped_pos,
                color=c_enum,
                shape=s_enum,
                name=eid,
            )
        else:  # toy
            ent = create_toy(
                entity_id=eid,
                position=clamped_pos,
                color=c_enum,
                shape=s_enum,
                name=eid,
            )

        if not regrows or movable is not None or authored:
            # Authored research food can be genuinely one-time (no replenishment),
            # rooted (not pushable) and/or an extra slot beyond the baseline
            # population. Ordinary spawns pass the defaults and are byte-identical to
            # the historical behaviour.
            ent.regrows = bool(regrows)
            ent.authored = bool(authored)
            if movable is not None:
                ent.affordances = replace(ent.affordances, is_movable=bool(movable))
        self.entities[eid] = ent
        if taste is not None:
            # Presentation-only flavour record (frontend audio/animation cue);
            # it is world state and never an Observation or engram feature.
            self.taste_tags[eid] = str(taste)
        return eid

    def begin_grab(
        self,
        entity_id: str,
        seq: int = 0,
        x: Optional[float] = None,
        y: Optional[float] = None,
    ) -> bool:
        """Initiate physical grab on an entity."""
        if seq > 0 and seq < self.last_applied_player_seq:
            return False
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        if entity_id not in self.entities:
            return False
        self.bramblebounce.cancel_entity(entity_id)
        self.held_entity_id = entity_id
        self.caretaker_gesture = CaretakerGesture.HOLD_OBJECT
        if x is not None and y is not None:
            clamped_x = max(0.5, min(self.width - 0.5, x))
            clamped_y = max(0.5, min(self.height - 0.5, y))
            self.caretaker_pos = Vec2D(clamped_x, clamped_y)
            self.entities[entity_id].position = Vec2D(clamped_x, clamped_y)
        else:
            self.caretaker_pos = Vec2D(self.entities[entity_id].position.x, self.entities[entity_id].position.y)
        return True

    def move_grabbed(self, entity_id: str, x: float, y: float, seq: int = 0) -> bool:
        """Update position of actively grabbed entity."""
        if seq > 0 and seq < self.last_applied_player_seq:
            return False
        if self.held_entity_id != entity_id:
            return False
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        clamped_x = max(0.5, min(self.width - 0.5, x))
        clamped_y = max(0.5, min(self.height - 0.5, y))
        self.caretaker_pos = Vec2D(clamped_x, clamped_y)
        self.held_entity_id = entity_id
        self.caretaker_gesture = CaretakerGesture.HOLD_OBJECT

        if entity_id in self.entities:
            self.entities[entity_id].position = Vec2D(clamped_x, clamped_y)
            self.bramblebounce.cancel_entity(entity_id)
            return True
        return False

    def end_grab(self, entity_id: str, x: float, y: float, seq: int = 0,
                 vx: float = 0.0) -> bool:
        """Commit final position and release grabbed entity (settles onto surface in layered habitat).

        An optional horizontal `vx` flick-tosses a released bouncy ball: the
        clamped velocity enters the same deterministic rolling physics as a
        genuine push, with elastic wall bounces. `vx == 0.0` (and any non-ball
        entity) keeps the historical rest-on-release behaviour exactly.
        """
        if seq > 0 and seq < self.last_applied_player_seq:
            return False
        if self.held_entity_id != entity_id:
            return False
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        clamped_x = max(0.5, min(self.width - 0.5, x))
        clamped_y = max(0.5, min(self.height - 0.5, y))
        self.caretaker_pos = Vec2D(clamped_x, clamped_y)
        if entity_id in self.entities:
            if self._surface_navigable() and entity_id != "wandering_mote":
                settled = self.topology.settle_position(Vec2D(clamped_x, clamped_y))
                self.entities[entity_id].position = settled
            else:
                self.entities[entity_id].position = Vec2D(clamped_x, clamped_y)
        self.bramblebounce.cancel_entity(entity_id)
        released = self.entities.get(entity_id)
        if released is not None and self._play_toy_kind(released) == "ball":
            if abs(vx) > 0.05:
                self.toy_velocities[entity_id] = Vec2D(max(-4.5, min(4.5, float(vx))), 0.0)
            elif self.use_cozy_world_features and self._surface_navigable():
                surf = self._find_ball_surface(released.position, released.position.y)
                if surf is not None and surf.is_ramp:
                    dx_s = max(1e-6, surf.x_end - surf.x_start)
                    slope = (surf.y_end - surf.y_start) / dx_s
                    # Gentle initial downhill nudge so a ball placed on a ramp rolls down naturally.
                    init_vx = 0.15 if slope >= 0.0 else -0.15
                    self.toy_velocities[entity_id] = Vec2D(init_vx, init_vx * slope)
        self.held_entity_id = None
        self.caretaker_gesture = CaretakerGesture.NONE
        # Caretaker moving/dropping an object refreshes its novelty for curiosity (cozy profiles only).
        if self.use_cozy_world_features:
            self.primary_creature.seen_entity_ids.discard(entity_id)
        self._observe_bramble_ball(entity_id)
        return True

    def move_hand(self, x: float, y: float, seq: int = 0) -> bool:
        """Update authoritative caretaker hand position."""
        if seq > 0 and seq < self.last_applied_player_seq:
            return False
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        clamped_x = max(0.0, min(self.width, x))
        clamped_y = max(0.0, min(self.height, y))
        self.caretaker_pos = Vec2D(clamped_x, clamped_y)
        if self.held_entity_id and self.held_entity_id in self.entities:
            clamped_obj_x = max(0.5, min(self.width - 0.5, x))
            clamped_obj_y = max(0.5, min(self.height - 0.5, y))
            self.entities[self.held_entity_id].position = Vec2D(clamped_obj_x, clamped_obj_y)
            self.bramblebounce.cancel_entity(self.held_entity_id)
        return True

    def touch_mochling(self, is_touching: bool, seq: int = 0) -> bool:
        """Update touch interaction state."""
        if seq > 0 and seq < self.last_applied_player_seq:
            return False
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        self.is_caretaker_touching = bool(is_touching)
        if self.is_caretaker_touching:
            self.caretaker_gesture = CaretakerGesture.TOUCH
        elif self.caretaker_gesture == CaretakerGesture.TOUCH:
            self.caretaker_gesture = CaretakerGesture.NONE
        return True

    def point_at(self, entity_id: Optional[str], seq: int = 0) -> bool:
        """Update pointing gesture at entity or clear pointing."""
        if seq > 0 and seq < self.last_applied_player_seq:
            return False
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        self.pointed_entity_id = entity_id if entity_id else None
        if self.pointed_entity_id:
            self.caretaker_gesture = CaretakerGesture.POINT
        elif self.caretaker_gesture == CaretakerGesture.POINT:
            self.caretaker_gesture = CaretakerGesture.NONE
        return True

    def clear_caretaker_interactions(self) -> None:
        """Clear all ongoing caretaker physical manipulations upon disconnect or focus loss."""
        if self.held_entity_id:
            self.bramblebounce.cancel_entity(self.held_entity_id)
        if self.held_entity_id and self.held_entity_id in self.entities:
            if self._surface_navigable() and self.held_entity_id != "wandering_mote":
                self.entities[self.held_entity_id].position = self.topology.settle_position(
                    self.entities[self.held_entity_id].position
                )
        self.held_entity_id = None
        self.is_caretaker_touching = False
        self.touch_target_creature = None
        self.pointed_entity_id = None
        self.caretaker_gesture = CaretakerGesture.NONE

    def set_caretaker_presence(
        self,
        cursor_x: Optional[float] = None,
        cursor_y: Optional[float] = None,
        is_touching: Optional[bool] = None,
        pointed_entity_id: Optional[str] = None,
        seq: int = 0,
    ) -> None:
        """Update caretaker cursor position and touch state (backward compatibility)."""
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        if cursor_x is not None and cursor_y is not None:
            self.move_hand(cursor_x, cursor_y, seq=seq)
        if is_touching is not None:
            self.touch_mochling(is_touching, seq=seq)
        if pointed_entity_id is not None or pointed_entity_id == "":
            self.point_at(pointed_entity_id, seq=seq)

    def _combined_entities(
        self, extra_targets: Optional[Dict[str, Entity]] = None
    ) -> Dict[str, Entity]:
        """Live shared objects plus optional derived target views, collision-checked.

        `extra_targets` are caller-derived read-only views (population peer
        bodies): they join perception, validation and motor resolution under
        the same rules as world objects but are never inserted into
        `self.entities`. An identity colliding with a shared world object
        fails here, before any perception or mutation. With no extras this is
        exactly `self.entities` (no copy, legacy-identical).
        """
        if not extra_targets:
            return self.entities
        combined = dict(self.entities)
        for eid, view in extra_targets.items():
            if eid in combined:
                raise ValueError(
                    f"Derived target identity {eid!r} collides with a shared world object")
            combined[eid] = view
        return combined

    def get_observation(
        self,
        attended_target_id: Optional[str] = None,
        *,
        creature: Optional[CreatureState] = None,
        extra_targets: Optional[Dict[str, Entity]] = None,
    ) -> Observation:
        """Construct grounded sensory observation within perceptual limits, including caretaker percept.

        Optional `extra_targets` (derived peer views) are perceived under the
        same distance limits as world objects; the default is legacy-identical.
        """
        creature = creature if creature is not None else self.primary_creature
        # Retain legacy simulator audit fields; SensoryEncoder still excludes
        # semantic types and affordance truth from learned model inputs.
        perceived = []
        check_los = self.use_line_of_sight and self._surface_navigable() and self.topology is not None
        for entity in self._combined_entities(extra_targets).values():
            distance = creature.position.distance_to(entity.position)
            if distance <= self.view_distance:
                if check_los and not self.topology.has_line_of_sight(creature.position, entity.position):
                    continue
                perceived.append(PerceivedEntity(
                    id=entity.id, shape=entity.shape, color=entity.color,
                    entity_type=entity.entity_type,
                    rel_x=entity.position.x - creature.position.x,
                    rel_y=entity.position.y - creature.position.y,
                    distance=distance, is_edible=entity.affordances.is_edible,
                    is_movable=entity.affordances.is_movable,
                    is_inspectable=entity.affordances.is_inspectable,
                ))

        # Compute structured caretaker percept. Touch contact is honest and
        # actor-specific: only the creature the caretaker actually targets
        # (and that is within touch range) perceives contact. Pointer and
        # held-entity perception remain shared and truthful for everyone.
        c_dist = creature.position.distance_to(self.caretaker_pos)
        rel_x = self.caretaker_pos.x - creature.position.x
        rel_y = self.caretaker_pos.y - creature.position.y
        touch_visible = (
            self.is_caretaker_touching
            and c_dist <= 1.5
            and (self.touch_target_creature is None or self.touch_target_creature is creature)
        )
        touch_contact = 1.0 if touch_visible else 0.0

        caretaker_percept = CaretakerPercept(
            present=True,
            rel_x=rel_x,
            rel_y=rel_y,
            distance=c_dist,
            gesture_type=self.caretaker_gesture,
            pointed_entity_slot=-1,  # Evaluated by SensoryEncoder based on distance slots
            touch_contact=touch_contact,
            pointed_entity_id=self.pointed_entity_id,
            held_entity_id=self.held_entity_id,
        )

        return Observation(
            body_state=creature.body_state,
            perceived_entities=perceived,
            attended_target_id=attended_target_id,
            tick=self.tick,
            working_state=creature.working_state,
            caretaker=caretaker_percept,
        )

    def queue_replenishment(self, entity: Entity, delay: float = 10.0,
                            *, at_origin: bool = False) -> None:
        """Queue replenishment of a consumed entity after a delay."""
        prefix = "red_berry" if entity.color == ColorType.RED else "green_herb"
        if (entity.shape, entity.color) == (ShapeType.SQUARE, ColorType.YELLOW):
            # WS-3 taste discovery: a tart yellow pod regrows as itself, never
            # as an unrelated green herb.
            prefix = "tart_pod"
        movable = entity.affordances.is_movable
        patch_origin = self.picnic_patch_origins.pop(entity.id, None)
        entry: Dict[str, Any] = {
            "time_left": self.PICNIC_PATCH_DELAY if patch_origin is not None else delay,
            "kind": "food",
            "shape": entity.shape,
            "color": entity.color,
            "nutrition": entity.affordances.nutrition,
            "prefix": prefix,
            # Presentation-only taste identity of the consumed item, so the
            # regrown entity keeps the same benign flavour record.
            "taste": self.taste_tags.get(entity.id),
            # A replenished entity is the same kind of object as the one consumed:
            # a rooted authored berry must not come back pushable. Ordinary food
            # passes None so its spawn stays byte-identical to the historical call.
            "movable": False if not movable else None,
            # Authored food is an extra slot on top of the baseline population. Without
            # this the 9th entity (an authored patch berry) would keep the world at its
            # baseline cap and the patch could never regrow while the baseline food is
            # intact — which would quietly turn a "patch" arm into a "once" arm.
            "authored": entity.authored,
        }
        if patch_origin is not None:
            px, py = patch_origin
            entry["position"] = {"x": px, "y": py}
            entry["patch_origin"] = [px, py]
        elif at_origin:
            entry["position"] = {"x": entity.position.x, "y": entity.position.y}
        self.replenishment_queue.append(entry)

    def _spawn_replenished_entity(self, item: Dict[str, Any]) -> str:
        """Spawn a replenished entity with unique ID in a valid foraging location."""
        self.replenishment_counter += 1
        eid = f"{item['prefix']}_{self.replenishment_counter + 2}"
        origin = item.get("position")
        patch_origin = item.get("patch_origin")
        if origin is not None:
            if patch_origin is not None:
                # Guard against duplicate berries on the same fixed picnic patch.
                op = Vec2D(float(patch_origin[0]), float(patch_origin[1]))
                for existing in self.entities.values():
                    if existing.entity_type == EntityType.FOOD and existing.position.distance_to(op) < 0.8:
                        return existing.id
            spawned = self.spawn_entity(kind=item["kind"], shape=item["shape"], color=item["color"],
                x=origin["x"], y=origin["y"], entity_id=eid, nutrition=item.get("nutrition"),
                movable=item.get("movable"), authored=bool(item.get("authored")),
                taste=item.get("taste"))
            if patch_origin is not None:
                self.picnic_patch_origins[spawned] = (float(patch_origin[0]), float(patch_origin[1]))
            return spawned
        candidate = Vec2D(10.0, 7.0)
        for _ in range(25):
            rx = self.rng.uniform(3.5, self.width - 2.0)
            ry = self.rng.uniform(2.5, self.height - 2.0)
            c = Vec2D(rx, ry)
            if c.distance_to(self.nest_pos) > (self.nest_radius + 0.8) and c.distance_to(self.creature_pos) > 1.5:
                candidate = c
                break
        return self.spawn_entity(
            kind=item["kind"],
            shape=item["shape"],
            color=item["color"],
            x=candidate.x,
            y=candidate.y,
            entity_id=eid,
            nutrition=item.get("nutrition"),
            movable=item.get("movable"),
            authored=bool(item.get("authored")),
            taste=item.get("taste"),
        )

    def apply_cognitive_action(
        self, proposed_action: Action, *, creature: Optional[CreatureState] = None,
        regrow_at_origin: bool = False,
        extra_targets: Optional[Dict[str, Entity]] = None,
        actor_id: Optional[str] = None,
    ) -> Tuple[ActionOutcome, Dict[str, float]]:
        """Validate and dispatch a cognitive decision to physical state/motor targets.

        Optional `extra_targets` (derived peer views) join validation and the
        gaze/motor branches. Peer views are never edible or movable, so EAT and
        PUSH on a peer clamp safely to WAIT via the validator; EAT/PUSH effects
        still mutate only actual shared world objects.
        
        Note: Does NOT step physiology or process experience.
        Motor modes:
          - APPROACH: enters 'walking' mode towards target entity
          - RETREAT: enters 'retreating' mode away from target entity
          - LOOK: turns heading towards target, marks inspected, stops motion
          - EAT: if at contact/reach distance, consumes food, queues replenishment, stops motion
          - WAIT: halts motion
        """
        creature = creature if creature is not None else self.primary_creature
        combined = self._combined_entities(extra_targets)
        executed_action, status, reason = ActionValidator.validate_and_clamp(
            proposed=proposed_action,
            creature_pos=creature.position,
            entities=combined,
            reach_distance=self.reach_distance,
            view_distance=self.view_distance,
        )

        nutrition_gained = 0.0
        displacement = 0.0
        reward = 0.0
        extras: Dict[str, float] = {}
        # Per-action presentation record: only a successful flavoured EAT sets
        # it, and any other action clears it. Frontend-only state.
        self.taste_outcome = None

        if executed_action.verb == ActionVerb.APPROACH and executed_action.target_id:
            if executed_action.target_id in combined:
                target = combined[executed_action.target_id]
                creature.motor_mode = "walking"
                creature.motor_target_id = executed_action.target_id
                if self._surface_navigable():
                    creature.current_waypoints = self.topology.find_path(creature.position, target.position)
                    creature.current_waypoint_idx = 0
                    if creature.current_waypoints:
                        next_pos = creature.current_waypoints[0][1]
                        creature.heading = creature.position.angle_to(next_pos)
                    else:
                        creature.motor_mode = "stopped"
                        creature.motor_target_id = None
                        creature.motor_velocity = Vec2D(0.0, 0.0)
                else:
                    creature.heading = creature.position.angle_to(target.position)
            else:
                creature.motor_mode = "stopped"
                creature.motor_target_id = None
                creature.motor_velocity = Vec2D(0.0, 0.0)
                creature.current_waypoints = []

        elif executed_action.verb == ActionVerb.RETREAT and executed_action.target_id:
            if executed_action.target_id in combined:
                creature.motor_mode = "retreating"
                creature.motor_target_id = executed_action.target_id
                creature.current_waypoints = []
            else:
                creature.motor_mode = "stopped"
                creature.motor_target_id = None
                creature.motor_velocity = Vec2D(0.0, 0.0)
                creature.current_waypoints = []

        elif executed_action.verb == ActionVerb.LOOK and executed_action.target_id:
            creature.motor_mode = "stopped"
            creature.motor_target_id = None
            creature.motor_velocity = Vec2D(0.0, 0.0)
            creature.current_waypoints = []
            if executed_action.target_id in combined:
                target = combined[executed_action.target_id]
                creature.heading = creature.position.angle_to(target.position)
                creature.inspected_entity_ids.add(executed_action.target_id)
                reward += 0.05

        elif executed_action.verb == ActionVerb.EAT and executed_action.target_id:
            creature.motor_mode = "stopped"
            creature.motor_target_id = None
            creature.motor_velocity = Vec2D(0.0, 0.0)
            creature.current_waypoints = []
            if executed_action.target_id in self.entities:
                target = self.entities[executed_action.target_id]
                garden_nutrition = (self.garden.harvest(self, executed_action.target_id)
                                    if self.garden is not None else None)
                if garden_nutrition is not None:
                    # Persistent plant: nutrition and reward follow the ordinary EAT rule,
                    # but the entity survives with the same id and position. Its fruit
                    # supply and observable state are the garden's business; nothing is
                    # deleted and nothing is queued for replenishment.
                    nutrition_gained = garden_nutrition
                    reward += 1.0 + (nutrition_gained * 2.0)
                else:
                    nutrition_gained = target.affordances.nutrition
                    reward += 1.0 + (nutrition_gained * 2.0)
                    # WS-3 benign taste discovery: the world records the item's
                    # presentation-only flavour and applies its benign body
                    # effect (mint refresh). The tart pod carries zero harm:
                    # its low nutrition is the whole outcome the creature (and
                    # its engram bank) ever sees.
                    taste = self.taste_tags.get(executed_action.target_id)
                    self.taste_outcome = taste
                    if taste == "mint" and creature.body_state.energy < 1.0:
                        boosted = min(1.0, creature.body_state.energy + self.MINT_ENERGY_BOOST)
                        extras["delta_energy_boost"] = boosted - creature.body_state.energy
                        creature.body_state = BodyState(
                            energy=boosted,
                            hunger=creature.body_state.hunger,
                            fatigue=creature.body_state.fatigue,
                            curiosity=creature.body_state.curiosity,
                        )
                    if target.regrows:
                        self.queue_replenishment(target, delay=4.0 if regrow_at_origin else 10.0,
                                                 at_origin=regrow_at_origin)
                    self.taste_tags.pop(executed_action.target_id, None)
                    self.bramblebounce.forget_entity(executed_action.target_id)
                    del self.entities[executed_action.target_id]

        elif executed_action.verb == ActionVerb.PUSH and executed_action.target_id:
            creature.motor_mode = "stopped"
            creature.motor_target_id = None
            creature.motor_velocity = Vec2D(0.0, 0.0)
            creature.current_waypoints = []
            if executed_action.target_id in self.entities:
                target = self.entities[executed_action.target_id]
                disp = target.position - creature.position
                push_dir = disp.normalized() if disp.norm() > 1e-6 else Vec2D(1.0, 0.0)
                toy_kind = self._play_toy_kind(target)
                if toy_kind == "ball":
                    self._observe_bramble_ball(executed_action.target_id)
                    # The bouncy ball barely shifts at the touch itself; the
                    # satisfying part is the elastic roll it starts (integrated
                    # in `_step_toy_physics`, with restitution 0.65 wall bounces).
                    push_dist = self.BALL_PUSH_DISPLACEMENT
                    self.toy_velocities[executed_action.target_id] = push_dir * self.BALL_PUSH_SPEED
                elif self._surface_navigable():
                    if target.shape in (ShapeType.CIRCLE, ShapeType.STAR):
                        push_dist = 1.2  # round toy rolls farther
                    elif target.shape == ShapeType.SQUARE:
                        push_dist = 0.5  # block / rock has heavier response
                    else:
                        push_dist = 0.8
                else:
                    push_dist = 0.8  # Legacy flat_debug constant push distance
                new_pos = target.position + push_dir * push_dist
                if self._surface_navigable() and executed_action.target_id != "wandering_mote":
                    settled = self.topology.settle_position(new_pos)
                    displacement = target.position.distance_to(settled)
                    target.position = settled
                else:
                    clamped = new_pos.clamp(0.5, self.width - 0.5, 0.5, self.height - 0.5)
                    displacement = target.position.distance_to(clamped)
                    target.position = clamped
                if toy_kind == "ball":
                    self.bramblebounce.record_ball_push(
                        executed_action.target_id,
                        actor_id or "",
                        target.position.x,
                        target.position.y,
                    )
                    self._observe_bramble_ball(executed_action.target_id)
                reward += 0.15
                if toy_kind in ("ball", "chime"):
                    # Genuine play engagement: the push itself is satisfying
                    # (curiosity relief + engagement reward), so a real
                    # positive PUSH engram is written from the ordinary
                    # salience path. This is a world outcome, not a neural
                    # input label.
                    reward += self.PLAY_PUSH_ENGAGEMENT_REWARD
                    relief = min(self.PLAY_CURIOSITY_RELIEF, creature.body_state.curiosity)
                    if relief > 0.0:
                        creature.body_state = BodyState(
                            energy=creature.body_state.energy,
                            hunger=creature.body_state.hunger,
                            fatigue=creature.body_state.fatigue,
                            curiosity=creature.body_state.curiosity - relief,
                        )
                        extras["engagement_curiosity_relief"] = relief
                    if toy_kind == "chime":
                        # Frontend presentation record for the ripple ring.
                        self.last_chime_pulse = {
                            "entity_id": executed_action.target_id,
                            "x": target.position.x,
                            "y": target.position.y,
                            "sim_time": self.sim_clock,
                        }

        else:  # WAIT or unhandled
            creature.motor_mode = "stopped"
            creature.motor_target_id = None
            creature.motor_velocity = Vec2D(0.0, 0.0)
            creature.current_waypoints = []

        outcome = ActionOutcome(
            proposed_action=proposed_action,
            executed_action=executed_action,
            status=status,
            nutrition_gained=nutrition_gained,
            displacement=displacement,
            reward=reward,
            message=reason,
        )
        deltas = {"reward": reward, "nutrition_gained": nutrition_gained,
                  "displacement": displacement}
        deltas.update(extras)
        return outcome, deltas

    def step_physics(self, dt: float) -> None:
        """Advance the legacy primary creature and shared ecology once."""
        self.step_creatures_physics(dt, [self.primary_creature])

    def step_creatures_physics(
        self, dt: float, creatures: List[CreatureState],
        extra_targets: Optional[Dict[str, Entity]] = None,
    ) -> None:
        """Advance each supplied body once, and shared ecology once.

        No primary/current-creature rebinding occurs. Clock/physiology cadence
        is owned by the caller, as in the legacy step_physics path. Optional
        derived extra targets are resolved from one snapshot taken before any
        body moves, so every creature's motor route in this microstep uses the
        same start-of-step target positions; moving peers re-resolve on the
        next microstep.
        """
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("Physics duration must be finite and nonnegative")
        if len({id(creature) for creature in creatures}) != len(creatures):
            raise ValueError("A creature cannot be advanced twice in one physics step")
        combined = self._combined_entities(extra_targets)
        self._step_weather(dt)
        # Honest ecological effect: while the gentle rain is falling, depleted
        # food replenishes and garden plants regrow 1.5x faster.
        regrowth_dt = (dt * self.RAIN_REGROWTH_MULTIPLIER
                       if self.weather_kind == "light_rain" else dt)
        self._step_replenishment(regrowth_dt)
        for creature in creatures:
            self._step_creature_motor(creature, dt, combined)
        self._step_mote(dt)
        self._sync_bramble_balls()
        self._step_toy_physics(dt)
        self._sync_bramble_balls(clear_resting=True)
        self._step_ambient_motes(dt)

    def _step_weather(self, dt: float) -> None:
        """Advance the gentle weather state machine by dt simulated seconds.

        Deterministic under the integer seed: every transition draws kind,
        (optional) intensity and duration from the private `self._weather_rng`
        stream, which never consumes `self.rng`, the ambient stream or any
        controller RNG. The weather fields are world/telemetry state only and
        never enter the neural `Observation`.
        """
        self.weather_remaining_s -= dt
        # A single very large dt may exhaust several consecutive weather
        # windows; each transition grants a fresh [35, 75] s duration, so the
        # loop always terminates.
        while self.weather_remaining_s <= 0.0:
            rng = self._weather_rng
            kind = rng.choices(
                WEATHER_KINDS,
                weights=[self.WEATHER_KIND_WEIGHTS[k] for k in WEATHER_KINDS],
                k=1,
            )[0]
            intensity = (0.0 if kind == "clear"
                         else rng.uniform(*self.WEATHER_INTENSITY_RANGE))
            duration = rng.uniform(*self.WEATHER_DURATION_RANGE)
            self.weather_kind = kind
            self.weather_intensity = intensity
            self.weather_remaining_s = duration

    def weather_view(self) -> Dict[str, Any]:
        """Renderer/telemetry-facing weather snapshot. Never a neural input."""
        return {
            "kind": self.weather_kind,
            "intensity": round(self.weather_intensity, 3),
            "remaining_s": round(max(0.0, self.weather_remaining_s), 1),
        }

    def _play_toy_kind(self, entity: Entity) -> Optional[str]:
        """Catalog play kind of an entity, keyed on observable toy cues only.

        World-side lookup (the simulator may consult its own affordances); it
        never adds a label to `Observation` or to engram features.
        """
        if entity.entity_type != EntityType.TOY:
            return None
        return self.PLAY_TOY_KINDS.get((entity.shape.value, entity.color.value))

    def _is_at_pavilion_listening_spot(self, creature: CreatureState) -> bool:
        """True when a Mochling rests/lingers at the mossy listening pad by the Moon Pavilion."""
        if self.width < 42.0:
            return False
        return (
            abs(creature.position.x - 39.2) <= 4.2
            and creature.position.y >= self.height - 3.2
        )

    def step_conch_tide_motes(self, creatures: List[CreatureState]) -> None:
        """Release a gentle drifting seafoam tide-mote when a Mochling visits the Nautilus Arch.

        Pure world-side benign curiosity event (40s cooldown, 14s lifetime).
        """
        if not self._surface_navigable() or self.topology is None:
            return
        for mid in list(self.conch_tide_motes):
            rec = self.conch_tide_motes[mid]
            age = self.sim_clock - float(rec["t_start"])
            if age < 0.0 or age >= 14.0:
                self.conch_tide_motes.pop(mid, None)
                self.entities.pop(mid, None)
                continue
            ent = self.entities.get(mid)
            if ent is not None:
                nx = max(1.0, min(self.width - 1.0, float(rec["x0"]) + float(rec["vx"]) * age))
                ny = max(1.0, min(self.height - 1.5, float(rec["y0"]) + float(rec["vy"]) * age + 0.35 * math.sin(age * 1.4)))
                ent.position = Vec2D(nx, ny)

        if (self.sim_clock - self._last_conch_mote_sim) < 40.0 or self.conch_tide_motes:
            return
        arch_x, arch_y = 11.0, self.height * 0.55
        for s in self.topology.surfaces.values():
            if not s.is_ramp and s.level == 1 and s.x_start < 18.0:
                arch_x = 0.5 * (s.x_start + s.x_end)
                arch_y = 0.5 * (s.y_start + s.y_end)
                break
        visitor = None
        for cr in creatures:
            if abs(cr.position.x - arch_x) <= 2.8 and abs(cr.position.y - arch_y) <= 2.2:
                visitor = cr
                break
        if visitor is None:
            return
        self._last_conch_mote_sim = self.sim_clock
        self._conch_mote_seq += 1
        mid = f"tide_mote_{self._conch_mote_seq}"
        drift_dir = 1.0 if (self._conch_mote_seq % 2 == 1) else -1.0
        x0 = arch_x
        y0 = max(1.5, arch_y - 1.0)
        self.conch_tide_motes[mid] = {
            "t_start": self.sim_clock,
            "x0": x0,
            "y0": y0,
            "vx": drift_dir * 0.38,
            "vy": -0.06,
        }
        mote_ent = create_toy(
            entity_id=mid,
            position=Vec2D(x0, y0),
            color=ColorType.YELLOW,
            shape=ShapeType.STAR,
            name=mid,
        )
        mote_ent.affordances = replace(mote_ent.affordances, is_movable=False)
        mote_ent.authored = True
        self.entities[mid] = mote_ent

    def _nearest_cushion(self, creature: CreatureState) -> Optional[Entity]:
        """The closest cozy cushion within `CUSHION_REST_RADIUS`, or None."""
        best: Optional[Entity] = None
        best_dist = self.CUSHION_REST_RADIUS
        for entity in self.entities.values():
            if self._play_toy_kind(entity) != "cushion":
                continue
            dist = creature.position.distance_to(entity.position)
            if dist <= best_dist:
                best = entity
                best_dist = dist
        return best

    def _observe_bramble_ball(self, entity_id: str) -> None:
        entity = self.entities.get(entity_id)
        if entity is None or entity_id == self.held_entity_id:
            return
        arch = self.bramblebounce
        if not arch.active or self._play_toy_kind(entity) != "ball":
            return
        if self._surface_navigable():
            # Match TerrariumView._ground_y_at. Floor sections vary slightly
            # in height, and a rolling ball keeps its original elevation.
            floor = min((s.y_start for s in self.topology.surfaces.values()
                         if s.level == 0 and not s.is_ramp
                         and s.x_start <= arch.x <= s.x_end),
                        default=self.height - 1.0)
            if abs(entity.position.y - floor) > 0.9:
                arch.cancel_entity(entity_id)
                return
        arch.observe_ball(entity_id, entity.position.x)

    def _sync_bramble_balls(self, *, clear_resting: bool = False) -> None:
        if not self.bramblebounce.active:
            return
        ball_ids: Set[str] = set()
        for entity_id, entity in self.entities.items():
            if self._play_toy_kind(entity) != "ball":
                continue
            ball_ids.add(entity_id)
            if entity_id != self.held_entity_id:
                self._observe_bramble_ball(entity_id)
                if clear_resting and entity_id not in self.toy_velocities:
                    self.bramblebounce.clear_pusher(entity_id)
        self.bramblebounce.prune(ball_ids)

    def _find_ball_surface(self, pos: Vec2D, prev_y: float):
        """Return the HabitatSurface supporting a ball at `pos`, or None if airborne."""
        if not self._surface_navigable() or self.topology is None:
            return None
        best_surf = None
        best_dy = 0.45
        for surf in self.topology.surfaces.values():
            if not surf.contains_x(pos.x, margin=0.04):
                continue
            sy = surf.get_y_at(pos.x)
            dy = abs(sy - pos.y)
            crossed = (prev_y <= sy + 0.12 and pos.y >= sy - 0.12)
            if dy <= best_dy or crossed:
                # Prefer the closest surface vertically; if tied at a junction, prefer the one
                # whose interior strictly contains pos.x (so balls enter ramps smoothly).
                score = dy - (0.02 if surf.contains_x(pos.x, margin=-0.01) else 0.0)
                if best_surf is None or score < best_dy:
                    best_dy = score
                    best_surf = surf
        return best_surf

    def _step_toy_physics(self, dt: float) -> None:
        """Integrate rolling toy motion (bouncy ball) with surface-following, ramp gravity & wall bounces.

        Deterministic pure function of the recorded velocity, `dt`, topology and
        the world bounds. In layered habitats, rolling balls follow terraces and
        diagonal ramps, accelerate downhill under gravity, and fall/bounce when
        rolling off an upper ledge.
        """
        if not self.toy_velocities:
            return
        min_x, max_x = 0.5, self.width - 0.5
        min_y, max_y = 0.5, self.height - 0.5
        layered = self.use_cozy_world_features and self._surface_navigable()
        for entity_id in list(self.toy_velocities):
            entity = self.entities.get(entity_id)
            velocity = self.toy_velocities[entity_id]
            if entity is None:
                self.toy_velocities.pop(entity_id, None)
                continue
            prev_pos = entity.position
            if not layered:
                if velocity.norm() <= 1e-9:
                    self.toy_velocities.pop(entity_id, None)
                    continue
                new_x = prev_pos.x + velocity.x * dt
                new_y = prev_pos.y + velocity.y * dt
                if new_x <= min_x:
                    new_x = min_x
                    velocity = Vec2D(-velocity.x * self.BALL_RESTITUTION, velocity.y)
                elif new_x >= max_x:
                    new_x = max_x
                    velocity = Vec2D(-velocity.x * self.BALL_RESTITUTION, velocity.y)
                if new_y <= min_y:
                    new_y = min_y
                    velocity = Vec2D(velocity.x, -velocity.y * self.BALL_RESTITUTION)
                elif new_y >= max_y:
                    new_y = max_y
                    velocity = Vec2D(velocity.x, -velocity.y * self.BALL_RESTITUTION)
                speed = velocity.norm()
                if speed > 1e-9:
                    velocity = velocity * max(0.0, 1.0 - self.BALL_ROLL_FRICTION_PER_S * dt)
                if velocity.norm() < self.BALL_REST_SPEED:
                    self.toy_velocities.pop(entity_id, None)
                    entity.position = Vec2D(new_x, new_y)
                    continue
                self.toy_velocities[entity_id] = velocity
                entity.position = Vec2D(new_x, new_y)
                continue

            # Layered habitat: follow surfaces/ramps and apply gravity on ramps & in open air.
            vx, vy = velocity.x, velocity.y
            new_x = prev_pos.x + vx * dt
            if new_x <= min_x:
                new_x = min_x
                vx = -vx * self.BALL_RESTITUTION
            elif new_x >= max_x:
                new_x = max_x
                vx = -vx * self.BALL_RESTITUTION

            # Predict tentative y before checking surface support.
            tentative_y = prev_pos.y + vy * dt
            surf = self._find_ball_surface(Vec2D(new_x, tentative_y), prev_pos.y)

            if surf is not None:
                surf_y = surf.get_y_at(new_x)
                if surf.is_ramp:
                    dx_s = max(1e-6, surf.x_end - surf.x_start)
                    slope = (surf.y_end - surf.y_start) / dx_s
                    # Downhill acceleration along inclined plane (y increases downward).
                    ax = self.BALL_GRAVITY * slope / (1.0 + slope * slope)
                    vx = (vx + ax * dt) * max(0.0, 1.0 - self.BALL_ROLL_FRICTION_PER_S * dt)
                    vx = max(-self.BALL_MAX_SPEED, min(self.BALL_MAX_SPEED, vx))
                    vy = vx * slope
                    new_y = surf_y
                else:
                    # Flat terrace: stay smoothly planted on the surface.
                    new_y = surf_y
                    vy = 0.0
                    vx = vx * max(0.0, 1.0 - self.BALL_ROLL_FRICTION_PER_S * dt)
            else:
                # Airborne (rolled off a ledge): fall under gravity until hitting a lower surface.
                vy = min(self.BALL_MAX_SPEED, vy + self.BALL_GRAVITY * dt)
                new_y = prev_pos.y + vy * dt
                # Check if we crossed any surface while falling.
                landed = None
                landed_y = max_y
                for s in self.topology.surfaces.values():
                    if not s.contains_x(new_x, margin=0.04):
                        continue
                    sy = s.get_y_at(new_x)
                    if prev_pos.y <= sy + 0.12 and new_y >= sy:
                        if sy < landed_y:
                            landed_y = sy
                            landed = s
                if landed is not None:
                    new_y = landed_y
                    if landed.is_ramp:
                        dx_s = max(1e-6, landed.x_end - landed.x_start)
                        slope = (landed.y_end - landed.y_start) / dx_s
                        vy = vx * slope
                    elif vy > 1.2:
                        vy = -vy * 0.35
                    else:
                        vy = 0.0
                elif new_y >= max_y:
                    new_y = max_y
                    vy = -vy * self.BALL_RESTITUTION if abs(vy) > 0.6 else 0.0
                elif new_y <= min_y:
                    new_y = min_y
                    vy = -vy * self.BALL_RESTITUTION

            new_vel = Vec2D(vx, vy)
            on_flat = (surf is not None and not surf.is_ramp and abs(vy) <= 1e-6)
            if on_flat and abs(vx) < self.BALL_REST_SPEED:
                self.toy_velocities.pop(entity_id, None)
                entity.position = Vec2D(new_x, new_y)
                continue
            self.toy_velocities[entity_id] = new_vel
            entity.position = Vec2D(new_x, new_y)

    def _ambient_event(self, index: int) -> Dict[str, float]:
        """Parameters of ambient event `index`, drawn lazily in strict order.

        Pure function of (seed, index): the dedicated ambient stream never
        touches `self.rng`, so the ecology RNG sequence is identical with and
        without ambient events, and a restored save replays exactly the same
        schedule (it only needs the persisted `sim_clock`).
        """
        while len(self._ambient_events) <= index:
            rng = self._ambient_rng
            prev_start = self._ambient_events[-1]["t_start"] if self._ambient_events else 0.0
            self._ambient_events.append({
                "t_start": prev_start + rng.uniform(
                    self.FIREFLY_MIN_INTERVAL_S, self.FIREFLY_MAX_INTERVAL_S),
                "x0": rng.uniform(4.0, self.width - 4.0),
                "y0": rng.uniform(self.height * 0.35, self.height * 0.65),
                "vx": (1.0 if rng.random() < 0.5 else -1.0) * rng.uniform(0.15, 0.45),
                "vy": rng.uniform(-0.12, 0.12),
            })
        return self._ambient_events[index]

    def _active_ambient_events(self) -> Dict[str, Dict[str, float]]:
        """Motes in flight at `sim_clock`, keyed by their entity id."""
        active: Dict[str, Dict[str, float]] = {}
        if not self.ambient_events_enabled:
            return active
        index = 0
        while True:
            event = self._ambient_event(index)
            if event["t_start"] > self.sim_clock:
                break
            elapsed = self.sim_clock - event["t_start"]
            if elapsed < self.FIREFLY_LIFETIME_S:
                active[f"{self.AMBIENT_MOTE_ID_PREFIX}{index}"] = {
                    "x": min(max(event["x0"] + event["vx"] * elapsed, 0.5), self.width - 0.5),
                    "y": min(max(event["y0"] + event["vy"] * elapsed, 0.5), self.height - 0.5),
                    "vx": event["vx"],
                    "vy": event["vy"],
                    "time_left": self.FIREFLY_LIFETIME_S - elapsed,
                }
            index += 1
        return active

    def _step_ambient_motes(self, dt: float) -> None:
        """Deterministic drifting firefly / sun-mote micro-events.

        The event stream is a pure function of (seed, sim_clock): every step
        reconciles the live entities to that stream. Identical seeds
        reproduce identical events, and a save/load mid-flight reconciles
        exactly: a restored entity table is re-adopted at the same ids and
        positions, and an orphan the schedule no longer owns (a mote whose
        lifetime elapsed while saved) fades out deterministically.
        """
        active = self._active_ambient_events()
        # 1. Orphan cleanup: prefix entities the schedule does not own right
        #    now (a restored save's leftover after its lifetime elapsed).
        orphans = [
            entity_id for entity_id in self.entities
            if entity_id.startswith(self.AMBIENT_MOTE_ID_PREFIX)
            and entity_id not in active
        ]
        if orphans:
            self._expire_ambient_motes(set(orphans))
        # 2. Drop live records for events that ended.
        ended = [entity_id for entity_id in self.ambient_motes if entity_id not in active]
        if ended:
            self._expire_ambient_motes(set(ended))
        # 3. Create or update the in-flight motes: every ~45-75 simulated
        #    seconds a glowing yellow star drifts through the mid-canopy
        #    for ~12 s, then fades out.
        for entity_id, mote in active.items():
            position = Vec2D(mote["x"], mote["y"])
            entity = self.entities.get(entity_id)
            if entity is None:
                entity = create_toy(
                    entity_id=entity_id,
                    position=position,
                    color=ColorType.YELLOW,
                    shape=ShapeType.STAR,
                    name=entity_id,
                )
                # A transient ambient phenomenon is not baseline population
                # content: neither edible, nor movable, nor counted by the
                # food cap.
                entity.affordances = replace(entity.affordances, is_movable=False)
                entity.authored = True
                self.entities[entity_id] = entity
            else:
                entity.position = position
            self.ambient_motes[entity_id] = {
                "vx": mote["vx"],
                "vy": mote["vy"],
                "time_left": mote["time_left"],
            }

    def _expire_ambient_motes(self, entity_ids: Set[str]) -> None:
        if not entity_ids:
            return
        self._drop_entity_references(entity_ids)
        for entity_id in entity_ids:
            self.entities.pop(entity_id, None)
            self.ambient_motes.pop(entity_id, None)

    def _step_replenishment(self, dt: float) -> None:
        # 0. Garden regrowth. Called once per shared physics microstep, exactly like the
        #    replenishment timers below, so regrowth advances once regardless of how many
        #    creatures act in this world and is independent of client frame rate.
        if self.garden is not None:
            self.garden.advance(self, dt)
        # 1. Update replenishment timers
        for item in list(self.replenishment_queue):
            item["time_left"] = max(0.0, item["time_left"] - dt)
            # The cap protects the baseline population. Authored scenario food is an
            # extra slot by design, so it replenishes even when the baseline is full;
            # baseline food keeps the historical cap.
            baseline = sum(1 for entity in self.entities.values() if not entity.authored)
            if item["time_left"] <= 0.0 and (item.get("authored") or baseline < 8):
                self._spawn_replenished_entity(item)
                self.replenishment_queue.remove(item)

    def _step_creature_motor(
        self, creature: CreatureState, dt: float,
        targets: Optional[Dict[str, Entity]] = None,
    ) -> None:
        # 2. Continuous motor integration. `targets` is the combined
        # world-object + derived-peer snapshot resolved by the caller.
        targets = self.entities if targets is None else targets
        if creature.motor_mode == "walking" and creature.motor_target_id:
            if creature.motor_target_id in targets:
                target = targets[creature.motor_target_id]
                dist = creature.position.distance_to(target.position)
                if within_contact(dist, self.contact_distance):
                    # Reached contact distance
                    creature.motor_mode = "stopped"
                    creature.motor_velocity = Vec2D(0.0, 0.0)
                elif self._surface_navigable():
                    # Refresh a route when its target moves, including peers.
                    target_surface = self.topology.find_surface_at(target.position)
                    goal = target_surface.project_point(target.position) if target_surface else target.position
                    route_stale = (creature.current_waypoints and
                                   creature.current_waypoints[-1][1].distance_to(goal) > 1e-6)
                    if route_stale or not creature.current_waypoints or creature.current_waypoint_idx >= len(creature.current_waypoints):
                        creature.current_waypoints = self.topology.find_path(creature.position, target.position)
                        creature.current_waypoint_idx = 0

                    if creature.current_waypoints and creature.current_waypoint_idx < len(creature.current_waypoints):
                        initial_pos = creature.position
                        remaining_budget = self.walk_speed * dt
                        reached_target = False

                        while remaining_budget > 1e-7 and creature.current_waypoint_idx < len(creature.current_waypoints):
                            # Target contact check at current position
                            if within_contact(creature.position.distance_to(target.position), self.contact_distance):
                                creature.motor_mode = "stopped"
                                reached_target = True
                                break

                            surf_id, wp_pos = creature.current_waypoints[creature.current_waypoint_idx]
                            surf = self.topology.get_surface(surf_id)

                            disp = wp_pos - creature.position
                            dist_to_wp = disp.norm()

                            # If already at or past the waypoint (numerical tolerance)
                            if dist_to_wp <= 1e-6:
                                if creature.current_waypoint_idx < len(creature.current_waypoints) - 1:
                                    creature.current_waypoint_idx += 1
                                    continue
                                else:
                                    creature.motor_mode = "stopped"
                                    reached_target = True
                                    break

                            if dist_to_wp <= remaining_budget:
                                # Creature walks all the way to this waypoint within this physics step
                                creature.position = wp_pos
                                if dist_to_wp > 1e-6:
                                    creature.heading = math.atan2(disp.y, disp.x)
                                remaining_budget -= dist_to_wp
                                if creature.current_waypoint_idx < len(creature.current_waypoints) - 1:
                                    creature.current_waypoint_idx += 1
                                    # Continue traversing to next waypoint with remaining budget
                                else:
                                    creature.motor_mode = "stopped"
                                    reached_target = True
                                    break
                            else:
                                # Spend all remaining budget towards wp_pos along the surface
                                step_dir = disp.normalized()
                                candidate_pos = creature.position + step_dir * remaining_budget
                                if surf:
                                    cx = surf.clamp_x(candidate_pos.x)
                                    cy = surf.get_y_at(cx)
                                    clamped_cand = Vec2D(cx, cy)
                                    # Bound Euclidean step length to remaining_budget
                                    cand_step = creature.position.distance_to(clamped_cand)
                                    if cand_step > remaining_budget + 1e-7:
                                        cdisp = clamped_cand - creature.position
                                        if cdisp.norm() > 1e-6:
                                            clamped_cand = creature.position + cdisp.normalized() * remaining_budget
                                    creature.position = clamped_cand
                                else:
                                    creature.position = candidate_pos
                                creature.heading = math.atan2(disp.y, disp.x)
                                remaining_budget = 0.0
                                break

                        # Authoritative velocity calculated from total displacement across the step:
                        actual_disp = creature.position - initial_pos
                        creature.motor_velocity = actual_disp / dt if dt > 0 else Vec2D(0.0, 0.0)
                        if reached_target or within_contact(creature.position.distance_to(target.position), self.contact_distance):
                            creature.motor_mode = "stopped"
                            creature.motor_velocity = Vec2D(0.0, 0.0)
                    else:
                        creature.motor_mode = "stopped"
                        creature.motor_velocity = Vec2D(0.0, 0.0)
                else:
                    initial_pos = creature.position
                    disp = target.position - creature.position
                    creature.heading = creature.position.angle_to(target.position)
                    step_dist = min(self.walk_speed * dt, dist - self.contact_distance)
                    step_dist = max(0.0, step_dist)
                    if step_dist > 1e-6 and dist > 1e-6:
                        step_vec = disp.normalized() * step_dist
                        creature.position = (creature.position + step_vec).clamp(0.5, self.width - 0.5, 0.5, self.height - 0.5)
                        creature.motor_velocity = (creature.position - initial_pos) / dt if dt > 0 else Vec2D(0.0, 0.0)
                    else:
                        creature.motor_mode = "stopped"
                        creature.motor_velocity = Vec2D(0.0, 0.0)
            else:
                creature.motor_mode = "stopped"
                creature.motor_target_id = None
                creature.motor_velocity = Vec2D(0.0, 0.0)

        elif creature.motor_mode == "retreating" and creature.motor_target_id:
            if creature.motor_target_id in targets:
                target = targets[creature.motor_target_id]
                initial_pos = creature.position
                budget = self.walk_speed * dt
                if self._surface_navigable():
                    surf = self.topology.find_surface_at(creature.position)
                    if surf:
                        surf_dx = surf.x_end - surf.x_start
                        surf_dy = surf.y_end - surf.y_start
                        surf_len = math.hypot(surf_dx, surf_dy)
                        if surf_len > 1e-6:
                            ux = surf_dx / surf_len
                            uy = surf_dy / surf_len
                            cand1 = Vec2D(creature.position.x + ux * budget, creature.position.y + uy * budget)
                            cand2 = Vec2D(creature.position.x - ux * budget, creature.position.y - uy * budget)
                            c1_x = surf.clamp_x(cand1.x)
                            c1_y = surf.get_y_at(c1_x)
                            p1 = Vec2D(c1_x, c1_y)
                            c2_x = surf.clamp_x(cand2.x)
                            c2_y = surf.get_y_at(c2_x)
                            p2 = Vec2D(c2_x, c2_y)

                            d1 = p1.distance_to(target.position)
                            d2 = p2.distance_to(target.position)
                            cur_dist = creature.position.distance_to(target.position)

                            best_p = p1 if d1 >= d2 else p2
                            best_dist = max(d1, d2)

                            if best_dist > cur_dist:
                                actual_step = creature.position.distance_to(best_p)
                                if actual_step > budget + 1e-7:
                                    step_dir = (best_p - creature.position).normalized()
                                    best_p = creature.position + step_dir * budget
                                creature.position = best_p
                                actual_disp = creature.position - initial_pos
                                creature.motor_velocity = actual_disp / dt if dt > 0 else Vec2D(0.0, 0.0)
                                if actual_disp.norm() > 1e-6:
                                    creature.heading = math.atan2(actual_disp.y, actual_disp.x)
                            else:
                                creature.motor_velocity = Vec2D(0.0, 0.0)
                                creature.motor_mode = "stopped"
                        else:
                            creature.motor_velocity = Vec2D(0.0, 0.0)
                    else:
                        creature.motor_velocity = Vec2D(0.0, 0.0)
                else:
                    disp = creature.position - target.position
                    dist = disp.norm()
                    if dist > 1e-6:
                        step_vec = disp.normalized() * (self.walk_speed * dt)
                        creature.position = (creature.position + step_vec).clamp(0.5, self.width - 0.5, 0.5, self.height - 0.5)
                        creature.motor_velocity = (creature.position - initial_pos) / dt if dt > 0 else Vec2D(0.0, 0.0)
                    else:
                        creature.motor_velocity = Vec2D(0.0, 0.0)
            else:
                creature.motor_mode = "stopped"
                creature.motor_target_id = None
                creature.motor_velocity = Vec2D(0.0, 0.0)

        else:
            creature.motor_mode = "stopped"
            creature.motor_velocity = Vec2D(0.0, 0.0)

    def _step_mote(self, dt: float) -> None:
        # 3. Autonomous moving stimulus integration (slow wandering mote)
        if "wandering_mote" in self.entities:
            mote = self.entities["wandering_mote"]
            new_x = mote.position.x + self.mote_velocity.x * dt
            new_y = mote.position.y + self.mote_velocity.y * dt
            vx, vy = self.mote_velocity.x, self.mote_velocity.y
            if self._surface_navigable():
                min_x, max_x = (2.0, self.width - 2.0)
                min_y, max_y = (2.0, self.height - 2.0)
            else:
                min_x, max_x = (1.0, self.width - 1.0)
                min_y, max_y = (1.0, self.height - 1.0)
            if new_x <= min_x:
                new_x = min_x
                vx = abs(vx)
            elif new_x >= max_x:
                new_x = max_x
                vx = -abs(vx)
            if new_y <= min_y:
                new_y = min_y
                vy = abs(vy)
            elif new_y >= max_y:
                new_y = max_y
                vy = -abs(vy)
            self.mote_velocity = Vec2D(vx, vy)
            mote.position = Vec2D(new_x, new_y)

    def get_current_motor_route(self, creature: Optional[CreatureState] = None) -> List[str]:
        """Return list of surface IDs in active navigation route for telemetry."""
        waypoints = self.current_waypoints if creature is None else creature.current_waypoints
        idx = self.current_waypoint_idx if creature is None else creature.current_waypoint_idx
        if not waypoints:
            return []
        return [surf_id for surf_id, _ in waypoints[idx:]]

    def count_novel_stimuli(
        self, creature: Optional[CreatureState] = None,
        extra_targets: Optional[Dict[str, Entity]] = None,
    ) -> int:
        """Count newly perceived entities within sensory range (event-based novelty).

        Optional derived peer views count under the same once-only novelty
        rule; the default is legacy-identical.
        """
        creature = creature if creature is not None else self.primary_creature
        novel_count = 0
        check_los = self.use_line_of_sight and self._surface_navigable() and self.topology is not None
        for e_id, ent in self._combined_entities(extra_targets).items():
            dist = creature.position.distance_to(ent.position)
            if dist <= self.view_distance and e_id not in creature.seen_entity_ids:
                if check_los and not self.topology.has_line_of_sight(creature.position, ent.position):
                    continue
                novel_count += 1
                creature.seen_entity_ids.add(e_id)
        return novel_count

    def is_in_nest(self, creature: Optional[CreatureState] = None) -> bool:
        """Return True if creature position is currently within nest zone radius."""
        creature = creature if creature is not None else self.primary_creature
        return creature.position.distance_to(self.nest_pos) <= self.nest_radius

    def apply_circadian_rest(
        self, action_verb: str, deltas: Dict[str, float], sim_time: float,
        *, creature: Optional[CreatureState] = None,
        resting_in_place: bool = False,
        sleep_eligible: bool = True,
    ) -> None:
        """Apply deterministic circadian rest dynamics for one cognitive tick.

        Sleeping is a functional rest label: night + inside nest + WAIT verb.
        While sleeping, fatigue recovers faster (physiological sleep bonus),
        and after SLEEP_CONSOLIDATION_TICKS consecutive sleeping ticks exactly
        one sleep-consolidation flag fires (consumed by the session, which
        then calls EngramMemoryBank.sleep_consolidate()).

        `resting_in_place` extends the label for the cozy-v1/cozy-v2 care
        profiles only: the caller passes it True exactly while the creature is in
        an ACTIVE body fatigue-rest episode, in which case a night WAIT sleeps
        where the creature is (benign habitat) without forced travel. The
        extension defaults to off; the nest still gives its ordinary recovery
        bonus. This is world/physiology logic only; it adds no neural inputs
        and no affinity or sentience claim.

        `sleep_eligible` defaults to True and exists for the cozy-v2 energy
        exhaustion gate: a body-imposed exhaustion WAIT must never be credited
        as sleep, must never count toward SLEEP_CONSOLIDATION_TICKS and must not
        manufacture memory consolidation. Passing False forces the tick to be
        non-sleeping and resets the consecutive-sleep streak, so a streak is
        never composed of a mix of genuine and body-imposed ticks. Genuine sleep
        for a non-exhausted creature is untouched.
        """
        creature = creature if creature is not None else self.primary_creature
        # The due flag describes THIS tick's transition only; the session
        # consumes it within the same cognitive tick. Clearing it first keeps
        # the signal from going stale in standalone step_simulation usage
        # (where no session exists to consume it).
        creature.sleep_consolidation_due = False
        sleeping = (
            sleep_eligible
            and is_night(sim_time, self.day_length)
            and (resting_in_place or self.is_in_nest(creature))
            and action_verb == ActionVerb.WAIT.value
        )
        creature.is_sleeping = sleeping
        if sleeping:
            if creature.body_state.fatigue > 0.0:
                extra_recovery = creature.physiology.fatigue_recovery * SLEEP_RECOVERY_NIGHT_BONUS
                new_fatigue = max(0.0, creature.body_state.fatigue - extra_recovery)
                actual_recovery = creature.body_state.fatigue - new_fatigue
                creature.body_state = BodyState(
                    energy=creature.body_state.energy,
                    hunger=creature.body_state.hunger,
                    fatigue=new_fatigue,
                    curiosity=creature.body_state.curiosity,
                )
                deltas["delta_fatigue"] = deltas.get("delta_fatigue", 0.0) - actual_recovery
            creature.sleep_ticks += 1
            if creature.sleep_ticks == SLEEP_CONSOLIDATION_TICKS:
                creature.sleep_consolidation_due = True
                creature.sleep_episode_count += 1
        else:
            creature.sleep_ticks = 0

        # WS-3 cozy cushion: resting (a WAIT tick, or an active body rest
        # episode) within reach of a soft green square pad recovers fatigue
        # 15% faster. This is authored world comfort applied to the body by
        # the habitat (the brain still only ever observes the result); it adds
        # no neural input and claims nothing about how resting "feels".
        resting_now = (
            action_verb == ActionVerb.WAIT.value
            or bool(getattr(creature, "is_resting", False))
        )
        if resting_now and creature.body_state.fatigue > 0.0 \
                and (
                    self._nearest_cushion(creature) is not None
                    or (self.use_cozy_world_features and self._is_at_pavilion_listening_spot(creature))
                ):
            bonus = self.CUSHION_REST_BONUS * creature.physiology.fatigue_recovery
            new_fatigue = max(0.0, creature.body_state.fatigue - bonus)
            actual_recovery = creature.body_state.fatigue - new_fatigue
            if actual_recovery > 0.0:
                creature.body_state = BodyState(
                    energy=creature.body_state.energy,
                    hunger=creature.body_state.hunger,
                    fatigue=new_fatigue,
                    curiosity=creature.body_state.curiosity,
                )
                deltas["delta_fatigue"] = deltas.get("delta_fatigue", 0.0) - actual_recovery

    def step_simulation(
        self, proposed_action: Action, dt_physics: float = 0.4
    ) -> Tuple[Observation, ActionOutcome, Dict[str, float]]:
        """Advance habitat simulation by one cognitive tick and evolve working interaction state."""
        prev_obs = self.get_observation()

        # 1. Apply cognitive action
        outcome, action_deltas = self.apply_cognitive_action(proposed_action)

        # 2. Physics integration over dt_physics (microsteps of 0.05s)
        micro_dt = 0.05
        steps = max(1, int(round(dt_physics / micro_dt)))
        for _ in range(steps):
            self.step_physics(micro_dt)

        # 3. Novel stimuli count (event-oriented)
        novel_count = self.count_novel_stimuli()

        # 4. Physiology engine step ONCE per cognitive tick with nest recovery
        in_nest = self.is_in_nest()
        self.body_state, phys_deltas = self.physiology.step(
            current=self.body_state,
            action_verb=outcome.executed_action.verb.value,
            nutrition_gained=outcome.nutrition_gained,
            novel_stimuli_count=novel_count,
            in_nest=in_nest,
        )
        deltas = {**action_deltas, **phys_deltas}

        # 4b. Deterministic circadian rest dynamics (day/night sleep rhythm)
        self.sim_clock += dt_physics
        self.apply_circadian_rest(
            action_verb=outcome.executed_action.verb.value,
            deltas=deltas,
            sim_time=self.sim_clock,
        )

        self.tick += 1
        new_obs = self.get_observation(attended_target_id=outcome.executed_action.target_id)

        # 5. Update working interaction state
        target_id = proposed_action.target_id or outcome.executed_action.target_id
        target_entity = next((e for e in prev_obs.perceived_entities if e.id == target_id), None)
        is_contact = any(within_contact(e.distance, self.contact_distance) for e in new_obs.perceived_entities)

        self.working_state = update_working_state(
            current=self.working_state,
            proposed_action=proposed_action,
            executed_action=outcome.executed_action,
            outcome_status=outcome.status,
            target_entity=target_entity,
            is_at_contact=is_contact,
        )

        # 6. Caretaker touch reaction (subtle physiological calming / gentle novelty)
        if self.is_caretaker_touching:
            c_dist = self.creature_pos.distance_to(self.caretaker_pos)
            if c_dist <= 1.5:
                deltas["delta_curiosity"] = deltas.get("delta_curiosity", 0.0) + 0.02
                deltas["delta_fatigue"] = deltas.get("delta_fatigue", 0.0) - 0.01
                new_curiosity = min(1.0, max(0.0, self.body_state.curiosity + 0.02))
                new_fatigue = min(1.0, max(0.0, self.body_state.fatigue - 0.01))
                self.body_state = BodyState(
                    energy=self.body_state.energy,
                    hunger=self.body_state.hunger,
                    fatigue=new_fatigue,
                    curiosity=new_curiosity,
                )

        evolved_obs = self.get_observation(attended_target_id=outcome.executed_action.target_id)
        return evolved_obs, outcome, deltas

    def step(self, proposed_action: Action) -> Tuple[Observation, ActionOutcome, Dict[str, float]]:
        """Override ToyWorld.step to route through TerrariumHabitat's simulation step."""
        return self.step_simulation(proposed_action)
