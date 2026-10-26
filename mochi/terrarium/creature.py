"""Per-creature embodied state for the terrarium.

A `CreatureState` owns exactly one creature's physical runtime: position,
heading, body/physiology, motor route and working interaction state, novelty
bookkeeping, and circadian rest state. It deliberately holds no brain, no
memory bank and no world state: shared entities, topology, the day clock,
replenishment ecology and caretaker coordinates remain world-level, owned by
`TerrariumHabitat`.

This is the ownership seam for the October 28 two-creature demo. Future
slices add additional `CreatureState` instances inside one shared world; they
must never swap a global "current creature" or duplicate the world.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState, PhysiologyEngine
from mochi.perception.working_state import WorkingInteractionState

DEFAULT_START_POS = Vec2D(3.5, 3.5)
DEFAULT_BODY_STATE = BodyState(energy=0.55, hunger=0.75, fatigue=0.15, curiosity=0.60)


@dataclass
class CreatureState:
    """Mutable embodied state of a single creature (one actor in a shared world).

    All fields are per-creature. The physiology engine instance is co-owned
    here so future individuals can carry inherited physiological parameters;
    the world never mutates these fields except through validated actions and
    deterministic dynamics.
    """

    position: Vec2D = field(default_factory=lambda: Vec2D(DEFAULT_START_POS.x, DEFAULT_START_POS.y))
    heading: float = 0.0
    body_state: BodyState = field(default_factory=lambda: BodyState(
        energy=DEFAULT_BODY_STATE.energy,
        hunger=DEFAULT_BODY_STATE.hunger,
        fatigue=DEFAULT_BODY_STATE.fatigue,
        curiosity=DEFAULT_BODY_STATE.curiosity,
    ))
    physiology: PhysiologyEngine = field(default_factory=PhysiologyEngine)
    working_state: WorkingInteractionState = field(default_factory=WorkingInteractionState)

    # Locomotion & motor route state
    motor_mode: str = "stopped"  # "stopped", "walking", "retreating"
    motor_target_id: Optional[str] = None
    motor_velocity: Vec2D = field(default_factory=lambda: Vec2D(0.0, 0.0))
    current_waypoints: List[Tuple[str, Vec2D]] = field(default_factory=list)
    current_waypoint_idx: int = 0

    # Novelty bookkeeping (entities this creature has perceived/inspected)
    seen_entity_ids: Set[str] = field(default_factory=set)
    inspected_entity_ids: Set[str] = field(default_factory=set)

    # Circadian rest state (per-creature; the day clock itself is world-level)
    sleep_ticks: int = 0
    sleep_episode_count: int = 0
    is_sleeping: bool = False
    sleep_consolidation_due: bool = False

    # Body fatigue rest reflex (cozy-v1 care profile only). `is_resting` is a
    # functional body-gate label: while True the world executes typed WAIT
    # (ActionStatus.PHYSIOLOGICAL_REST) regardless of the neural proposal.
    is_resting: bool = False
    rest_ticks: int = 0

    # Nonlethal energy exhaustion (cozy-v2 care profile only). `is_exhausted` is
    # a functional body-capacity label: while True the world executes typed
    # WAIT (ActionStatus.PHYSIOLOGICAL_EXHAUSTION) regardless of the neural
    # proposal, and the body gains a slow authored passive recovery. The
    # creature keeps its identity, memory bank, brain context and lineage.
    is_exhausted: bool = False
    exhausted_ticks: int = 0
