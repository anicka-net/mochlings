"""Ownership-extraction tests: per-creature state in CreatureState, world state in the habitat.

Covers the October 28 demo slice A: TerrariumHabitat keeps shared world state
(entities, topology, day clock, replenishment, caretaker) while all embodied
per-creature state (position/heading/body/physiology/motor/working/novelty/
sleep) lives in a CreatureState container accessed through explicit
forwarding properties. No fake second actor is constructed here.
"""

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.perception.working_state import WorkingInteractionState
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.persistence import TerrariumSaveManager


def _fresh_habitat(seed: int = 42, profile: str = TerrariumHabitat.PROFILE_FLAT_DEBUG) -> TerrariumHabitat:
    hab = TerrariumHabitat(seed=seed, profile=profile)
    hab.reset(seed=seed)
    return hab


def test_legacy_names_are_forwarding_properties_not_storage():
    """Legacy single-creature attributes are views on the CreatureState container."""
    hab = _fresh_habitat()
    assert isinstance(hab.primary_creature, CreatureState)
    # The embodied fields no longer live directly in the habitat __dict__;
    # they are stored exactly once, on the creature.
    for field in ("creature_pos", "creature_heading", "body_state", "physiology",
                  "working_state", "motor_mode", "motor_target_id", "motor_velocity",
                  "current_waypoints", "current_waypoint_idx", "seen_entity_ids",
                  "inspected_entity_ids", "sleep_ticks", "sleep_episode_count",
                  "is_sleeping", "sleep_consolidation_due"):
        assert field not in vars(hab)
        assert hasattr(hab, field)


def test_forwarding_is_bidirectionally_consistent():
    """Writes through legacy names reach the container and vice versa."""
    hab = _fresh_habitat()

    # Habitat -> creature
    hab.creature_pos = Vec2D(7.5, 6.5)
    assert hab.primary_creature.position == Vec2D(7.5, 6.5)
    hab.creature_heading = 2.25
    hab.body_state = BodyState(energy=0.3, hunger=0.9, fatigue=0.4, curiosity=0.7)
    hab.motor_mode = "walking"
    hab.motor_target_id = "red_berry"
    hab.motor_velocity = Vec2D(0.4, -0.2)
    hab.sleep_ticks = 5
    hab.is_sleeping = True

    # Creature -> habitat
    assert hab.primary_creature.heading == pytest.approx(2.25)
    assert hab.primary_creature.body_state.hunger == pytest.approx(0.9)
    assert hab.primary_creature.motor_mode == "walking"
    assert hab.primary_creature.motor_target_id == "red_berry"
    assert hab.primary_creature.motor_velocity == Vec2D(0.4, -0.2)
    assert hab.primary_creature.sleep_ticks == 5
    assert hab.primary_creature.is_sleeping is True

    # Direct container mutation is visible through the legacy names
    hab.primary_creature.position = Vec2D(1.5, 2.5)
    assert hab.creature_pos == Vec2D(1.5, 2.5)
    hab.primary_creature.motor_mode = "stopped"
    assert hab.motor_mode == "stopped"
    hab.primary_creature.sleep_consolidation_due = True
    assert hab.sleep_consolidation_due is True


def test_mutable_collections_are_live_and_independent():
    """Novelty sets and working state are the creature's own objects; reassignment rebinds."""
    hab = _fresh_habitat()

    # Getters return the live per-creature object, so in-place mutation is consistent
    assert hab.seen_entity_ids is hab.primary_creature.seen_entity_ids
    assert hab.inspected_entity_ids is hab.primary_creature.inspected_entity_ids
    assert hab.working_state is hab.primary_creature.working_state
    assert hab.current_waypoints is hab.primary_creature.current_waypoints

    hab.seen_entity_ids.add("red_berry")
    assert "red_berry" in hab.primary_creature.seen_entity_ids
    hab.primary_creature.inspected_entity_ids.add("blue_star")
    assert "blue_star" in hab.inspected_entity_ids

    # Reassignment through the legacy name rebinds the container's collection
    hab.seen_entity_ids = {"green_herb"}
    assert hab.primary_creature.seen_entity_ids == {"green_herb"}
    ws = WorkingInteractionState()
    hab.working_state = ws
    assert hab.primary_creature.working_state is ws

    # Individual containers do not alias their mutable state or physiology.
    first, second = CreatureState(), CreatureState()
    assert first.physiology is not second.physiology
    assert first.working_state is not second.working_state
    first.current_waypoints.append(("surface", Vec2D(1, 2)))
    first.seen_entity_ids.add("observed")
    first.inspected_entity_ids.add("inspected")
    assert second.current_waypoints == []
    assert second.seen_entity_ids == set()
    assert second.inspected_entity_ids == set()

    # Two habitats never share creature state or world collections
    other = _fresh_habitat(seed=99)
    other.seen_entity_ids.add("nest")
    assert "nest" not in hab.primary_creature.seen_entity_ids
    assert hab.entities is not other.entities
    assert hab.primary_creature is not other.primary_creature


def test_creature_container_holds_no_world_state():
    """World ownership stays in the habitat; the creature container is purely embodied state."""
    hab = _fresh_habitat()
    creature = hab.primary_creature
    assert not hasattr(creature, "entities")
    assert not hasattr(creature, "topology")
    assert not hasattr(creature, "caretaker_pos")
    assert not hasattr(creature, "replenishment_queue")
    assert not hasattr(creature, "sim_clock")

    # Shared world state lives exactly once on the habitat
    assert hab.sim_clock == 0.0
    assert "red_berry" in hab.entities


def test_reset_restores_creature_defaults_and_keeps_identity():
    """World reset restores fresh creature state on the same container instance."""
    hab = _fresh_habitat()
    creature_before = hab.primary_creature
    hab.creature_pos = Vec2D(9.0, 9.0)
    hab.motor_mode = "walking"
    hab.motor_target_id = "red_berry"
    hab.motor_velocity = Vec2D(1.0, 1.0)
    hab.sleep_ticks = 9
    hab.is_sleeping = True
    hab.seen_entity_ids.add("red_berry")
    hab.inspected_entity_ids.add("yellow_rock")

    hab.reset(seed=42)

    assert hab.primary_creature is creature_before  # container identity is stable
    assert hab.creature_pos == Vec2D(3.5, 3.5)
    assert hab.creature_heading == 0.0
    assert hab.body_state == BodyState(energy=0.55, hunger=0.75, fatigue=0.15, curiosity=0.60)
    assert hab.motor_mode == "stopped"
    assert hab.motor_target_id is None
    assert hab.motor_velocity == Vec2D(0.0, 0.0)
    assert hab.current_waypoints == []
    assert hab.current_waypoint_idx == 0
    assert hab.sleep_ticks == 0
    assert hab.is_sleeping is False
    assert hab.sleep_consolidation_due is False
    assert hab.seen_entity_ids == set()
    assert hab.inspected_entity_ids == set()
    assert hab.working_state == WorkingInteractionState()


def test_physics_and_replenishment_use_creature_state_once():
    """Walking moves the container's position; eating consumes the shared entity exactly once."""
    hab = _fresh_habitat()
    hab.step_simulation(Action(verb=ActionVerb.APPROACH, target_id="red_berry"))
    assert hab.primary_creature.motor_mode == "walking"
    start = hab.primary_creature.position
    for _ in range(20):
        hab.step_physics(0.4)
    assert hab.primary_creature.position != start  # motor integration acts on the creature
    assert hab.primary_creature.motor_target_id == "red_berry"

    # Approach to contact, then consume the shared resource
    for _ in range(40):
        if hab.creature_pos.distance_to(hab.entities["red_berry"].position) <= hab.contact_distance:
            break
        hab.step_physics(0.4)
    obs, outcome, deltas = hab.step_simulation(Action(verb=ActionVerb.EAT, target_id="red_berry"))
    assert outcome.status.value == "success"
    assert "red_berry" not in hab.entities  # world entity consumed exactly once
    assert len(hab.replenishment_queue) == 1  # replenishment queued exactly once, world-level
    assert hab.primary_creature.motor_mode == "stopped"


def test_persistence_roundtrip_preserves_creature_state():
    """Format 1.4 saves/loads restore embodied state through the forwarding seam."""
    hab = _fresh_habitat(seed=101)
    hab.creature_pos = Vec2D(6.2, 4.8)
    hab.creature_heading = 1.2
    hab.body_state = BodyState(energy=0.72, hunger=0.28, fatigue=0.45, curiosity=0.88)
    hab.motor_mode = "walking"
    hab.motor_target_id = "blue_star"
    hab.motor_velocity = Vec2D(0.3, 0.1)
    hab.sleep_ticks = 3
    hab.sleep_episode_count = 1
    hab.seen_entity_ids = {"red_berry", "nest"}
    hab.inspected_entity_ids = {"blue_star"}

    bank = EngramMemoryBank(capacity=10)
    appearance = MochlingAppearance(pattern_seed=101)
    bundle = TerrariumSaveManager.save_to_dict(
        hab, bank, appearance, "checkpoints/grounding/childes_mvp011_bridge.pt",
        seed=101,
    )

    hab2 = TerrariumHabitat(seed=7)  # different live world pre-load
    hab2.reset(seed=7)
    bank2 = EngramMemoryBank(capacity=10)
    TerrariumSaveManager.restore_from_dict(bundle, habitat=hab2, memory_bank=bank2)

    # Restored embodied state is visible through both names
    assert hab2.creature_pos == Vec2D(6.2, 4.8)
    assert hab2.primary_creature.position == Vec2D(6.2, 4.8)
    assert hab2.creature_heading == pytest.approx(1.2)
    assert hab2.body_state == hab.body_state
    assert hab2.primary_creature.body_state == hab.body_state
    assert hab2.motor_mode == "walking"
    assert hab2.primary_creature.motor_target_id == "blue_star"
    assert hab2.motor_velocity == Vec2D(0.3, 0.1)
    assert hab2.sleep_ticks == 3
    assert hab2.primary_creature.sleep_episode_count == 1
    assert hab2.seen_entity_ids == {"red_berry", "nest"}
    assert hab2.primary_creature.seen_entity_ids == {"red_berry", "nest"}
    assert hab2.inspected_entity_ids == {"blue_star"}


def test_deterministic_replay_across_fresh_habitats():
    """Independent habitats produce equal trajectories for the same seed."""
    actions = [
        Action(verb=ActionVerb.APPROACH, target_id="red_berry"),
        Action(verb=ActionVerb.LOOK, target_id="yellow_rock"),
        Action(verb=ActionVerb.RETREAT, target_id="blue_star"),
        Action(verb=ActionVerb.WAIT),
    ]

    def rollout(hab):
        records = []
        for action in actions * 3:
            obs, outcome, deltas = hab.step_simulation(action)
            hab.step_physics(0.4)
            records.append((
                round(hab.creature_pos.x, 6), round(hab.creature_pos.y, 6),
                round(hab.body_state.energy, 6), round(hab.body_state.hunger, 6),
                outcome.status.value, sorted(hab.entities.keys()),
            ))
        return records

    first = rollout(_fresh_habitat(seed=42))
    second = rollout(_fresh_habitat(seed=42))
    assert first == second
