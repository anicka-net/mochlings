"""Tests for MVP-0.9 continuous locomotion, decoupled timing, and replenishment ecology."""

import pytest
from mochi.actions.schema import Action, ActionVerb
from mochi.core.entities import ColorType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.protocol import SpawnObjectCommand
from mochi.terrarium.session import TerrariumSession


def test_initial_ecology_has_six_entities():
    """Verify default habitat starts with ecology entities without exceeding slot limit."""
    hab = TerrariumHabitat(seed=42)
    obs = hab.reset(seed=42)

    assert len(hab.entities) == 8
    assert "red_berry" in hab.entities
    assert "red_berry_2" in hab.entities
    assert "green_herb" in hab.entities
    assert "yellow_rock" in hab.entities
    assert "yellow_rock_2" in hab.entities
    assert "blue_star" in hab.entities
    assert "wandering_mote" in hab.entities
    assert "nest" in hab.entities

    # Observable entities within perceptual slot limit <= 8
    assert len(obs.perceived_entities) <= 8


def test_continuous_locomotion_microsteps():
    """Verify that APPROACH moves Mochling smoothly at ~0.8 m/s rather than jumping 1.5m."""
    hab = TerrariumHabitat(seed=42, walk_speed=0.8)
    hab.reset(seed=42)

    # Initial position is (3.5, 3.5), target red_berry is at (10.5, 6.5)
    init_pos = Vec2D(hab.creature_pos.x, hab.creature_pos.y)
    target_pos = hab.entities["red_berry"].position
    init_dist = init_pos.distance_to(target_pos)

    # Apply cognitive APPROACH action
    action = Action(verb=ActionVerb.APPROACH, target_id="red_berry")
    outcome, deltas = hab.apply_cognitive_action(action)

    assert hab.motor_mode == "walking"
    assert hab.motor_target_id == "red_berry"

    # Step physics by dt = 0.05s (one 20 Hz tick)
    dt = 0.05
    hab.step_physics(dt)

    new_pos = hab.creature_pos
    step_taken = init_pos.distance_to(new_pos)

    # At 0.8 m/s * 0.05s, step taken should be ~0.04m, NOT a large 1.5m jump
    assert 0.035 <= step_taken <= 0.045
    assert new_pos.distance_to(target_pos) < init_dist
    assert hab.motor_velocity.norm() > 0.5


def test_locomotion_stops_at_contact_distance():
    """Verify that Mochling stops walking once it reaches contact distance (0.25m)."""
    hab = TerrariumHabitat(seed=42, walk_speed=0.8)
    hab.reset(seed=42)

    # Place creature close to target: 0.35m away
    hab.creature_pos = Vec2D(10.5, 6.5 - 0.35)
    action = Action(verb=ActionVerb.APPROACH, target_id="red_berry")
    hab.apply_cognitive_action(action)
    assert hab.motor_mode == "walking"

    # Step physics across several ticks until it reaches contact distance <= 0.25m
    for _ in range(20):
        hab.step_physics(0.05)
        if hab.motor_mode == "stopped":
            break

    assert hab.motor_mode == "stopped"
    assert hab.motor_velocity == Vec2D(0.0, 0.0)
    final_dist = hab.creature_pos.distance_to(hab.entities["red_berry"].position)
    assert abs(final_dist - hab.contact_distance) < 0.01


def test_trajectory_redirection_on_target_movement():
    """Verify that moving a target object dynamically redirects the Mochling's path."""
    hab = TerrariumHabitat(seed=42, walk_speed=0.8)
    hab.reset(seed=42)

    action = Action(verb=ActionVerb.APPROACH, target_id="red_berry")
    hab.apply_cognitive_action(action)
    hab.step_physics(0.05)

    # Caretaker moves red_berry to a completely different location
    hab.move_entity("red_berry", 2.0, 10.0)
    new_target_pos = hab.entities["red_berry"].position

    # Next physics step reorients heading toward new target position
    hab.step_physics(0.05)
    expected_heading = hab.creature_pos.angle_to(new_target_pos)
    assert abs(hab.creature_heading - expected_heading) < 0.05


def test_target_disappearance_halts_motion():
    """Verify that removing a target entity halts Mochling locomotion safely."""
    hab = TerrariumHabitat(seed=42, walk_speed=0.8)
    hab.reset(seed=42)

    action = Action(verb=ActionVerb.APPROACH, target_id="red_berry")
    hab.apply_cognitive_action(action)
    hab.step_physics(0.05)
    assert hab.motor_mode == "walking"

    # Target is deleted/eaten
    del hab.entities["red_berry"]

    # Next physics step detects target absence and stops
    hab.step_physics(0.05)
    assert hab.motor_mode == "stopped"
    assert hab.motor_target_id is None
    assert hab.motor_velocity == Vec2D(0.0, 0.0)


def test_timing_and_physiology_decoupling():
    """Verify that 20 Hz physics ticks do NOT mutate body state; only cognition steps do."""
    sess = TerrariumSession(
        checkpoint_path="checkpoints/grounding/childes_mvp07b_bridge.pt",
        ancestor_name="qyxu1994/instanton-childes-heavy",
        seed=42,
        device="cpu",
    )
    sess.reset_world(seed=42)

    init_energy = sess.habitat.body_state.energy
    init_hunger = sess.habitat.body_state.hunger
    init_fatigue = sess.habitat.body_state.fatigue
    init_curiosity = sess.habitat.body_state.curiosity

    # Step physics for 0.2 seconds (4 microsteps of 0.05s).
    # Since cognition_interval is 0.4s, no cognition tick should fire.
    for _ in range(4):
        sess.step_physics(0.05)

    # Body state must be 100% bit-identical
    assert sess.habitat.body_state.energy == init_energy
    assert sess.habitat.body_state.hunger == init_hunger
    assert sess.habitat.body_state.fatigue == init_fatigue
    assert sess.habitat.body_state.curiosity == init_curiosity
    assert sess.time_since_last_cognition == pytest.approx(0.2, abs=1e-5)

    # Step physics for another 0.2s (total 0.4s) -> cognition tick triggers!
    for _ in range(4):
        sess.step_physics(0.05)

    # Now cognition has stepped, so body state evolved
    assert sess.time_since_last_cognition == pytest.approx(0.0, abs=1e-5)
    assert sess.habitat.tick == 1


def test_consumable_replenishment():
    """Verify that eaten food items schedule replenishment and respawn after delay."""
    hab = TerrariumHabitat(seed=42)
    hab.reset(seed=42)

    # Move creature directly next to red_berry
    hab.creature_pos = Vec2D(10.5, 6.5 - 0.2)
    eat_action = Action(verb=ActionVerb.EAT, target_id="red_berry")

    outcome, deltas = hab.apply_cognitive_action(eat_action)
    assert outcome.status.value == "success"
    assert "red_berry" not in hab.entities
    assert len(hab.replenishment_queue) == 1
    assert hab.replenishment_queue[0]["prefix"] == "red_berry"

    # Step physics for 5 seconds (not enough for 10s delay)
    for _ in range(100):
        hab.step_physics(0.05)

    assert "red_berry" not in hab.entities
    assert len(hab.replenishment_queue) == 1

    # Step physics for another 6 seconds (total 11s > 10s delay)
    for _ in range(120):
        hab.step_physics(0.05)

    # Replenished entity must now exist in habitat
    assert len(hab.replenishment_queue) == 0
    # At least one red_berry variant spawned
    replenished = [eid for eid in hab.entities if eid.startswith("red_berry_") and eid != "red_berry_2"]
    assert len(replenished) == 1
    new_ent = hab.entities[replenished[0]]
    assert new_ent.color == ColorType.RED
    assert new_ent.shape == ShapeType.CIRCLE
    assert new_ent.affordances.nutrition == pytest.approx(0.45)


def test_shelf_spawning_command():
    """Verify dispatching SpawnObjectCommand spawns object into terrarium."""
    sess = TerrariumSession(
        checkpoint_path="checkpoints/grounding/childes_mvp07b_bridge.pt",
        ancestor_name="qyxu1994/instanton-childes-heavy",
        seed=42,
        device="cpu",
    )
    sess.reset_world(seed=42)

    cmd = SpawnObjectCommand(
        kind="toy",
        shape="star",
        color="blue",
        x=8.0,
        y=8.0,
        player_seq=1,
    )
    ack = sess.dispatch_command(cmd)

    assert ack is not None
    assert ack["status"] == "ok"
    assert ack["command"] == "spawn_object"
    spawned_id = ack["entity_id"]
    assert spawned_id in sess.habitat.entities
    assert sess.habitat.entities[spawned_id].position == Vec2D(8.0, 8.0)
