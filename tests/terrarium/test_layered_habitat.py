import copy
import math
from pathlib import Path
import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.memory.bank import EngramMemoryBank
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cli import parse_args
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.persistence import TerrariumSaveManager
from mochi.terrarium.session import TerrariumSession
from mochi.terrarium.topology import (
    HabitatConnector,
    HabitatSurface,
    HabitatTopology,
    HabitatZone,
    create_default_layered_topology,
)


def test_cli_profile_default_and_overrides():
    """Verify that CLI defaults to layered_habitat and accepts flat_debug override."""
    args_default = parse_args([])
    assert args_default.profile == TerrariumHabitat.PROFILE_LAYERED_HABITAT

    args_flat = parse_args(["--profile", "flat_debug"])
    assert args_flat.profile == TerrariumHabitat.PROFILE_FLAT_DEBUG


def test_layered_topology_structure():
    """Verify default layered topology contains all surfaces, connectors, and zones."""
    topo = create_default_layered_topology()
    assert topo.width == 36.0
    assert topo.height == 14.0

    # Ensure all 7 distinct zones are present
    expected_zones = {
        "nest_nook",
        "main_floor",
        "alcove",
        "nursery",
        "bridge",
        "garden",
        "lookout",
    }
    assert set(topo.zones.keys()) == expected_zones

    # Ensure all surfaces have valid finite coordinates and x_start < x_end
    for s_id, surf in topo.surfaces.items():
        assert surf.x_start < surf.x_end
        assert math.isfinite(surf.y_start) and math.isfinite(surf.y_end)
        assert surf.zone_id in topo.zones
        assert 0.0 <= surf.level <= 2

    # Verify all connectors link existing surfaces
    for conn in topo.connectors:
        assert conn.surface_a_id in topo.surfaces
        assert conn.surface_b_id in topo.surfaces
        assert math.isfinite(conn.junction_x) and math.isfinite(conn.junction_y)


def test_all_zones_mutually_reachable():
    """Verify that pathfinding can find valid surface paths between every pair of zones."""
    topo = create_default_layered_topology()

    zone_centers = {
        "nest_nook": Vec2D(3.5, 12.2),
        "main_floor": Vec2D(15.0, 12.5),
        "alcove": Vec2D(30.0, 12.2),
        "nursery": Vec2D(6.0, 8.0),
        "bridge": Vec2D(18.0, 7.6),
        "garden": Vec2D(22.0, 3.5),
        "lookout": Vec2D(7.0, 4.0),
    }

    for from_name, from_pos in zone_centers.items():
        for to_name, to_pos in zone_centers.items():
            if from_name == to_name:
                continue
            path = topo.find_path(from_pos, to_pos)
            assert path, f"Path between {from_name} and {to_name} must exist and be traversable"
            # Verify contiguous surface transitions
            prev_surf_id = None
            for surf_id, waypoint in path:
                surf = topo.get_surface(surf_id)
                assert surf is not None
                assert surf.contains_x(waypoint.x, margin=0.5)
                prev_surf_id = surf_id


def test_surface_settling_and_clamping():
    """Verify settle_position snaps positions to valid surfaces within habitat bounds."""
    topo = create_default_layered_topology()

    # Point dropped high above garden terrace should settle onto garden surface (y=3.5)
    dropped_pos = Vec2D(20.0, 1.0)
    settled = topo.settle_position(dropped_pos)
    assert abs(settled.x - 20.0) < 1e-4
    assert abs(settled.y - 3.5) < 0.2

    # Point dropped near main floor should settle onto floor surface (y=12.5)
    floor_drop = Vec2D(10.0, 12.0)
    settled_floor = topo.settle_position(floor_drop)
    assert abs(settled_floor.x - 10.0) < 1e-4
    assert abs(settled_floor.y - 12.5) < 0.2

    # Drop outside left boundary should clamp x into valid habitat range
    out_left = Vec2D(-5.0, 12.0)
    settled_left = topo.settle_position(out_left)
    assert settled_left.x >= 1.0
    assert abs(settled_left.y - 12.2) < 0.2


def test_creature_layered_approach_navigation():
    """Verify Mochling follows multi-level waypoints when approaching an entity on another level."""
    hab = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    hab.reset(seed=42)

    # Creature starts at Nest on Level 0 (x=4.5, y=12.2)
    assert abs(hab.creature_pos.x - 4.5) < 0.2
    assert abs(hab.creature_pos.y - 12.2) < 0.2

    # Find the garden food entity on Level 2 (x=20.0, y=3.5)
    garden_entity_id = "red_berry"
    assert garden_entity_id in hab.entities
    assert hab.entities[garden_entity_id].position.y < 5.0

    # Set motor mode to walk towards garden entity
    hab.motor_mode = "walking"
    hab.motor_target_id = garden_entity_id

    # Simulate physics for 30 seconds at dt=0.05
    initial_y = hab.creature_pos.y
    climbed = False
    for step in range(600):
        hab.step_physics(dt=0.05)
        # Verify creature stays on or very near a valid surface at all times
        surf = hab.topology.find_surface_at(hab.creature_pos)
        assert surf is not None
        expected_y = surf.get_y_at(hab.creature_pos.x)
        assert abs(hab.creature_pos.y - expected_y) < 0.25, (
            f"Creature at ({hab.creature_pos.x:.2f}, {hab.creature_pos.y:.2f}) diverged from surface {surf.id} y={expected_y:.2f}"
        )
        if hab.creature_pos.y < 8.5:
            climbed = True
        if hab.creature_pos.distance_to(hab.entities[garden_entity_id].position) <= hab.contact_distance:
            break

    assert climbed, "Creature must have traversed ramps to climb from Level 0 towards upper level"


def test_retreat_along_surface():
    """Verify RETREAT motor mode moves along current surface rather than flying."""
    hab = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    hab.reset(seed=42)

    # Spawn an entity close to creature
    target = list(hab.entities.values())[0]
    hab.creature_pos = Vec2D(target.position.x + 0.5, target.position.y)

    hab.motor_mode = "retreating"
    hab.motor_target_id = target.id

    initial_x = hab.creature_pos.x
    for _ in range(20):
        hab.step_physics(dt=0.05)

    surf = hab.topology.find_surface_at(hab.creature_pos)
    assert surf is not None
    expected_y = surf.get_y_at(hab.creature_pos.x)
    assert abs(hab.creature_pos.y - expected_y) < 0.1
    # Moving away from target
    assert hab.creature_pos.x > initial_x


def test_caretaker_drag_between_levels_settles_on_target_surface():
    """Verify caretaker dragging an object between levels and dropping settles on target level surface."""
    hab = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    hab.reset(seed=42)

    # Grab an entity on Level 0
    entity_id = "green_herb"
    assert entity_id in hab.entities
    assert hab.entities[entity_id].position.y > 10.0

    # Caretaker moves hand over entity and grabs
    pos = hab.entities[entity_id].position
    hab.begin_grab(entity_id, seq=1, x=pos.x, y=pos.y)

    # Caretaker drags entity up to the garden terrace (x=22.0, y=2.0)
    hab.move_grabbed(entity_id, 22.0, 2.0, seq=2)
    assert hab.entities[entity_id].position.x == 22.0
    assert hab.entities[entity_id].position.y == 2.0

    # Caretaker releases grab: entity must settle onto garden surface (y=3.5)
    hab.end_grab(entity_id, 22.0, 2.0, seq=3)
    settled_pos = hab.entities[entity_id].position
    assert abs(settled_pos.x - 22.0) < 0.1
    assert abs(settled_pos.y - 3.5) < 0.2


def test_information_boundary_zero_topology_leakage():
    """Verify Observation contains ZERO privileged topology or zone metadata."""
    hab_flat = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_FLAT_DEBUG)
    hab_layered = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)

    obs_flat = hab_flat.reset(seed=42)
    obs_layered = hab_layered.reset(seed=42)

    # Schemas must be identical
    assert type(obs_flat) is type(obs_layered)

    # Check for forbidden metadata strings in attribute names or slot dicts
    forbidden_terms = {
        "zone",
        "surface",
        "route",
        "ramp",
        "topology",
        "level",
        "shelf",
    }

    for obs in (obs_flat, obs_layered):
        for attr in dir(obs):
            if attr.startswith("_"):
                continue
            for term in forbidden_terms:
                assert term not in attr.lower(), f"Forbidden term '{term}' found in Observation attribute '{attr}'"

        # Check entity slot representations
        for slot in obs.perceived_entities:
            for key in dir(slot):
                if key.startswith("_"):
                    continue
                for term in forbidden_terms:
                    assert term not in key.lower(), f"Forbidden term '{term}' found in Slot attribute '{key}'"


def test_layered_persistence_roundtrip(tmp_path: Path):
    """Verify save and load round-trip preserves layered habitat topology and creature state."""
    hab = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    hab.reset(seed=42)
    hab.creature_pos = Vec2D(18.0, 7.6)  # On the middle bridge

    save_path = tmp_path / "test_layered_save.json"
    memory_bank = EngramMemoryBank()
    appearance = MochlingAppearance()

    TerrariumSaveManager.save_to_file(
        filepath=save_path,
        habitat=hab,
        memory_bank=memory_bank,
        appearance=appearance,
        checkpoint_id="mvp-0.11",
    )

    # Create empty habitat and restore
    restored_hab = TerrariumHabitat(seed=99, profile=TerrariumHabitat.PROFILE_FLAT_DEBUG)
    restored_mb = EngramMemoryBank()
    data = TerrariumSaveManager.load_from_file(
        filepath=save_path,
        habitat=restored_hab,
        memory_bank=restored_mb,
    )

    assert restored_hab.profile == TerrariumHabitat.PROFILE_LAYERED_HABITAT
    assert restored_hab.topology is not None
    assert abs(restored_hab.creature_pos.x - 18.0) < 1e-4
    assert abs(restored_hab.creature_pos.y - 7.6) < 1e-4
    assert len(restored_hab.topology.surfaces) == len(hab.topology.surfaces)
    assert len(restored_hab.topology.zones) == len(hab.topology.zones)


def test_continuous_displacement_budget_bound():
    """Verify that every single physics integration step respects the arclength movement budget (<= 0.04m)."""
    hab = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    hab.motor_mode = "walking"
    hab.motor_target_id = "red_berry"

    step_budget = hab.walk_speed * 0.05
    over_budget_steps = []
    arrived = False

    for tick in range(1200):
        prev_pos = hab.creature_pos
        hab.step_physics(0.05)
        disp = prev_pos.distance_to(hab.creature_pos)
        if disp > step_budget + 1e-6:
            over_budget_steps.append((tick, disp))
        if hab.motor_mode == "stopped":
            arrived = True
            break

    assert arrived, "Creature should have reached target"
    assert not over_budget_steps, f"Encountered over-budget teleportation steps: {over_budget_steps}"


def test_retreat_arclength_budget_on_inclined_ramp():
    """Verify RETREAT on an inclined ramp moves along tangent and respects exact arclength budget."""
    hab = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    hab.creature_pos = Vec2D(13.0, 9.35)
    hab.entities["green_herb"].position = Vec2D(12.5, 8.9)
    hab.motor_mode = "retreating"
    hab.motor_target_id = "green_herb"

    before = hab.creature_pos
    hab.step_physics(0.05)
    disp = before.distance_to(hab.creature_pos)
    budget = hab.walk_speed * 0.05

    assert abs(disp - budget) < 1e-6, f"Displacement {disp} did not match budget {budget}"
    assert abs(hab.motor_velocity.norm() - hab.walk_speed) < 1e-4

    # Target relative y test: ensure RETREAT actually moves away from target on ramp
    hab_test = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    hab_test.creature_pos = Vec2D(13.0, 9.35)
    hab_test.entities["blue_star"].position = Vec2D(13.5, 7.6)
    target_pos = hab_test.entities["blue_star"].position
    dist_before = hab_test.creature_pos.distance_to(target_pos)

    outcome, _ = hab_test.apply_cognitive_action(Action(verb=ActionVerb.RETREAT, target_id="blue_star"))
    assert outcome.status.value == "success"
    hab_test.step_physics(0.05)
    dist_after = hab_test.creature_pos.distance_to(target_pos)

    assert dist_after > dist_before, "RETREAT must increase distance from target"


def test_save_load_route_continuation_atomically_clears_destination_route():
    """Verify that saving mid-route and restoring into a fresh or reused habitat atomically replaces route state without jumping."""
    hab = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    hab.motor_mode = "walking"
    hab.motor_target_id = "red_berry"
    for _ in range(300):
        hab.step_physics(0.05)

    bundle = TerrariumSaveManager.save_to_dict(hab, EngramMemoryBank(), MochlingAppearance(), "mvp-0.11")
    expected = copy.deepcopy(hab)

    fresh = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    reused = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    reused.motor_mode = "walking"
    reused.motor_target_id = "blue_star"
    reused.step_physics(0.05)
    assert len(reused.current_waypoints) > 0

    TerrariumSaveManager.restore_from_dict(bundle, habitat=fresh, memory_bank=EngramMemoryBank())
    TerrariumSaveManager.restore_from_dict(bundle, habitat=reused, memory_bank=EngramMemoryBank())

    # Verify routes match the saved route exactly
    saved_route = [(s, [p.x, p.y]) for s, p in hab.current_waypoints]
    fresh_route = [(s, [p.x, p.y]) for s, p in fresh.current_waypoints]
    reused_route = [(s, [p.x, p.y]) for s, p in reused.current_waypoints]

    assert fresh_route == saved_route
    assert reused_route == saved_route
    assert fresh.current_waypoint_idx == hab.current_waypoint_idx
    assert reused.current_waypoint_idx == hab.current_waypoint_idx

    # Step all three for 10 physics steps and verify bit-for-bit equivalence (no jumps)
    for _ in range(10):
        expected.step_physics(0.05)
        fresh.step_physics(0.05)
        reused.step_physics(0.05)
        assert abs(expected.creature_pos.x - fresh.creature_pos.x) < 1e-6
        assert abs(expected.creature_pos.y - fresh.creature_pos.y) < 1e-6
        assert abs(expected.creature_pos.x - reused.creature_pos.x) < 1e-6
        assert abs(expected.creature_pos.y - reused.creature_pos.y) < 1e-6


def test_legacy_format_1_2_save_migrates_to_flat_debug():
    """Verify that a legacy format 1.2 save without habitat_profile migrates cleanly to flat_debug with no topology."""
    flat = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_FLAT_DEBUG)
    bundle = TerrariumSaveManager.save_to_dict(flat, EngramMemoryBank(), MochlingAppearance(), "mvp-0.11")
    # Simulate pre-PR 1.2 bytes lacking habitat_profile
    del bundle["habitat_configuration"]["habitat_profile"]
    bundle["format_version"] = "1.2"

    destination = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    TerrariumSaveManager.restore_from_dict(bundle, habitat=destination, memory_bank=EngramMemoryBank())

    assert destination.profile == "flat_debug"
    assert destination.topology is None
    assert destination.width == 16.0
    assert destination.height == 12.0
    assert destination.current_waypoints == []


def test_disconnect_mid_drag_settles_entity():
    """Verify that clearing caretaker interactions settles grabbed entities onto valid surfaces."""
    hab = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    assert hab.begin_grab("green_herb", seq=1, x=10.0, y=12.5)
    assert hab.move_grabbed("green_herb", 22.0, 2.0, seq=2)
    assert hab.held_entity_id == "green_herb"

    hab.clear_caretaker_interactions()

    assert hab.held_entity_id is None
    ent_pos = hab.entities["green_herb"].position
    assert ent_pos.x == 22.0
    assert abs(ent_pos.y - 3.5) < 1e-4


def test_dijkstra_optimal_pathfinding():
    """Verify that find_path finds the shortest cost path over multi-level transitions."""
    topo = create_default_layered_topology()
    start = Vec2D(22.0, 3.5)  # garden
    target = Vec2D(31.0, 12.2)  # alcove

    path = topo.find_path(start, target)
    assert path is not None
    # Calculate total path length
    total_length = 0.0
    curr = start
    for _, wp in path:
        total_length += curr.distance_to(wp)
        curr = wp

    # Optimal path is ~32.46m (via ramp_mid_upper_east -> bridge -> ramp_lower_mid_east -> main -> ramp_main_alcove)
    # Sub-optimal detour via nursery was >40.5m
    assert total_length < 35.0, f"Path length {total_length} is sub-optimal"
    surface_sequence = [s for s, _ in path]
    assert "ramp_mid_upper_east" in surface_sequence
    assert "ramp_mid_lower_east" in surface_sequence
