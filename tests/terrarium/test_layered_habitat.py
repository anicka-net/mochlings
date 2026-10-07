"""Tests for deterministic layered habitat topology, multi-level locomotion, and information boundaries."""

import math
from pathlib import Path
import pytest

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
