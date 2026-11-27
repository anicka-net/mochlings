"""Tests for the 60m x 14m 4-biome multi_biome habitat profile (WS-A).

Covers the four biomes, full navigation-graph connectivity, solid boundary
margins, deterministic construction and the CLI profile defaulting.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pytest

from mochi.core.geometry import Vec2D
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.topology import (
    HabitatSurface,
    create_default_layered_topology,
    create_multibiome_topology,
)


BIOMES = ("greenhouse", "meadow", "forest", "beach")

# Expected x-extent of each biome's ground region within the 60m world.
BIOME_X_RANGES: Dict[str, Tuple[float, float]] = {
    "greenhouse": (0.0, 15.0),
    "meadow": (15.0, 30.0),
    "forest": (30.0, 45.0),
    "beach": (45.0, 60.0),
}


def _biome_of_zone(zone) -> str:
    """Biome metadata carried on a HabitatZone via its id / description."""
    for biome in BIOMES:
        if zone.id.startswith(f"{biome}_") or f"Biome: {biome}" in zone.description:
            return biome
    raise AssertionError(f"Zone {zone.id!r} carries no biome metadata")


@pytest.fixture()
def topology():
    return create_multibiome_topology()


def test_multibiome_default_dimensions():
    topo = create_multibiome_topology()
    assert topo.width == pytest.approx(60.0)
    assert topo.height == pytest.approx(14.0)


def test_all_four_biomes_exist_and_cover_world(topology):
    zones = list(topology.zones.values())
    assert zones, "multi_biome topology must define zones"
    found = {_biome_of_zone(zone) for zone in zones}
    assert found == set(BIOMES)

    # Each biome claims its ground zone inside its own x-range; elevated
    # structures may overlap a neighbouring biome's airspace by design
    # (the meadow bridge starts at x=14, one metre into the greenhouse sky).
    for biome, (x_min, x_max) in BIOME_X_RANGES.items():
        biome_zones = [z for z in zones if _biome_of_zone(z) == biome]
        assert biome_zones, f"biome {biome} has no zone"
        ground = [z for z in biome_zones if z.level == 0]
        assert ground, f"biome {biome} has no ground zone"
        for zone in ground:
            assert zone.x_min >= x_min - 1e-9
            assert zone.x_max <= x_max + 1e-9
        for zone in biome_zones:
            assert zone.x_min >= x_min - 1.0 - 1e-9
            assert zone.x_max <= x_max + 1e-9

    # ...and together the biomes tile the whole 60m span with solid margins.
    assert min(z.x_min for z in zones) <= 1.5
    assert max(z.x_max for z in zones) >= 58.0


def test_surfaces_lie_inside_solid_boundary_margin(topology):
    assert topology.width == pytest.approx(60.0)
    for surface in topology.surfaces.values():
        assert surface.x_start >= 1.5 - 1e-9, f"{surface.id} clips the west wall"
        assert surface.x_end <= topology.width - 2.0 + 1e-9, f"{surface.id} clips the east wall"


def test_full_navigation_graph_connectivity(topology):
    """find_path() must succeed between ANY two surfaces in multi_biome."""
    surfaces: List[HabitatSurface] = list(topology.surfaces.values())
    assert len(surfaces) >= 20
    points = [
        (surface, surface.project_point(Vec2D((surface.x_start + surface.x_end) / 2.0,
                                              (surface.y_start + surface.y_end) / 2.0)))
        for surface in surfaces
    ]
    for start_surf, start_pos in points:
        for target_surf, target_pos in points:
            path = topology.find_path(start_pos, target_pos)
            assert path, (
                f"no route from {start_surf.id} at ({start_pos.x}, {start_pos.y}) "
                f"to {target_surf.id} at ({target_pos.x}, {target_pos.y})"
            )


def test_layered_topology_unchanged_for_legacy_saves():
    legacy = create_default_layered_topology()
    assert legacy.width == pytest.approx(36.0)
    assert legacy.height == pytest.approx(14.0)
    assert set(legacy.surfaces) == {
        "surf_nest", "ramp_nest_main", "surf_main", "ramp_main_alcove", "surf_alcove",
        "surf_nursery", "ramp_nursery_bridge", "surf_bridge",
        "surf_lookout", "surf_garden",
        "ramp_lower_mid_center", "ramp_mid_lower_east",
        "ramp_mid_upper_east", "ramp_upper_mid_west",
    }
    # Legacy geometry is byte-identical to the historical layout.
    main = legacy.surfaces["surf_main"]
    assert (main.x_start, main.x_end, main.y_start) == (7.0, 25.0, 12.5)
    # The multibiome world redefines the shared surface names with new
    # geometry and adds its own biome surfaces; the legacy layout is untouched.
    multi = create_multibiome_topology()
    assert multi.surfaces["surf_nest"].x_start == pytest.approx(1.5)
    assert legacy.surfaces["surf_nest"].x_start == pytest.approx(1.0)
    assert "surf_greenhouse_floor" in multi.surfaces
    assert "surf_greenhouse_floor" not in legacy.surfaces


def test_multibiome_habitat_construction():
    world = TerrariumHabitat(seed=1234, profile=TerrariumHabitat.PROFILE_MULTI_BIOME)
    assert world.width == pytest.approx(60.0)
    assert world.height == pytest.approx(14.0)
    assert world.topology is not None
    assert world.topology.width == pytest.approx(60.0)
    # Nest in the Mossy Greenhouse
    assert world.nest_pos.x == pytest.approx(4.0)
    assert world.nest_pos.y == pytest.approx(12.2)
    assert "nest" in world.entities
    assert world.entities["nest"].position.x == pytest.approx(4.0)
    # Ambient firefly motes enabled
    assert world.ambient_events_enabled is True


def test_multibiome_entity_layout_and_boundary_clamping():
    world = TerrariumHabitat(seed=7, profile=TerrariumHabitat.PROFILE_MULTI_BIOME)
    lo, hi = 1.2, world.width - 1.5
    expected = {
        "red_berry": (10.0, 12.5),
        "red_berry_2": (24.0, 12.5),
        "green_herb": (36.0, 12.2),
        "tart_pod": (52.5, 12.4),
        "bouncy_ball": (27.0, 12.5),
        "wind_chime": (40.0, 7.8),
        "cozy_cushion": (3.0, 12.2),
        "nest": (4.0, 12.2),
    }
    for entity_id, (x, y) in expected.items():
        assert entity_id in world.entities, f"missing entity {entity_id}"
        pos = world.entities[entity_id].position
        assert pos.x == pytest.approx(x), entity_id
        assert pos.y == pytest.approx(y), entity_id
    for entity_id, entity in world.entities.items():
        assert lo - 1e-9 <= entity.position.x <= hi + 1e-9, (
            f"entity {entity_id} clips a boundary wall at x={entity.position.x}"
        )
    # Creatures spawn inside the walkable bounds too.
    assert lo - 1e-9 <= world.creature_pos.x <= hi + 1e-9
    # Mint herb and tart pod carry their presentation-only taste records.
    assert world.taste_tags["green_herb"] == "mint"
    assert world.taste_tags["tart_pod"] == "tart"


def test_multibiome_spawn_settles_onto_surfaces_within_bounds():
    world = TerrariumHabitat(seed=9, profile=TerrariumHabitat.PROFILE_MULTI_BIOME)
    # Spawning far outside the walls clamps back inside the walkable margin.
    eid = world.spawn_entity("food", "circle", "red", -50.0, 0.0, nutrition=0.4)
    assert 1.2 - 1e-9 <= world.entities[eid].position.x <= world.width - 1.5 + 1e-9
    # Moving an existing entity across the world settles it on a valid surface.
    assert world.move_entity("red_berry", 55.0, 12.4)
    surf = world.topology.find_surface_at(world.entities["red_berry"].position)
    assert surf is not None
    assert 1.2 - 1e-9 <= world.entities["red_berry"].position.x <= world.width - 1.5 + 1e-9


def test_multibiome_determinism():
    def layout(seed: int):
        world = TerrariumHabitat(seed=seed, profile=TerrariumHabitat.PROFILE_MULTI_BIOME)
        world.reset(seed=seed)
        return (
            world.topology.to_dict(),
            {eid: (e.position.x, e.position.y, e.shape.value, e.color.value,
                   e.affordances.nutrition)
             for eid, e in world.entities.items()},
        )

    topo_a, entities_a = layout(42)
    topo_b, entities_b = layout(42)
    assert topo_a == topo_b
    assert entities_a == entities_b

    # A different seed changes nothing about the authored layout (no RNG in
    # construction), which is itself a determinism guarantee of the profile.
    topo_c, entities_c = layout(4242)
    assert topo_c == topo_a
    assert entities_c == entities_a


def test_cli_family_demo_defaults_to_multibiome():
    from mochi.terrarium.cli import parse_args

    parsed = parse_args(["--family-demo", "--offline"])
    assert parsed.profile == TerrariumHabitat.PROFILE_MULTI_BIOME
    assert parsed.creatures == 2

    # Explicit profiles always win, and keep their historical dimensions.
    assert parse_args(["--family-demo", "--profile", "layered_habitat"]).profile == \
        TerrariumHabitat.PROFILE_LAYERED_HABITAT
    assert parse_args(["--family-demo", "--profile", "flat_debug"]).profile == \
        TerrariumHabitat.PROFILE_FLAT_DEBUG

    # Non-family-demo entry points keep the legacy default.
    assert parse_args([]).profile == TerrariumHabitat.PROFILE_LAYERED_HABITAT


def test_layered_profile_stays_36m():
    layered = TerrariumHabitat(seed=1, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    assert layered.width == pytest.approx(36.0)
    assert layered.topology is not None
    assert "surf_main" in layered.topology.surfaces
