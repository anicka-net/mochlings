"""Deterministic tests for the opt-in Bramblebounce picnic layout."""
from __future__ import annotations

from mochi.actions.schema import Action, ActionVerb
from mochi.core.entities import EntityType
from mochi.core.geometry import Vec2D
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.population import prepare_founder_scenario


class _DummyState:
    def __init__(self, x: float, y: float) -> None:
        self.position = Vec2D(x, y)


class _DummyActor:
    def __init__(self, x: float, y: float) -> None:
        self.state = _DummyState(x, y)


def test_ordinary_multibiome_unchanged() -> None:
    h = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_MULTI_BIOME)
    assert h.picnic_layout is False
    assert h.picnic_patch_origins == {}
    assert getattr(h, "garden", None) is None
    assert h.entities["bouncy_ball"].position.x == 27.0
    assert h.entities["red_berry"].position.x == 10.0
    assert h.entities["red_berry_2"].position.x == 24.0


def test_picnic_layout_clearing_and_bounds() -> None:
    h = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_MULTI_BIOME, picnic_layout=True)
    actors = [_DummyActor(3.0, 12.2), _DummyActor(5.0, 12.2)]
    prepare_founder_scenario(h, actors, family_demo=True)

    ball = h.entities["bouncy_ball"]
    b_left = h.entities["red_berry"]
    b_right = h.entities["red_berry_2"]
    assert (ball.position.x, ball.position.y) == h.PICNIC_BALL_POS
    assert (b_left.position.x, b_left.position.y) == h.PICNIC_BERRY_LEFT_POS
    assert (b_right.position.x, b_right.position.y) == h.PICNIC_BERRY_RIGHT_POS
    assert actors[0].state.position.x == h.PICNIC_FOUNDER_XS[0]
    assert actors[1].state.position.x == h.PICNIC_FOUNDER_XS[1]
    assert getattr(h, "garden", None) is None

    # No food, cushion, or nest sits within immediate ball push range (3.5 m)
    for eid, ent in h.entities.items():
        if eid == "bouncy_ball":
            continue
        assert ent.position.distance_to(ball.position) > 3.5, f"{eid} crowds rolling lane"


def test_patch_regrows_at_fixed_origin_even_after_drag_and_no_duplicates() -> None:
    h = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_MULTI_BIOME, picnic_layout=True)
    actors = [_DummyActor(3.0, 12.2), _DummyActor(5.0, 12.2)]
    prepare_founder_scenario(h, actors, family_demo=True)

    # Player drags left berry far away before it gets eaten
    origin = h.PICNIC_BERRY_LEFT_POS
    h.move_entity("red_berry", 21.0, 12.5)
    berry = h.entities["red_berry"]
    h.queue_replenishment(berry)
    del h.entities["red_berry"]

    assert len(h.replenishment_queue) == 1
    queued = h.replenishment_queue[0]
    assert queued["position"] == {"x": origin[0], "y": origin[1]}
    assert queued["time_left"] == h.PICNIC_PATCH_DELAY

    new_id = h._spawn_replenished_entity(queued)
    assert new_id in h.entities
    assert h.entities[new_id].position.x == origin[0]
    assert h.entities[new_id].position.y == origin[1]
    assert h.picnic_patch_origins[new_id] == origin

    # Duplicate spawn guard on occupied patch
    food_count_before = sum(1 for e in h.entities.values() if e.entity_type == EntityType.FOOD)
    dup_id = h._spawn_replenished_entity(queued)
    food_count_after = sum(1 for e in h.entities.values() if e.entity_type == EntityType.FOOD)
    assert dup_id == new_id
    assert food_count_after == food_count_before


def test_reset_restores_picnic_layout_cleanly() -> None:
    h = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_MULTI_BIOME, picnic_layout=True)
    actors = [_DummyActor(3.0, 12.2), _DummyActor(5.0, 12.2)]
    prepare_founder_scenario(h, actors, family_demo=True)
    h.move_entity("bouncy_ball", 26.0, 12.5)

    h.reset(seed=42)
    prepare_founder_scenario(h, actors, family_demo=True, picnic_layout=h.picnic_layout)
    assert h.entities["bouncy_ball"].position.x == h.PICNIC_BALL_POS[0]
    assert h.entities["red_berry"].position.x == h.PICNIC_BERRY_LEFT_POS[0]
    assert h.entities["red_berry_2"].position.x == h.PICNIC_BERRY_RIGHT_POS[0]
    assert set(h.picnic_patch_origins.keys()) == {"red_berry", "red_berry_2"}


def test_bramblebounce_both_ways_in_clearing() -> None:
    h = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_MULTI_BIOME, picnic_layout=True)
    actors = [_DummyActor(3.0, 12.2), _DummyActor(5.0, 12.2)]
    prepare_founder_scenario(h, actors, family_demo=True)

    h.bramblebounce.place(h.PICNIC_LANE_X)
    snap0 = h.bramblebounce.snapshot()
    assert snap0["active"] is True
    assert snap0["bloom"] is False

    # Ball crosses left -> right by mochi-1, then right -> left by mochi-2
    h.bramblebounce.observe_ball("bouncy_ball", 21.0)
    h.bramblebounce.record_ball_push("bouncy_ball", "mochi-1", 21.5, 12.5)
    h.bramblebounce.observe_ball("bouncy_ball", 24.0)
    h.bramblebounce.record_ball_push("bouncy_ball", "mochi-2", 23.5, 12.5)
    h.bramblebounce.observe_ball("bouncy_ball", 21.0)
    snap1 = h.bramblebounce.snapshot()
    assert snap1["bloom"] is True
    assert snap1["left"] is True and snap1["right"] is True

    # Non-ball / unpushed scenery never triggers a score
    h.bramblebounce.place(h.PICNIC_LANE_X)
    h.bramblebounce.observe_ball("bouncy_ball", 21.0)
    h.bramblebounce.observe_ball("bouncy_ball", 24.0)
    assert h.bramblebounce.snapshot()["bloom"] is False


def test_picnic_save_restore_roundtrip_and_isolation() -> None:
    import pytest
    from mochi.memory.bank import EngramMemoryBank
    from mochi.terrarium.persistence import TerrariumSaveManager

    # 1. Start picnic world, drag & eat left berry, let right berry regrow to a new ID
    h = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_MULTI_BIOME, picnic_layout=True)
    actors = [_DummyActor(3.0, 12.2), _DummyActor(5.0, 12.2)]
    prepare_founder_scenario(h, actors, family_demo=True)

    # Right berry regrows as a fresh replacement ID while keeping its fixed patch origin
    r_origin = h.PICNIC_BERRY_RIGHT_POS
    h.queue_replenishment(h.entities["red_berry_2"])
    del h.entities["red_berry_2"]
    r_queued = h.replenishment_queue.pop(0)
    new_right_id = h._spawn_replenished_entity(r_queued)
    assert h.picnic_patch_origins[new_right_id] == r_origin

    # Left berry dragged away, eaten, and still on its countdown timer
    l_origin = h.PICNIC_BERRY_LEFT_POS
    h.move_entity("red_berry", 21.0, 12.5)
    h.queue_replenishment(h.entities["red_berry"])
    del h.entities["red_berry"]
    h.replenishment_queue[0]["time_left"] = 5.25

    from mochi.terrarium.appearance import MochlingAppearance
    bank = EngramMemoryBank(capacity=16)
    app = MochlingAppearance()
    saved = TerrariumSaveManager.save_to_dict(h, bank, app, "mvp-0.11")
    assert saved["habitat_configuration"]["picnic_layout"] is True
    assert saved["habitat_configuration"]["picnic_patch_origins"][new_right_id] == list(r_origin)

    # 2. Load picnic save into a STANDARD destination session -> gains exact layout, new ID & countdown
    dest_std = TerrariumHabitat(seed=99, profile=TerrariumHabitat.PROFILE_MULTI_BIOME, picnic_layout=False)
    TerrariumSaveManager._restore_decoded(saved, habitat=dest_std, memory_bank=EngramMemoryBank(capacity=16), brain=None)
    assert dest_std.picnic_layout is True
    assert dest_std.picnic_patch_origins == {new_right_id: r_origin}
    assert len(dest_std.replenishment_queue) == 1
    assert dest_std.replenishment_queue[0]["time_left"] == 5.25
    assert dest_std.replenishment_queue[0]["patch_origin"] == list(l_origin)

    # Eating the restored regrown right berry queues its next cycle at the FIXED patch origin
    dest_std.queue_replenishment(dest_std.entities[new_right_id])
    assert dest_std.replenishment_queue[-1]["position"] == {"x": r_origin[0], "y": r_origin[1]}
    assert dest_std.replenishment_queue[-1]["patch_origin"] == list(r_origin)

    # 3. Loading a STANDARD save into a PICNIC session clears stale picnic flag & origins
    plain = TerrariumHabitat(seed=7, profile=TerrariumHabitat.PROFILE_MULTI_BIOME, picnic_layout=False)
    plain_saved = TerrariumSaveManager.save_to_dict(plain, EngramMemoryBank(capacity=16), app, "mvp-0.11")
    assert "picnic_layout" not in plain_saved["habitat_configuration"]
    TerrariumSaveManager._restore_decoded(plain_saved, habitat=dest_std, memory_bank=EngramMemoryBank(capacity=16), brain=None)
    assert dest_std.picnic_layout is False
    assert dest_std.picnic_patch_origins == {}

    # 4. Malformed picnic metadata raises ValueError without corrupting valid fields
    bad = TerrariumSaveManager.save_to_dict(h, bank, app, "mvp-0.11")
    bad["habitat_configuration"]["picnic_patch_origins"] = {"red_berry_9": [999.0, 12.5]}
    guard = TerrariumHabitat(seed=5, profile=TerrariumHabitat.PROFILE_MULTI_BIOME, picnic_layout=False)
    with pytest.raises(ValueError, match="picnic patch origin"):
        TerrariumSaveManager._restore_decoded(bad, habitat=guard, memory_bank=EngramMemoryBank(capacity=16), brain=None)
    assert guard.picnic_layout is False
    assert guard.picnic_patch_origins == {}

