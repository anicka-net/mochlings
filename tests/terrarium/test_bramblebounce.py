"""Bramblebounce marker, crossing and push-credit tests."""

from __future__ import annotations

import json

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.terrarium.habitat import TerrariumHabitat


def _flat(seed: int = 42) -> TerrariumHabitat:
    world = TerrariumHabitat(seed=seed)
    world.reset(seed=seed)
    return world


def _spawn_ball(world: TerrariumHabitat, x: float, y: float = 3.5) -> str:
    return world.spawn_entity("toy", "circle", "blue", x, y)


def _flick(world: TerrariumHabitat, ball: str, x: float, vx: float) -> None:
    world.entities[ball].position = Vec2D(x, 3.5)
    world.begin_grab(ball, x=x, y=3.5)
    world.end_grab(ball, x, 3.5, vx=vx)


def test_snapshot_shape_defaults_and_json_safe():
    world = _flat()
    snap = world.bramblebounce.snapshot()
    assert set(snap) == {
        "active", "x", "half_width", "left", "right", "bloom",
        "contributors", "push_seq", "push_actor", "push_x", "push_y",
    }
    assert snap["active"] is False
    assert snap["x"] == 0.0
    assert snap["half_width"] == pytest.approx(0.35)
    assert snap["left"] is False and snap["right"] is False and snap["bloom"] is False
    assert snap["contributors"] == []
    assert snap["push_seq"] == 0 and snap["push_actor"] == ""
    json.dumps(snap)  # must be JSON-serializable


def test_place_clamps_and_none_disables_and_resets_attempt():
    world = _flat()
    world.bramblebounce.place(-5.0)
    snap = world.bramblebounce.snapshot()
    assert snap["active"] is True
    assert snap["x"] == pytest.approx(0.5 + snap["half_width"])
    world.bramblebounce.place(999.0)
    snap = world.bramblebounce.snapshot()
    assert snap["x"] == pytest.approx(world.width - 0.5 - snap["half_width"])
    assert world.bramblebounce.place(None)["active"] is False


def test_player_crossings_light_left_then_right_and_bloom_without_credit():
    world = _flat()
    ball = _spawn_ball(world, 6.5)
    world.bramblebounce.place(8.0)
    world.begin_grab(ball, x=6.5, y=3.5)
    world.end_grab(ball, 6.5, 3.5, vx=3.0)
    for _ in range(120):
        world.step_physics(0.05)
        snap = world.bramblebounce.snapshot()
        assert snap["left"] is True or snap["right"] is False
        if snap["left"]:
            break
    snap = world.bramblebounce.snapshot()
    assert snap["left"] is True and snap["right"] is False
    assert snap["bloom"] is False and snap["contributors"] == []

    # Reverse direction: right edge then left edge lights the right berry.
    world.toy_velocities.pop(ball, None)
    world.move_entity(ball, 9.5, 3.5)
    world.begin_grab(ball, x=9.5, y=3.5)
    world.end_grab(ball, 9.5, 3.5, vx=-3.0)
    for _ in range(120):
        world.step_physics(0.05)
        if world.bramblebounce.snapshot()["right"]:
            break
    snap = world.bramblebounce.snapshot()
    assert snap["left"] is True and snap["right"] is True
    assert snap["bloom"] is True and snap["contributors"] == []


@pytest.mark.parametrize("vx", [1.5, 3.0])
def test_slow_roll_and_strong_flick_cross_same_marker(vx):
    world = _flat()
    ball = _spawn_ball(world, 7.0)
    world.bramblebounce.place(8.0)
    _flick(world, ball, 7.0, vx)
    for _ in range(300):
        world.step_physics(0.05)
        if world.bramblebounce.snapshot()["left"]:
            break
    assert world.bramblebounce.snapshot()["left"] is True


def test_crossing_requires_same_released_ball_to_clear_both_edges():
    world = _flat()
    ball = _spawn_ball(world, 8.0)  # starts inside the strip
    world.bramblebounce.place(8.0)
    _flick(world, ball, 8.0, 3.0)
    for _ in range(100):
        world.step_physics(0.05)
    # It only ever saw the right edge: never cleared the left edge first.
    assert world.bramblebounce.snapshot()["left"] is False
    assert world.bramblebounce.snapshot()["right"] is False


def test_jitter_at_one_edge_repeated_snapshots_and_holding_never_light():
    world = _flat()
    ball = _spawn_ball(world, 7.0)
    world.bramblebounce.place(8.0)
    for _ in range(20):
        world.entities[ball].position = Vec2D(7.64, 3.5)
        world.step_physics(0.05)
        world.entities[ball].position = Vec2D(7.66, 3.5)
        world.step_physics(0.05)
        assert world.bramblebounce.snapshot() == world.bramblebounce.snapshot()
        assert not world.bramblebounce.snapshot()["left"]
        assert not world.bramblebounce.snapshot()["right"]

    world.begin_grab(ball, x=8.0, y=3.5)
    for x in (7.0, 8.0, 9.0, 8.0):
        world.move_grabbed(ball, x, 3.5)
        for _ in range(5):
            world.step_physics(0.05)
        snap = world.bramblebounce.snapshot()
        assert snap["left"] is False and snap["right"] is False
    world.end_grab(ball, 8.0, 3.5)
    for _ in range(5):
        world.step_physics(0.05)
    assert world.bramblebounce.snapshot()["left"] is False
    assert world.bramblebounce.snapshot()["right"] is False


def test_grab_drop_teleport_remove_reset_and_move_arch_cancel_crossing():
    # Grab/drop cancels an armed left crossing.
    world = _flat()
    ball = _spawn_ball(world, 7.0)
    world.bramblebounce.place(8.0)
    world.step_physics(0.05)  # arm left
    world.begin_grab(ball, x=9.0, y=3.5)
    world.end_grab(ball, 9.0, 3.5)
    world.step_physics(0.05)
    assert world.bramblebounce.snapshot()["left"] is False

    # Teleport cancels unfinished crossing.
    world = _flat()
    ball = _spawn_ball(world, 7.0)
    world.bramblebounce.place(8.0)
    world.step_physics(0.05)
    world.move_entity(ball, 9.0, 3.5)
    world.step_physics(0.05)
    assert world.bramblebounce.snapshot()["left"] is False

    # Removal cancels unfinished crossing.
    world = _flat()
    ball = _spawn_ball(world, 7.0)
    world.bramblebounce.place(8.0)
    world.step_physics(0.05)
    world._drop_entity_references({ball})
    world.entities.pop(ball, None)
    world.step_physics(0.05)
    assert world.bramblebounce.snapshot()["left"] is False

    # Reset cancels and clears the transient marker.
    world = _flat()
    ball = _spawn_ball(world, 7.0)
    world.bramblebounce.place(8.0)
    world.step_physics(0.05)
    world.reset(seed=42)
    snap = world.bramblebounce.snapshot()
    assert snap["active"] is False
    assert snap["left"] is False and snap["right"] is False and snap["bloom"] is False
    assert snap["contributors"] == []

    # Moving the arch starts a new attempt and cancels unfinished crossing.
    world = _flat()
    ball = _spawn_ball(world, 7.0)
    world.bramblebounce.place(8.0)
    world.step_physics(0.05)
    assert world.bramblebounce.snapshot()["left"] is False
    world.bramblebounce.place(10.0)
    snap = world.bramblebounce.snapshot()
    assert snap["active"] is True and snap["x"] == pytest.approx(10.0)
    world.entities[ball].position = Vec2D(8.0, 3.5)
    world.step_physics(0.05)
    assert world.bramblebounce.snapshot()["left"] is False


def test_real_push_records_ripple_and_credits_crossing_actor():
    world = _flat()
    ball = _spawn_ball(world, 5.0)
    world.creature_pos = Vec2D(4.0, 3.5)
    world.bramblebounce.place(5.5)
    outcome, _ = world.apply_cognitive_action(
        Action(ActionVerb.PUSH, ball), actor_id="mochi-1")
    assert outcome.status.value == "success"
    snap = world.bramblebounce.snapshot()
    assert snap["push_seq"] == 1
    assert snap["push_actor"] == "mochi-1"
    assert snap["push_x"] == pytest.approx(world.entities[ball].position.x)
    assert snap["push_y"] == pytest.approx(3.5)
    assert snap["contributors"] == []  # no crossing yet
    for _ in range(80):
        world.step_physics(0.05)
        if world.bramblebounce.snapshot()["left"]:
            break
    snap = world.bramblebounce.snapshot()
    assert snap["left"] is True
    assert snap["contributors"] == ["mochi-1"]


def test_family_relay_credits_both_founders_and_unique_order():
    world = _flat()
    ball = _spawn_ball(world, 5.0)
    world.creature_pos = Vec2D(4.0, 3.5)
    world.bramblebounce.place(5.5)
    world.apply_cognitive_action(Action(ActionVerb.PUSH, ball), actor_id="founder-1")
    for _ in range(80):
        world.step_physics(0.05)
        if world.bramblebounce.snapshot()["left"]:
            break
    assert world.bramblebounce.snapshot()["left"] is True

    world.toy_velocities.pop(ball, None)
    world.move_entity(ball, 6.2, 3.5)
    world.creature_pos = Vec2D(7.2, 3.5)
    world.apply_cognitive_action(Action(ActionVerb.PUSH, ball), actor_id="founder-2")
    for _ in range(120):
        world.step_physics(0.05)
        if world.bramblebounce.snapshot()["right"]:
            break
    snap = world.bramblebounce.snapshot()
    assert snap["left"] is True and snap["right"] is True
    assert snap["bloom"] is True
    assert snap["contributors"] == ["founder-1", "founder-2"]
    assert snap["push_seq"] == 2
    assert snap["push_actor"] == "founder-2"


def test_bank_shot_single_flick_lights_both_and_is_deterministic():
    def run():
        world = _flat(42)
        ball = _spawn_ball(world, 13.0)
        world.bramblebounce.place(14.8)
        _flick(world, ball, 13.0, 4.5)
        trace = []
        for _ in range(200):
            world.step_physics(0.05)
            snap = world.bramblebounce.snapshot()
            trace.append((round(world.entities[ball].position.x, 9),
                          snap["left"], snap["right"], snap["bloom"]))
            if snap["bloom"]:
                break
        return trace, world.bramblebounce.snapshot()

    trace_a, snap_a = run()
    trace_b, snap_b = run()
    assert trace_a == trace_b
    assert snap_a == snap_b
    assert snap_a["left"] is True and snap_a["right"] is True
    assert snap_a["bloom"] is True
    assert snap_a["contributors"] == []  # wall rebound is never a creature


def test_moving_arch_resets_lit_berries_bloom_and_contributors():
    world = _flat()
    ball = _spawn_ball(world, 5.0)
    world.creature_pos = Vec2D(4.0, 3.5)
    world.bramblebounce.place(5.5)
    world.apply_cognitive_action(Action(ActionVerb.PUSH, ball), actor_id="mochi-1")
    for _ in range(80):
        world.step_physics(0.05)
        if world.bramblebounce.snapshot()["left"]:
            break
    assert world.bramblebounce.snapshot()["left"] is True
    world.bramblebounce.place(9.0)
    snap = world.bramblebounce.snapshot()
    assert snap["active"] is True and snap["x"] == pytest.approx(9.0)
    assert snap["left"] is False and snap["right"] is False and snap["bloom"] is False
    assert snap["contributors"] == []

@pytest.mark.parametrize("height, expected", [(7.6, False), (12.5, True)])
def test_meadow_bridge_is_above_the_arch(height, expected):
    world = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_MULTI_BIOME)
    world.reset(seed=42)
    world.bramblebounce.place(23.0)
    ball = "bouncy_ball"
    assert world.begin_grab(ball)
    assert world.end_grab(ball, 22.0, height, vx=3.0)
    for _ in range(20):
        world.step_physics(0.05)
    pos = world.entities[ball].position
    assert pos.x > 23.35 and pos.y == pytest.approx(height)
    assert world.bramblebounce.left is expected
