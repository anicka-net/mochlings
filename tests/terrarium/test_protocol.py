"""Unit tests for the terrarium network and IPC protocol."""

import json
import pytest

from mochi.terrarium.protocol import (
    PROTOCOL_VERSION,
    CaretakerView,
    DebugTelemetryView,
    EntityView,
    LoadWorldCommand,
    MochlingStateView,
    MoveObjectCommand,
    MovePointerCommand,
    PauseCommand,
    PlayerCommand,
    PointAtCommand,
    ResetWorldCommand,
    ResumeCommand,
    SaveWorldCommand,
    SetSpeedCommand,
    SpawnObjectCommand,
    StepCommand,
    TouchMochlingCommand,
    WorldState,
    parse_player_command,
)


def test_protocol_command_parsing():
    """Test parsing of valid player commands."""
    # point_at
    cmd = parse_player_command('{"command": "point_at", "entity_id": "red_berry"}')
    assert isinstance(cmd, PointAtCommand)
    assert cmd.entity_id == "red_berry"

    # point_at null
    cmd = parse_player_command({"command": "point_at", "entity_id": None})
    assert isinstance(cmd, PointAtCommand)
    assert cmd.entity_id is None

    # touch_mochling
    cmd = parse_player_command('{"command": "touch_mochling", "is_touching": true}')
    assert isinstance(cmd, TouchMochlingCommand)
    assert cmd.is_touching is True

    # move_object
    cmd = parse_player_command({"command": "move_object", "entity_id": "blue_star", "x": 4.5, "y": 6.2})
    assert isinstance(cmd, MoveObjectCommand)
    assert cmd.entity_id == "blue_star"
    assert cmd.x == 4.5
    assert cmd.y == 6.2

    # move_pointer
    cmd = parse_player_command({"command": "move_pointer", "x": 3.0, "y": 2.0})
    assert isinstance(cmd, MovePointerCommand)
    assert cmd.x == 3.0
    assert cmd.y == 2.0

    # spawn_object
    cmd = parse_player_command({
        "command": "spawn_object",
        "kind": "food",
        "shape": "circle",
        "color": "red",
        "x": 5.0,
        "y": 5.0,
    })
    assert isinstance(cmd, SpawnObjectCommand)
    assert cmd.kind == "food"

    # pause, resume, step, set_speed
    assert isinstance(parse_player_command({"command": "pause"}), PauseCommand)
    assert isinstance(parse_player_command({"command": "resume"}), ResumeCommand)
    assert isinstance(parse_player_command({"command": "step"}), StepCommand)

    spd_cmd = parse_player_command({"command": "set_speed", "speed": 2.5})
    assert isinstance(spd_cmd, SetSpeedCommand)
    assert spd_cmd.speed == 2.5

    # save, load, reset
    assert isinstance(parse_player_command({"command": "save_world"}), SaveWorldCommand)
    assert isinstance(parse_player_command({"command": "load_world", "filepath": "save.json"}), LoadWorldCommand)
    assert isinstance(parse_player_command({"command": "reset_world", "seed": 123}), ResetWorldCommand)


def test_protocol_invalid_command_rejection():
    """Verify invalid payloads raise descriptive ValueError."""
    with pytest.raises(ValueError, match="Invalid JSON string"):
        parse_player_command("not valid json {")

    with pytest.raises(ValueError, match="must be a JSON object containing a 'command' key"):
        parse_player_command({"foo": "bar"})

    with pytest.raises(ValueError, match="Unknown command"):
        parse_player_command({"command": "teleport_god_mode"})

    with pytest.raises(ValueError, match="move_object requires"):
        parse_player_command({"command": "move_object", "entity_id": "item1"})


def test_world_state_roundtrip():
    """Test round-trip JSON serialization and absence of privileged affordance leakage."""
    ent = EntityView(
        id="berry_1",
        position={"x": 5.0, "y": 4.0},
        shape="circle",
        color="red",
        size=0.5,
        is_movable=True,
        is_held=False,
        distance_to_creature=2.1,
    )
    moch = MochlingStateView(
        position={"x": 3.0, "y": 3.0},
        heading=1.57,
        action={"verb": "look", "target_id": "berry_1"},
        action_status="success",
        body={"energy": 0.8, "hunger": 0.3, "fatigue": 0.1, "curiosity": 0.7},
        working_state={"last_action": "look", "last_target_shape": "circle", "last_target_color": "red"},
        appearance={"head_scale": 1.25, "body_scale": 1.0},
        retrieved_memories=[],
        memory_bank_count=5,
    )
    player = CaretakerView(cursor_pos={"x": 5.0, "y": 4.0}, is_touching=False, pointed_entity_id=None)
    dbg = DebugTelemetryView(
        raw_verb_probs={"look": 0.5, "wait": 0.5},
        valid_verb_mask={"look": True, "wait": True},
        post_mask_verb_probs={"look": 0.5, "wait": 0.5},
        decision_latency_ms=35.2,
        model_name="MochiCausalBrain",
        trainable_parameters=852000,
    )

    state = WorldState(
        tick=42,
        sim_time=16.8,
        is_paused=False,
        speed_multiplier=1.0,
        bounds={"width": 16.0, "height": 12.0},
        nest={"x": 2.5, "y": 2.5, "radius": 1.8},
        entities=[ent],
        mochling=moch,
        player=player,
        debug_telemetry=dbg,
    )

    json_str = state.to_json()
    assert isinstance(json_str, str)
    data = json.loads(json_str)

    # Privileged leakage check: entities must NOT contain visual_kind, is_edible, nutrition
    for e in data["entities"]:
        assert "visual_kind" not in e
        assert "is_edible" not in e
        assert "nutrition" not in e
        assert "affordances" not in e

    # Deserialization check
    restored = WorldState.from_dict(data)
    assert restored.tick == 42
    assert restored.bounds["width"] == 16.0
    assert len(restored.entities) == 1
    assert restored.entities[0].id == "berry_1"
    assert restored.mochling.body["hunger"] == 0.3
    assert restored.debug_telemetry is not None
    assert restored.debug_telemetry.decision_latency_ms == 35.2


def test_decode_perceptual_features():
    """Verify perceptual feature vector decodes to observable strings without affordance leakage."""
    from mochi.terrarium.protocol import decode_perceptual_features

    # 1. Red circle: shape 0 (circle) + color 0 (red)
    red_circle = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.5]
    assert decode_perceptual_features(red_circle) == "red circle"

    # 2. Yellow square: shape 1 (square) + color 3 (yellow)
    yellow_square = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.2, 0.5]
    assert decode_perceptual_features(yellow_square) == "yellow square"

    # 3. Blue star: shape 3 (star) + color 1 (blue)
    blue_star = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.1, 0.2, 0.5]
    assert decode_perceptual_features(blue_star) == "blue star"
