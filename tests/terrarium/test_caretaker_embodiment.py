"""Unit tests for MVP-0.8.2 Real Caretaker Embodiment."""

import pytest
import torch

from mochi.actions.schema import ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.core.entities import ColorType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.grounding.caretaker_curriculum import evaluate_caretaker_metrics
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import (
    CaretakerGesture,
    CaretakerPercept,
    Observation,
    PerceivedEntity,
)
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.protocol import (
    BeginGrabCommand,
    CaretakerView,
    EndGrabCommand,
    MoveGrabbedCommand,
    MoveHandCommand,
    PlayerAck,
    PointAtCommand,
    TouchMochlingCommand,
    parse_player_command,
)
from mochi.terrarium.session import TerrariumSession


def test_caretaker_percept_vector_encoding():
    """Verify 18D caretaker feature vector format and slot resolution."""
    # 1. Absent caretaker produces all zeros
    absent = CaretakerPercept(present=False)
    vec_absent = absent.to_vector(max_entities=8)
    assert len(vec_absent) == 18
    assert all(v == 0.0 for v in vec_absent)

    # 2. Present caretaker pointing at slot 2
    present_pointing = CaretakerPercept(
        present=True,
        rel_x=3.0,
        rel_y=-4.0,
        distance=5.0,
        gesture_type=CaretakerGesture.POINT,
        pointed_entity_slot=2,
        touch_contact=False,
    )
    vec = present_pointing.to_vector(max_entities=8, max_distance=15.0)
    assert len(vec) == 18
    # Continuous geometry (5 dims)
    assert vec[0] == 1.0  # present
    assert pytest.approx(vec[1], abs=1e-3) == 3.0 / 15.0
    assert pytest.approx(vec[2], abs=1e-3) == -4.0 / 15.0
    assert pytest.approx(vec[3], abs=1e-3) == 5.0 / 15.0
    assert vec[4] == 0.0  # touch_contact

    # Gesture one-hot (4 dims): NONE, POINT, TOUCH, HOLD_OBJECT
    assert vec[5:9] == [0.0, 1.0, 0.0, 0.0]

    # Slot one-hot (9 dims): slot 0..7 and none (slot 8)
    # Slot 2 should be active: index 9 + 2 = 11
    assert vec[11] == 1.0
    assert sum(vec[9:18]) == 1.0


def test_sensory_encoder_caretaker_slot_resolution():
    """Verify SensoryEncoder automatically resolves pointed_entity_id to distance-sorted slot."""
    encoder = SensoryEncoder(max_entities=8)

    ent1 = PerceivedEntity(
        id="near_toy",
        shape=ShapeType.CIRCLE,
        color=ColorType.RED,
        entity_type=None,  # Not used by encoder
        rel_x=1.0,
        rel_y=0.0,
        distance=1.0,
        is_edible=False,
        is_movable=True,
        is_inspectable=True,
    )
    ent2 = PerceivedEntity(
        id="far_toy",
        shape=ShapeType.STAR,
        color=ColorType.YELLOW,
        entity_type=None,
        rel_x=3.0,
        rel_y=0.0,
        distance=3.0,
        is_edible=False,
        is_movable=True,
        is_inspectable=True,
    )

    # Point at the farther entity
    caretaker = CaretakerPercept(
        present=True,
        rel_x=2.0,
        rel_y=0.0,
        distance=2.0,
        gesture_type=CaretakerGesture.POINT,
        pointed_entity_id="far_toy",
    )
    obs = Observation(
        body_state=BodyState(),
        perceived_entities=[ent1, ent2],
        caretaker=caretaker,
    )

    batch = encoder.encode([obs])
    assert batch.caretaker_vector.shape == (1, 18)
    assert batch.caretaker_mask.shape == (1, 1)
    assert batch.caretaker_mask.item() == 1.0

    # In distance-sorted slots: slot 0 is near_toy (dist 1.0), slot 1 is far_toy (dist 3.0)
    assert batch.slot_to_entity_id[0][:2] == ["near_toy", "far_toy"]
    # Check that pointed slot was resolved to slot 1 (index 9 + 1 = 10)
    vec = batch.caretaker_vector[0].tolist()
    assert vec[9 + 1] == 1.0


def test_grab_lifecycle_and_sequence_monotonicity():
    """Verify BeginGrab, MoveGrabbed, and EndGrab commands update habitat state and maintain sequence numbers."""
    habitat = TerrariumHabitat(seed=42)
    assert habitat.held_entity_id is None
    assert habitat.last_applied_player_seq == 0

    # 1. Begin grab
    ok = habitat.begin_grab(entity_id="red_berry", x=10.5, y=6.5, seq=10)
    assert ok is True
    assert habitat.held_entity_id == "red_berry"
    assert habitat.last_applied_player_seq == 10
    assert habitat.caretaker_gesture == CaretakerGesture.HOLD_OBJECT

    # 2. Move grabbed
    ok = habitat.move_grabbed(entity_id="red_berry", x=8.0, y=5.0, seq=11)
    assert ok is True
    assert habitat.held_entity_id == "red_berry"
    assert habitat.entities["red_berry"].position.x == 8.0
    assert habitat.entities["red_berry"].position.y == 5.0
    assert habitat.last_applied_player_seq == 11

    # 3. End grab
    ok = habitat.end_grab(entity_id="red_berry", x=7.5, y=4.5, seq=12)
    assert ok is True
    assert habitat.held_entity_id is None
    assert habitat.entities["red_berry"].position.x == 7.5
    assert habitat.entities["red_berry"].position.y == 4.5
    assert habitat.last_applied_player_seq == 12
    assert habitat.caretaker_gesture == CaretakerGesture.NONE

    # Stale sequence number rejection
    habitat.move_hand(x=2.0, y=2.0, seq=5)  # Older seq < 12
    assert habitat.last_applied_player_seq == 12  # Monotonicity preserved


def test_session_command_dispatch_and_acks():
    """Verify session dispatches lifecycle commands and returns compliant PlayerAck responses."""
    sess = TerrariumSession(
        checkpoint_path="checkpoints/grounding/childes_mvp07b_bridge.pt",
        seed=42,
        device="cpu",
    )

    # 1. Begin grab dispatch
    ack1 = sess.dispatch_command({
        "command": "begin_grab",
        "entity_id": "red_berry",
        "x": 10.5,
        "y": 6.5,
        "player_seq": 101,
    })
    assert ack1["type"] == "player_ack"
    assert ack1["status"] == "ok"
    assert ack1["last_applied_player_seq"] == 101
    assert ack1["command"] == "begin_grab"

    # 2. Move grabbed dispatch
    ack2 = sess.dispatch_command({
        "command": "move_grabbed",
        "entity_id": "red_berry",
        "x": 9.0,
        "y": 6.0,
        "player_seq": 102,
    })
    assert ack2["type"] == "player_ack"
    assert ack2["last_applied_player_seq"] == 102

    # 3. End grab dispatch
    ack3 = sess.dispatch_command({
        "command": "end_grab",
        "entity_id": "red_berry",
        "x": 8.5,
        "y": 5.5,
        "player_seq": 103,
    })
    assert ack3["type"] == "player_ack"
    assert ack3["last_applied_player_seq"] == 103

    # Check WorldState has synchronized sequence number
    state = sess.get_world_state()
    assert state.last_applied_player_seq == 103
    assert state.player.last_applied_player_seq == 103


def test_neural_caretaker_metrics():
    """Verify that the trained MochiCausalBrain demonstrates genuine caretaker responsiveness."""
    brain = MochiCausalBrain(device="cpu", seed=42)
    brain.load_bridge_checkpoint("checkpoints/grounding/childes_mvp07b_bridge.pt")

    metrics = evaluate_caretaker_metrics(brain, num_trials=30, seed=999)
    assert metrics["mean_pointing_prob_delta"] > 0.1
    assert metrics["pointing_responsiveness_rate"] >= 0.8
    assert metrics["counterpoint_shift_rate"] >= 0.7
    assert metrics["touch_soothe_rate"] >= 0.8
    assert metrics["zero_semantic_leakage"] is True


def test_stale_command_rejection_and_grab_ownership():
    """Verify that commands with older sequence numbers are rejected and grab ownership is enforced."""
    ckpt = "checkpoints/grounding/childes_mvp07b_bridge.pt"
    sess = TerrariumSession(checkpoint_path=ckpt, seed=42, device="cpu")

    # 1. Begin grab on red_berry at seq 10
    ack1 = sess.dispatch_command({
        "command": "begin_grab",
        "entity_id": "red_berry",
        "x": 10.0,
        "y": 6.0,
        "player_seq": 10,
    })
    assert ack1["status"] == "ok"
    assert sess.habitat.held_entity_id == "red_berry"
    assert sess.last_applied_player_seq == 10

    # 2. Stale move command with seq 5 must be rejected and not mutate position
    berry_pos_before = Vec2D(sess.habitat.entities["red_berry"].position.x, sess.habitat.entities["red_berry"].position.y)
    ack_stale = sess.dispatch_command({
        "command": "move_grabbed",
        "entity_id": "red_berry",
        "x": 2.0,
        "y": 2.0,
        "player_seq": 5,
    })
    assert ack_stale["status"] == "stale"
    assert sess.habitat.entities["red_berry"].position.x == berry_pos_before.x
    assert sess.habitat.entities["red_berry"].position.y == berry_pos_before.y

    # 3. Ownership violation: trying to move an unheld entity (e.g. yellow_rock)
    rock_pos_before = Vec2D(sess.habitat.entities["yellow_rock"].position.x, sess.habitat.entities["yellow_rock"].position.y)
    ack_wrong_entity = sess.dispatch_command({
        "command": "move_grabbed",
        "entity_id": "yellow_rock",
        "x": 3.0,
        "y": 3.0,
        "player_seq": 15,
    })
    assert ack_wrong_entity["status"] == "error"
    assert sess.habitat.entities["yellow_rock"].position.x == rock_pos_before.x

    # 4. Clear interactions clears all active manipulation state
    sess.clear_caretaker_interactions()
    assert sess.habitat.held_entity_id is None
    assert sess.habitat.is_caretaker_touching is False
    assert sess.habitat.pointed_entity_id is None
    assert sess.habitat.caretaker_gesture == CaretakerGesture.NONE

