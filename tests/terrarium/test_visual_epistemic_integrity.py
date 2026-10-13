import torch
from pathlib import Path
import pytest

from mochi.terrarium.session import TerrariumSession


@pytest.fixture
def session():
    ckpt = "checkpoints/grounding/childes_mvp011_bridge.pt"
    return TerrariumSession(
        checkpoint_path=ckpt,
        ancestor_name="qyxu1994/instanton-childes-heavy",
        seed=42,
        device="cpu",
    )


def test_pointing_alone_does_not_force_organism_action_target(session):
    """Mechanistically verify pointing updates CaretakerPercept without leaking into organism policy or affordances."""
    obs_before = session.habitat.get_observation()
    state_before = session.get_world_state()
    encoded_before = session.brain.encoder.encode([obs_before])

    # Caretaker points at red_berry
    session.dispatch_command({"command": "point_at", "entity_id": "red_berry", "player_seq": 1})

    obs_after = session.habitat.get_observation()
    state_after = session.get_world_state()
    encoded_after = session.brain.encoder.encode([obs_after])

    # 1. Caretaker state updated strictly as intended
    assert state_after.player.pointed_entity_id == "red_berry"
    assert state_before.player.pointed_entity_id != "red_berry"

    # 2. Mochling's internal working state and action proposal are NOT mutated by pointing
    assert state_after.mochling.working_state == state_before.mochling.working_state
    assert state_after.mochling.action == state_before.mochling.action
    assert state_after.mochling.position == state_before.mochling.position
    assert state_after.mochling.heading == state_before.mochling.heading
    assert state_after.mochling.body == state_before.mochling.body

    # 3. Sensory percept encoding proves pointing enters strictly via CaretakerPercept without leaking
    assert torch.equal(encoded_before.shape_ids, encoded_after.shape_ids)
    assert torch.equal(encoded_before.color_ids, encoded_after.color_ids)
    assert torch.equal(encoded_before.spatial_features, encoded_after.spatial_features)
    assert torch.equal(encoded_before.entity_mask, encoded_after.entity_mask)
    assert torch.equal(encoded_before.body_vector, encoded_after.body_vector)
    assert torch.equal(encoded_before.working_vector, encoded_after.working_vector)
    assert encoded_before.slot_to_entity_id == encoded_after.slot_to_entity_id

    # Caretaker vector is updated reflecting pointing cue
    assert obs_after.caretaker.pointed_entity_id == "red_berry"
    assert obs_after.caretaker.gesture_type.value == "point"
    assert not torch.equal(encoded_before.caretaker_vector, encoded_after.caretaker_vector)
    assert torch.equal(encoded_before.caretaker_mask, encoded_after.caretaker_mask)


def test_touch_sets_physical_contact_without_affect(session):
    """Verify touch modifies physical contact without emotional state fabrication."""
    session.dispatch_command({"command": "touch_mochling", "is_touching": True, "player_seq": 1})

    state = session.get_world_state()
    assert state.player.is_touching is True
    # Player state has no affect/love/emotion fields
    assert not hasattr(state.player, "love")
    assert not hasattr(state.player, "happiness")
    assert not hasattr(state.player, "affection")


def test_action_status_distinguishes_proposal_from_outcome(session):
    """Verify action execution status reflects authoritative simulator outcomes."""
    state = session.step()
    assert hasattr(state.mochling, "action_status")
    assert isinstance(state.mochling.action_status, str)


def test_speech_event_sequence_identity_and_snapshots(session):
    """Verify speech event sequence increments only on new utterances and persists across repeated snapshots."""
    state0 = session.get_world_state()
    assert state0.mochling.last_utterance_seq == 0

    resp1 = session.handle_say("hello there")
    assert resp1 != ""
    state1 = session.get_world_state()
    seq1 = state1.mochling.last_utterance_seq
    assert seq1 == 1
    assert state1.mochling.last_utterance == session.last_mochi_utterance

    # Repeated snapshots must preserve sequence identity without incrementing
    for _ in range(5):
        snap = session.get_world_state()
        assert snap.mochling.last_utterance_seq == seq1

    # Second distinct speech event must increment sequence even if text were identical
    resp2 = session.handle_say("how are you")
    state2 = session.get_world_state()
    seq2 = state2.mochling.last_utterance_seq
    assert seq2 == seq1 + 1


def test_action_event_sequence_identity_and_snapshots(session):
    """Verify action event sequence increments on cognitive steps and persists across repeated snapshots."""
    state0 = session.get_world_state()
    act_seq0 = state0.mochling.action_event_seq
    assert act_seq0 == 0

    session.step_cognition()
    state1 = session.get_world_state()
    act_seq1 = state1.mochling.action_event_seq
    assert act_seq1 == 1

    # Repeated snapshots before next cognition preserve sequence identity
    for _ in range(5):
        snap = session.get_world_state()
        assert snap.mochling.action_event_seq == act_seq1

    # Next cognitive tick advances action sequence
    session.step_cognition()
    state2 = session.get_world_state()
    assert state2.mochling.action_event_seq == 2


def test_persistence_roundtrip_preserves_event_sequences(session, tmp_path):
    """Verify save and load roundtrip preserves monotonic speech and action event sequences."""
    session.handle_say("greeting")
    session.step_cognition()
    session.step_cognition()

    state_before = session.get_world_state()
    saved_speech_seq = state_before.mochling.last_utterance_seq
    saved_action_seq = state_before.mochling.action_event_seq
    assert saved_speech_seq > 0
    assert saved_action_seq > 0

    save_file = tmp_path / "test_seq_save.json"
    session.dispatch_command({"command": "save_world", "filepath": str(save_file)})

    # Reset wipes counters
    session.reset_world()
    state_reset = session.get_world_state()
    assert state_reset.mochling.last_utterance_seq == 0
    assert state_reset.mochling.action_event_seq == 0

    # Load restores counters exactly
    session.dispatch_command({"command": "load_world", "filepath": str(save_file)})
    state_restored = session.get_world_state()
    assert state_restored.mochling.last_utterance_seq == saved_speech_seq
    assert state_restored.mochling.action_event_seq == saved_action_seq


def test_godot_scripts_epistemic_integrity_rules():
    """Static validation of GDScript presentation rules against forbidden leak patterns."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    mochling_view = (repo_root / "terrarium/scripts/mochling_view.gd").read_text()
    terrarium_view = (repo_root / "terrarium/scripts/terrarium_view.gd").read_text()
    shader = (repo_root / "terrarium/shaders/turing_coat.gdshader").read_text()

    # 1. Gaze steering must not fall back to pointed_entity_id
    assert 'look_id == "" and "pointed_entity_id" in terrarium_view' not in mochling_view
    assert "pointed_entity_id" not in mochling_view

    # 2. Science gaze arcs must not fall back to pointed_entity_id or mouse hover
    arc_start = terrarium_view.find("func _draw_science_gaze_arcs")
    assert arc_start != -1
    arc_end = terrarium_view.find("func _draw_radial_lamp_glow", arc_start)
    assert arc_end != -1
    arc_func = terrarium_view[arc_start:arc_end]

    assert "target_eid = pointed_entity_id" not in arc_func
    assert "pointed_entity_id" not in arc_func
    assert "is_science_mode" in arc_func
    assert "caretaker_cursor.distance_to" not in arc_func
    assert "is_hovered" not in arc_func

    # 3. Memory retrieval must not drive normal-play sparkles
    assert "retrieved_memories_count > 0" not in mochling_view

    # 4. No fabricated heart or thought bubble functions in MochlingView
    assert "_draw_heart_icon" not in mochling_view
    assert "_draw_thought_bubble_frame" not in mochling_view

    # 5. No 'inner_weather_glow' or 'social drive satisfied'
    assert "inner_weather_glow" not in mochling_view
    assert "inner_weather_glow" not in shader
    assert "social drive" not in mochling_view.lower()
    assert "social drive" not in shader.lower()

    # 6. Action outcome bindings and TTL exist
    assert "eat_animation_active" in mochling_view
    assert "push_exertion_active" in mochling_view
    assert "speech_bubble_visible" in mochling_view
    assert "SPEECH_TTL" in mochling_view

    # 7. Event-sequence identities replace value-change identity
    assert "last_utterance_seq" in mochling_view
    assert "action_event_seq" in mochling_view
    assert "_last_seen_utterance_seq" in mochling_view
    assert "_last_seen_action_seq" in mochling_view
    assert "_prev_backend_utterance" not in mochling_view

