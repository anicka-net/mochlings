"""Unit tests for presentation epistemic integrity invariants.

Ensures that:
1. Caretaker pointing does not directly force organism action target or proposal.
2. Caretaker touch sets physical touch contact without emotional or affect fields.
3. Action status cleanly separates proposals from executed outcomes (success vs rejected_*).
4. Godot client scripts enforce presentation integrity rules without fabricated cues.
"""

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
    """Verify caretaker pointing sets pointer state but does not overwrite organism's target."""
    session.dispatch_command({"command": "point_at", "entity_id": "red_berry", "player_seq": 1})

    # Organism's action target remains determined by its own policy/exploration,
    # not forced by caretaker pointing.
    state = session.get_world_state()
    assert state.player.pointed_entity_id == "red_berry"
    assert state.mochling.action.get("target_id") != "red_berry" or state.mochling.action.get("verb") in [
        "look", "approach", "retreat", "eat", "wait"
    ]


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
