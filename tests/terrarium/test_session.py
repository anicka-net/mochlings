"""Unit tests for the authoritative TerrariumSession."""

from pathlib import Path
import pytest

from mochi.terrarium.session import TerrariumSession


@pytest.fixture
def session(tmp_path):
    """Create a test terrarium session with session logging."""
    ckpt = "checkpoints/grounding/childes_mvp07b_bridge.pt"
    sess = TerrariumSession(
        checkpoint_path=ckpt,
        ancestor_name="qyxu1994/instanton-childes-heavy",
        seed=42,
        device="cpu",
        log_session=True,
        log_dir=tmp_path / "logs",
    )
    return sess


def test_session_step_and_world_state(session):
    """Step session and verify generated WorldState adheres to architectural invariants."""
    state = session.step()

    assert state.tick == 1
    assert state.mochling.position["x"] > 0
    assert state.mochling.position["y"] > 0
    assert state.mochling.body["energy"] > 0
    assert state.mochling.action["verb"] in ["look", "approach", "eat", "interact", "sleep", "wait"]

    # Invariant: No privileged label leakage
    for e in state.entities:
        ent_dict = e.to_dict()
        assert "is_edible" not in ent_dict
        assert "nutrition" not in ent_dict
        assert "affordances" not in ent_dict

    # Science telemetry present
    assert state.debug_telemetry is not None
    assert state.debug_telemetry.decision_latency_ms >= 0.0
    assert "look" in state.debug_telemetry.post_mask_verb_probs

    # Verify session log entry was written
    assert session.log_file is not None
    assert session.log_file.exists()


def test_session_command_dispatch(session, tmp_path):
    """Verify commands dispatch correctly through the session."""
    # Point at berry
    res = session.dispatch_command({"command": "point_at", "entity_id": "red_berry"})
    assert res["status"] == "ok"
    assert session.habitat.pointed_entity_id == "red_berry"

    # Touch mochling
    res = session.dispatch_command({"command": "touch_mochling", "is_touching": True})
    assert res["status"] == "ok"
    assert session.habitat.is_caretaker_touching is True

    # Move object
    res = session.dispatch_command({"command": "move_object", "entity_id": "red_berry", "x": 6.0, "y": 6.0})
    assert res["status"] == "ok"
    assert session.habitat.entities["red_berry"].position.x == 6.0

    # Pause and Step
    session.dispatch_command({"command": "pause"})
    assert session.is_paused is True

    tick_before = session.habitat.tick
    session.step()  # should not advance when paused
    assert session.habitat.tick == tick_before

    session.dispatch_command({"command": "step"})  # explicit single step while paused
    assert session.habitat.tick == tick_before + 1

    # Resume
    session.dispatch_command({"command": "resume"})
    assert session.is_paused is False

    # Speed
    session.dispatch_command({"command": "set_speed", "speed": 2.0})
    assert session.speed_multiplier == 2.0

    # Save and Load
    save_path = tmp_path / "manual_save.json"
    session.dispatch_command({"command": "save_world", "filepath": str(save_path)})
    assert save_path.exists()

    load_res = session.dispatch_command({"command": "load_world", "filepath": str(save_path)})
    assert load_res["status"] == "ok"

    # Reset
    reset_res = session.dispatch_command({"command": "reset_world", "seed": 99})
    assert reset_res["status"] == "ok"
    assert session.seed == 99
    assert session.habitat.tick == 0
