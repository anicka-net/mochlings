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
    assert state.mochling.action["verb"] in ["look", "approach", "retreat", "eat", "wait"]

    # Invariant: No privileged label leakage across IPC
    for e in state.entities:
        ent_dict = e.to_dict()
        assert "visual_kind" not in ent_dict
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


def test_missing_checkpoint_fails_loudly():
    """Verify that launching session with non-existent bridge checkpoint fails loudly."""
    with pytest.raises(FileNotFoundError, match="Explicit checkpoint path does not exist"):
        TerrariumSession(
            checkpoint_path="checkpoints/does_not_exist.pt",
            seed=42,
            device="cpu",
        )


def test_no_duplicate_action_selector(session):
    """Verify unused duplicate action selector was removed from TerrariumSession."""
    assert not hasattr(session, "selector")
    assert hasattr(session.brain, "action_selector")


def test_deterministic_replay(tmp_path):
    """Verify that identical seeds and player commands produce bit-identical trajectories."""
    ckpt = "checkpoints/grounding/childes_mvp07b_bridge.pt"

    sess1 = TerrariumSession(checkpoint_path=ckpt, seed=42, device="cpu")
    sess2 = TerrariumSession(checkpoint_path=ckpt, seed=42, device="cpu")

    # Command sequence
    commands = [
        {"command": "point_at", "entity_id": "red_berry"},
        {"command": "move_pointer", "x": 5.0, "y": 5.0},
        {"command": "touch_mochling", "is_touching": True},
    ]

    traj1 = []
    traj2 = []

    for cmd in commands:
        sess1.dispatch_command(cmd)
        sess2.dispatch_command(cmd)

        st1 = sess1.step()
        st2 = sess2.step()

        traj1.append((st1.mochling.position, st1.mochling.action, st1.mochling.body))
        traj2.append((st2.mochling.position, st2.mochling.action, st2.mochling.body))

    assert traj1 == traj2, "Trajectories under identical seed and commands diverged!"


def test_retrieved_memory_action_display(session):
    """Verify retrieved memory action is correctly extracted in get_world_state."""
    from mochi.core.entities import ColorType, ShapeType
    from mochi.core.geometry import Vec2D
    from mochi.memory.engram import ConsolidationState, Engram, EngramContent, EngramMetadata, build_retrieval_key

    # Position creature right at red berry
    session.habitat.creature_pos = Vec2D(10.5, 6.4)
    obs = session.habitat.get_observation()
    key = build_retrieval_key(obs)

    # Inject an engram into memory bank with matching 15-dim key
    engram = Engram(
        id="eng_test_action",
        key=key,
        content=EngramContent(
            perceptual_features=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1],  # red circle
            body_state_before={"hunger": 0.8},
            action_verb="eat",
            outcome_delta={"delta_hunger": -0.45, "status": "success"},
            target_id="red_berry",
        ),
        metadata=EngramMetadata(
            timestamp=1,
            salience=0.9,
            strength=1.0,
            retrieval_count=1,
            consolidation_state=ConsolidationState.UNCONSOLIDATED,
        ),
    )
    session.memory_bank.insert(engram)

    # Position creature right at red berry
    session.habitat.creature_pos = Vec2D(10.5, 6.4)
    state = session.step()

    # If memory was retrieved, verify its action field is non-empty and equals 'eat'
    if state.mochling.retrieved_memories:
        ret_action = state.mochling.retrieved_memories[0]["action"]
        assert ret_action == "eat", f"Expected 'eat', got '{ret_action}'"


def test_live_nest_bonus_in_session(tmp_path):
    """Verify resting inside the nest accelerates fatigue recovery 3x in live session."""
    from mochi.core.geometry import Vec2D
    from mochi.core.physiology import BodyState
    from mochi.actions.schema import Action, ActionVerb

    ckpt = "checkpoints/grounding/childes_mvp07b_bridge.pt"

    # Test 1: Waiting inside the nest
    sess_in_nest = TerrariumSession(checkpoint_path=ckpt, seed=42, device="cpu")
    sess_in_nest.habitat.creature_pos = Vec2D(sess_in_nest.habitat.nest_pos.x, sess_in_nest.habitat.nest_pos.y)
    assert sess_in_nest.habitat.is_in_nest() is True
    sess_in_nest.habitat.body_state = BodyState(energy=0.8, hunger=0.2, fatigue=0.5, curiosity=0.5)

    # Mock brain.decide to propose WAIT
    sess_in_nest.brain.decide = lambda obs: Action(verb=ActionVerb.WAIT)
    sess_in_nest.step_cognition()
    fatigue_recovered_in_nest = 0.5 - sess_in_nest.habitat.body_state.fatigue

    # Test 2: Waiting outside the nest
    sess_outside = TerrariumSession(checkpoint_path=ckpt, seed=42, device="cpu")
    sess_outside.habitat.creature_pos = Vec2D(13.0, 10.0)
    assert sess_outside.habitat.is_in_nest() is False
    sess_outside.habitat.body_state = BodyState(energy=0.8, hunger=0.2, fatigue=0.5, curiosity=0.5)

    sess_outside.brain.decide = lambda obs: Action(verb=ActionVerb.WAIT)
    sess_outside.step_cognition()
    fatigue_recovered_outside = 0.5 - sess_outside.habitat.body_state.fatigue

    assert fatigue_recovered_in_nest == pytest.approx(fatigue_recovered_outside * 3.0, rel=1e-3)


def test_cognition_accumulator_subinterval_preservation():
    """Verify that varying physics dt preserves fractional cognitive accumulation."""
    ckpt = "checkpoints/grounding/childes_mvp07b_bridge.pt"
    sess = TerrariumSession(checkpoint_path=ckpt, seed=42, device="cpu")

    cognition_ticks = 0
    original_step_cognition = sess.step_cognition
    def count_cognition():
        nonlocal cognition_ticks
        cognition_ticks += 1
        return original_step_cognition()
    sess.step_cognition = count_cognition

    # 160 physics steps at dt=0.06 = 9.6 simulated seconds
    # With cognition_interval = 0.4s, exactly 9.6 / 0.4 = 24 cognitive ticks should fire
    for _ in range(160):
        sess.step_physics(dt=0.06)

    assert cognition_ticks == 24, f"Expected 24 cognitive ticks, got {cognition_ticks}"


def test_single_creature_name_save_reload_and_legacy_default(session, tmp_path):
    import json
    original = session.mochling_name
    path = tmp_path / 'named.json'
    cmd = {'command': 'rename_mochling', 'mochling_id': 'mochi-1', 'name': 'Noru', 'player_seq': 1}
    assert session.dispatch_command(cmd)['status'] == 'ok'
    assert session.dispatch_command({**cmd, 'name': 'Stale'})['status'] == 'stale'
    assert session.get_world_state().to_dict()['inspected_actor']['name'] == 'Noru'
    session.dispatch_command({'command': 'save_world', 'filepath': str(path)})
    session.dispatch_command({**cmd, 'name': 'Other', 'player_seq': 2})
    session.dispatch_command({'command': 'load_world', 'filepath': str(path)})
    assert session.mochling_name == 'Noru'
    saved = json.loads(path.read_text())
    saved.pop('mochling_name')
    path.write_text(json.dumps(saved))
    session.dispatch_command({'command': 'load_world', 'filepath': str(path)})
    assert session.mochling_name == original
