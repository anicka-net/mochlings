"""Tests for the MVP-0.14 learning plane backend (protocol v1.4)."""

import pytest

from mochi.terrarium.protocol import PROTOCOL_VERSION, WorldState
from mochi.terrarium.session import TerrariumSession


EXPECTED_VERBS = {"look", "approach", "retreat", "eat", "wait"}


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


def test_protocol_version_is_v1_4():
    """The learning plane rides protocol v1.4."""
    assert PROTOCOL_VERSION == "1.4"


def test_learning_plane_decision_entry(session):
    """A stepped session exposes one real-telemetry decision entry."""
    state = session.step()

    assert state.learning_plane is not None
    assert len(state.learning_plane.decision_history) == 1

    entry = state.learning_plane.decision_history[0]
    assert entry["tick"] == 1
    assert entry["tick"] == state.tick
    assert entry["selected_verb"] in ["look", "approach", "retreat", "eat", "wait"]
    assert isinstance(entry["action_status"], str) and entry["action_status"] != ""
    assert EXPECTED_VERBS <= set(entry["post_mask_verb_probs"])
    assert set(entry["raw_verb_probs"]) == set(entry["post_mask_verb_probs"])
    assert isinstance(entry["exploration_fired"], bool)
    assert isinstance(entry["retrieved_memories"], list)
    for mem in entry["retrieved_memories"]:
        assert "id" in mem and "similarity" in mem
    assert entry["memory_written"] is None or isinstance(entry["memory_written"], str)


def test_decision_history_is_a_bounded_ring(session):
    """The history keeps only the newest 32 decisions."""
    for _ in range(36):
        session.step()

    history = session.get_world_state().learning_plane.decision_history
    assert len(history) == 32
    assert history[0]["tick"] == 5
    assert history[-1]["tick"] == 36
    ticks = [e["tick"] for e in history]
    assert ticks == sorted(ticks)


def test_consolidation_event_recorded_once(session):
    """A due sleep consolidation produces exactly one audit event."""
    session.habitat.sleep_consolidation_due = True
    state = session.step()

    plane = state.learning_plane
    assert plane is not None
    assert len(plane.consolidation_events) == 1

    event = plane.consolidation_events[0]
    assert event["tick"] == plane.decision_history[-1]["tick"]
    assert event["consolidation_index"] == 1
    assert event["remaining_count"] == len(session.memory_bank)
    assert session.last_sleep_consolidation_audit is not None

    # No new event without a new due consolidation.
    next_state = session.step()
    assert len(next_state.learning_plane.consolidation_events) == 1


def test_last_engram_write_tracks_memory_formation(session):
    """A successful eat writes an engram mirrored by last_engram_write."""
    from mochi.actions.schema import Action, ActionVerb
    from mochi.core.geometry import Vec2D

    session.habitat.creature_pos = Vec2D(10.5, 6.4)
    session.brain.decide = lambda obs: Action(verb=ActionVerb.EAT, target_id="red_berry")
    state = session.step_cognition()

    assert len(session.memory_bank) > 0
    write = state.learning_plane.last_engram_write
    assert write is not None
    assert write["id"] == session.latest_written_engram_id
    assert write["tick"] == state.learning_plane.decision_history[-1]["tick"] == state.tick
    assert write["action_verb"] == "eat"
    assert write["target_id"] == "red_berry"
    assert write["outcome_status"] == "success"
    assert write["delta_hunger"] < 0.0
    assert write["cue"] == "red circle"
    assert write["salience"] >= 0.0


def test_rejected_eat_keeps_proposed_selection(session):
    """A validator-clamped EAT still records the brain selection."""
    from mochi.actions.schema import Action, ActionVerb
    from mochi.core.geometry import Vec2D

    session.habitat.creature_pos = Vec2D(6.5, 4.5)  # at the inedible yellow_rock
    session.brain.decide = lambda obs: Action(verb=ActionVerb.EAT, target_id="yellow_rock")
    state = session.step_cognition()

    entry = state.learning_plane.decision_history[-1]
    assert entry["selected_verb"] == "eat"
    assert entry["target_id"] == "yellow_rock"
    assert entry["action_status"] == "rejected_not_edible"
    assert entry["tick"] == 1
    # Validation clamps execution; it never consumes the inedible target.
    assert "yellow_rock" in session.habitat.entities


def test_learning_plane_json_roundtrip_and_legacy_tolerance(session):
    """WorldState JSON roundtrip preserves the plane; v1.3 payloads decode without it."""
    state = session.step()

    payload = state.to_dict()
    assert payload["protocol_version"] == "1.4"
    assert payload["learning_plane"]["decision_history"]

    restored = WorldState.from_dict(payload)
    assert restored.learning_plane is not None
    assert restored.learning_plane.decision_history == payload["learning_plane"]["decision_history"]
    assert restored.learning_plane.consolidation_events == payload["learning_plane"]["consolidation_events"]

    legacy = dict(payload)
    legacy.pop("learning_plane")
    legacy["protocol_version"] = "1.3"
    legacy_state = WorldState.from_dict(legacy)
    assert legacy_state.learning_plane is None


def test_world_state_snapshot_is_deep_copied(session):
    """Mutating a returned snapshot never corrupts session telemetry buffers."""
    session.habitat.sleep_consolidation_due = True
    state = session.step()

    plane = state.learning_plane
    assert plane is not None
    entry = plane.decision_history[0]
    orig_probs = dict(entry["raw_verb_probs"])
    orig_retrieved = list(entry["retrieved_memories"])
    orig_written = entry["memory_written"]
    orig_merged = plane.consolidation_events[0]["merged_count"]

    # Mutate every mutable level of the snapshot.
    entry["raw_verb_probs"]["eat"] = 0.999
    entry["retrieved_memories"].append({"id": "fake", "similarity": 1.0})
    entry["memory_written"] = "tampered"
    plane.consolidation_events[0]["merged_count"] = 999
    if plane.last_engram_write is not None:
        plane.last_engram_write["cue"] = "tampered"

    fresh = session.get_world_state().learning_plane
    fresh_entry = fresh.decision_history[0]
    assert fresh_entry["raw_verb_probs"] == orig_probs
    assert fresh_entry["retrieved_memories"] == orig_retrieved
    assert fresh_entry["memory_written"] == orig_written
    assert fresh.consolidation_events[0]["merged_count"] == orig_merged
    if session.last_engram_write is not None:
        assert fresh.last_engram_write["cue"] == session.last_engram_write["cue"]


def test_reset_and_load_clear_learning_plane(session, tmp_path):
    """Reset and load both start a fresh presentation history."""
    session.step()
    session.step()
    assert len(session.decision_history) == 2

    save_path = tmp_path / "save.json"
    session.dispatch_command({"command": "save_world", "filepath": str(save_path)})
    load_res = session.dispatch_command({"command": "load_world", "filepath": str(save_path)})
    assert load_res["status"] == "ok"
    assert session.decision_history == []
    assert session.last_engram_write is None
    assert session.consolidation_events == []
    assert session.get_world_state().learning_plane.decision_history == []

    # History after a load describes only the restored timeline.
    session.step()
    assert [e["tick"] for e in session.decision_history] == [session.habitat.tick]

    session.reset_world()
    assert session.decision_history == []
    assert session.last_engram_write is None
    assert session.consolidation_events == []
