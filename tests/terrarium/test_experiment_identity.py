"""Tests for experiment-identity and step-decision attribution across sessions."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mochi.actions.schema import Action, ActionVerb
from mochi.terrarium.protocol import parse_player_command, StepCommand, WorldState
from mochi.terrarium.session import PRIMARY_ACTOR_ID, TerrariumSession
from mochi.terrarium.session_attribution import new_world_id
from tests.terrarium.test_population_transport import RecordedTestBrain, scripted_session


class _StubSessionBrain(RecordedTestBrain):
    """Lightweight CPU stub satisfying TerrariumSession's brain surface."""

    def __init__(self, ancestor_name: str, device: str = "cpu", seed: int = 0) -> None:
        super().__init__(seed=seed, action=Action(ActionVerb.LOOK, target_id="red_berry"))
        self.model_name = ancestor_name
        self.device = device

    def load_bridge_checkpoint(self, path) -> None:
        self.checkpoint_identity = {"checkpoint_id": "stub-bridge", "sha256": "0" * 64}

    def load_speech_adapter(self, path) -> None:
        pass

    def load_motor_adapter(self, path) -> None:
        pass


@pytest.fixture
def fast_session(monkeypatch, tmp_path):
    monkeypatch.setattr("mochi.terrarium.session.MochiCausalBrain", _StubSessionBrain)
    return TerrariumSession(
        checkpoint_path=Path(__file__),
        ancestor_name="stub-ancestor",
        seed=42,
        device="cpu",
        log_session=False,
        log_dir=tmp_path / "logs",
    )


def test_new_world_id_is_rng_clean():
    py_state = random.getstate()
    torch_state = torch.get_rng_state()
    ids = {new_world_id() for _ in range(10)}
    assert len(ids) == 10
    assert all(isinstance(i, str) and len(i) > 0 for i in ids)
    assert random.getstate() == py_state
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_parse_step_command_supports_optional_mochling_id():
    cmd_default = parse_player_command({"command": "step", "player_seq": 3})
    assert isinstance(cmd_default, StepCommand)
    assert cmd_default.mochling_id is None
    assert cmd_default.player_seq == 3

    cmd_target = parse_player_command({"command": "step", "player_seq": 4, "mochling_id": "mochi-2"})
    assert isinstance(cmd_target, StepCommand)
    assert cmd_target.mochling_id == "mochi-2"
    assert cmd_target.player_seq == 4


def test_session_step_ack_and_state_attribution(fast_session):
    assert fast_session.world_id
    ack = fast_session.dispatch_command({"command": "step", "player_seq": 1})
    assert ack is not None
    assert ack["type"] == "player_ack"
    assert ack["status"] == "ok"
    assert ack["command"] == "step"
    assert ack["world_id"] == fast_session.world_id
    assert ack["timeline_epoch"] == fast_session.timeline_epoch
    assert ack["tick"] == 1
    assert ack["last_applied_player_seq"] == 1
    assert ack["decision_occurred"] is True
    assert ack["actor_id"] == PRIMARY_ACTOR_ID
    assert ack["decision_tick"] == 1
    assert ack["action_event_seq"] == 1
    assert ack["proposed_action"] == {"verb": "look", "target_id": "red_berry"}
    assert ack["executed_action"] is not None
    assert ack["execution_source"] == "controller"
    assert ack["actor_decisions"][PRIMARY_ACTOR_ID]["decision_tick"] == 1
    assert ack["actor_decisions"][PRIMARY_ACTOR_ID]["proposed_action"] == ack["proposed_action"]

    state = fast_session.get_world_state()
    assert state.world_id == fast_session.world_id
    assert state.mochling.decision_tick == 1
    # Round-trip serialization preserves world_id and decision_tick
    roundtrip = WorldState.from_dict(copy.deepcopy(state.to_dict()))
    assert roundtrip.world_id == fast_session.world_id
    assert roundtrip.mochling.decision_tick == 1


def test_session_step_no_decision_at_low_speed(fast_session):
    fast_session.dispatch_command({"command": "set_speed", "speed": 0.25, "player_seq": 1})
    ack = fast_session.dispatch_command({"command": "step", "player_seq": 2})
    assert ack["type"] == "player_ack"
    assert ack["status"] == "ok"
    assert ack["command"] == "step"
    assert ack["world_id"] == fast_session.world_id
    assert ack["decision_occurred"] is False
    assert ack["actor_decisions"] == {}
    assert "actor_id" not in ack
    assert fast_session.get_world_state().mochling.decision_tick == 0


def test_session_pause_resume_reset_load_rotate_world_id(fast_session, tmp_path):
    wid0 = fast_session.world_id
    epoch0 = fast_session.timeline_epoch

    pause_ack = fast_session.dispatch_command({"command": "pause", "player_seq": 1})
    assert pause_ack["command"] == "pause"
    assert pause_ack["world_id"] == wid0
    assert pause_ack["timeline_epoch"] == epoch0

    resume_ack = fast_session.dispatch_command({"command": "resume", "player_seq": 2})
    assert resume_ack["command"] == "resume"
    assert resume_ack["world_id"] == wid0
    assert resume_ack["timeline_epoch"] == epoch0

    save_path = tmp_path / "world_save.json"
    fast_session.dispatch_command({"command": "save_world", "filepath": str(save_path), "player_seq": 3})

    reset_ack = fast_session.dispatch_command({"command": "reset_world", "seed": 99, "player_seq": 4})
    wid1 = fast_session.world_id
    assert wid1 != wid0
    assert fast_session.timeline_epoch == epoch0 + 1
    assert reset_ack["command"] == "reset_world"
    assert reset_ack["world_id"] == wid1
    assert reset_ack["timeline_epoch"] == fast_session.timeline_epoch
    assert fast_session.get_world_state().world_id == wid1

    load_ack = fast_session.dispatch_command({"command": "load_world", "filepath": str(save_path), "player_seq": 5})
    wid2 = fast_session.world_id
    assert wid2 not in (wid0, wid1)
    assert load_ack["command"] == "load_world"
    assert load_ack["world_id"] == wid2
    assert load_ack["timeline_epoch"] == epoch0 + 2
    assert fast_session.get_world_state().world_id == wid2


def test_population_step_ack_multi_actor_and_targeting():
    sess = scripted_session(seed=7, action=Action(ActionVerb.LOOK, target_id="red_berry"))
    wid0 = sess.world_id
    assert wid0

    ack1 = sess.dispatch_command({"command": "step", "player_seq": 1})
    assert ack1["type"] == "player_ack"
    assert ack1["status"] == "ok"
    assert ack1["command"] == "step"
    assert ack1["world_id"] == wid0
    assert ack1["decision_occurred"] is True
    assert set(ack1["actor_decisions"]) == {"mochi-1", "mochi-2"}
    assert ack1["actor_id"] == "mochi-1"
    assert ack1["decision_tick"] == 1
    assert ack1["proposed_action"] == {"verb": "look", "target_id": "red_berry"}

    ack2 = sess.dispatch_command({"command": "step", "player_seq": 2, "mochling_id": "mochi-2"})
    assert ack2["status"] == "ok"
    assert ack2["actor_id"] == "mochi-2"
    assert ack2["decision_tick"] == 2
    assert ack2["actor_decisions"]["mochi-2"]["action_event_seq"] == 2

    tick_before = sess.habitat.tick
    seqs_before = {a.id: a.cognition.action_event_seq for a in sess.runtime.actors}
    bad_ack = sess.dispatch_command({"command": "step", "player_seq": 3, "mochling_id": "nope"})
    assert bad_ack["type"] == "player_ack"
    assert bad_ack["status"] == "error"
    assert bad_ack["command"] == "step"
    assert "nope" in bad_ack["message"]
    assert sess.habitat.tick == tick_before
    assert {a.id: a.cognition.action_event_seq for a in sess.runtime.actors} == seqs_before


def test_population_pause_resume_reset_load_world_id(tmp_path):
    sess = scripted_session(seed=7)
    wid0 = sess.world_id
    epoch0 = sess.timeline_epoch

    pause_ack = sess.dispatch_command({"command": "pause", "player_seq": 1})
    assert pause_ack["command"] == "pause"
    assert pause_ack["world_id"] == wid0
    assert pause_ack["timeline_epoch"] == epoch0

    resume_ack = sess.dispatch_command({"command": "resume", "player_seq": 2})
    assert resume_ack["command"] == "resume"
    assert resume_ack["world_id"] == wid0
    assert resume_ack["timeline_epoch"] == epoch0

    save_path = tmp_path / "pop_save.json"
    sess.dispatch_command({"command": "save_world", "filepath": str(save_path), "player_seq": 3})

    reset_ack = sess.dispatch_command({"command": "reset_world", "seed": 11, "player_seq": 4})
    wid1 = sess.world_id
    assert wid1 != wid0
    assert reset_ack["command"] == "reset_world"
    assert reset_ack["world_id"] == wid1
    assert reset_ack["timeline_epoch"] == epoch0 + 1
    assert sess.get_world_state().world_id == wid1

    load_ack = sess.dispatch_command({"command": "load_world", "filepath": str(save_path), "player_seq": 5})
    wid2 = sess.world_id
    assert wid2 not in (wid0, wid1)
    assert load_ack["command"] == "load_world"
    assert load_ack["world_id"] == wid2
    assert load_ack["timeline_epoch"] == epoch0 + 2
    assert sess.get_world_state().world_id == wid2
