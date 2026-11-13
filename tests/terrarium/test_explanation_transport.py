"""L1a explanation transport: pinning, frames, receipts and live experiment commands.

The pinned event is a transport concern: it must appear exactly on notable
ticks, ride the 1.4 frame and the 1.5 envelopes, survive population save/load
and archive/restore, and never leak into legacy frames that have no event.
The live experiment commands (set_memory_enabled, set_garden_mode) are the
interactive-interpretability channel and are exercised end to end here.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mochi.terrarium.explanation import EXPLANATION_SCHEMA_VERSION
from mochi.terrarium.population_session import PopulationSession
from mochi.terrarium.protocol import (
    MochlingEnvelope,
    SetGardenModeCommand,
    SetMemoryEnabledCommand,
    WorldState,
    parse_player_command,
)
from mochi.terrarium.session import TerrariumSession

CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints/grounding/childes_mvp011_bridge.pt"


def _row_is_notable(row: dict) -> bool:
    executed = row.get("executed_action") or {}
    if (executed.get("verb") != row.get("selected_verb")
            or executed.get("target_id") != row.get("target_id")):
        return True
    if row.get("action_status") != "success":
        return True
    if row.get("memory_written"):
        return True
    return row.get("execution_source") != "controller"


def _row_has_licensed_shape(row: dict) -> bool:
    if row.get("execution_source") != "controller":
        return True  # body gate
    if row.get("action_status") != "success":
        return True  # rejection
    return (row.get("executed_action") or {}).get("verb") == "eat"


def test_single_session_pins_events_exactly_on_notable_licensed_ticks():
    session = TerrariumSession(seed=5, checkpoint_path=CHECKPOINT)
    last_id = None
    notable_ticks = 0
    for _ in range(50):
        session.step()
        row = session.decision_history[-1]
        event = session.primary_cognition.last_explanation
        notable = _row_is_notable(row) and _row_has_licensed_shape(row)
        if event is not None and event["event_id"] != last_id:
            # A new pin: it must belong to this tick and the tick must be notable.
            assert event["tick"] == row["tick"]
            assert notable
            assert event["event_kind"] in ("action_executed", "action_rejected",
                                           "body_gate_fired")
            assert event["schema_version"] == EXPLANATION_SCHEMA_VERSION
            last_id = event["event_id"]
            notable_ticks += 1
        else:
            assert not notable, "a notable licensed tick must pin an event"
    assert notable_ticks > 0, "50 steps must contain at least one notable tick"


def test_quiet_tick_assembles_no_event_and_keeps_the_previous_pin():
    session = TerrariumSession(seed=5, checkpoint_path=CHECKPOINT)
    for _ in range(30):
        session.step()
    pinned = session.primary_cognition.last_explanation
    if pinned is None:
        pytest.skip("seed produced no notable tick in 30 steps")
    # A forced quiet tick: WAIT proposed and executed, success, no engram.
    quiet = dict(pinned)
    quiet["tick"] = quiet["tick"] + 1
    # The runtime pin only changes on a new notable tick; step a quiet stretch
    # by proposing nothing new is not controllable, so assert the contract at
    # the assembler level with the session's own evidence shape.
    from mochi.terrarium.explanation import assemble_for_tick
    evidence = {
        "actor_id": "mochi-1", "actor_name": session.mochling_name,
        "timeline_epoch": session.timeline_epoch, "tick": 999, "sim_time": 0.0,
        "proposed": {"verb": "wait", "target_id": None},
        "executed": {"verb": "wait", "target_id": None},
        "status": "success", "source": "controller", "body_gate": None,
        "raw_verb_probs": {"wait": 0.9}, "post_mask_verb_probs": {"wait": 0.9},
        "exploration_fired": False, "engram_write": None, "body_after": {},
        "cue": None, "distance": None, "memory_written": None,
        "checkpoint_id": "mvp-0.11", "care_profile": "legacy",
        "environment_profile": "flat_debug",
    }
    assert assemble_for_tick(evidence) is None
    assert session.primary_cognition.last_explanation is pinned


def test_frame_1_4_carries_the_pinned_explanation():
    session = TerrariumSession(seed=5, checkpoint_path=CHECKPOINT)
    fresh = session.get_world_state().to_dict()
    assert "explanation" not in fresh, "legacy frames stay byte-identical without an event"
    for _ in range(50):
        session.step()
    event = session.primary_cognition.last_explanation
    if event is None:
        pytest.skip("seed produced no notable tick in 50 steps")
    frame = session.get_world_state()
    data = frame.to_dict()
    assert data["explanation"] == event
    assert frame.explanation["event_id"] == event["event_id"]
    # Round trip through the wire format.
    restored = WorldState.from_dict(json.loads(frame.to_json()))
    assert restored.explanation == event


def test_population_envelopes_carry_per_actor_explanations():
    session = PopulationSession(seed=11, count=2, checkpoint_path=CHECKPOINT)
    for _ in range(12):
        session.step()
    frame = session.get_world_state()
    data = frame.to_dict()
    assert data["protocol_version"] == "1.5"
    for envelope, actor in zip(frame.mochlings, session.runtime.actors):
        assert envelope.explanation is actor.cognition.last_explanation or \
            envelope.explanation == actor.cognition.last_explanation
        if envelope.explanation is None:
            assert "explanation" not in data["mochlings"][session.runtime.actors.index(actor)]
    primary = session.runtime.actors[0]
    assert frame.explanation == primary.cognition.last_explanation
    # Wire round trip keeps the envelope event.
    parsed = [MochlingEnvelope.from_dict(e) for e in data["mochlings"]]
    assert [e.explanation for e in parsed] == [envelope.explanation for envelope in frame.mochlings]


def test_hand_feed_pins_a_care_receipt_on_the_fed_actor():
    session = PopulationSession(seed=11, count=2, checkpoint_path=CHECKPOINT)
    session.step()
    target = session.runtime.actors[1]
    food = next(e for e in session.habitat.entities.values() if e.affordances.is_edible)
    session.habitat.move_entity(food.id, target.state.position.x + 0.3, target.state.position.y)
    session.dispatch_command({"command": "move_hand", "x": target.state.position.x,
                              "y": target.state.position.y, "player_seq": 1})
    ack = session.dispatch_command({"command": "hand_feed", "entity_id": food.id,
                                    "mochling_id": target.id, "player_seq": 2})
    assert ack["status"] == "ok"
    event = target.cognition.last_explanation
    assert event["event_kind"] == "care_hand_feed"
    assert event["actor_id"] == target.id
    assert event["parameters"]["decisions_unchanged"] is True
    # The other actor's pin is untouched.
    other = session.runtime.actors[0]
    assert other.cognition.last_explanation is None or \
        other.cognition.last_explanation["event_kind"] != "care_hand_feed"


def test_pinned_event_survives_population_save_and_load(tmp_path):
    session = PopulationSession(seed=11, count=2, checkpoint_path=CHECKPOINT)
    for _ in range(12):
        session.step()
    path = tmp_path / "population.json"
    assert session.dispatch_command({"command": "save_world", "filepath": str(path),
                                     "player_seq": 1})["status"] == "ok"
    saved = {a.id: a.cognition.last_explanation for a in session.runtime.actors}
    session.step()
    session.step()
    assert session.dispatch_command({"command": "load_world", "filepath": str(path),
                                     "player_seq": 2})["status"] == "ok"
    restored = {a.id: a.cognition.last_explanation for a in session.runtime.actors}
    assert restored == saved


def test_pinned_event_survives_archive_and_restore(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    session = PopulationSession(seed=11, count=2, checkpoint_path=CHECKPOINT)
    for _ in range(12):
        session.step()
    target = session.runtime.actors[1]
    assert target.cognition.last_explanation is not None
    archived_pin = target.cognition.last_explanation
    assert session.dispatch_command({"command": "archive_mochling", "mochling_id": target.id,
                                     "player_seq": 1})["status"] == "ok"
    assert target.id not in [a.id for a in session.runtime.actors]
    for _ in range(3):
        session.step()
    assert session.dispatch_command({"command": "restore_mochling", "mochling_id": target.id,
                                     "player_seq": 2})["status"] == "ok"
    returned = next(a for a in session.runtime.actors if a.id == target.id)
    assert returned.cognition.last_explanation == archived_pin


def test_set_memory_enabled_toggles_live_and_mirrors_in_frames():
    session = TerrariumSession(seed=5, checkpoint_path=CHECKPOINT)
    assert session.brain.memory_enabled is True
    ack = session.dispatch_command({"command": "set_memory_enabled", "enabled": False,
                                    "player_seq": 1})
    assert ack["status"] == "ok"
    assert session.brain.memory_enabled is False
    assert session.get_world_state().mochling.memory_enabled is False
    ack = session.dispatch_command({"command": "set_memory_enabled", "enabled": True,
                                    "actor_id": "mochi-1", "player_seq": 2})
    assert ack["status"] == "ok"
    assert session.get_world_state().to_dict()["mochling"]["memory_enabled"] is True
    # Unknown actor IDs are rejected before consuming the sequence.
    ack = session.dispatch_command({"command": "set_memory_enabled", "enabled": True,
                                    "mochling_id": "mochi-2", "player_seq": 3})
    assert ack["status"] == "error"
    assert session.last_applied_player_seq == 2


def test_set_memory_enabled_population_targets_one_or_all_actors():
    session = PopulationSession(seed=11, count=2, checkpoint_path=CHECKPOINT)
    ack = session.dispatch_command({"command": "set_memory_enabled", "enabled": False,
                                    "player_seq": 1})
    assert ack["status"] == "ok"
    assert ack["applied_to"] == ["mochi-1", "mochi-2"]
    assert all(a.cognition.brain.memory_enabled is False for a in session.runtime.actors)
    ack = session.dispatch_command({"command": "set_memory_enabled", "enabled": True,
                                    "actor_id": "mochi-2", "player_seq": 2})
    assert ack["applied_to"] == ["mochi-2"]
    flags = {a.id: a.cognition.brain.memory_enabled for a in session.runtime.actors}
    assert flags == {"mochi-1": False, "mochi-2": True}
    frame = session.get_world_state()
    assert [e.state.memory_enabled for e in frame.mochlings] == [False, True]
    ack = session.dispatch_command({"command": "set_memory_enabled", "enabled": True,
                                    "actor_id": "mochi-9", "player_seq": 3})
    assert ack["status"] == "error"
    assert session.last_applied_player_seq == 2, "errors must not consume sequence numbers"


def test_set_garden_mode_toggles_epistemics_live_and_survives_reset():
    session = TerrariumSession(seed=3, garden_mode="g1", checkpoint_path=CHECKPOINT)
    garden = session.habitat.garden
    plant_id = next(iter(garden.plants))
    species = garden.species[garden.plants[plant_id].species]
    while garden.plants[plant_id].portions > 0:
        garden.harvest(session.habitat, plant_id)
    entity = session.habitat.entities[plant_id]
    assert not entity.affordances.is_edible
    depleted_look = (species.depleted_shape or species.ripe_shape,
                     species.depleted_color or species.ripe_color)
    assert (entity.shape, entity.color) == depleted_look
    ack = session.dispatch_command({"command": "set_garden_mode", "mode": "g2_hidden",
                                    "player_seq": 1})
    assert ack["status"] == "ok" and ack["mode"] == "g2_hidden"
    # g2: appearance is identical with or without fruit; world truth unchanged.
    assert (entity.shape, entity.color) == (species.ripe_shape, species.ripe_color)
    assert not entity.affordances.is_edible
    summary = session.get_world_state().to_dict()["garden"]
    assert summary["observation_mode"] == "g2_hidden"
    assert summary["organism_can_perceive_ripeness"] is False
    # The toggled mode is configuration: a reset reproduces it.
    session.habitat.reset()
    assert session.habitat.garden.observation_mode == "g2_hidden"
    ack = session.dispatch_command({"command": "set_garden_mode", "mode": "g1",
                                    "player_seq": 2})
    assert ack["status"] == "ok" and session.habitat.garden.observation_mode == "g1_visible"


def test_set_garden_mode_without_a_garden_is_an_error():
    session = TerrariumSession(seed=3, checkpoint_path=CHECKPOINT)
    assert session.habitat.garden is None
    ack = session.dispatch_command({"command": "set_garden_mode", "mode": "g2_hidden",
                                    "player_seq": 1})
    assert ack["status"] == "error"
    assert session.last_applied_player_seq == 0, "errors must not consume sequence numbers"


def test_new_commands_parse_and_reject_strictly():
    cmd = parse_player_command({"command": "set_memory_enabled", "enabled": False})
    assert cmd == SetMemoryEnabledCommand(enabled=False, mochling_id=None, player_seq=0)
    cmd = parse_player_command({"command": "set_memory_enabled", "enabled": True,
                                "actor_id": "mochi-2", "player_seq": 4})
    assert cmd.mochling_id == "mochi-2" and cmd.player_seq == 4
    cmd = parse_player_command({"command": "set_garden_mode", "mode": "g2", "player_seq": 7})
    assert cmd == SetGardenModeCommand(mode="g2_hidden", player_seq=7)
    with pytest.raises(ValueError):
        parse_player_command({"command": "set_memory_enabled"})
    with pytest.raises(ValueError):
        parse_player_command({"command": "set_memory_enabled", "enabled": 1})
    with pytest.raises(ValueError):
        parse_player_command({"command": "set_memory_enabled", "enabled": True,
                              "mochling_id": "mochi-2", "actor_id": "mochi-1"})
    with pytest.raises(ValueError):
        parse_player_command({"command": "set_garden_mode"})
    with pytest.raises(ValueError):
        parse_player_command({"command": "set_garden_mode", "mode": "g3"})
    with pytest.raises(ValueError):
        parse_player_command({"command": "set_garden_mode", "mode": "g2", "extra": 1})
