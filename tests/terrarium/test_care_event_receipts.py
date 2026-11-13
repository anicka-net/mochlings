"""L1a care receipts: hand-feed events are identifiable, monotonic and honest.

A hand-feed runs no cognitive tick, so its receipt must say that itself
(``neural_action: "none"``, ``memory_written: None``) and must be addressable
by a number that no reset or replay can reuse (``care_seq``). The 24-item
ring keeps receipts bounded; ``care_seq`` makes the drop detectable.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mochi.core.physiology import BodyState
from mochi.terrarium.care import hand_feed
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints/grounding/childes_mvp011_bridge.pt"


def _feed(session: TerrariumSession, seq: int) -> dict:
    pos = session.habitat.creature_pos
    session.habitat.caretaker_pos = pos
    session.habitat.primary_creature.body_state = BodyState(energy=.4, hunger=.8)
    food = session.habitat.spawn_entity(kind="food", shape="circle", color="red",
                                        x=pos.x + .5, y=pos.y)
    ack = session.dispatch_command({"command": "hand_feed", "entity_id": food,
                                    "player_seq": seq})
    assert ack["status"] == "ok"
    return ack["event"]


def test_receipts_carry_the_l1a_contract_fields():
    session = TerrariumSession(seed=42, checkpoint_path=CHECKPOINT)
    event = _feed(session, 1)
    assert event["care_seq"] == 1
    assert event["neural_action"] == "none"
    assert event["memory_written"] is None
    assert event["source"] == "caretaker" and event["kind"] == "hand_feed"
    # The pinned explanation is the receipt for this very feed.
    pinned = session.primary_cognition.last_explanation
    assert pinned["event_kind"] == "care_hand_feed"
    assert pinned["event_id"] == "mochi-1/0/care_hand_feed/1"
    assert pinned["parameters"]["decisions_unchanged"] is True


def test_care_seq_increments_monotonically():
    session = TerrariumSession(seed=42, checkpoint_path=CHECKPOINT)
    seqs = [_feed(session, n)["care_seq"] for n in (1, 2, 3)]
    assert seqs == [1, 2, 3]
    assert session.habitat.care_seq == 3


def test_care_seq_survives_a_player_seq_reset():
    """player_seq restarts at 0 on a world reset; receipts must not."""
    session = TerrariumSession(seed=42, checkpoint_path=CHECKPOINT)
    first = _feed(session, 5)
    assert first["care_seq"] == 1 and first["player_seq"] == 5
    session.reset_world()
    assert session.last_applied_player_seq == 0
    assert session.habitat.care_events == []
    second = _feed(session, 1)
    assert second["player_seq"] == 1
    assert second["care_seq"] == 2, "a receipt number must never be reused"


def test_24_item_ring_drop_is_detectable_via_care_seq():
    habitat = TerrariumHabitat(seed=42)
    actor = habitat.primary_creature
    habitat.caretaker_pos = actor.position
    for number in range(26):
        actor.body_state = BodyState(energy=.4, hunger=.8)
        food = habitat.spawn_entity(kind="food", shape="circle", color="red",
                                    x=actor.position.x + .5, y=actor.position.y)
        assert hand_feed(habitat, actor, "mochi-1", food, number,
                         regrow_at_origin=False)["status"] == "ok"
    assert len(habitat.care_events) == 24
    # The ring dropped receipts 1 and 2; the surviving sequence says so.
    assert [e["care_seq"] for e in habitat.care_events] == list(range(3, 27))
    assert habitat.care_seq == 26
    assert all(e["neural_action"] == "none" for e in habitat.care_events)


def test_receipts_survive_save_and_load_without_reuse(tmp_path):
    session = TerrariumSession(seed=42, checkpoint_path=CHECKPOINT)
    _feed(session, 1)
    _feed(session, 2)
    path = tmp_path / "save.json"
    assert session.dispatch_command({"command": "save_world", "filepath": str(path),
                                     "player_seq": 3})["status"] == "ok"
    _feed(session, 4)  # a third receipt the save does not know about
    assert session.habitat.care_seq == 3
    assert session.dispatch_command({"command": "load_world", "filepath": str(path),
                                     "player_seq": 5})["status"] == "ok"
    assert session.habitat.care_seq == 2, "the counter restores with the receipts"
    assert [e["care_seq"] for e in session.habitat.care_events] == [1, 2]
    # The next receipt continues after the restored ones: no reuse, no collision.
    event = _feed(session, 6)
    assert event["care_seq"] == 3


def test_legacy_saves_without_receipt_numbers_still_load(tmp_path):
    session = TerrariumSession(seed=42, checkpoint_path=CHECKPOINT)
    _feed(session, 1)
    path = tmp_path / "legacy.json"
    assert session.dispatch_command({"command": "save_world", "filepath": str(path),
                                     "player_seq": 2})["status"] == "ok"
    bundle = json.loads(path.read_text())
    bundle.pop("care_seq", None)
    for event in bundle.get("care_events", []):
        event.pop("care_seq", None)
        event.pop("neural_action", None)
        event.pop("memory_written", None)
    path.write_text(json.dumps(bundle))
    assert session.dispatch_command({"command": "load_world", "filepath": str(path),
                                     "player_seq": 3})["status"] == "ok"
    assert session.habitat.care_events[0].get("care_seq") is None
    # The live counter keeps counting from where this habitat instance was.
    event = _feed(session, 4)
    assert event["care_seq"] == 2
