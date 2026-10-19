"""Regression tests for sequenced caretaker speech and pointer acknowledgements.

Use the real command parser and habitat, but a deterministic speech stub so
transport idempotency does not depend on model weights or generation latency.
"""

from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.server import TerrariumServer
from mochi.terrarium.session import TerrariumSession


class SpeechSession:
    dispatch_command = TerrariumSession.dispatch_command

    def __init__(self):
        self.habitat = TerrariumHabitat(seed=42)
        self.last_applied_player_seq = 0
        self._last_say_ack = None
        self.generated = []

    def handle_say(self, text):
        self.generated.append(text)
        return f"generated-{len(self.generated)}"


def say(text, seq):
    return {"command": "say", "text": text, "player_seq": seq}


def test_duplicate_say_replays_original_ack_without_generating():
    session = SpeechSession()
    original = session.dispatch_command(say("Hello Mochi", 1))
    repeated = session.dispatch_command(say("Hello Mochi", 1))

    assert original == repeated
    assert original["status"] == "ok"
    assert original["player_seq"] == 1
    assert original["mochi_response"] == "generated-1"
    assert session.generated == ["Hello Mochi"]


def test_old_say_replay_after_other_commands_is_still_side_effect_free():
    session = SpeechSession()
    original = session.dispatch_command(say("Hello", 1))
    assert session.dispatch_command({
        "command": "move_pointer", "x": 3.0, "y": 2.0, "player_seq": 2,
    })["status"] == "ok"

    assert session.dispatch_command(say("Hello", 1)) == original
    assert session.last_applied_player_seq == 2
    assert session.dispatch_command(say("New turn", 3))["mochi_response"] == "generated-2"
    assert session.generated == ["Hello", "New turn"]
    assert session.dispatch_command(say("Hello", 1))["status"] == "stale"


def test_sequence_reuse_with_different_speech_is_not_accepted():
    session = SpeechSession()
    session.dispatch_command(say("First", 7))
    wrong_payload = session.dispatch_command(say("Different", 7))
    assert wrong_payload["status"] == "stale"
    assert session.generated == ["First"]

    # Equal to an already applied non-speech sequence is not a new speech turn.
    session.dispatch_command({"command": "move_pointer", "x": 1.0, "y": 1.0, "player_seq": 8})
    assert session.dispatch_command(say("Also different", 8))["status"] == "stale"
    assert session.generated == ["First"]


def test_new_owner_starts_a_fresh_speech_sequence_namespace():
    session = SpeechSession()
    session.dispatch_command(say("Same words", 1))
    server = TerrariumServer(session)
    server._claim_owner(object())
    assert session._last_say_ack is None
    assert session.last_applied_player_seq == 0
    assert session.habitat.last_applied_player_seq == 0

    result = session.dispatch_command(say("Same words", 1))
    assert result["mochi_response"] == "generated-2"
    assert session.generated == ["Same words", "Same words"]


def test_legacy_unsequenced_say_is_not_accidentally_blocked():
    session = SpeechSession()
    assert session.dispatch_command(say("Hello", 0))["status"] == "ok"
    assert session.dispatch_command(say("Hello", 0))["status"] == "ok"
    assert session.generated == ["Hello", "Hello"]


def test_pointer_ack_reports_failed_hand_move(monkeypatch):
    session = SpeechSession()
    before = session.habitat.caretaker_pos
    monkeypatch.setattr(session.habitat, "move_hand", lambda *args, **kwargs: False)
    result = session.dispatch_command({
        "command": "move_pointer", "x": 8.0, "y": 6.0, "player_seq": 1,
    })
    assert result["status"] == "error"
    assert result["command"] == "move_pointer"
    assert session.habitat.caretaker_pos == before
