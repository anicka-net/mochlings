"""Focused tests for terrarium protocol checkpoint identity and player ACK speech feedback."""

from mochi.terrarium.protocol import (
    CaretakerView,
    MochlingStateView,
    PlayerAck,
    SayCommand,
    WorldState,
    parse_player_command,
)


def _make_dummy_world_state(**kwargs) -> WorldState:
    return WorldState(
        tick=1,
        sim_time=0.4,
        is_paused=False,
        speed_multiplier=1.0,
        bounds={"width": 16.0, "height": 12.0},
        nest={"x": 8.0, "y": 6.0, "radius": 2.0},
        entities=[],
        mochling=MochlingStateView(
            position={"x": 8.0, "y": 6.0},
            heading=0.0,
            action={"verb": "wait", "target_id": None},
            action_status="success",
            body={"energy": 1.0, "hunger": 0.0, "fatigue": 0.0, "curiosity": 0.5},
            working_state={},
            appearance={},
        ),
        player=CaretakerView(),
        **kwargs,
    )


def test_world_state_checkpoint_identity_roundtrip():
    ckpt = {"checkpoint_id": "test_checkpoint", "sha256": "1234567890abcdef"}
    ws = _make_dummy_world_state(checkpoint_identity=ckpt, timeline_epoch=7, presentation_sync=True)
    data = ws.to_dict()
    assert data["checkpoint_identity"] == ckpt

    reconstructed = WorldState.from_dict(data)
    assert reconstructed.checkpoint_identity == ckpt
    assert reconstructed.timeline_epoch == 7
    assert reconstructed.presentation_sync is True


def test_world_state_legacy_missing_checkpoint_identity():
    ws = _make_dummy_world_state()
    data = ws.to_dict()
    data.pop("checkpoint_identity", None)

    reconstructed = WorldState.from_dict(data)
    assert reconstructed.checkpoint_identity is None


def test_say_command_character_limit_and_player_ack():
    long_text = "a" * 200
    cmd = parse_player_command({"command": "say", "text": long_text, "player_seq": 7})
    assert isinstance(cmd, SayCommand)
    assert len(cmd.text) == 128
    assert cmd.player_seq == 7


def test_server_handler_player_seq_correlation():
    import json
    from types import SimpleNamespace
    from mochi.terrarium.server import TerrariumServer

    class FakeClient:
        def __init__(self):
            self.frames = []

        def enqueue(self, frame: bytes, snapshot: bool = False):
            if not snapshot:
                self.frames.append(json.loads(frame.decode("utf-8")))
            return True

    class FakeSession:
        def __init__(self):
            self.last_applied_player_seq = 10
            self.is_paused = False
            self.habitat = SimpleNamespace(last_applied_player_seq=10)

        def dispatch_command(self, cmd):
            cmd_name = cmd.get("command")
            seq = cmd.get("player_seq", 0)
            if cmd_name == "error_cmd":
                raise ValueError("Simulated command failure")
            if seq <= 5:
                return {
                    "type": "player_ack",
                    "status": "stale",
                    "last_applied_player_seq": self.last_applied_player_seq,
                }
            return {
                "type": "player_ack",
                "status": "ok",
                "last_applied_player_seq": seq,
            }

        def get_world_state(self):
            return _make_dummy_world_state(last_applied_player_seq=self.last_applied_player_seq)

        def clear_caretaker_interactions(self):
            pass

    session = FakeSession()
    server = TerrariumServer(session=session)

    sock_owner = object()
    client_owner = FakeClient()
    sock_spectator = object()
    client_spectator = FakeClient()

    server._clients[sock_owner] = client_owner
    server._clients[sock_spectator] = client_spectator
    server._owner = sock_owner

    # 1. Normal command: echoes submitted player_seq additively alongside last_applied_player_seq
    server._handle_client_message(sock_owner, json.dumps({"command": "pause", "player_seq": 12}))
    assert len(client_owner.frames) == 1
    ack_normal = client_owner.frames[-1]
    assert ack_normal["type"] == "player_ack"
    assert ack_normal["status"] == "ok"
    assert ack_normal["player_seq"] == 12
    assert ack_normal["last_applied_player_seq"] == 12

    # 2. Stale command: echoes submitted player_seq without replacing last_applied_player_seq
    server._handle_client_message(sock_owner, json.dumps({"command": "point_at", "player_seq": 3}))
    assert len(client_owner.frames) == 2
    ack_stale = client_owner.frames[-1]
    assert ack_stale["type"] == "player_ack"
    assert ack_stale["status"] == "stale"
    assert ack_stale["player_seq"] == 3
    assert ack_stale["last_applied_player_seq"] == 10

    # 3. Error command: exception in dispatch surfaces error ACK with echoed player_seq
    server._handle_client_message(sock_owner, json.dumps({"command": "error_cmd", "player_seq": 7}))
    assert len(client_owner.frames) == 3
    ack_err = client_owner.frames[-1]
    assert ack_err["type"] == "player_ack"
    assert ack_err["status"] == "error"
    assert ack_err["player_seq"] == 7
    assert "Simulated command failure" in ack_err["message"]

    # 4. Spectator command: non-owner gets spectator rejection with echoed player_seq
    server._handle_client_message(sock_spectator, json.dumps({"command": "say", "text": "hi", "player_seq": 99}))
    assert len(client_spectator.frames) == 1
    ack_spec = client_spectator.frames[-1]
    assert ack_spec["type"] == "player_ack"
    assert ack_spec["status"] == "error"
    assert ack_spec["player_seq"] == 99
    assert "spectator" in ack_spec["message"].lower()

    # 5. Non-integer / boolean player_seq: must not echo invalid player_seq
    server._handle_client_message(sock_owner, json.dumps({"command": "pause", "player_seq": True}))
    ack_bool = client_owner.frames[-1]
    assert ack_bool["status"] == "stale"
    assert "player_seq" not in ack_bool
