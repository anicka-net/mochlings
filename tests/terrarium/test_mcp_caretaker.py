"""MCP caretaker transport tests; no checkpoint, GUI or MCP package required."""
import json
import socket
import threading

import pytest

from mochi.terrarium.ipc_client import CaretakerIPC, player_view, text_map


def snapshot(tick=0):
    return {
        "type": "world_state", "tick": tick, "sim_time": tick * .4,
        "is_paused": True, "habitat_profile": "flat_debug",
        "bounds": {"width": 16.0, "height": 12.0},
        "entities": [{
            "id": "unknown_1", "position": {"x": 5.0, "y": 6.0},
            "shape": "circle", "color": "red", "size": .5,
            "is_movable": True, "is_held": False,
            "is_edible": True, "nutrition": 50, "secret_target": "food",
        }],
        "mochling": {
            "position": {"x": 3.0, "y": 3.0},
            "heading": 0.0, "velocity": {"x": 0, "y": 0},
            "body": {"hunger": .8}, "action": {"verb": "look"},
            "action_status": "success", "working_state": {"private": 1},
        },
        "player": {"cursor_pos": {"x": 0, "y": 0}},
        "debug_telemetry": {"secret": "science-only"},
        "topology": {"secret": "simulator-only"},
    }


def test_player_view_is_strictly_allowlisted():
    visible = player_view(snapshot())
    encoded = json.dumps(visible)
    assert visible["entities"][0]["shape"] == "circle"
    for forbidden in ("nutrition", "is_edible", "secret_target", "topology", "debug_telemetry", "private"):
        assert forbidden not in encoded
    assert "M" in visible["text_map"]
    assert "o" in text_map(snapshot())


def test_caretaker_ipc_reads_fragmented_frames_and_matches_acks(monkeypatch):
    a, b = socket.socketpair()
    monkeypatch.setattr(socket, "create_connection", lambda *args: a)
    seen = []

    def backend():
        try:
            initial = (json.dumps(snapshot()) + "\n").encode()
            b.sendall(initial[:13])
            b.sendall(initial[13:])
            buffer = b""
            while len(seen) < 2:
                chunk = b.recv(4096)
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    cmd = json.loads(line)
                    seen.append(cmd)
                    state = snapshot(len(seen))
                    # Structural broadcast arrives BEFORE its ACK.
                    b.sendall((json.dumps(state) + "\n").encode())
                    ack = {
                        "type": "player_ack", "status": "ok",
                        "last_applied_player_seq": cmd["player_seq"],
                    }
                    b.sendall((json.dumps(ack) + "\n").encode())
        finally:
            b.close()

    task = threading.Thread(target=backend, daemon=True)
    task.start()
    client = CaretakerIPC(port=8765)
    try:
        assert client.poll(0)["tick"] == 0
        assert client.command("point_at", entity_id="unknown_1")["status"] == "ok"
        assert client.state["tick"] == 1
        assert client.command("pause")["last_applied_player_seq"] == 2
        assert client.state["tick"] == 2
        assert [x["player_seq"] for x in seen] == [1, 2]
        assert len(client.history) == 2
    finally:
        client.close()
        task.join(timeout=1)


def test_backend_error_is_not_mistaken_for_success(monkeypatch):
    a, b = socket.socketpair()
    monkeypatch.setattr(socket, "create_connection", lambda *args: a)

    def backend():
        try:
            b.sendall((json.dumps(snapshot()) + "\n").encode())
            b.recv(4096)
            b.sendall(b'{"type":"player_ack","status":"error","message":"Read-only spectator"}\n')
        finally:
            b.close()

    task = threading.Thread(target=backend, daemon=True)
    task.start()
    client = CaretakerIPC(port=8765)
    try:
        with pytest.raises(RuntimeError, match="Read-only spectator"):
            client.command("pause")
    finally:
        client.close()
        task.join(timeout=1)


def test_loopback_only():
    with pytest.raises(ValueError, match="loopback"):
        CaretakerIPC(host="0.0.0.0")

def test_mcp_v2_tool_registration_if_installed():
    """Verify actual SDK registration when the optional extra is installed."""
    pytest.importorskip("mcp.server")
    import asyncio
    from mochi.terrarium.mcp_bridge import create_server

    server = create_server(CaretakerIPC())
    names = {tool.name for tool in asyncio.run(server.list_tools())}
    assert names == {
        "play_observe", "play_point", "play_touch", "play_drag",
        "play_spawn", "play_say", "play_pause", "play_step",
        "play_reset", "science_inspect",
    }
