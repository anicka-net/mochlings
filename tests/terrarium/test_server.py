"""Integration test for TerrariumServer TCP communication."""

import json
import socket
import time
import pytest

from mochi.terrarium.protocol import PROTOCOL_VERSION
from mochi.terrarium.server import TerrariumServer
from mochi.terrarium.session import TerrariumSession


def test_server_tcp_communication():
    """Verify TCP client connects, receives state, sends commands, and disconnects cleanly."""
    port = 19876
    sess = TerrariumSession(
        checkpoint_path="checkpoints/grounding/childes_mvp07b_bridge.pt",
        ancestor_name="qyxu1994/instanton-childes-heavy",
        seed=42,
        device="cpu",
    )
    # Pause session initially to avoid background stepping race in test
    sess.set_paused(True)

    server = TerrariumServer(session=sess, host="127.0.0.1", port=port, base_tick_rate=2.5)
    server.start()
    time.sleep(0.1)

    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        client.connect(("127.0.0.1", port))
        client.settimeout(2.0)

        # 1. Receive initial state line
        buffer = ""
        while "\n" not in buffer:
            chunk = client.recv(4096).decode("utf-8")
            buffer += chunk

        line, buffer = buffer.split("\n", 1)
        initial_state = json.loads(line)
        # The broadcast advertises exactly the protocol version the backend
        # implements (pinned by mochi.terrarium.protocol.PROTOCOL_VERSION).
        assert initial_state["protocol_version"] == PROTOCOL_VERSION
        assert initial_state["tick"] == 0
        assert initial_state["is_paused"] is True

        # 2. Send resume command
        client.sendall(b'{"command": "resume"}\n')

        # Receive broadcast after command
        while "\n" not in buffer:
            chunk = client.recv(4096).decode("utf-8")
            buffer += chunk

        line, buffer = buffer.split("\n", 1)
        resumed_state = json.loads(line)
        assert resumed_state["is_paused"] is False

        # 3. Send pause command
        client.sendall(b'{"command": "pause"}\n')

        # ACKs and periodic snapshots share the stream; old resume frames may
        # still be in flight. Wait for an authoritative paused snapshot.
        while True:
            while "\n" not in buffer:
                buffer += client.recv(4096).decode("utf-8")
            line, buffer = buffer.split("\n", 1)
            paused_state = json.loads(line)
            if "protocol_version" in paused_state and paused_state["is_paused"]:
                break
        assert paused_state["is_paused"] is True

    finally:
        client.close()
        server.stop()


def test_server_multibyte_utf8_split_packet():
    """Verify that a multibyte UTF-8 character split across packet chunks parses cleanly."""
    port = 19877
    sess = TerrariumSession(
        checkpoint_path="checkpoints/grounding/childes_mvp07b_bridge.pt",
        seed=42,
        device="cpu",
    )
    sess.set_paused(True)
    server = TerrariumServer(session=sess, host="127.0.0.1", port=port, base_tick_rate=2.5)
    server.start()
    time.sleep(0.1)

    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        client.connect(("127.0.0.1", port))
        client.settimeout(2.0)

        # Read initial state (a full frame can exceed one recv window)
        initial_line = b""
        while b"\n" not in initial_line:
            initial_line += client.recv(4096)
        assert b"protocol_version" in initial_line

        # Command with Czech multibyte characters: 'přátelství'
        # 'ř' in UTF-8 is 2 bytes: 0xC5 0x99
        cmd_full = '{"command": "point_at", "entity_id": "red_berry", "note": "přátelství"}\n'.encode("utf-8")
        split_idx = cmd_full.index(0xC5) + 1  # Split between 0xC5 and 0x99!

        part1 = cmd_full[:split_idx]
        part2 = cmd_full[split_idx:]

        client.sendall(part1)
        time.sleep(0.05)
        client.sendall(part2)

        # Read response (world_state broadcast since session is paused)
        response_bytes = b""
        while b"\n" not in response_bytes:
            response_bytes += client.recv(4096)
        assert b"red_berry" in response_bytes
        assert sess.habitat.pointed_entity_id == "red_berry"
    finally:
        client.close()
        server.stop()


def test_server_disconnect_clears_caretaker_interactions():
    """Verify client disconnect automatically resets held objects and touch state."""
    port = 19878
    sess = TerrariumSession(
        checkpoint_path="checkpoints/grounding/childes_mvp07b_bridge.pt",
        seed=42,
        device="cpu",
    )
    sess.set_paused(True)
    server = TerrariumServer(session=sess, host="127.0.0.1", port=port, base_tick_rate=2.5)
    server.start()
    time.sleep(0.1)

    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        client.connect(("127.0.0.1", port))
        client.recv(4096)  # consume initial

        client.sendall(b'{"command": "begin_grab", "entity_id": "red_berry", "x": 6.0, "y": 6.0, "player_seq": 1}\n')
        client.sendall(b'{"command": "touch_mochling", "is_touching": true, "player_seq": 2}\n')
        time.sleep(0.1)

        assert sess.habitat.held_entity_id == "red_berry"
        assert sess.habitat.is_caretaker_touching is True
    finally:
        client.close()

    # Allow server handler to detect disconnect and clean up
    time.sleep(0.2)
    assert sess.habitat.held_entity_id is None
    assert sess.habitat.is_caretaker_touching is False
    server.stop()


def test_server_slow_consumer_does_not_block_simulation():
    """Verify a client that fails to read broadcasts does not freeze the physics loop."""
    port = 19879
    sess = TerrariumSession(
        checkpoint_path="checkpoints/grounding/childes_mvp07b_bridge.pt",
        seed=42,
        device="cpu",
    )
    sess.set_paused(False)
    # Fast 20 Hz simulation
    server = TerrariumServer(session=sess, host="127.0.0.1", port=port, base_tick_rate=20.0)
    server.start()
    time.sleep(0.1)

    # Fast client that reads
    fast_client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    fast_client.connect(("127.0.0.1", port))
    fast_client.setblocking(False)

    # Slow client that connects and NEVER reads, with minimal OS buffer
    slow_client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    slow_client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
    slow_client.connect(("127.0.0.1", port))

    start_sim_time = sess.simulation_time
    # Let server run for 0.4s real time (about 8 physics ticks at 20 Hz)
    time.sleep(0.4)

    advanced = sess.simulation_time - start_sim_time
    # Physics must have advanced by at least 0.2s without being locked by slow_client
    assert advanced >= 0.2, f"Physics was blocked by slow consumer! Advanced only {advanced}s"

    fast_client.close()
    slow_client.close()
    server.stop()
