"""Integration test for TerrariumServer TCP communication."""

import json
import socket
import time
import pytest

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
        assert initial_state["protocol_version"] == "1.0"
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

        while "\n" not in buffer:
            chunk = client.recv(4096).decode("utf-8")
            buffer += chunk

        line, buffer = buffer.split("\n", 1)
        paused_state = json.loads(line)
        assert paused_state["is_paused"] is True

    finally:
        client.close()
        server.stop()
