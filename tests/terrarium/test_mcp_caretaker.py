"""MCP caretaker transport tests; no checkpoint, GUI or MCP package required."""
import json
import socket
import threading
from types import SimpleNamespace

import pytest

from mochi.terrarium.ipc_client import BackendRejected, CaretakerIPC, player_view, text_map


def snapshot(tick=0):
    return {
        "type": "world_state", "tick": tick, "sim_time": tick * .4,
        "last_applied_player_seq": tick,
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


@pytest.mark.parametrize("ack_first,stale_ack", [(False, False), (True, False), (True, True)])
def test_command_waits_for_its_ack_and_snapshot(monkeypatch, ack_first, stale_ack):
    a, b = socket.socketpair()
    monkeypatch.setattr(socket, "create_connection", lambda *args: a)

    def backend():
        try:
            b.sendall((json.dumps(snapshot()) + "\n").encode())
            command = json.loads(b.recv(4096))
            ack = {"type": "player_ack", "status": "ok",
                   "last_applied_player_seq": command["player_seq"]}
            if stale_ack:
                b.sendall((json.dumps({**ack, "last_applied_player_seq": 0}) + "\n").encode())
            frames = [ack, snapshot(1)] if ack_first else [snapshot(1), ack]
            b.sendall("".join(json.dumps(frame) + "\n" for frame in frames).encode())
        finally:
            b.close()

    task = threading.Thread(target=backend, daemon=True)
    task.start()
    client = CaretakerIPC()
    try:
        assert client.command("step")["last_applied_player_seq"] == 1
        assert client.state["tick"] == 1
    finally:
        client.close()
        task.join(timeout=1)


def test_malformed_command_response_closes_connection(monkeypatch):
    a, b = socket.socketpair()
    monkeypatch.setattr(socket, "create_connection", lambda *args: a)

    def backend():
        try:
            b.sendall((json.dumps(snapshot()) + "\n").encode())
            b.recv(4096)
            b.sendall(b'{broken\n')
        finally:
            b.close()

    task = threading.Thread(target=backend, daemon=True)
    task.start()
    client = CaretakerIPC()
    try:
        with pytest.raises(RuntimeError, match="Malformed"):
            client.command("step")
        assert client.sock is None
    finally:
        client.close()
        task.join(timeout=1)


def test_player_step_excludes_science_only_memory_count():
    pytest.importorskip("mcp.server")
    import asyncio
    from mochi.terrarium.mcp_bridge import create_server

    state = snapshot()
    state["mochling"]["memory_bank_count"] = 987654

    def command(verb, **kwargs):
        if verb == "step":
            state["tick"] += 1
        return {"status": "ok", "tick": state["tick"]}

    client = SimpleNamespace(state=state, lock=threading.RLock(),
                             poll=lambda: state, command=command)
    result = asyncio.run(create_server(client).call_tool("play_step", {"steps": 2}))
    assert "memory_bank_count" not in result.model_dump_json()
    assert "987654" not in result.model_dump_json()


def test_mcp_preserves_spectator_error_message():
    pytest.importorskip("mcp.server")
    import asyncio
    from mochi.terrarium.mcp_bridge import create_server

    def rejected(verb, **kwargs):
        raise BackendRejected("Backend rejected command: Read-only spectator")

    client = SimpleNamespace(lock=threading.RLock(), command=rejected)
    with pytest.raises(Exception, match="Read-only spectator"):
        asyncio.run(create_server(client).call_tool("play_pause", {}))


def test_mcp_serializes_the_whole_drag_gesture():
    pytest.importorskip("mcp.server")
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from mochi.terrarium.mcp_bridge import create_server

    state = snapshot()
    started = threading.Event()
    release = threading.Event()
    competing = threading.Event()
    commands = []

    def command(verb, **kwargs):
        commands.append(verb)
        if verb == "begin_grab":
            started.set()
            assert release.wait(2)
        return {"status": "ok"}

    client = SimpleNamespace(lock=threading.RLock(), state=state,
                             poll=lambda: state, command=command)
    server = create_server(client)
    asyncio.run(server.call_tool("play_observe", {}))

    def call(name, arguments):
        if name == "play_point":
            competing.set()
        return asyncio.run(server.call_tool(name, arguments))

    with ThreadPoolExecutor(max_workers=2) as pool:
        drag = pool.submit(call, "play_drag", {"entity_id": "object_001", "x": 4, "y": 5})
        assert started.wait(2)
        point = pool.submit(call, "play_point", {"entity_id": "object_001"})
        assert competing.wait(2)
        # The second tool must not enter the IPC client's command body yet.
        assert commands == ["begin_grab"]
        release.set()
        drag.result(timeout=3)
        point.result(timeout=3)
    assert commands == ["begin_grab", "move_grabbed", "end_grab", "point_at"]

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


def test_real_cpu_backend_through_mcp_stdio():
    """Exercise every tool over real stdio/TCP, including spectator rejection."""
    pytest.importorskip("mcp.server")
    import asyncio
    import os
    from pathlib import Path
    import sys
    from mcp.client import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client
    from mochi.terrarium.server import TerrariumServer
    from mochi.terrarium.session import TerrariumSession

    root = Path(__file__).resolve().parents[2]
    session = TerrariumSession(
        checkpoint_path=root / "checkpoints/grounding/childes_mvp011_bridge.pt", seed=42,
    )
    session.set_paused(True)
    backend = TerrariumServer(session, port=0)
    backend.start()
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mochi.terrarium.mcp_bridge", "--port", str(backend.port)],
        cwd=root,
        env={"PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])},
    )

    async def exercise():
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=15) as client:
                await client.initialize()
                assert len((await client.list_tools()).tools) == 10

                async def call(name, arguments=None):
                    response = await client.call_tool(name, arguments or {})
                    assert not response.is_error, response
                    data = response.structured_content
                    assert isinstance(data, dict), response
                    if name != "science_inspect":
                        encoded = json.dumps(data)
                        for forbidden in ("red_berry", "nutrition", "is_edible",
                                          "debug_telemetry", "memory_bank_count"):
                            assert forbidden not in encoded
                    return data

                view = await call("play_observe")
                obj = next(entity for entity in view["entities"] if entity["is_movable"])
                identifier = obj["id"]
                await call("play_point", {"entity_id": identifier})
                touched = await call("play_touch")
                assert touched["view"]["caretaker"]["is_touching"]
                await call("play_touch", {"enabled": False})
                x, y = obj["position"]["x"] + .5, obj["position"]["y"]
                dragged = await call("play_drag", {"entity_id": identifier, "x": x, "y": y})
                moved = next(entity for entity in dragged["view"]["entities"] if entity["id"] == identifier)
                assert moved["position"]["x"] == pytest.approx(x)
                assert not moved["is_held"]
                await call("play_spawn", {"kind": "toy", "shape": "star", "color": "blue", "x": 8, "y": 12.5})
                await call("play_say", {"text": "hello"})
                await call("play_pause", {"paused": False})
                await call("play_pause")
                stepped = await call("play_step", {"steps": 3})
                assert [row["tick"] for row in stepped["trace"]] == list(
                    range(stepped["trace"][0]["tick"], stepped["view"]["tick"] + 1)
                )
                reset = await call("play_reset", {"seed": 123})
                assert reset["view"]["tick"] == 0
                assert reset["view"]["paused"]
                assert len((await call("play_step"))["trace"]) == 1
                diagnostics = await call("science_inspect")
                assert "memory_bank_count" in diagnostics

                async with stdio_client(parameters) as (spectator_read, spectator_write):
                    async with ClientSession(spectator_read, spectator_write, read_timeout_seconds=15) as spectator:
                        await spectator.initialize()
                        assert not (await spectator.call_tool("play_observe", {})).is_error
                        rejected = await spectator.call_tool("play_pause", {})
                        assert rejected.is_error
                        assert "Read-only spectator" in rejected.model_dump_json()

    try:
        asyncio.run(exercise())
    finally:
        backend.stop()


def test_family_aliases_follow_actors_and_hide_internals():
    pytest.importorskip("mcp.server")
    import asyncio
    from mochi.terrarium.mcp_bridge import create_server

    state = snapshot()
    state["mochlings"] = [{"id": name, "state": state["mochling"]} for name in ("left", "right")]
    calls = []

    def command(verb, **kwargs):
        calls.append((verb, kwargs))
        return {"mochling_id": kwargs["mochling_id"], "mochi_response": "Hello"}

    client = SimpleNamespace(lock=threading.RLock(), poll=lambda: state, command=command)
    server = create_server(client)

    async def exercise():
        await server.call_tool("play_observe", {})
        state["mochlings"].reverse()
        reply = await server.call_tool("play_say", {"text": "Hi", "actor_id": "actor_002"})
        assert calls == [("say", {"text": "Hi", "mochling_id": "right"})]
        assert reply.structured_content["ack"]["actor_id"] == "actor_002"
        assert not any(word in reply.model_dump_json() for word in ("right", "private", "left"))
        state["mochlings"].pop(0)
        with pytest.raises(Exception, match="Unknown actor"):
            await server.call_tool("play_say", {"text": "Hi", "actor_id": "actor_002"})
        assert len(calls) == 1

    asyncio.run(exercise())


def test_play_drag_release_velocity_default_wire_shape_and_flick():
    """A default drop must not add vx to end_grab; a nonzero flick must forward it."""
    pytest.importorskip("mcp.server")
    import asyncio
    from mochi.terrarium.mcp_bridge import create_server

    state = snapshot()
    sent = []

    def command(verb, **kwargs):
        sent.append((verb, kwargs))
        return {"status": "ok"}

    client = SimpleNamespace(lock=threading.RLock(), state=state,
                             poll=lambda: state, command=command)
    server = create_server(client)
    asyncio.run(server.call_tool("play_observe", {}))

    asyncio.run(server.call_tool("play_drag", {"entity_id": "object_001", "x": 4, "y": 5}))
    assert [verb for verb, _ in sent] == ["begin_grab", "move_grabbed", "end_grab"]
    assert sent[-1][1] == {"entity_id": "unknown_1", "x": 4, "y": 5}

    sent.clear()
    asyncio.run(server.call_tool(
        "play_drag", {"entity_id": "object_001", "x": 4, "y": 5, "vx": 2.5}))
    assert [verb for verb, _ in sent] == ["begin_grab", "move_grabbed", "end_grab"]
    assert sent[-1][1]["vx"] == 2.5
    assert sent[-1][1]["entity_id"] == "unknown_1"


def test_play_drag_rejects_invalid_velocity_before_any_gesture():
    """NaN, infinity, booleans and non-numbers must fail before begin_grab."""
    pytest.importorskip("mcp.server")
    import asyncio
    from mochi.terrarium.mcp_bridge import create_server

    state = snapshot()
    sent = []

    def command(verb, **kwargs):
        sent.append((verb, kwargs))
        return {"status": "ok"}

    client = SimpleNamespace(lock=threading.RLock(), state=state,
                             poll=lambda: state, command=command)
    server = create_server(client)
    asyncio.run(server.call_tool("play_observe", {}))

    for bad in (float("nan"), float("inf"), float("-inf"), True, "2.5"):
        sent.clear()
        with pytest.raises(Exception):
            asyncio.run(server.call_tool(
                "play_drag", {"entity_id": "object_001", "x": 4, "y": 5, "vx": bad}))
        assert sent == []
