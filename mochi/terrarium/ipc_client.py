"""Bounded stdlib client for the authoritative Mochi terrarium TCP protocol."""
from __future__ import annotations

from collections import deque
import json
import math
import select
import socket
import threading
import time
from typing import Any

MAX_FRAME = 2 * 1024 * 1024
# These commands produce a snapshot while paused, or on the next running tick.
# Pointer movement and intermediate drag movement intentionally only need ACKs.
SNAPSHOT_COMMANDS = {
    "pause", "resume", "step", "reset_world", "spawn_object", "move_object",
    "say", "begin_grab", "end_grab", "point_at", "touch_mochling",
}


class BackendRejected(RuntimeError):
    """A negative ACK, distinct from a broken or ambiguous transport."""


class CaretakerIPC:
    """One connection, serialized commands, buffered snapshots, and reliable ACKs."""

    def __init__(self, port: int = 8765, host: str = "127.0.0.1", timeout: float = 8.0):
        if host != "127.0.0.1" or not 1 <= port <= 65535:
            raise ValueError("Caretaker IPC requires a local loopback endpoint")
        self.host, self.port, self.timeout = host, port, timeout
        self.sock: socket.socket | None = None
        self.buffer = bytearray()
        self.state: dict[str, Any] = {}
        self.seq = 0
        self.lock = threading.RLock()
        self.history: deque[dict[str, Any]] = deque(maxlen=40)

    def close(self):
        with self.lock:
            if self.sock:
                self.sock.close()
            self.sock = None
            self.buffer.clear()
            self.state = {}
            self.seq = 0

    def connect(self):
        if self.sock:
            return
        try:
            self.sock = socket.create_connection((self.host, self.port), self.timeout)
            first = self._read(time.monotonic() + self.timeout)
            if first.get("type") != "world_state":
                raise RuntimeError("Expected initial world_state")
        except Exception:
            self.close()
            raise

    def _read(self, deadline: float) -> dict[str, Any]:
        assert self.sock
        while b"\n" not in self.buffer:
            if len(self.buffer) > MAX_FRAME:
                raise RuntimeError("Terrarium frame exceeds limit")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Terrarium did not respond")
            self.sock.settimeout(remaining)
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout as exc:
                raise TimeoutError("Terrarium did not respond") from exc
            if not chunk:
                raise ConnectionError("Terrarium connection closed")
            self.buffer.extend(chunk)
        frame, _, rest = self.buffer.partition(b"\n")
        self.buffer = bytearray(rest)
        if len(frame) > MAX_FRAME:
            raise RuntimeError("Terrarium frame exceeds limit")
        try:
            obj = json.loads(frame.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Malformed terrarium frame") from exc
        if not isinstance(obj, dict):
            raise RuntimeError("Expected JSON object")
        if obj.get("type") == "world_state":
            self.state = obj
        return obj

    def poll(self, seconds: float = 0.05) -> dict[str, Any]:
        with self.lock:
            self.connect()
            assert self.sock
            deadline = time.monotonic() + seconds
            try:
                while time.monotonic() < deadline:
                    if b"\n" not in self.buffer:
                        readable, _, _ = select.select(
                            [self.sock], [], [], max(0.0, deadline - time.monotonic())
                        )
                        if not readable:
                            break
                    self._read(deadline)
                return self.state
            except (OSError, RuntimeError):
                self.close()
                raise

    def command(self, verb: str, **kwargs: Any) -> dict[str, Any]:
        with self.lock:
            self.connect()
            assert self.sock
            self.seq += 1
            payload = {"command": verb, "player_seq": self.seq, **kwargs}
            frame = (json.dumps(payload, allow_nan=False) + "\n").encode("utf-8")
            if len(frame) > 16 * 1024:
                raise ValueError("Command too long")
            try:
                self.sock.settimeout(self.timeout)
                self.sock.sendall(frame)
                deadline = time.monotonic() + self.timeout
                ack = None
                state_received = False
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Terrarium did not respond")
                    response = self._read(deadline)
                    if response.get("type") == "world_state":
                        state_received = True
                    if response.get("type") == "player_ack":
                        if response.get("status") != "ok":
                            # Do not expose raw entity identifiers in player errors.
                            raise BackendRejected("Backend rejected command: " +
                                                  str(response.get("message") or response.get("status")))
                        sequence = response.get("last_applied_player_seq")
                        if isinstance(sequence, bool) or not isinstance(sequence, int):
                            raise RuntimeError("Malformed terrarium ACK sequence")
                        if verb == "reset_world" and sequence == 0:
                            ack = response
                        elif sequence < self.seq:
                            continue
                        elif sequence != self.seq:
                            raise RuntimeError("Unexpected terrarium ACK sequence")
                        else:
                            ack = response
                    if ack is not None and (
                        verb not in SNAPSHOT_COMMANDS or
                        (state_received and self.state.get("last_applied_player_seq") ==
                         ack["last_applied_player_seq"])
                    ):
                        self.history.append({
                            "command": verb,
                            "tick": self.state.get("tick"),
                            "action": self.state.get("mochling", {}).get("action"),
                        })
                        return ack
            except BackendRejected:
                raise
            except (OSError, RuntimeError):
                self.close()
                raise


def player_view(state: dict[str, Any]) -> dict[str, Any]:
    """Only visibly observable state. Never pass through unknown future fields."""
    creature = state.get("mochling", {})
    return {
        "tick": state.get("tick"),
        "sim_time": state.get("sim_time"),
        "paused": state.get("is_paused"),
        "bounds": state.get("bounds"),
        "habitat_profile": state.get("habitat_profile"),
        "entities": [
            {k: e.get(k) for k in
             ("id", "position", "shape", "color", "size", "is_movable", "is_held")}
            for e in state.get("entities", [])
        ],
        "mochling": {k: creature.get(k) for k in
                     ("position", "heading", "velocity", "action", "action_status",
                      "motor_mode", "last_utterance", "body")},
        "caretaker": {k: state.get("player", {}).get(k) for k in
                      ("cursor_pos", "is_touching", "touch_contact",
                       "pointed_entity_id", "held_entity_id")},
        "text_map": text_map(state),
    }


def text_map(state: dict[str, Any], width: int = 56, height: int = 16) -> str:
    """Coarse visual proxy, not a Godot screenshot or a physics map."""
    bounds = state.get("bounds") or {}
    w, h = bounds.get("width", 1), bounds.get("height", 1)
    if not all(isinstance(x, (float, int)) and math.isfinite(x) and x > 0 for x in (w, h)):
        return "(invalid world bounds)"
    grid = [["." for _ in range(width)] for _ in range(height)]

    def mark(pos, symbol):
        if not isinstance(pos, dict):
            return
        x, y = pos.get("x"), pos.get("y")
        if not all(isinstance(n, (float, int)) and math.isfinite(n) for n in (x, y)):
            return
        col = max(0, min(width - 1, int(x * width / w)))
        row = max(0, min(height - 1, int(y * height / h)))
        grid[row][col] = symbol

    for e in state.get("entities", []):
        mark(e.get("position"), {"circle": "o", "square": "#",
                                 "triangle": "^", "star": "*"}.get(e.get("shape"), "?"))
    mark(state.get("mochling", {}).get("position"), "M")
    return "\n".join("".join(row) for row in grid)
