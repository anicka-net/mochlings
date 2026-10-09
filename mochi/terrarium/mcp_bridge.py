"""Opt-in MCP v2 stdio caretaker for an already running local terrarium.

Start the authoritative backend separately (headless is recommended).
The MCP SDK is an optional dependency; normal gameplay imports no MCP code.
"""
from __future__ import annotations

import argparse
from functools import wraps
import math
from typing import Any

from mochi.terrarium.ipc_client import BackendRejected, CaretakerIPC, player_view


def create_server(client: CaretakerIPC):
    try:
        from mcp.server import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError as exc:
        raise RuntimeError('Install MCP with: pip install -e ".[mcp]"') from exc

    server = MCPServer("mochlings-caretaker")
    aliases: dict[str, str] = {}
    reverse: dict[str, str] = {}

    def caretaker_tool(function):
        @wraps(function)
        def serialized(*args, **kwargs):
            # A complete gesture and its aliases must survive concurrent MCP calls.
            with client.lock:
                try:
                    return function(*args, **kwargs)
                except (BackendRejected, ValueError, OSError, RuntimeError) as exc:
                    # SDK v2 hides unexpected exceptions. These are anticipated
                    # validation/transport failures the caretaker needs to correct.
                    raise ToolError(str(exc)) from exc
        return server.tool()(serialized)

    def alias(real: str | None) -> str | None:
        if real is None:
            return None
        if real not in aliases:
            public = f"object_{len(aliases) + 1:03d}"
            aliases[real] = public
            reverse[public] = real
        return aliases[real]

    def resolve(public: str) -> str:
        if public not in reverse:
            raise ValueError("Unknown visible object alias; call play_observe first")
        return reverse[public]

    def observe() -> dict[str, Any]:
        view = player_view(client.poll())
        for entity in view["entities"]:
            entity["id"] = alias(entity["id"])
        action = view["mochling"].get("action")
        if isinstance(action, dict):
            # The IPC state is shared with later science reads; never mutate it
            # while substituting aliases in the player-facing copy.
            action = action.copy()
            view["mochling"]["action"] = action
            if action.get("target_id"):
                action["target_id"] = alias(action["target_id"])
        for key in ("pointed_entity_id", "held_entity_id"):
            if view["caretaker"].get(key):
                view["caretaker"][key] = alias(view["caretaker"][key])
        return view

    def result(verb: str, **kwargs: Any) -> dict[str, Any]:
        ack = client.command(verb, **kwargs).copy()
        for key in ("entity_id", "pointed_entity_id"):
            if ack.get(key):
                ack[key] = alias(ack[key])
        return {"ack": ack, "view": observe()}

    def finite_coordinates(x: float, y: float):
        if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in (x, y)):
            raise ValueError("Coordinates must be finite")

    @caretaker_tool
    def play_observe() -> dict[str, Any]:
        """View visible objects, creature behaviour, and an approximate text map. No hidden labels."""
        return observe()

    @caretaker_tool
    def play_point(entity_id: str = "") -> dict[str, Any]:
        """Point to an object by its visible ID. Empty string clears pointing."""
        return result("point_at", entity_id=resolve(entity_id) if entity_id else None)

    @caretaker_tool
    def play_touch(enabled: bool = True) -> dict[str, Any]:
        """Touch or release the Mochling as a caretaker."""
        if enabled:
            pos = observe()["mochling"]["position"]
            client.command("move_hand", x=pos["x"], y=pos["y"])
        return result("touch_mochling", is_touching=enabled)

    @caretaker_tool
    def play_drag(entity_id: str, x: float, y: float) -> dict[str, Any]:
        """Pick up a visible movable object, relocate and release it."""
        finite_coordinates(x, y)
        visible = observe()["entities"]
        obj = next((e for e in visible if e["id"] == entity_id and e["is_movable"]), None)
        if obj is None:
            raise ValueError("Unknown or immovable object")
        start = obj["position"]
        real_id = resolve(entity_id)
        client.command("begin_grab", entity_id=real_id, x=start["x"], y=start["y"])
        try:
            client.command("move_grabbed", entity_id=real_id, x=x, y=y)
        finally:
            client.command("end_grab", entity_id=real_id, x=x, y=y)
        return {"view": observe()}

    @caretaker_tool
    def play_spawn(kind: str, shape: str, color: str, x: float, y: float) -> dict[str, Any]:
        """Place a caretaker supply in the habitat. Kinds: food, toy, obstacle."""
        finite_coordinates(x, y)
        if kind not in ("food", "toy", "obstacle"):
            raise ValueError("Invalid supply kind")
        if shape not in ("circle", "square", "triangle", "star"):
            raise ValueError("Invalid shape")
        if color not in ("red", "blue", "green", "yellow"):
            raise ValueError("Invalid colour")
        return result("spawn_object", kind=kind, shape=shape, color=color, x=x, y=y)

    @caretaker_tool
    def play_say(text: str) -> dict[str, Any]:
        """Say up to 128 characters to the Mochling. Its speech is experimental."""
        if not text.strip() or len(text) > 128:
            raise ValueError("Speech must have 1..128 characters")
        return result("say", text=text)

    @caretaker_tool
    def play_pause(paused: bool = True) -> dict[str, Any]:
        """Pause or resume simulation."""
        return result("pause" if paused else "resume")

    @caretaker_tool
    def play_step(steps: int = 1) -> dict[str, Any]:
        """Run 1..20 cognitive ticks while paused; return trace of actions and body state."""
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 20:
            raise ValueError("steps must be 1..20")
        client.command("pause")
        trace = []
        for _ in range(steps):
            ack = client.command("step")
            snapshot = client.state.get("mochling", {})
            trace.append({
                "tick": ack.get("tick"),
                "action": {**snapshot["action"], "target_id": alias(snapshot["action"].get("target_id"))} if isinstance(snapshot.get("action"), dict) else None,
                "position": snapshot.get("position"),
                "body": snapshot.get("body"),
            })
        return {"trace": trace, "view": observe()}

    @caretaker_tool
    def play_reset(seed: int = 42) -> dict[str, Any]:
        """Reset the habitat using an explicit deterministic seed; leave it paused."""
        # Drain the current sequence's snapshot before reset returns sequence zero.
        # Pausing also prevents old running frames being confused with the new world.
        client.command("pause")
        client.command("reset_world", seed=seed)
        aliases.clear()
        reverse.clear()
        client.history.clear()
        return {"view": observe()}

    @caretaker_tool
    def science_inspect() -> dict[str, Any]:
        """Developer diagnostics; do NOT use for blind player experience scoring."""
        state = client.poll()
        creature = state.get("mochling", {})
        return {
            "tick": state.get("tick"),
            "debug_telemetry": state.get("debug_telemetry"),
            "working_state": creature.get("working_state"),
            "motor_route": creature.get("motor_route"),
            "recent_engrams": state.get("recent_engrams"),
            "retrieved_memories": creature.get("retrieved_memories"),
            "memory_bank_count": creature.get("memory_bank_count"),
            "command_history": list(client.history),
        }

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Mochlings MCP stdio server")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    client = CaretakerIPC(port=args.port)
    try:
        create_server(client).run(transport="stdio")
    finally:
        client.close()


if __name__ == "__main__":
    main()
