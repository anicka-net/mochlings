"""Opt-in MCP v2 stdio caretaker for an already running local terrarium.

Start the authoritative backend separately (headless is recommended).
The MCP SDK is an optional dependency; normal gameplay imports no MCP code.
"""
from __future__ import annotations

import argparse
import math
from typing import Any

from mochi.terrarium.ipc_client import CaretakerIPC, player_view


def create_server(client: CaretakerIPC):
    try:
        from mcp.server import MCPServer
    except ImportError as exc:
        raise RuntimeError('Install MCP with: pip install -e ".[mcp]"') from exc

    server = MCPServer("mochlings-caretaker")

    def observe() -> dict[str, Any]:
        return player_view(client.poll())

    def result(verb: str, **kwargs: Any) -> dict[str, Any]:
        ack = client.command(verb, **kwargs)
        return {"ack": ack, "view": observe()}

    def finite_coordinates(x: float, y: float):
        if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in (x, y)):
            raise ValueError("Coordinates must be finite")

    @server.tool()
    def play_observe() -> dict[str, Any]:
        """View visible objects, creature behaviour, and an approximate text map. No hidden labels."""
        return observe()

    @server.tool()
    def play_point(entity_id: str = "") -> dict[str, Any]:
        """Point to an object by its visible ID. Empty string clears pointing."""
        return result("point_at", entity_id=entity_id or None)

    @server.tool()
    def play_touch(enabled: bool = True) -> dict[str, Any]:
        """Touch or release the Mochling as a caretaker."""
        if enabled:
            pos = observe()["mochling"]["position"]
            client.command("move_hand", x=pos["x"], y=pos["y"])
        return result("touch_mochling", is_touching=enabled)

    @server.tool()
    def play_drag(entity_id: str, x: float, y: float) -> dict[str, Any]:
        """Pick up a visible movable object, relocate and release it."""
        finite_coordinates(x, y)
        visible = observe()["entities"]
        obj = next((e for e in visible if e["id"] == entity_id and e["is_movable"]), None)
        if obj is None:
            raise ValueError("Unknown or immovable object")
        start = obj["position"]
        client.command("begin_grab", entity_id=entity_id, x=start["x"], y=start["y"])
        try:
            client.command("move_grabbed", entity_id=entity_id, x=x, y=y)
        finally:
            client.command("end_grab", entity_id=entity_id, x=x, y=y)
        return {"view": observe()}

    @server.tool()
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

    @server.tool()
    def play_say(text: str) -> dict[str, Any]:
        """Say up to 128 characters to the Mochling. Its speech is experimental."""
        if not text.strip() or len(text) > 128:
            raise ValueError("Speech must have 1..128 characters")
        return result("say", text=text)

    @server.tool()
    def play_pause(paused: bool = True) -> dict[str, Any]:
        """Pause or resume simulation."""
        return result("pause" if paused else "resume")

    @server.tool()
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
                "action": snapshot.get("action"),
                "position": snapshot.get("position"),
                "body": snapshot.get("body"),
                "memory_bank_count": snapshot.get("memory_bank_count"),
            })
        return {"trace": trace, "view": observe()}

    @server.tool()
    def play_reset(seed: int = 42) -> dict[str, Any]:
        """Reset the habitat using an explicit deterministic seed."""
        return result("reset_world", seed=seed)

    @server.tool()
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
