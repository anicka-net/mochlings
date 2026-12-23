"""Opt-in MCP v2 stdio caretaker for an already running local terrarium.

Start the authoritative backend separately (headless is recommended).
The MCP SDK is an optional dependency; normal gameplay imports no MCP code.
"""
from __future__ import annotations

import argparse
from functools import wraps
import math
from typing import Any
from pydantic import StrictFloat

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

    actors: dict[str, str] = {}

    def actor_views(state):
        visible = []
        for envelope in state.get("mochlings", []):
            real = envelope["id"]
            public = actors.setdefault(real, f"actor_{len(actors) + 1:03d}")
            body = envelope["state"]
            fields = ("position", "body", "last_utterance", "action_status")
            visible.append({
                "id": public,
                **{key: body.get(key) for key in fields},
                "action": public_action(body.get("action")),
            })
        return visible

    def public_action(action):
        if not isinstance(action, dict):
            return action
        return {**action, "target_id": alias(action.get("target_id"))}

    def target(actor_id):
        if not actor_id:
            return {}
        visible = actor_views(client.poll())
        if not any(actor["id"] == actor_id for actor in visible):
            raise ValueError("Unknown actor alias; call play_observe first")
        return {"mochling_id": next(real for real, public in actors.items() if public == actor_id)}

    def observe() -> dict[str, Any]:
        state = client.poll()
        view = player_view(state)
        for entity in view["entities"]:
            entity["id"] = alias(entity["id"])
        view["actors"] = actor_views(state)
        view["mochling"]["action"] = public_action(view["mochling"].get("action"))
        for key in ("pointed_entity_id", "held_entity_id"):
            if view["caretaker"].get(key):
                view["caretaker"][key] = alias(view["caretaker"][key])
        return view

    def result(verb: str, **kwargs: Any) -> dict[str, Any]:
        ack = client.command(verb, **kwargs).copy()
        for key in ("entity_id", "pointed_entity_id"):
            if ack.get(key):
                ack[key] = alias(ack[key])
        view = observe()
        if kwargs.get("mochling_id") and ack.get("mochling_id") != kwargs["mochling_id"]:
            raise RuntimeError("Backend did not acknowledge the addressed actor")
        if "mochling_id" in ack:
            ack["actor_id"] = actors.get(ack.pop("mochling_id"))
        return {"ack": ack, "view": view}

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
    def play_drag(entity_id: str, x: float, y: float, vx: StrictFloat = 0.0) -> dict[str, Any]:
        """Pick up a visible movable object, relocate and release it, with optional release speed."""
        finite_coordinates(x, y)
        if isinstance(vx, bool) or not isinstance(vx, (float, int)) or not math.isfinite(vx):
            raise ValueError("Release velocity must be finite")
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
            # A zero/default release keeps the original wire shape; only an
            # explicit nonzero flick adds the optional velocity field.
            release = {"vx": float(vx)} if vx else {}
            client.command("end_grab", entity_id=real_id, x=x, y=y, **release)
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
    def play_say(text: str, actor_id: str = "") -> dict[str, Any]:
        """Address an actor alias from play_observe, defaulting to the primary."""
        if not text.strip() or len(text) > 128:
            raise ValueError("Speech must have 1..128 characters")
        return result("say", text=text, **target(actor_id))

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
                "actors": actor_views(client.state),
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
        actors.clear()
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
