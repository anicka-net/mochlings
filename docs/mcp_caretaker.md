# Codex caretaker MCP (local, opt-in)

This adapter lets an agent play the **authoritative Mochi simulation** without implementing another physics engine. It speaks MCP over stdio and forwards caretaker actions over the existing JSON-lines TCP protocol.

It is a behavioural playtest interface, **not a substitute for Godot GUI evaluation**.

## Setup

In the project checkout, install optional MCP support:

    uv pip install -e ".[dev,mcp]"

Start a dedicated headless backend in terminal 1:

    mochi-terrarium --headless --offline --port 8765

If the MVP-0.11 checkpoint is not cached, omit --offline and let the existing immutable Hugging Face resolver fetch it.

In terminal 2, register the adapter with Codex:

    codex mcp add mochlings -- /absolute/path/to/.venv/bin/mochi-mcp --port 8765
    codex mcp list

Restart Codex and check /mcp in the TUI.

### Ownership

The **first** TCP client owns caretaker actions. Use a dedicated headless backend for Codex, rather than competing with a Godot caretaker. A spectator may observe but command ACKs return an error. MCP cannot override ownership.

The adapter exposes only stdio; its TCP client connects only to 127.0.0.1. There is no network-facing MCP endpoint.

## Tools

| Tool | Purpose |
|---|---|
| play_observe | Visible objects and creature state, with a coarse text map |
| play_point | Point to an object alias or clear the hint |
| play_touch | Touch or release the Mochling |
| play_drag | Grab, relocate, release a movable object by alias |
| play_spawn | Introduce a caretaker supply |
| play_say | Experimental caretaker speech |
| play_pause | Pause or resume |
| play_step | Run 1–20 cognitive ticks with action and body trace |
| play_reset | Reset to a known seed and leave the simulation paused |
| science_inspect | Developer diagnostics only; forbidden in blind-player verdict |

Object IDs in player tools are opaque aliases (e.g. object_001), not revealing backend identifiers such as red_berry. Science inspection intentionally exposes internal telemetry to diagnose a completed blind trial. Neither tool path injects privileged affordance labels into the Mochling's own cognitive input.

Player tools use simulation coordinates, not screen pixels. Dragging through MCP **does not** exercise Godot pointer handling; the ASCII map is **not** a Godot screenshot.

Commands match their ACK sequence and wait for the corresponding snapshot when
the protocol broadcasts one. Compound gestures are serialized across tool
calls. Malformed replies and timeouts close the connection without replaying
the command; backend rejection and spectator errors remain visible to Codex.
Step traces expose actions, positions and body state; memory counts are confined
to `science_inspect`.

## Autonomous playtesting

1. Reset multiple deterministic seeds. Using only player tools, discover actions and record what the world visibly does.
2. Point, introduce supplies, drag objects, touch, speak, and advance time. Track repeatability, delayed consequences, whether the Mochling responds, and whether changes persist.
3. Identify game-feel failures: no feedback, no agency, confusing controls, passive loops, no meaningful reason to continue.
4. Only after recording the independent player verdict, switch to science_inspect and source code for diagnosis.
5. Fix bugs in a separate change, rerun the blind test with a fresh agent/context, and also run the real Godot playtest validation.

Do not equate passing protocol tests with human GUI playability. Do not infer consciousness or long-term learning from cosmetic animation or raw model responses.

## Verification

    pytest tests/terrarium/test_mcp_caretaker.py -q
    pytest tests/terrarium/test_transport_integrity.py -q
    ./scripts/run_playtest_validation.sh

MCP v2 is an optional dependency; ordinary CPU runtime has no MCP import or network-facing server. Keep failures visible, and record which checks were actually executed.
