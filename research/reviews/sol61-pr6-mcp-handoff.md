# PR #6 caretaker MCP review and executed validation

2026-10-09. Anna requested review, fixes, merge and installation of
`anicka-net/mochlings#6`. Codex inspected the original PR head
`aa0a400f1cc9059043acdbf02f08d2a3fbd43536` against main
`250208c178fd0d61ac3b58b4fbb977cd6860ec6b` in an isolated checkout.

## Confirmed findings and fixes

- The transport writer prioritizes ACKs over queued snapshots. The original
  bridge returned success before the command's state arrived and accepted an
  unrelated successful ACK. Socketpair regressions reproduced both failures.
  Commands now match sequence numbers and wait for the matching snapshot for
  commands that publish state. Intermediate pointer/drag movement remains
  ACK-only, matching the paused backend's protocol.
- Malformed replies raised an error without closing the ambiguous connection.
  The reproducer failed before the fix; protocol failures now close it. A
  negative backend ACK remains distinct and usable without retrying a command.
- MCP v2 wraps unexpected exceptions and hides their text. A real SDK call
  reduced a spectator rejection to `Error executing tool play_pause` before
  the fix. Expected validation and transport errors now become SDK `ToolError`
  values, retaining the actionable message without echoing raw entity IDs.
- Primitive IPC commands were locked but compound gestures and alias changes
  could interleave across MCP calls. Entire tools now share the client's
  reentrant lock. The concurrent drag/point regression checks gesture ordering.
- `play_step` exposed the science-only memory count. The SDK regression
  reproduced the leak; player traces now contain tick, action, position and
  body state. Memory remains available through `science_inspect`.
- Reset pauses and drains the old sequence before the backend resets its
  sequence to zero, clears aliases/history, and returns the new paused world.
  The real MCP test also exercises the next command after reset.

## Executed evidence

- Original transport tests without the optional SDK: 10 passed, 1 skipped.
- Original SDK registration with MCP 2.3.0: 5 passed.
- Four new regression cases failed before their fixes; the spectator-message
  regression separately failed before its SDK error fix.
- Full offline CPU suite after source fixes: 310 passed, 4 expected failures.
  The first isolated full run lacked the untracked historical checkpoints;
  after copying the existing local assets, the full run passed. No checkpoint
  was substituted or trained for this review.
- Final MCP file: 13 passed, including real stdio initialization, discovery and
  all ten tools against the authoritative CPU backend. This covers observe,
  point, touch/release, drag/release, spawn, speech, resume/pause, step traces,
  reset/next-step, science diagnostics and a second client's spectator error.
- Existing Godot framing validator passed. All ten in-engine pointer playtest
  checks passed on Godot 4.6.2 with an isolated Xvfb display and CPU llvmpipe.
  The initial screenshot was separately inspected. Source whitespace checks
  pass. No renderer, world physics, model weights or neural inputs were changed.

## Limits and next iteration

This verifies the caretaker interface and existing GUI mechanics. It does not
establish enjoyable gameplay or a blind-player verdict: Codex had read the
implementation before testing. The GUI speech trial produced repeated
`op` tokens. Its protocol passed, while meaningful dialogue remains unproven.
Begin the next game-feel trial in a fresh context using only player tools;
record its verdict before using science diagnostics. Preserve the organism,
CPU runtime and perception/affordance boundaries when diagnosing failures.

Runtime logs, screenshots and installed-server configuration stay outside Git.
The separately frozen Wisdom Care Stage A package was not changed or run.
