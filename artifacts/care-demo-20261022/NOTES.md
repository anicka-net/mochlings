# Care engineering artifacts, 22 October 2026

- `replay_care.py` / `newborn-replay.json`: twelve exact saved newborn decisions,
  repeated identically; captured-logit counterfactual preserves target slots.
  This predicts one choice, not successful self-feeding.
- `play_care.py` / `scripted-care.json`: three real CPU controllers for 600
  simulated seconds. A scripted caretaker moves existing food and hand-feeds;
  it does not inject neural decisions, mutate bodies directly or spawn food.
  Midpoint save/load equal, no depletion; 218 assisted feeds, no sleep episodes.
- `capture_care.py`, `capture-receipt.json`, `capture-fixed.txt`: real Godot mouse
  motion and F6 over TCP, genuine newborn, one existing berry consumed, separate
  caretaker receipt, zero child decisions/memories. Actual image in
  `docs/images/20261022-hand-feeding.png`.
- `paused-motion-before.txt`: pointer accepted but no updated paused snapshot,
  leaving the button disabled. Earlier captures without command tracing showed
  the same stale readiness; one initial assertion timed out. Adding command/ACK
  tracing distinguished input delivery from transport publication. The server
  fix and actual rendered repetition passed.
- `root-ui-review-before.txt`: new reset/load regression rejects Gemini draft's
  stale feed label; integrated control rebuilds authoritative event history.
  Root also fixed single-actor fallback, dynamic placement and F6 activation.
- `provider-receipt.json`: whitelisted GLM/Vibe and Gemini/agy metadata only.
  Gemini completed draft/tests but its final result retained a provider503/ERROR.
  GLM's raw counterfactual remapped pointers, so its target claim was rejected;
  the committed corrected replay is Codex's. Native logs/exports stay local.

First focused run: 30 passed, one TCP check blocked by filesystem sandbox's
socket restriction. Repeated with host socket access after integration.
One attempted focused invocation named a nonexistent test_server_owner.py and
ran no tests; corrected to existing test_server.py. One direct headless Godot
invocation could not open its protected default user log and crashed; isolated
XDG locations and the existing test wrappers resolve this environment issue.
Final validation is recorded in acceptance.json and full-suite.txt.
No training, research sweep, GPU, new dependency, purchase, provider fallback or
public publication. The human family playtest and autonomous care remain open.

Committed console excerpts normalize trailing whitespace; original command outputs
remain unchanged under /tmp/mochi-care-20261022/.
