# Initial actor contract — 21 October 2026

Implementation reference: DEMO-IMPLEMENTATION-20261028.md. This is a transport
contract for parallel work, not a claim the backend already implements it.

- Stable IDs: primary `mochi-1`, second founder `mochi-2`.
- Proposed IPC 1.5 `WorldState.mochlings` is an ordered list of actor envelopes:
  `{id, name, state, debug_telemetry, recent_engrams, learning_plane}`.
  `state` has the existing `MochlingStateView` shape. Additional age/generation/
  parent fields are deferred until genetics. Top-level `mochling` remains the
  primary compatibility view. Shared entities/time stay world-level.
- Godot selection stores an ID locally; choosing a portrait never mutates the
  simulation. Unknown selected IDs fall back to the first available actor;
  empty lists clear the selection. Emit selection only when it changes.
- Initial selector API: `update_creatures(records: Array, selected_id: String)`
  and signal `creature_selected(mochling_id: String)`; display names as text.
- Every actor owns body, position/motor, brain, memory, context, RNG/schedule.
  No mutable global current-actor swap and no independent worlds presented as
  shared. Time/resources advance once. Decisions observe a common pre-action
  snapshot; conflicts validate against live shared resources in rotating order.
- Backend first slice may stop at tested ownership extraction if shared-world
  correctness needs more time. Preserve one-creature defaults and saves; do not
  emit invented second actors or advertise unsupported multi-actor persistence.
- GLM owns Python backend/tests; Gemini owns new selector/validator and visual
  notes. Codex owns this contract, integration and final verification. Agents
  must not commit/push, install dependencies, train models or touch services.
