# Actor transport contract — 22 October 2026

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

## Integration slice: transport, selection and continuation

IPC 1.5 population snapshots use the envelope above. The top-level compatibility
view always describes the primary actor, regardless of the frontend selection.
The existing single-creature session may continue emitting IPC 1.4. An absent
`mochlings` field means legacy single-actor input; an explicitly empty list means
no actors, and must clear inspector content rather than reuse primary data.
Inspector headings identify the selected actor by name and stable ID. Selection
refreshes the panels immediately and never advances simulation time.

`say`, `touch_mochling`/`touch` and `release_touch` accept an optional
`mochling_id`. Omission selects the primary actor. An explicit unknown ID or
invalid ID type must fail before any dialogue, touch or sequence-state mutation.
Sequenced SAY replay is actor-specific: matching sequence/text for another actor
must not replay a previous actor's answer. Pointing, hand movement and object
placement remain shared-world operations. Touch must identify the actual actor
and respect physical contact distance; nearby actors do not inherit the target's
touch state. Changing selection must release an active old contact before routing
new actor input.

Population save 1.5 stores shared world state once, with independent actor body,
motor, physiology, sleep, appearance, memory, brain context and RNG, bounded
inspection buffers and cadence state. A partial physics-frame remainder must
continue exactly. Loading validates every actor/checkpoint before replacing live
state. Legacy 1.2–1.4 saves migrate to one primary actor; loading must not invent
a second historical individual. Reset/load creates a new presentation epoch so
rig animation cannot replay stale action or utterance events.

The backend adapter and frontend are developed in separate worktrees. Synthetic
frontend fixtures establish schema and routing only. Acceptance requires a real
two-controller TCP snapshot, actor-specific inspection, population continuation
and an actual Godot rendering. No genetics, birth or family-play acceptance is
implied by this integration slice.
