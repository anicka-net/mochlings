# Learning Plane (MVP-0.14)

The learning plane is a read-only visualization layer that shows what the
Mochling's brain and memory actually did: which action verbs it considered,
what it chose, which memories were retrieved, what episodic memory it wrote,
and what happened during night sleep consolidation. Project Mochi's identity
is mechanistic interpretability as a game; the learning plane is how the
game shows that without turning the creature into a prompted chatbot.

## Scope: three slices

1. **Slice 1 (implemented): backend foundation.** Protocol v1.4 adds an
   optional `learning_plane` view to every `WorldState`. The
   session accumulates bounded ring buffers of real telemetry. No frontend
   changes yet.
2. **Slice 2 (implemented): Godot F3 panel.** The learning plane panel
   (`terrarium/scripts/learning_plane_panel.gd`) renders the
   v1.4 view verbatim: per-decision cards with raw (dim, thin) vs
   post-mask (accent, thick) verb probability bars that keep the
   proposed selection even when validation rejected it, the latest
   engram write, night consolidation audit cards, a legacy v1.3
   upgrade hint, and an honest flat-trace caption. Gated behind F3
   and the Learning toolbar toggle so normal play remains
   blind-evaluation suitable; a headless SceneTree validator guards
   the rendering.
3. **Slice 3: "Why?" inspector.** Read-only counterfactual queries about
   the current situation: what if a retrieved memory were absent (memory
   ablation through the existing `memory_mode` API), what if a drive
   were perturbed. The paired-probability pattern already used by
   `handle_say` extends naturally to this.

## Invariants

- **Strict read side.** Learning-plane buffers are presentation only. They
  are never fed back into cognition, physiology, or RNG. Trajectories are
  bit-identical to MVP-0.13: the plane changes what is observed, not what
  happens.
- **No privileged labels.** The plane reuses only observables and science
  telemetry that already cross the IPC boundary: verb probabilities, engram
  cues decoded from perceptual features, and consolidation audit counters.
  It must not leak simulator answer keys (food, edible, nutrition).
- **Presentation integrity.** The panel is developer tooling gated in the
  frontend. A blind evaluator playing without the panel sees exactly the
  MVP-0.13 game, so subjective evaluation stays uncompromised.
- **Fresh history per timeline.** Buffers clear on `reset_world` and
  `load_world`: the plane describes one timeline, never a splice of two.
- **Snapshot isolation.** WorldState construction deep-copies the plane
  buffers, so a consumer mutating a returned snapshot never corrupts the
  session history.

## Protocol v1.4 field spec

`WorldState.learning_plane` is an optional `LearningPlaneView`:

| Field | Type | Meaning |
| --- | --- | --- |
| `decision_history` | list, cap 32, newest last | one entry per cognitive tick |
| `last_engram_write` | object or null | latest episodic memory write |
| `consolidation_events` | list, cap 8, newest last | sleep consolidation audits |

A `decision_history` entry carries `tick`,
`selected_verb`, `target_id`, `action_status`,
`raw_verb_probs` and `post_mask_verb_probs` (rounded to 4),
`exploration_fired`, `retrieved_memories` (id, similarity),
and `memory_written` (engram id or null).

`selected_verb` and `target_id` record the brain's proposed selection,
not the validator-clamped executed action: a rejected EAT on a rock
still shows `selected_verb` `eat` with `action_status`
`rejected_not_edible`. All learning-plane records for one cognitive
step share the decision record's tick (the post-increment world tick),
so a timeline can join them without off-by-one handling; internal
engram timestamps stay on the pre-increment tick and are unchanged.

A `last_engram_write` object carries `tick`, `id`,
`cue`, `action_verb`, `target_id`,
`outcome_status`, `delta_hunger`, `delta_energy`,
`reward`, and `salience` - the same fields the memory viewer
already shows, plus the tick they belong to.

A `consolidation_events` entry carries `tick`,
`sim_time`, `consolidation_index`, `merged_count`,
`consolidated_count`, `pruned_count`, and
`remaining_count` - the exact audit dictionary the sleep
consolidation already returns.

Older clients that ignore unknown JSON fields are unaffected, and a v1.3
payload without `learning_plane` still decodes (the field defaults
to null). Protocol versioning and the save format are separate streams;
the save format is unchanged.

## Honest negative results

The plane must be able to show boring. A learning game that only ever
displays successes teaches cargo-cult interpretation. When probes fail
their permutation nulls (see CLAIM-004 in the research claims register),
the slice 2 timeline shows the flat, uninformative probability trace
next to an honest caption, not manufacture a story.

## Non-goals

- No new write paths into memory or cognition; slice 3 counterfactuals are
  queries, never interventions in the live trajectory.
- No save format change (saves remain format 1.4 from MVP-0.13).
- Multi-creature/breeding support is not implemented by this panel. It is now
  planned separately in the [28 October demo plan](DEMO-IMPLEMENTATION-20261028.md),
  following Anna's explicit scope request.
