# Independent review of the runtime change (#24/#25) — 2026-10-28

Two reviewer passes over the *runtime* diff (not the research bundle that
`PR23-INDEPENDENT-REVIEW-20261028.md` covers), both on the same day, both verified
against the files before anything was accepted.

## Reviewer identity, and a correction to an earlier claim

| | |
| --- | --- |
| Requested | `gemini-4-argon-high` (Antigravity `agy`, pinned, verified against `agy models` before use) |
| Resolved | the same model; the run reports `status: SUCCESS` with 119k input / 40k output tokens, and the pinned model was checked against the live catalog, so no silent fallback |
| Mode | bounded, no tools, one complete pass over a self-contained bundle (sources + diffs embedded in the prompt) |
| First pass | 13 changed modules + both test files, ~365 KB of source and diff; the transport truncated the last ~234 KB, so `entities.py`, `persistence.py`, `population_persistence.py`, `cli.py` and both test files were not visible — the reviewer said so itself, and those gaps are why the second pass exists |
| Second pass | fix commit diff + current `spatial_history.py` + both test files, ~160 KB, complete |

**Correction.** The research-bundle review recorded on 2026-10-28 as a "GLM-5.3" review was
requested with the `glm-5-3` alias, but the local Vibe configuration has no entry for that
alias and the harness logged, twice, `Active model 'glm-5-3' is not in your configured models;
falling back to default model 'mistral-medium-3.5'`. The served model is therefore unverified
and was probably `mistral-medium-3.5`. The findings themselves were verified against the code
independently and stand; only the model attribution was wrong, and
`docs/PR23-INDEPENDENT-REVIEW-20261028.md` is corrected. The lesson is the skill's own rule:
verify the *resolved* model from generated metadata, not the requested alias.

## First pass: eight findings, all verified, all fixed

1. **[A] Family events were re-recorded on every boundary.** A real family event carries
   `sim_time`, not `tick`; the recorder keyed deduplication on the event tick and fell back to
   the frame tick, so every event still in the runtime's 24-entry ring was re-emitted at every
   subsequent boundary for the rest of the timeline. Fixed by deduplicating on event identity
   in a set pruned to the ring. Regression: `test_a_family_event_without_a_tick_field_is_recorded_once`.
2. **[A] A `patch` birth berry could not regrow, and a regrown berry came back pushable.** The
   habitat replenishes only below its baseline count of 8 entities, and an authored berry is
   the 9th, so a patch berry stayed gone while baseline food was intact. Separately,
   `queue_replenishment` hardcoded the colour-derived id prefix and dropped the consumed
   entity's movability, so a rooted authored berry became pushable the moment it regrew. Fixed:
   authored food has its own slot (see finding 9 below for the second-pass correction of the
   first fix), and the replenishment queue carries the entity's movability.
3. **[A] One physics call can cross several cognition boundaries.** At speed > 1,
   `advance_physics` runs two decisions and keeps only the last audit, so a frame-level
   observer lost the earlier boundary's meals and attributed its entity changes to the wrong
   actions. Fixed: the session advances in slices that end at a boundary and observes each one.
   Regression: `test_every_cognition_boundary_is_recorded_at_raised_speed`.
4. **[B] Attention was credited as physical causation.** Any successful action targeting an
   entity could be named the cause of its movement or removal, and a bystander's `look` could
   make a real pusher ambiguous. Fixed: only a manipulative verb counts.
   Regressions: `test_looking_at_or_approaching_an_object_is_never_credited_with_moving_it`,
   `test_an_entity_removed_after_only_a_look_is_unattributed`.
5. **[B] Zero-gain eats counted as meals.** `outcome["nutrition_gained"]` was discarded, so an
   eat that gained nothing counted as resource use and could mark a real meal ambiguous. Fixed:
   a positive gain is required, and the recorded nutrition is the gain.
   Regressions: `test_a_zero_gain_eat_is_not_a_meal_and_does_not_make_a_real_meal_ambiguous`,
   `test_the_recorded_nutrition_is_the_gain_not_the_entity_label`.
6. **[B] Loading a save replayed the previous timeline's history**, and archiving an actor wiped
   the place's history. Fixed by an explicit adoption at load/reset time and a session window
   epoch that only advances when the world is replaced. Regressions:
   `test_loading_a_save_starts_a_new_window_and_adopts_the_loaded_history`,
   `test_archiving_an_actor_does_not_erase_the_world_history`.
7. **[B] The caretaker was a "creature" in every cell it fed in**, so one creature plus one
   hand-feed looked like a multi-creature gathering; and the caretaker cursor was the length of
   a 24-entry ring, so nothing after the 24th event was recorded. Fixed: identity sets hold
   creatures only; the cursor is the player sequence. Regressions:
   `test_a_caretaker_hand_feed_does_not_make_a_cell_a_multi_creature_gathering`,
   `test_caretaker_actions_are_recorded_past_the_ring_buffer`.
8. **[C] A cross-cell move added an arrival without a departure.** Fixed: both cells count it.
   Regression: `test_a_cross_cell_move_is_both_a_departure_and_an_arrival`.

## Second pass: what the first pass's fixes got wrong, and what the first pass could not see

The second pass was asked narrowly: *would each regression actually fail if the fix were
reverted, and did the fixes introduce new defects?* It found both kinds of problem.

- **[A] `dump_history` sealed the old window against the new world's entities** after a reset,
  and stamped the file with the new world's seed. Fixed: sealing only runs while the live world
  *is* the window's world (`world.window_open`), and the file names the window's own seed and
  profile separately from the live session's. Regression:
  `test_a_dump_seals_the_final_boundary_only_while_its_window_is_open`.
- **[A] Lazy adoption inside `observe()` was wrong in two directions.** A save loaded into a
  *fresh* session (recorder epoch `None`) was never adopted, so the loaded care and family
  events replayed; and a command dispatched before the new window's first boundary had its real
  event swallowed by the adoption. Fixed: adoption is an explicit session call at load/reset
  time, and the epoch branch of `observe()` starts a window empty instead of adopting.
  Regression: `test_a_command_before_the_first_boundary_of_a_reset_window_is_recorded`.
- **[A] The first `bypass_capacity` fix keyed the cap exemption on `not movable`**, which is
  movability, not authorship: `STARTER_FOOD_SCENARIO` is an *unrooted* patch, so it still could
  not regrow, and any hand-made rooted object would have earned a free slot. Fixed properly:
  entities carry `authored`, the cap counts baseline entities only, and the marker is
  persisted with a backward-compatible default. Regressions:
  `test_the_cap_exemption_belongs_to_the_authored_marker_not_to_rootedness`,
  `test_ordinary_food_still_replenishes_only_below_the_baseline_cap`.
- **[B] `seal()` left the sealed boundary's executed actions in place**, so motion between a
  dump and the next observation was attributed to a boundary that had already been used. Fixed:
  the attribution memory is cleared when the seal consumes it. Regression:
  `test_sealing_then_more_movement_does_not_double_attribute`.
- **[B] Care events without a `player_seq` were treated as "already seen"** and dropped. Fixed:
  such events are deduped by identity inside the bounded ring and remain attributable.
  Regression: `test_a_caretaker_event_without_a_player_sequence_is_recorded_and_attributable`.
- **[B] Logging regressed at speed 1** once observers moved to a runtime boundary hook: the
  hook fired before `simulation_time` was updated, so every logged line carried the previous
  boundary's time. This is why the hook was removed entirely rather than patched; the session's
  own boundary slicing keeps the old ordering and still observes every boundary.
- **[B] A newborn could be pruned from the cell it was born in**, because the frame's actor
  table is pre-action and the birth event names a child it cannot contain yet. Fixed: the
  birth event's child ids count as live for that frame's pruning. Regression:
  `test_a_newborn_is_not_pruned_from_the_cell_it_was_born_in`.
- **[C] `observe(audits)` without a family list wiped the dedupe set**, so a family event could
  be re-emitted later. Fixed: the set is only pruned when a family list was supplied.
  Regression: `test_the_family_seen_set_shrinks_with_the_runtime_ring`.

It also called out regression tests that would pass with the bug still present, which is the
more useful half of a test review:

- the boundedness test's family assertion was vacuous (`140 <= 140` with no trimming) — now the
  set is asserted to shrink as the ring shrinks;
- the recorded nutrition could not distinguish the gain from the entity's label because both
  were 0.4 — the test now uses a label of 0.4 and a gain of 0.25;
- the live-world comparison would pass as an empty set — the ground truth must now be non-empty;
- the save-load window test never stepped before the load, so neither of its assertions could
  fail — it now steps first, loads a save that really carries a caretaker feed, and asserts the
  new window holds neither the feed nor the pairing.

## Not fixed, recorded as a limitation

- A `patch` scenario that produces **repeated births** adds one permanent authored slot per
  birth (each `birth_food_<n>` is an extra entity). The recorded research runs use a single
  birth, so nothing reported depends on it; a long multi-birth patch world would slowly grow.
  A cap on authored slots is the obvious next step and is deliberately not done here, because
  it changes scenario semantics that no result depends on yet.

## What the reviewer's claims were checked against

Every finding above was re-derived from the code before being accepted; the two passes together
produced no claim that survived as false. Where a finding proposed a fix that would have changed
default gameplay (for example keying the cap on `at_origin`, which family-mode food also uses),
the fix was reshaped to keep the default path byte-identical.

## State after the fixes

`tests/terrarium/test_spatial_history.py` — 43 tests. `tests/terrarium/test_starter_food_scenario.py` — 12.
Full suite: **860 passed, 4 xfailed**.
