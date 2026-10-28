# Spatial history: a world that records what happened where (2026-10-28)

**Status:** passive prototype. Opt-in, off by default, no gameplay effect. Nothing here changes
physics, food, rewards, physiology, action validity or any model input.

The goal is to answer, later and honestly: *what traces do Mochlings actually leave in the
environment, and can we represent them for rendering without changing what the creatures do?* This
document defines the layer, its data contract and its integrity rules. A small observational study
(§6) uses it on the existing family scenario.

---

## 1. What is recorded, and what is deliberately not

The recorder writes **physical events**: what happened, where, when and to whom. It never records
what a creature intended, wanted or expected. Six categories are kept separate and are never summed
into one number:

| category | meaning | event fields |
| --- | --- | --- |
| `actor_activity` | where a body was at a decision and what it physically did | `verb`, `target_id`, `status`, `source`, `still`, `cell_changed` |
| `resource_use` | food actually consumed | `subject_id`, `nutrition`, cue (`shape`/`color`), `actor_id` |
| `resource_availability` | a food entity appeared (spawn or regrowth) | `subject_id`, `nutrition`, cue, position |
| `object_movement` | a non-food object arrived, left or changed position | `subject_id`, `arrived`, `moved_from` |
| `caretaker_activity` | the caretaker actually acted | `command`, `target_id`, `player_seq` |
| `family_event` | pairing, birth (and their positions) | `family_kind`, `parent_ids` |

Deliberately **not** recorded: proposed-but-rejected verbs (that is intent, not history), emotional or
social labels, per-creature "personality" attributions, and any combined "importance" or "garden"
score. A renderer is free to layer categories; the data layer refuses to.

Ambience is excluded on purpose: the free-moving `wandering_mote` drifts every frame and is not a
world object a creature can manipulate, so it does not enter object history.

## 2. Integrity rules (and how each is enforced)

| rule | enforcement |
| --- | --- |
| Off by default | `PopulationSession(record_history=False)` keeps `history is None`; `--record-history` is opt-in and requires nothing else |
| Never changes a decision | the recorder only *reads* the audits the runtime already produced; `test_recording_changes_no_decision_between_actors` compares 12 decisions of two full runs and asserts identical ticks, verbs, targets, statuses, raw and post-mask probabilities and energies |
| Never consumes randomness | it holds no RNG and calls none; `test_recording_consumes_no_randomness` compares Python and Torch RNG state before/after a recorded decision block |
| Reproducible | the same seed and the same events give a byte-identical dump; `test_history_is_reproducible_from_the_same_events` |
| Bounded — **every** structure, not only the ring | event ring `max_events` (4096); grid aggregate bounded by habitat ÷ `cell`; routes capped at `max_routes` (512, lowest-count pairs dropped first); per-cell actor identities pruned to actors still in the world and hard-capped; family events tracked by a tick watermark instead of a growing id set; completed windows in a deque of 8. `test_every_persistent_structure_is_bounded` |
| Timeline identity | every event carries `timeline_epoch`; a new epoch (reset or load) summarises the old window into `windows` and clears the aggregate **and the remembered executed actions**, so one timeline's actions can never attribute the next timeline's entity changes; `test_timeline_epoch_change_starts_a_new_window_and_never_merges`, `test_an_epoch_change_forgets_previous_executed_actions` |
| No new save schema | history is a **sidecar** file, never part of the game save; `test_game_save_does_not_carry_the_history` |
| Correct eater attribution | a `resource_use` names exactly one actor only when exactly one actor's executed `eat` **succeeded and gained nutrition**; two or more such eaters are recorded with `ambiguous: true`, `actor_id: null` and `candidate_actors`; a zero-gain eat is never a meal; a disappearance with no successful eat is an object departure with `cause: "unattributed"`, never a guessed eater; `test_two_actors_targeting_one_berry_attribute_to_the_successful_eater_only`, `test_two_successful_eaters_on_one_entity_are_marked_ambiguous_not_guessed`, `test_a_disappearing_edible_entity_without_a_successful_eat_is_not_a_meal`, `test_a_moved_entity_is_attributed_only_to_a_successful_mover` |
| Only manipulation moves an object | attention and locomotion (`look`, `approach`, `retreat`) can never be named the cause of a movement or a removal, and a bystander's look cannot make a real pusher ambiguous; `test_looking_at_or_approaching_an_object_is_never_credited_with_moving_it`, `test_an_entity_removed_after_only_a_look_is_unattributed` |
| Caretaker feeding is not the creature's meal | a hand-feed that consumes food is a `resource_use` with `source: "caretaker"` and the fed actor's id, so an analysis can separate it from controller meals; a stale feed still in the memory ring cannot claim a later creature meal on a reused id; `test_a_caretaker_hand_feed_is_recorded_as_a_caretaker_resource_use`, `test_a_caretaker_feed_for_an_earlier_entity_never_steals_a_later_creature_meal` |
| The caretaker cursor survives a ring buffer | `care_events` is a 24-entry ring, so its length stops growing; the cursor is the player sequence, and an event without one is deduped by identity rather than silently dropped; `test_caretaker_actions_are_recorded_past_the_ring_buffer`, `test_a_caretaker_event_without_a_player_sequence_is_recorded_and_attributable` |
| The caretaker is not a creature | caretaker actions never enter a cell's creature identity set, so one creature plus one hand-feed is not a "gathering"; `test_a_caretaker_hand_feed_does_not_make_a_cell_a_multi_creature_gathering` |
| No phantom meals from regrowth | consumption and regrowth between two observations yield one `resource_use` and one `resource_availability` with no actor; `test_a_regrown_entity_is_a_new_arrival_and_never_a_phantom_meal` |
| Family events are recorded once | a real family event carries `sim_time`, not `tick`; deduplication is by event identity inside a set pruned to the runtime's own ring, so an event is recorded once and the set stays bounded; `test_a_family_event_without_a_tick_field_is_recorded_once`, `test_the_family_seen_set_shrinks_with_the_runtime_ring` |
| A newborn is not pruned at birth | the frame's actor table is pre-action, so the child named by a birth event is added to the identity set and kept there; `test_a_newborn_is_not_pruned_from_the_cell_it_was_born_in` |
| Every decision is observed | observation happens once per cognition boundary, not once per physics frame: at speed 2.0 a physics call crosses two boundaries, and every one is recorded; `test_every_cognition_boundary_is_recorded_at_raised_speed` |
| The recorded meals are the real ones | in a live family world, the set of `(tick, actor, target)` from `resource_use` equals the set from the audit's own successful controller eats, including the preparation phase; the ground truth is asserted non-empty so the comparison cannot pass vacuously; `test_recorded_meals_match_real_successful_controller_eats_in_a_live_world` |
| Physically inert | entity tables, food nutrition, body/energy trajectory, regrowth queue and positions are identical with recording on and off; `test_recording_does_not_change_bodies_world_physics_or_food` |
| Save/load inert | the game save is identical with recording on and off apart from wall-clock timing fields, and a restored session can still run with or without a recorder; `test_recording_does_not_change_save_or_restore_behaviour` |
| A dumped file is attributable | the sidecar carries a `world` block (seed, habitat profile, timeline epoch, checkpoint id and sha256), so a file on disk can be tied to the world that produced it; `test_history_dump_carries_world_identity_so_a_file_is_attributable` |

## 3. Data contract for a future renderer (`mochi-spatial-history-v1`)

`PopulationSession.history_snapshot()` returns a plain dict; nothing in it is renderer-specific. The
event `position` is the audit's pre-action world state, and `verb`/`status`/`source` describe what was
*executed*, never what was proposed.

This example is a real capture, not a sketch: seed 42 family demo, `history_max_events=64`, twelve
decisions after a `pair_mochlings` birth, so the ring had already dropped events.

```json
{
  "schema": "mochi-spatial-history-v1",
  "grid": {"cell": 1.0},
  "window": {"epoch": 1, "first_tick": 1, "last_tick": 36,
             "events_recorded": 96, "events_retained": 64, "events_dropped": 32,
             "bounded": true, "max_events": 64, "previous_windows": []},
  "categories": {
    "actor_activity":      {"description": "...", "cells": [{"cell": [5, 12], "centre": [5.5, 12.5], "count": 96, "distinct_actors": 3}]},
    "resource_availability": {"description": "...", "cells": [...]},
    "resource_use":        {"description": "where food was actually consumed by a creature",
                            "cells": [{"cell": [3, 12], "centre": [3.5, 12.5], "count": 2, "distinct_actors": 2},
                                      {"cell": [5, 12], "centre": [5.5, 12.5], "count": 2, "distinct_actors": 3}],
                            "nutrition_consumed": 1.7},
    "object_history":      {"description": "...", "arrived": [...], "departed": [...]},
    "caretaker_activity":  {"description": "...", "cells": [...]},
    "family":              {"description": "...", "cells": [...]}
  },
  "routes":    [{"from_cell": [4, 12], "to_cell": [5, 12], "count": 4}],
  "gathering": [{"cell": [4, 12], "centre": [4.5, 12.5], "distinct_actors": 3, "actor_decisions": 37, "actors": ["mochi-1", "mochi-2", "mochi-3"]}],
  "events":    [{"tick": 14, "epoch": 1, "kind": "actor_activity", "position": {"x": 4.78, "y": 12.2}, "cell": [4, 12], "actor_id": "mochi-2", "subject_id": null, "verb": "wait", "target_id": null, "status": "family_ceremony", "source": "family", "still": true, "cell_changed": false}]
}
```

What a renderer can distinguish **from this data alone**:

- a frequently travelled route — `routes`;
- a place where food repeatedly appears — `resource_availability` cells by count;
- a place where food is repeatedly eaten — `resource_use` cells by count and `nutrition_consumed`;
- a location where several creatures spend time — `gathering` (needs ≥N distinct actors, not a role);
- a place where objects accumulate — `object_history.arrived` minus `departed`;
- a location mostly shaped by the caretaker — `caretaker_activity` cells against `actor_activity`.

Those are observed histories. None of them asserts a social role, a territory or a tradition. A
renderer may draw them; the simulation never reads them back.

## 4. How it attaches

`mochi/terrarium/spatial_history.py` implements `SpatialHistory`. `PopulationSession` attaches one when
`record_history=True` and calls `observe()` once per cognition boundary with the runtime's own audit
snapshot (pre-action world state) and the family event ring. The recorder diffs consecutive entity
tables to derive consumption, regrowth and object movement, and reads `care_events` for caretaker
activity. Nothing else in the runtime is touched.

CLI: `--record-history` (off by default) writes `logs/history/history-seed<seed>-epoch<epoch>.json` at
shutdown. A failed dump never breaks shutdown.

### 4b. Lifecycle: reset, load, restart, and what the file means

| situation | what happens | what it means |
| --- | --- | --- |
| **reset** | the session advances its own window epoch; the recorder summaries the current window into `windows`, clears the ring, the grid, the routes, the per-actor tracking, the entity snapshot **and the remembered executed actions**, and the session tells it to adopt the (now empty) new world's caretaker and family history as already seen | the new window starts with no attribution history; the old window survives only as a summary |
| **loading a save** | the same window advance, plus an explicit adoption of the loaded world's existing care and family events | the loaded window records only what happens after the load; the previous timeline's events are never replayed at the new tick |
| **archiving or restoring an actor** | the audit epoch advances (actor membership changed) but the window does **not**: no aggregate is cleared | a population change is not a world change, so the place's history survives |
| **loading a different world** | same as a load: new epoch, new window; nothing from the previous world's aggregate carries over | the `world` block in a dumped file names the seed, profile and checkpoint, so files from two worlds cannot be confused |
| **interrupted or restarted session** | the recorder lives in memory only; a new process starts with an empty history and a fresh window | history is **not** resumed across process boundaries |
| **stale frame** | an audit whose tick is not greater than the last recorded tick is ignored | a boundary is recorded once, not once per physics frame |

**A dump seals its own boundary.** Audits carry the pre-action world, so the effects of the very last
cognition boundary are invisible to any observation. `dump_history` therefore seals them once before
writing, which is why a sidecar can contain the last meal or spawn of a session. Sealing compares the
recorder's snapshot with the live entities, so it only runs while the live world *is* the window's world
(`world.window_open` in the file); after a reset the live world belongs to the next window and sealing
would invent movements between two different worlds. The sidecar names the world its data came from
(`world.seed`, `world.habitat_profile`, `world.timeline_epoch`) and, separately, the live session
(`session_seed`, `session_timeline_epoch`), because those two can differ.

**Limits of persistence, stated so nobody assumes more:** the sidecar is written once, at shutdown, for
the window that was live at that moment; earlier windows exist only as summaries inside
`previous_windows`, and the event ring's dropped events are counted, not recoverable. Nothing is
written during play, so an interrupted process loses the whole window. The sidecar is not read back
by the runtime, is not part of the game save, and no gameplay path consults it. A future feature that
needs history to survive a save would have to add its own versioned persisted field — deliberately not
done here, because the recorder has to prove it does not change the game before it is allowed to be
part of the game's state.

## 5. What it must never become

Accumulated history is **not** a gameplay advantage. Making places respond to history — richer food
where creatures fed often, obstacles worn into paths, a garden that grows — is a separately versioned
mechanic that needs its own authorisation and its own tests, and it is not implemented here.

## 6. Observational study (A4)

Six seeds (81–86), 600 decisions each, standard family preparation, **no caretaker commands**,
recording on. Results in §7 and in `artifacts/spatial-history-20261028/ecology.json`.

Questions: do feeding places recur across seeds; are they explained by regrowth, initial spawn
geometry or activity; do several organisms share them; how stable are they inside a run; and does
changing the environment move where creatures spend time without any policy change?

## 7. Results — a six-seed observational run (600 decisions each, no caretaker commands)

Data: `artifacts/spatial-history-20261028/runs/seed-{81..86}.json.gz` (packed traces including the
recorded event log), analysis `artifacts/spatial-history-20261028/ecology.json` from
`harness/analyze_ecology.py`. Six seeds is a descriptive sample; nothing here is a rate.

### 7.1 What was measured

| quantity | value |
| --- | --- |
| genuine controller meals (all actors) | **249** |
| meals eaten by the newborn itself | **1** (seed 86) |
| distinct cells with at least one meal | **21** |
| cells shared by ≥ 2 distinct eaters | **15** |
| top-5 meal cells across seeds | `[3,12]` in 6/6, `[5,12]` in 6/6, `[10,12]` in 4/6, `[1,12]` 2/6, `[6,12]` 2/6 |
| meals at a cell with no initial food entity in the window | **201 / 249** |
| meals at a cell that held an initial food entity | **48 / 249** |
| meals at a cell with neither initial food nor any regrowth event | **0 / 249** |
| split-half top-5 agreement, meals | Jaccard median **1.00** (range 0.17–1.0) |
| split-half top-5 agreement, regrowth | Jaccard median **1.00** (range 0.17–1.0) |
| split-half top-5 agreement, activity | Jaccard median **0.80** (range 0.25–1.0) |

Medians use the upper-middle element of the sorted six values, with no interpolation.

### 7.2 The mechanism behind the hotspots is supply geometry, not creature memory

In every seed the per-cell counts of `resource_availability` and `resource_use` coincide almost
exactly (seed 81: arrivals `{10:12}` 23, `{5:12}` 5, `{3:12}` 3 against meals 22 / 5 / 3; seed 83:
arrivals `{5:12}` 27, `{3:12}` 20 against meals 28 / 21). That is not a coincidence of behaviour: a
berry arrives as a **new entity id at a fixed coordinate** (`red_berry_3` at `(5.0, 12.2)`,
`red_berry_4` at `(3.0, 12.2)`, …) and no subject id ever appears in two different cells, so these
are spawns, not food carried between places. The eaten points are a small fixed set in the lower
band (`x ≈ 1, 3, 5, 6` at `y = 12.2`; the ambient `green_herb` at `(10.0, 12.5)`), and the
layered habitat's `regrow_at_origin` rule makes any eaten point a permanent supply.

So a "hotspot" here is a **spawning patch that survives because eating refills it in place**. The
creature's activity is drawn to those cells (they appear in the top-5 activity cells too), but the
identity of the patch is set by world geometry. Nothing in this run shows a place acquiring food
*because* an organism remembered it, or two organisms coordinating there.

### 7.3 Sharing

15 of 21 meal cells had at least two distinct eaters. In practice that is both founders at the nest
patch, not a social arrangement: the child ate in exactly one cell in one seed. A shared hotspot is
therefore an opportunity both individuals can reach, not an opportunity one individual created for
another. That distinction is the one Track C needs (§8).

### 7.4 Stability

Within a run, meal locations are stable in most seeds: median split-half Jaccard 1.00 for meals and
1.00 for regrowth (upper-middle of six sorted values), with seed 81 the least stable (0.33) and
seeds 82/83/85/86 at 1.0. Because
regrowth is fixed at the consumption point, meal-location stability and regrowth-location stability
are the same number by construction — the honest statement is "the patch is stable", not two
independent confirmations.

### 7.5 Does changing the environment move occupancy without changing the policy?

Yes, descriptively. Comparing the same ten seeds with and without the one authored starter berry
(E1 traces vs the continuation control, both 1,500 decisions), the newborn's median distance from
the nest is **smaller with the starter in 7 of 10 seeds** (81: 0.96 vs 2.79; 83: 1.88 vs 3.73;
85: 1.44 vs 3.10; 87: 0.32 vs 3.10; 88: 0.72 vs 4.69; 90: 1.00 vs 4.41; 86: 2.50 vs 3.55) and
larger in three (82: 2.75 vs 1.92; 84: 2.56 vs 1.40; 89: 3.49 vs 3.83). The controller is frozen and
identical in both arms, so the difference is the world plus its downstream effects (founders eat the
berry, the patch regrows at the nest), not a policy change. The three exceptions are a caution
against reading this as a robust environmental effect.

### 7.6 Confound audit (what would make this look right while being wrong)

- **Regrowth and consumption are the same event class.** Because `regrow_at_origin` places the
  replacement where the meal happened, "meals are explained by regrowth" and "regrowth follows
  meals" are not separable in this world. The measurement can say the patch persists; it cannot say
  the organism chose the patch.
- **Six seeds, one world, one profile.** The y ≈ 12 band and its spawn coordinates are properties of
  `layered_habitat`. Different profiles or a changed spawn table would move every hotspot.
- **Both founders and the child act in the same world.** Meals are pooled across actors; the
  newborn ate once, so "shared hotspot" describes founders far more than it describes the child.
- **No caretaker commands were issued**, so `caretaker_activity` is empty in all six runs; the
  caretaker-shaped-place question in §3 is representable but not exercised by this run.
- **The occupancy comparison uses the E1 traces**, i.e. a second intervention (a berry at birth),
  and includes its own downstream founder behaviour. It is a matched-seed comparison, not a
  controlled experiment on occupancy.

