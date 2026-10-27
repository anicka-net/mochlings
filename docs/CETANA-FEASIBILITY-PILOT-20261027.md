# Controlled-failure feasibility pilot — report

**Date:** 2026-10-27 · **Status:** exploratory feasibility pilot, **not** a confirmatory
experiment · **PR:** #21 (research-only, not merged)
**Pre-registration:** [`docs/CETANA-FEASIBILITY-PILOT-PROTOCOL-20261027.md`](CETANA-FEASIBILITY-PILOT-PROTOCOL-20261027.md)
**Artefacts:** `artifacts/cetana-feasibility-20261027/` · **Subject:** frozen
`mvp-0.11` checkpoint, CPU-only, no training, no game-rule change.

> **Revision r2 (2026-10-27, post-review).** Four defects found while PR #22 was stacked on
> this branch are fixed and every artefact regenerated: the reproduction gate compared one
> row short; the sweep classified trials by a distance that was not the one the controller
> saw (first the placement command's distance, then — in a partial fix — the entity's
> position *after* the decision had moved it, and at one point the encoder's *normalised*
> slot value read as metres); the placement recorded the best attempt's coordinates rather
> than the position left in the world; and the NOOP control compared an intervened session
> against an unmatchable fresh one. **The verdict is unchanged** — all five conditions
> still fail — but the numbers moved and the §3.2 table now bands trials by the distance the
> controller actually observed. Numeric deltas and the rechecked verdict are in §7.

## 0. Question and answer

> Can the existing `move_object` caretaker command create a valid experiment in which the
> same Mochling, the same target identity and the same verb sometimes succeed and
> sometimes fail physically — with position, distance, visual input and body state
> matched or bounded?

**No.** The pre-registered decision rule fails on **all five** conditions (§2), and the
reason is structural rather than a matter of sample size (§3):

- the frozen policy proposes a reach-requiring verb (`eat`, `push`) only while the target
  is closer than **0.98 m**, and never at all beyond **1.0 m** — verified over **2,838**
  stored confirmatory decisions (PR #21) and again in this pilot's own interventions;
- the physical outcome boundary sits at `reach = 1.0 + radius` = **1.4 m** for every entity
  the game can spawn (smallest radius 0.4);
- so a **0.42 m gap** separates the region where the verb is proposed from the region where
  it fails. Moving the target across the boundary does not create a failure with a matched
  verb: it removes the verb. The creature proposes `approach` instead, which succeeds.

An outcome contrast on the same `(verb, target)` therefore cannot be constructed with the
existing mechanics. Following the pre-registered stop rule, **no confirmatory protocol is
proposed**, and no substitute metric is invented to rescue the design.

## 1. What was actually run

Three things, kept separate throughout:

1. **The frozen protocol** (§1 of the pre-registration): four exploratory seeds
   **74, 75, 76, 77** — disjoint from PR #21's confirmatory set (50, 52–60) and its pilot
   (42, 43) — with FAIL (`1.42 m`) / SHAM (`1.38 m`) placement of the entity the creature
   itself had just chosen, alternating arms, plus a NOOP arm. 82 trials total
   (34 non-NOOP + 48 NOOP) over 8,000 decision boundaries, from one homogeneous run of one
   code version (seed 74: 3 FAIL + 3 SHAM; 75: 8 + 7; 76: 5 + 5; 77: 2 + 1).
2. **A post-hoc diagnostic**, written *after* the frozen verdict had formed and labelled as
   such: the same intervention with a **corrected trigger** and a **distance sweep**
   (`0.60, 0.90, 1.20, 1.38, 1.42, 1.70 m`). It exists only to explain the verdict, and none
   of its numbers enter the decision rule.
3. **A re-analysis of PR #21's stored confirmatory streams** (no new simulation): 3,268
   decisions on food targets across the ten confirmatory seeds, classified by target
   distance and proposed verb.

The diagnostic was necessary because the frozen protocol's own eligibility rule (§3 E3:
"the creature's previous decision proposed `(V, E)` with `V ∈ {eat, push}`") turned out to
admit **non-edible** targets. In practice it admitted them almost exclusively: **17 of the
18 FAIL trials and 12 of the 16 SHAM trials delivered the nest or a rock**, for which `eat`
is `rejected_not_edible` and `push` `rejected_not_movable` at every distance. Only 5 of 34
non-NOOP trials moved an edible entity. That is a defect in *my* pre-registration, and it
is disclosed here rather than repaired in place: the protocol was frozen before any pilot
decision was examined, so it was run as written and its verdict stands. What the defect
means is that the frozen run cannot distinguish "the mechanics cannot do this" from "the
eligibility rule picked the wrong entities" — which is exactly why the diagnostic and the
stored-stream re-analysis were added, and why the report's conclusion rests on those too.

## 2. Frozen-protocol result

The pre-registered rule (protocol §7) requires **all five** conditions:

| # | condition | measured | pass |
| --- | --- | --- | --- |
| 1 | ≥ 99 % of placements land within 0.01 m of the request | **27 / 34 (79.4 %)**, FAIL-arm maximum error **0.0139 m**, SHAM **0.0138 m** | ✗ |
| 2 | ≥ 5 reach-requiring proposals **on the delivered target** in the out-of-reach arm | **0** of 13 FAIL decisions (3 reach-requiring proposals were made about *other* entities and are reported separately) | ✗ |
| 3 | ≥ 80 % of arm pairs, among trials whose `t−1` proposal was reach-requiring, propose the same `(verb, target)` | **0 / 5** eligible pairs kept the trigger proposal in both arms | ✗ |
| 4 | ≥ 5 FAIL `rejected_out_of_range` and ≥ 5 SHAM `success` on the same preserved `(verb, target)` strata, ≥ 3 strata with both | **0** FAIL rejections, **0** SHAM successes, **0** strata with both | ✗ |
| 5 | matched-arm input delta confined to the delivered slot's distance channel | **5 / 5** pairs contain a forbidden difference (slot order/identity or another entity's geometry); delivered-slot distance delta max **0.0028**; body delta max **0.895** | ✗ |

Conditions 2–5 are now computed exactly as registered. The r4 run had counted a
reach-requiring proposal on *any* entity for condition 2 (3, all peer-directed), any
success/failure for condition 4 (2/11, none on a preserved proposal), a 25 % tolerance for
condition 5, and eligibility from the *post*-placement proposal for condition 3 — which
removed exactly the pairs that switched away, i.e. the failures the condition exists to
count. Every one of these corrections moves the measured values *further* from passing; none
of them moved any condition towards a pass.

**Post-hoc (not part of the rule, reported because it changes what the failures mean):** at
the observed decision the delivered entity sat at median **1.82 m** in the FAIL arm
(1.42–1.83) and **1.78 m** in the SHAM arm (1.38–1.79) — i.e. the placements did land where
they were asked to, one decision of walking included. The NOOP arm's entity sat at median
**6.32 m** (0.64–10.70), as expected for an untouched, authored spawn.

**Verdict: `design cannot support a confirmatory study: 1_delivery, 2_verb_availability,
3_matching, 4_outcome_contrast, 5_confound_bound`.**

Two of these failures are informative in themselves rather than incidental:

- **Condition 5's body delta (0.895)** is not noise: arms were assigned to *different
  decision boundaries*, so the two trials of a "pair" are separated in time and the body
  state has drifted between them. Matching arms within one boundary is impossible — one
  placement per boundary is all the design allows — so any future design must either
  match on body state at analysis time or accept that the body is a covariate.
- **Condition 1's failure** comes from the layered habitat: `move_object` settles an entity
  onto a platform surface, which snaps its coordinate, so a requested distance is not an
  achieved distance. The harness searches for an achievable distance (14 attempts,
  `_place_to_distance`) and reports the residual honestly instead of accepting a clamped
  placement. On the flat `surface_main` band the search usually hits the request exactly
  (median residual ≤ 1e−6); on ramps and cross-platform bearings it cannot, and the worst
  residuals are **0.0139 m** (FAIL arm) and **0.0138 m** (SHAM arm), just over the 0.01 m
  tolerance. 27 of 34 placements are inside tolerance; the 7 failures are recorded as
  failures.

## 3. Why it failed — the action region ends before the outcome boundary

### 3.1 The stored confirmatory streams (no new simulation)

Across **3,294** decisions on food targets in PR #21's ten confirmatory seeds (both food
families, replenished instances included):

| target distance (m) | decisions | reach-requiring (`eat`/`push`) | rate |
| --- | --- | --- | --- |
| 0.0–0.4 | 151 | 97 | **0.642** |
| 0.4–0.8 | 197 | 132 | **0.670** |
| 0.8–1.0 | 108 | 58 | **0.537** |
| 1.0–1.2 | 121 | 0 | **0.000** |
| 1.2–1.4 | 60 | 0 | **0.000** |
| 1.4–3.0 | 944 | 0 | **0.000** |
| 3.0–9.0 | 1,713 | 0 | **0.000** |

Maximum `eat` distance ever observed: **0.98 m**. Maximum `push`: **0.76 m**. Reach is
**1.4 m**. Between 1.0 and 1.4 m — which is *inside* reach, i.e. where a placement could
still succeed — the policy already proposes no reach-requiring verb at all; beyond reach
it proposes none either. So the boundary the intervention must cross lies outside the
policy's action region by **0.42 m**. **2,838** decisions sit at ≥ 1.0 m, and none of them
proposes a reach-requiring verb. An earlier version of this table matched only the bare
`green_herb` id and therefore dropped 26 `green_herb_<n>` decisions created by
`_spawn_replenished_entity()`; the totals above include them.

The natural data is confounded by the creature's own movement (it eats when it has already
walked close), so this table describes *where the policy acts*, not what it would do if
teleported. That is why the intervention was also run.

### 3.2 The post-hoc intervention diagnostic

Teleporting a committed-to edible target along the existing bearing and recording the next
decision (240 trials, 4 seeds; every delivered entity was food). The rows are banded by the
distance **the controller actually observed at its decision**, not by the distance that was
requested:

| observed distance (m) | trials | proposals about the **delivered** entity | | proposals about **other** entities | |
| --- | --- | --- | --- | --- | --- |
| | | `eat`/`push` | other verb | `eat`/`push` | other verb |
| 0.0–0.7 | 56 | **11** | 13 | 8 | 24 |
| 0.7–1.0 | 46 | **8** | 13 | 5 | 20 |
| 1.0–1.4 | 100 | **0** | 47 | 24 | 29 |
| 1.4–2.0 | 35 | **0** | 13 | 20 | 2 |

The decisive number is unchanged and now measured at the right moment: **19** trials kept a
reach-requiring verb on the delivered entity inside reach, and **0** kept one beyond reach.
But the row that locates the mechanism is the third: between **1.0 and 1.4 m** the creature
never proposes `eat` or `push` for the delivered entity (0 of 100), even though a physical
`eat` would still *succeed* there (the validator's limit is `1.0 + radius = 1.4 m`). That is
the 0.42 m difference between the selector's mask boundary (`reach_distance = 1.0`, applied
without the entity radius, `mochi/brain/selection.py`) and the validator's outcome boundary.

Two measurement corrections sit behind this table:

- **Requested versus observed.** The placement is delivered while paused, one decision
  before the observation, and the creature keeps walking during that decision: on this
  creature ~0.3 m per decision. Requested `1.70 m` therefore appears at a median observed
  `1.38 m`, and requested `0.60 m` at `0.60 m` (it was already close enough not to walk).
  The sweep's own observed means are 0.45 / 0.79 / 1.02 / 1.19 / 1.25 / 1.50 m for requested
  0.60 / 0.90 / 1.20 / 1.38 / 1.42 / 1.70 m.
- **The recorded slot table is encoder input.** `neural_visible.slots[i].distance` is divided
  by the encoder's `max_distance = 15.0`; reading it as metres made every trial look ~15×
  closer (a 1.38 m trial appeared at 0.09 m). Classification now takes
  `observed_decision.entity_distance_m`, the metre value read straight from the observation,
  and falls back to `slot × 15`; across all 240 trials that reconstruction agrees with the
  direct read to within 7e-6 m. Trials with no observation slot for the delivered entity are
  excluded, never classified by another distance.

The apparent "reach-requiring proposals at 1.42" in the published r1 table were proposals
about *other* entities — mostly peers — whose `eat` outcome is `rejected_not_edible` at every
distance. Those are identity-bound failures wearing a geometric costume, and they are why a
naive failure count looks high at *every* distance including 0.60 m. Counting them as
outcome contrast would be exactly the confound the pilot was built to detect.

So the placement does not flip an outcome; it changes a verb. Where the creature still
proposes `eat`, the target is in reach and `eat` succeeds; where the target is at or beyond
the selector's mask boundary, the creature proposes `approach` or `look`, which succeed too.
There is no cell in which the same `(verb, target)` fails and succeeds.

### 3.3 Why no existing command closes the gap

| route | why it fails |
| --- | --- |
| move the target to a distance where the outcome flips | the flip point (1.4 m) is where the verb is already gone (§3.1, §3.2) |
| use a smaller entity so reach is smaller | radius is fixed per kind (`food` 0.4 → reach 1.4, `toy` 0.5 → 1.5, `obstacle` 0.8 → 1.8); `spawn_object`/`spawn_entity` accept kind/shape/colour/x/y only, never radius |
| toggle the target's affordance (same cues, switchable edibility) | no player command exists; the available list is `pause, resume, step, reset_world, spawn_object, spawn_entity, move_object, say, pair_mochlings, hand_feed, rename_mochling, archive_mochling, restore_mochling` |
| delete the entity mid-commitment so the same proposal fails `rejected_unknown_target` | no player command deletes entities; consumption is the only deletion path and is not controllable at a chosen moment. The creature *does* propose `eat` on already-consumed berries (69 of the 1,200 audited decisions in a 400-boundary eligibility probe), but the target is absent in the failure case, so the input differs completely — the same confound in another form |
| use a body gate as the "failure" | a body override is not a physical outcome; protocol §5 X2 excludes it, and it is a mechanism change, not a measurement |

Every one of these is a game-rule, spawn-path or controller change. The brief forbids all
of them, and the stop condition applies.

## 4. Negative controls

- **Controller unchanged:** checkpoint sha256
  `03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb` in every seed of
  both runs; `git diff` against the PR #21 head contains no `mochi/` or `terrarium/` file.
- **Delivery (N1):** every placement recorded with requested distance, realised distance,
  error and attempt count; failures reported rather than smoothed (79.4 % within tolerance
  in the frozen run). The recorded position is the position the world actually holds when
  the placement returns, asserted in code; when the search's best attempt was not the one
  in use, the best placement is re-delivered and re-measured rather than reported as if it
  had been left there.
- **NOOP (N2) — no matched comparison exists; the control is inconclusive.** r1 compared
  48 NOOP trials against a fresh session of the same seed and reported a total variation
  distance of 0.304 as evidence that "the harness does not manufacture the behaviour". That
  comparison was not matched at all: the intervened session's body and world have drifted,
  and — as an independent review then showed — the pairing used the NOOP trial's *ordinal*
  rather than the actor's decision index, and pooled the reference across seeds by actor id,
  although actor ids restart at `mochi-1` in every seed. Pairing is now on
  `(seed, actor, observed tick)`.
  **Result: 0 of 48 NOOP decisions have a matched counterpart.** The fresh reference covers
  ticks 25–156; the intervened session's NOOP decisions sit at ticks 2028–2062. There is
  therefore **no time-matched comparison to report**: `total_variation_distance` is `null`,
  `unmatched_noop` is 48, `conclusive` is `false`, and `equivalence_claim` is `null`.
  What remains is descriptive only: the NOOP arm's own `verb|status` distribution. N2 cannot
  say that the harness leaves behaviour unchanged, and it no longer pretends to.
- **Condition definitions (post-review).** Conditions 2–5 are now computed exactly as the
  frozen protocol states them: condition 2 counts reach-requiring proposals **on the
  delivered entity** only; condition 3 takes eligibility from the pre-intervention proposal
  and keeps switched-away pairs in the denominator; condition 4 counts FAIL
  `rejected_out_of_range` and SHAM `success` on the same preserved `(verb, target)` strata;
  condition 5 requires **zero** differences outside the delivered slot's distance channel.
  The earlier implementation counted any-entity proposals, any success/failure, tolerated
  25 % slot mismatches, and selected pairs by their post-placement proposal. All four moved
  the measured values further from passing, not towards it.
- **Assignment (N3):** arms were fixed by trial index before each decision executed; no
  trial's arm is derivable from its outcome.
- **Input separation (N4):** every trial keeps `neural_visible` (observable slots, body,
  working state) in a separate key from `sim_truth` (entity type, edibility, movability,
  radius). `feas_analysis.py` never reads `sim_truth`, asserted by
  `test_analysis_module_never_references_simulator_truth`. Affordance truth is used only
  for *selection* in the diagnostic (an edible target is what the contrast requires), which
  is provenance for the design, not input to any metric.
- **Geometry predicts the outcome where it can:** of the 19 delivered-entity `eat`/`push`
  proposals (all inside reach, observed 0.28–0.90 m), **18 / 19** matched the geometric
  prediction (`success` iff observed distance ≤ `1.0 + radius`); the exception was
  `rejected_unknown_target` because the berry had been consumed by a sibling before the
  decision executed. That is a positive control for the placement path itself: when the
  contrast is available, the intervention does produce the predicted status.

## 5. What this pilot does and does not establish

**Established (measured):**

- the frozen policy's reach-requiring verbs never appear on a chosen target at observed
  distances ≥ 1.0 m, over 2,838 stored confirmatory decisions and 240 intervention trials
  (0 of 135 trials observed between 1.0 and 2.0 m);
- the placement intervention changes the verb rather than the outcome for the delivered
  entity: 19 usable delivered-entity cells inside reach, 0 beyond it;
- the frozen protocol's own eligibility admitted immovable, non-edible entities in 29 of its
  34 non-NOOP trials, so its failure is partly an identity-bound artefact rather than a
  geometric one — disclosed, not repaired;
- the frozen protocol's decision rule fails on all five conditions;
- the layered habitat's surface settling limits placement precision: 27 of 34 placements
  land within 0.01 m, the worst residual is 0.0139 m on ramps and cross-platform bearings,
  so "matched distance" is an approximation that must be reported.

**Not established, and not claimed:**

- that the creature is **not** outcome-sensitive. The pilot could not test it; §3 says the
  *design* fails, not the organism. Behavioural persistence (PR #21 M1), outcome
  sensitivity (untested) and an internal goal representation (untested) remain three
  different claims, and this pilot moves only the middle one from "undetermined by the
  scenario" to "undetermined by the scenario *and* by every constructible intervention with
  the current mechanics".
- anything from the frozen run about edible targets: its eligibility rule admitted the nest
  and rocks, so 29 of its 34 non-NOOP trials test only identity-bound failures.
- that a human player could not create failures: a player can, of course, move a berry away
  while the creature is approaching. What they cannot do is keep the *verb* fixed across the
  outcome flip, which is what a matched contrast needs.

## 6. Decision

**No confirmatory protocol is proposed.** The pre-registered rule failed, the mechanism of
the failure is measured, and every route that would close the gap requires a game-rule,
spawn-path or controller change that this brief excludes.

What a future study would need — stated for completeness, **not** authorized, not
implemented, and not a recommendation to change the game:

1. an entity whose radius can be set below 0.4 m (reach < 1.0 m, inside the policy's action
   region), or
2. a target whose affordance can be toggled while its observable cues stay identical, or
3. a player command that removes an entity at a chosen moment *while leaving the observable
   scene otherwise identical*, or
4. a controller that proposes reach-requiring verbs out of reach (a controller change, which
   would make the original question unanswerable by construction).

Any of (1)–(3) is a product change to the terrarium, not a measurement; (4) is a change to
the thing under study. All four are outside the brief, and the honest result is the negative
one above.

## 7. Revision log (r2, post-review) and what moved

Four defects were reported by an independent review of this branch while PR #22 was stacked
on it. All four are fixed, unit-tested in `tests/terrarium/test_cetana_harness_integrity.py`,
and every artefact was regenerated from one homogeneous run.

| # | defect | fix | numeric effect |
| --- | --- | --- | --- |
| 1 | the reproduction gate stopped one row short, so each actor's final position/status row was never compared | all stored rows are compared for `x`, `y`, `status`; only the shifted `energy` comparison stays conditional | 597 → **600** rows compared; gate still **PASSED**; a negative control that corrupts the final row's `x` or `status` now fails it |
| 2 | classification used a distance that was not the one the controller saw | classification reads `observed_decision.entity_distance_m` (metres, from the observation), falling back to `slot × 15`; no observation slot ⇒ trial excluded | §3.2 rows rebanded by observed distance; the cell totals stay **19 in reach / 0 beyond**, but the sweep's observed means are 0.45–1.50 m rather than the requested 0.60–1.70 m |
| 3 | `_place_to_distance` reported the best attempt's coordinates while leaving the entity elsewhere | the best attempt is re-delivered if the world holds a different position, the actual final position/distance/error is recorded, with runtime assertions | frozen run: 27 / 34 within tolerance (**79.4 %**, was 86.7 %); 82 trials (was 78) because the re-delivery changes the subsequent trajectory |
| 4 | the NOOP control compared an intervened session against a fresh one and claimed equivalence | matched-by-actor-and-index comparison labelled exploratory, unmatched trials declared inconclusive, `equivalence_claim: null` | TVD **0.292** over 48 matched pairs (was 0.304 over an unmatched comparison); the equivalence claim is withdrawn |

**The verdict was rechecked, not assumed.** It is unchanged:

`design cannot support a confirmatory study: 1_delivery, 2_verb_availability,
3_matching, 4_outcome_contrast, 5_confound_bound`

Condition-by-condition movement against r1 (final r5 values): delivery 26/30 → **27/34**;
reach-requiring proposals on the delivered entity in the FAIL arm 2 → **0**; eligible pairs
6 → **5**, matched pairs 0 → **0**; FAIL rejections/SHAM successes 1/11 → **0/0**; strata with
both outcomes 0 → **0**; maximum delivered-slot distance delta (r1 measured a different
quantity entirely) → **0.0028**, maximum body delta 0.895 → **0.895**. No condition moved
towards a pass at any point in the review cycle.

### Second review round (10 findings, all accepted and fixed)

A fresh independent review of the same branch produced ten more findings. Each is real and
fixed; the verdict is again unchanged, and the corrections again move the numbers away from
passing rather than towards it.

| # | defect | fix | numeric effect |
| --- | --- | --- | --- |
| 5 | the reproduction gate could pass on an incomplete run (matching prefix, missing actor, short stream) | actor sets and per-actor row counts must match before values are compared; `complete`, `missing_actors`, `short_streams` are now part of the result | gate PASSED with `complete: true`; a shortened stream now fails it (test) |
| 6 | the causal-probe memory replay used the bank's insertion order, not the audited retrieval-rank order | replay is built in `audited_ids` order and asserted | memory-ablation KL and selection-change counts regenerated (§6 of `CETANA-20261026.md`) |
| 7 | condition 2 counted reach-requiring proposals on *any* entity | restricted to the delivered entity; other-entity proposals reported separately | 3 → **0** reach-requiring proposals in the FAIL arm |
| 8 | condition 3 chose eligible pairs by their *post*-placement proposal, dropping the pairs that switched away | eligibility from the pre-intervention trigger; a pair matches only if both arms keep the trigger proposal; switched-away pairs stay in the denominator | 5 eligible pairs, **0** matched |
| 9 | condition 4 counted unrelated successes and pooled strata without retaining arm identity | FAIL `rejected_out_of_range` and SHAM `success` on preserved proposals only, strata carry seed/actor/trial identity | 2 failures / 11 successes → **0 / 0**, 0 strata |
| 10 | condition 5 tolerated slot/colour mismatches in up to a quarter of pairs and compared only shared ids | zero tolerated differences outside the delivered slot's distance channel; ordered slot identity and every other slot's geometry must be equal; body deltas reported separately | 1/5 mismatched pairs → **5/5** pairs with a forbidden difference; delivered distance delta max 0.0028 |
| 11 | the NOOP comparison paired on the NOOP ordinal, not the actor's decision index | pairing on `(seed, actor, observed tick)` | 48 "matched" pairs → **0**; the comparison is now inconclusive |
| 12 | the NOOP natural reference was pooled across seeds by actor id, though ids restart at `mochi-1` per seed | per-seed keying (`seed|actor`), rebuilt on re-analysis for older payloads | seeds 74–76 no longer compared against seed 77 |
| 13 | the cue-swap "raw argmax changed" count compared maximum probabilities, so a confidence change counted as an identity change | record `top_target(swapped) != top_target(baseline)` in the frame and aggregate that boolean | cue-swap raw-argmax count regenerated |
| 14 | the stored-stream re-analysis matched only the bare `green_herb` id, omitting replenished `green_herb_<n>` food | both food families' prefixes | 3,268 → **3,294** food decisions; 2,829 → **2,838** at ≥ 1.0 m; band rates 0.662 → 0.642, 0.672 → 0.670, 0.537 unchanged |

What the recheck *did* change is the explanation: the frozen run's arms delivered the nest
or a rock in **29 of 34** trials, so its failures are largely identity-bound; and the
selector's mask boundary at 1.0 m — not the validator's outcome boundary at 1.4 m — is where
the verb disappears (0 of 100 trials observed between 1.0 and 1.4 m proposed `eat`/`push` on
the delivered entity). Both strengthen the same conclusion with better evidence.
