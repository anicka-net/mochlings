# Controlled-failure feasibility pilot — report

**Date:** 2026-10-27 · **Status:** exploratory feasibility pilot, **not** a confirmatory
experiment · **PR:** #21 (research-only, not merged)
**Pre-registration:** [`docs/CETANA-FEASIBILITY-PILOT-PROTOCOL-20261027.md`](CETANA-FEASIBILITY-PILOT-PROTOCOL-20261027.md)
**Artefacts:** `artifacts/cetana-feasibility-20261027/` · **Subject:** frozen
`mvp-0.11` checkpoint, CPU-only, no training, no game-rule change.

## 0. Question and answer

> Can the existing `move_object` caretaker command create a valid experiment in which the
> same Mochling, the same target identity and the same verb sometimes succeed and
> sometimes fail physically — with position, distance, visual input and body state
> matched or bounded?

**No.** The pre-registered decision rule fails on **all five** conditions (§2), and the
reason is structural rather than a matter of sample size (§3):

- the frozen policy proposes a reach-requiring verb (`eat`, `push`) only while the target
  is closer than **0.98 m**, and never at all beyond **1.0 m** — verified over **2,829**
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
   itself had just chosen, alternating arms, plus a NOOP arm. 78 trials total
   (30 non-NOOP + 48 NOOP) over 8,000 decision boundaries.
2. **A post-hoc diagnostic**, written *after* the frozen verdict had formed and labelled as
   such: the same intervention with a **corrected trigger** and a **distance sweep**
   (`0.60, 0.90, 1.20, 1.38, 1.42, 1.70 m`). It exists only to explain the verdict, and none
   of its numbers enter the decision rule.
3. **A re-analysis of PR #21's stored confirmatory streams** (no new simulation): 3,268
   decisions on food targets across the ten confirmatory seeds, classified by target
   distance and proposed verb.

The diagnostic was necessary because the frozen protocol's own eligibility rule (§3 E3:
"the creature's previous decision proposed `(V, E)` with `V ∈ {eat, push}`") turned out to
admit **non-edible** targets — the nest and rocks, for which `eat` is
`rejected_not_edible` at every distance. That is a defect in *my* pre-registration, and it
is disclosed here rather than repaired in place: the protocol was frozen before any pilot
decision was examined, so it was run as written and its verdict stands. What the defect
means is that the frozen run cannot distinguish "the mechanics cannot do this" from "the
eligibility rule picked the wrong entities" — which is exactly why the diagnostic and the
stored-stream re-analysis were added, and why the report's conclusion rests on those too.

## 2. Frozen-protocol result

The pre-registered rule (protocol §7) requires **all five** conditions:

| # | condition | measured | pass |
| --- | --- | --- | --- |
| 1 | ≥ 99 % of placements land within 0.01 m of the request | 26 / 30 (86.7 %); FAIL-arm maximum error **0.0136 m** | ✗ |
| 2 | ≥ 5 reach-requiring proposals in the out-of-reach arm | **2** (and both were on peers, not on the delivered entity) | ✗ |
| 3 | ≥ 80 % of arm pairs propose the same `(verb, target)` | **0 / 6** | ✗ |
| 4 | ≥ 5 failures and ≥ 5 successes per outcome, ≥ 3 strata with both | 0 strata with both outcomes; FAIL arm 1 failure / 11 success | ✗ |
| 5 | matched-arm input delta confined to the distance channels | maximum distance delta **0.19 m**, maximum body delta **0.895**, 1 / 7 pairs with a slot mismatch | ✗ |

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
  placement. On the flat `surface_main` band the search hits the request exactly
  (SHAM-arm maximum error 0.0086 m, mostly ≤ 1e−6); on ramps and cross-platform bearings it
  cannot.

## 3. Why it failed — the action region ends before the outcome boundary

### 3.1 The stored confirmatory streams (no new simulation)

Across 3,268 decisions on food targets in PR #21's ten confirmatory seeds:

| target distance (m) | decisions | reach-requiring (`eat`/`push`) | rate |
| --- | --- | --- | --- |
| 0.0–0.4 | 139 | 92 | **0.662** |
| 0.4–0.8 | 192 | 129 | **0.672** |
| 0.8–1.0 | 108 | 58 | **0.537** |
| 1.0–1.2 | 120 | 0 | **0.000** |
| 1.2–1.4 | 60 | 0 | **0.000** |
| 1.4–3.0 | 943 | 0 | **0.000** |
| 3.0–9.0 | 1,706 | 0 | **0.000** |

Maximum `eat` distance ever observed: **0.98 m**. Maximum `push`: **0.76 m**. Reach is
**1.4 m**. Between 1.0 and 1.4 m — which is *inside* reach, i.e. where a placement could
still succeed — the policy already proposes no reach-requiring verb at all; beyond reach
it proposes none either. So the boundary the intervention must cross lies outside the
policy's action region by **0.42 m**.

The natural data is confounded by the creature's own movement (it eats when it has already
walked close), so this table describes *where the policy acts*, not what it would do if
teleported. That is why the intervention was also run.

### 3.2 The post-hoc intervention diagnostic

Teleporting a committed-to edible target to the sweep distances and recording the next
decision (240 trials, 4 seeds):

| placement (m) | trials | proposals about the **delivered** entity | | proposals about **other** entities | | delivered-entity outcomes |
| --- | --- | --- | --- | --- | --- | --- |
| | | `eat`/`push` | other verb | `eat`/`push` | other verb | |
| 0.60 | 40 | **10** | 8 | 6 | 16 | 9 `success`, 1 `rejected_unknown_target` |
| 0.90 | 40 | **9** | 10 | 7 | 14 | 9 `success` |
| 1.20 | 40 | **0** | 16 | 7 | 17 | — (all `approach`/`look`) |
| 1.38 | 40 | **0** | 20 | 12 | 8 | — (all `approach`/`look`) |
| 1.42 | 40 | **0** | 14 | 14 | 12 | — (all `approach`/`look`) |
| 1.70 | 40 | **0** | 18 | 12 | 10 | — (all `approach`/`look`) |

The cell split (`support-analysis.json` → `delivered_entity_cells`) is the decisive
measurement: **19** trials kept a reach-requiring verb on the delivered entity *inside*
reach, and **0** trials kept one *beyond* reach. The apparent "reach-requiring proposals at
1.42" are proposals about *other* entities — mostly peers — whose `eat` outcome is
`rejected_not_edible` at every distance. Those are identity-bound failures wearing a
geometric costume, and they are why a naive failure count looks high at *every* distance
including 0.60 m (6 of 40 trials rejected there, none of them about the moved entity):
counting them as outcome contrast would be exactly the confound the pilot was built to
detect.

The one non-success on a delivered entity is `rejected_unknown_target` — the berry had been
consumed by a sibling before the decision executed — which is the same confound in another
form and is why the deletion route is excluded in §3.3.

So the placement does not flip an outcome; it changes a verb. Where the creature still
proposes `eat`, the target is in reach and `eat` succeeds; where the target is out of
reach, the creature proposes `approach`, which succeeds too. There is no cell in which the
same `(verb, target)` fails and succeeds.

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
  error and attempt count; failures reported rather than smoothed (86.7 % within tolerance
  in the frozen run).
- **NOOP (N2):** 48 trials with the same pause/step cadence and no world edit. Total
  variation distance to the natural stream (720 decisions) is **0.304**, and the direction
  matters: the NOOP arm *under*-represents reach-requiring verbs (4.2 % `eat` vs 10.6 %
  natural), so the harness does not manufacture the behaviour the design needs.
- **Assignment (N3):** arms were fixed by trial index before each decision executed; no
  trial's arm is derivable from its outcome.
- **Input separation (N4):** every trial keeps `neural_visible` (observable slots, body,
  working state) in a separate key from `sim_truth` (entity type, edibility, movability,
  radius). `feas_analysis.py` never reads `sim_truth`, asserted by
  `test_analysis_module_never_references_simulator_truth`. Affordance truth is used only
  for *selection* in the diagnostic (an edible target is what the contrast requires), which
  is provenance for the design, not input to any metric.
- **Geometry predicts the outcome where it can:** on the 18 delivered-entity `eat`
  proposals that occurred (all inside reach), 17 / 18 matched the geometric prediction
  (`success` iff realised distance ≤ 1.4); the exception was `rejected_unknown_target`
  because the berry had been consumed by the time the decision executed. That is a positive
  control for the placement path itself: when the contrast is available, the intervention
  does produce the predicted status.

## 5. What this pilot does and does not establish

**Established (measured):**

- the frozen policy's reach-requiring verbs never appear at target distances ≥ 1.0 m, over
  2,829 stored confirmatory decisions and 240 intervention trials;
- the placement intervention changes the verb rather than the outcome for the delivered
  entity: 19 usable delivered-entity cells inside reach, 0 beyond it;
- the frozen protocol's decision rule fails on all five conditions;
- the layered habitat's surface settling limits placement precision to ~1 cm in general and
  worse across ramps, so "matched distance" is an approximation that must be reported.

**Not established, and not claimed:**

- that the creature is **not** outcome-sensitive. The pilot could not test it; §3 says the
  *design* fails, not the organism. Behavioural persistence (PR #21 M1), outcome
  sensitivity (untested) and an internal goal representation (untested) remain three
  different claims, and this pilot moves only the middle one from "undetermined by the
  scenario" to "undetermined by the scenario *and* by every constructible intervention with
  the current mechanics".
- anything from the frozen run about edible targets: its eligibility rule admitted the nest
  and rocks, so its 78 trials mostly test identity-bound failures.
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
