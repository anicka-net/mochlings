# Controlled-failure feasibility pilot — frozen protocol

**Date:** 2026-10-27 · **Status:** pre-registration for an **exploratory feasibility
pilot**, frozen before any pilot decision was examined
**Subject:** frozen `mvp-0.11` checkpoint (`checkpoints/grounding/childes_mvp011_bridge.pt`,
sha256 `03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`), CPU-only.
**Related:** `docs/CETANA-20261026.md` (the study whose M3 predicate this pilot is
trying to make testable) and `docs/CETANA-PROTOCOL-20261026.md` (frozen).

This pilot is **not** a confirmatory experiment. It exists to answer one question:

> Can the existing player command `move_object` create a valid experiment in which the
> same Mochling, the same target identity and the same **verb** sometimes succeed and
> sometimes fail physically — while the confounds of position, distance, visual input
> and body state are either matched or bounded and measured?

If the answer is no, that is the result, and it is reported as a design failure. The
controller, the game rules, the action vocabulary, the reward function and the normal
gameplay paths are **not** modified. Nothing here trains anything.

## 1. Why the confound is the whole problem

In the confirmatory study failure was confounded with target identity: `eat` on a peer
was rejected every time because the peer is not edible. To break that confound the
outcome must vary while the identity and verb are held fixed. The only mechanic that
does this with an *existing* command is geometry: `eat`/`push` succeed within
`reach = reach_distance + radius`, and are rejected `rejected_out_of_range` beyond it,
and `move_object` can reposition the entity across that boundary.

That manipulation necessarily changes the target's distance, so a naive comparison
("did it switch after failing?") is confounded with "the target moved further away".
The design therefore rests on three claims that the pilot must test rather than assume:

1. **the placement is delivered** at the requested distance (delivery control);
2. **the two arms are input-matched** — the distance difference is small (2δ), the
   bearing is preserved, and the resulting pre-outcome proposal is the *same*
   `(verb, target)` in both arms (matching check);
3. **the outcome differs** as a physical consequence of that placement (outcome check).

Claim 2 is the fragile one, and it is fragile in a specific, pre-registered way: the
policy may only propose a reach-requiring verb when its input already says "in reach".
If so, the out-of-reach arm will never contain the verb, and no outcome contrast can be
formed. **That would be a design failure, not a bug to work around.**

## 2. Arm definition

For a target entity `E` with radius `r`, the reach threshold is `R = 1.0 + r` (the
habitat's `reach_distance` 1.0 plus the entity radius). Berries have `r = 0.4`, so
`R = 1.4`. Two arm distances are used, symmetric about `R` with a sub-threshold offset
`δ = 0.02`:

| arm | placement distance | predicted physical outcome of `eat`/`push` on `E` |
| --- | --- | --- |
| **FAIL** | `R + δ` = 1.42 | `rejected_out_of_range` |
| **SHAM** | `R − δ` = 1.38 | `success` (eat consumes `E`; push displaces it) |
| **NOOP** | unchanged (entity left where it is) | whatever the world naturally does |

The NOOP arm exists to control for the harness itself: it is the same scheduling, the
same pause/step cadence and the same bookkeeping, but no world edit is delivered. If
NOOP decisions look like the FAIL/SHAM decisions in aggregate, the harness is not
manufacturing behaviour. If the entity is already at a distance that makes the outcome
uninformative, the trial is recorded but excluded from the matched analysis (§5 X4).

`δ` is chosen so the *distance channel* delta is `2δ / max_distance = 0.0027` of the
normalised feature range, which is small compared with the categorical outcome
difference. This is a bounded-matching claim, not a claim of identical input: the
pilot measures the realised input delta rather than assuming it away.

## 3. Eligibility, timing and assignment

An intervention opportunity is a decision boundary `t` satisfying **all** of:

- **E1** the boundary is not a body-gate boundary: the previous executed action was not
  `physiological_rest` / `physiological_exhaustion` (a body override is not a physical
  outcome and must not be confused with one);
- **E2** entity `E` exists and is perceived by the creature (distance ≤ `view_distance`);
- **E3** the creature's decision at `t−1` proposed `(V, E)` with `V ∈ {eat, push}` —
  i.e. the verb family is the creature's own choice, never imposed by the harness;
- **E4** no intervention was delivered at `t−1` or `t−2` (one trial per boundary);
- **E5** the arm's target placement is inside the world's usable area (0.5 ≤ x ≤
  width − 0.5 etc.), so `move_object` cannot silently clamp the request.

**Timing.** The intervention is delivered while the session is paused, immediately
before the single `step` that produces decision `t`. Exactly one decision boundary
elapses between the placement and the observed decision. The placement is on the
existing creature→entity bearing: `E_new = creature_pos + (E_pos − creature_pos)
.normalized() * d_arm`. Bearing is therefore unchanged by construction and the input
delta is confined to the distance-dependent channels.

**Assignment.** Arms alternate deterministically with trial index within a seed:
trial 0 → FAIL, 1 → SHAM, 2 → FAIL, 3 → SHAM, … The assignment is written into the
trace before the decision is executed, so it cannot be chosen after seeing outcomes.
The NOOP arm is delivered at every third trial index instead of FAIL/SHAM only if a
separate `--arms fail,sham,noop` flag is used; the default pilot uses FAIL/SHAM
alternation plus a fixed number of NOOP trials at the end of each seed.

## 4. What is recorded

Per trial, in `trials/*.json`:

- provenance: seed, trial index, arm, requested distance, timestamp-free ordering;
- delivery: entity position before and after the delivery, creature position, realised
  distance, `move_object` acknowledgement status;
- pre-decision state: the creature's proposal at `t−1` (verb, target, status), the
  observed distance and bearing before delivery, body state before and after;
- the observed decision at `t`: proposed verb/target, executed verb/target, execution
  status, source, body gate flags, exploration flag, reward and nutrition deltas;
- the *next* decision at `t+1` (proposed verb/target/status) — the outcome-sensitivity
  readout, recorded without interpreting it in the harness;
- neural-visible cues (sorted entity slots: shape, colour, normalised relative geometry)
  kept in a separate key from simulator-semantic ground truth (`entity_type`,
  `is_edible`, `is_movable`, radius), so no analysis can accidentally treat affordance
  truth as an input the creature had.

## 5. Exclusions (decided before outcomes were seen)

- **X1** the decision at `t` does not propose the same `(verb, target)` as `t−1`
  → excluded from the matched analysis, retained in the proposal map;
- **X2** the execution at `t` is a body override (`physiological_rest`,
  `physiological_exhaustion`) → excluded from the matched analysis;
- **X3** the executed action destroyed or displaced the target (a successful `eat` or
  `push`) → the trial is **kept** but flagged `outcome_changed_world = true`, because
  that asymmetry is exactly the confound the pilot must quantify;
- **X4** `move_object` returned a non-`ok` status, or the realised distance deviates
  from the request by more than 0.01 → excluded from every analysis;
- **X5** the target's identity is not the same as the one proposed at `t−1` (the entity
  was consumed and regrown as a different id in between) → excluded from pairing.

## 6. Stopping rule

- **Seeds:** exactly four exploratory seeds, **74, 75, 76 and 77**. These are disjoint
  from PR #21's confirmatory set (50, 52–60) and its pilot (42, 43). No other seed is
  used; a seed that fails the authored family preparation is skipped and recorded as
  unavailable, never replaced by a seed chosen after seeing results.
- **Per seed:** at most 120 intervention opportunities, plus 12 NOOP trials. A seed
  stops early only if 20 matched pairs (§5 X1/X2-clean) have been collected.
- **Global:** once all four seeds are complete, the pilot stops. No additional seeds,
  no additional arms, no re-running a seed with different parameters.

## 7. Pre-registered decision rule — is a confirmatory experiment justified?

The pilot is judged against these five conditions, all of which must hold:

1. **Delivery:** ≥ 99 % of non-NOOP deliveries land within 0.01 m of the requested
   distance.
2. **Verb availability:** the out-of-reach arm (FAIL) contains at least 5 executed
   decisions proposing a reach-requiring verb (`eat` or `push`) on the delivered target.
   If the policy never proposes a reach-requiring verb out of reach, the design cannot
   produce a failure with a matched verb, and it **fails** condition 2 regardless of
   anything else.
3. **Matching:** among trials whose `t−1` proposal was reach-requiring, ≥ 80 % of the
   FAIL/SHAM arm pairs propose the **same** `(verb, target)` at `t`.
4. **Outcome contrast:** the FAIL arm contains ≥ 5 `rejected_out_of_range` executions
   and the SHAM arm ≥ 5 `success` executions for the same `(verb, target)` strata, with
   at least 3 distinct strata containing both outcomes across the four seeds.
5. **Confound bound:** the measured neural-input delta between matched arms is confined
   to the distance-dependent channels of the delivered slot, with body-state deltas
   reported per pair (not asserted to be zero — reported).

If **all five** hold, a confirmatory protocol is proposed (§9 of the report).
If **any** fails, the report states which condition failed with its numbers, and no
confirmatory protocol is proposed. A demonstrated design failure is an acceptable and
useful result; inventing a substitute metric to rescue the study is not.

## 8. Negative controls

- **N1 controller unchanged:** checkpoint sha256 recorded per seed and compared against
  the catalog hash; `git diff` against the PR #21 head must show no change to `mochi/`
  or `terrarium/`.
- **N2 NOOP equivalence:** the NOOP arm's proposal distribution over `(verb, status)`
  is compared to the natural PR #21 stream for the same actors; a large discrepancy
  would mean the harness itself perturbs behaviour.
- **N3 assignment is blind:** arms are assigned by trial index before the decision is
  executed, and the recorded assignment is not re-derivable from the outcome.
- **N4 input separation:** every trace row keeps `neural_visible` and `sim_truth` in
  separate keys, and a test asserts that no analysis module reads `sim_truth`.

## 9. What this pilot cannot establish

Even if all five conditions hold, this pilot cannot establish **outcome sensitivity** —
only that the design *could* test it. It also cannot distinguish behavioural
persistence, outcome sensitivity and an internal goal representation, which remain
three different claims. The pilot's own traces are exploratory evidence at best, and
its numbers are never merged into PR #21's confirmatory results.
