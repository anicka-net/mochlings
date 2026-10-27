# Controlled-failure feasibility pilot — artefacts (2026-10-27)

Everything here is regenerable from the frozen checkpoint and the scripts in `harness/`.
No organism was modified: the controller, checkpoint, perception encoder, action selector
and action vocabulary are the ones on `main`, and no `mochi/` or `terrarium/` file changed
(see the report's §4 negative controls).

## Files

| path | what it is |
| --- | --- |
| `feasibility-report.json` | the **frozen-protocol** result: delivery, verb availability, matching, outcome support, input deltas, NOOP control, and the five-condition decision rule |
| `trials/seed-{74,75,76,77}.json` | raw frozen-protocol trials with arm, delivery provenance, pre-decision state, observed decision, next decision, `neural_visible` and `sim_truth` kept apart |
| `diagnostic-report.json` | **post-hoc diagnostic** (distance sweep). Explicitly not part of the decision rule; written after the frozen verdict formed |
| `diagnostic/seed-{74,75,76,77}.json` | raw diagnostic trials |
| `support-analysis.json` | the re-analysis of PR #21's stored confirmatory streams by target distance |
| `post_hoc_diagnostics` (inside both reports) | where the delivered entity actually was at the observed decision, and what kind of entity it was — **not** part of the frozen rule |
| `harness/feas_analysis.py` | pure analysis functions: delivery, availability, matching, support, input deltas, NOOP comparison, decision rule, sweep summary, delivered-entity cells. Unit-tested in `tests/terrarium/test_cetana_feasibility.py` |
| `harness/feasibility.py` | the frozen-protocol runner (`--reanalyze` re-derives the report from saved trials without re-simulating) |
| `harness/diagnostic.py` | the post-hoc sweep runner |
| `harness/support_analysis.py` | reads saved artefacts + PR #21 streams, writes `support-analysis.json` |

## What the numbers say

- **Frozen protocol:** all five conditions fail; verdict `design cannot support a
  confirmatory study`. 82 trials (34 non-NOOP, 48 NOOP) over 8,000 boundaries across the
  four exploratory seeds. 29 of the 34 non-NOOP trials delivered an immovable, non-edible
  entity (nest/rock), so most of the frozen run tests identity-bound failures.
- **The decisive cell:** 19 trials kept a reach-requiring verb on the entity the harness
  moved *inside* reach; **0** kept one *beyond* reach. Placement changes the verb, not the
  outcome. Banded by the distance the controller actually observed, the verb vanishes at
  1.0 m: 0 of 135 trials observed between 1.0 and 2.0 m proposed `eat`/`push` on the
  delivered entity.
- **The gap:** the policy proposes `eat`/`push` only below ~0.98 m; the physical outcome
  boundary is 1.4 m (smallest spawnable radius 0.4). Verified on 2,829 stored confirmatory
  decisions at distances ≥ 1.0 m, where the reach-requiring rate is exactly **0**.

## Reproduction

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=.

# 1. frozen protocol (four exploratory seeds, disjoint from PR #21's sets)
.venv/bin/python artifacts/cetana-feasibility-20261027/harness/feasibility.py 74 75 76 77

# 2. post-hoc diagnostic (clearly labelled as such in the report)
.venv/bin/python artifacts/cetana-feasibility-20261027/harness/diagnostic.py 74 75 76 77

# 3. support analysis (no simulation: reads the artefacts above + PR #21's streams)
.venv/bin/python artifacts/cetana-feasibility-20261027/harness/support_analysis.py
```

Determinism: sessions are seeded per seed, the harness consumes no global RNG and sends
only player commands. `--reanalyze` reproduces `feasibility-report.json` from the saved
trials; trial files are written once per seed and never edited.

## Notes and traps

- **The frozen protocol's eligibility rule was too permissive** (§3 E3 of the protocol): it
  admitted non-edible targets (nest, rocks), for which `eat` is `rejected_not_edible` at
  every distance. That is a defect in the pre-registration, recorded rather than repaired:
  the protocol was frozen before outcomes were examined, so it was run as written. The
  diagnostic's corrected trigger (edible targets only) and the stored-stream re-analysis
  carry the report's conclusion.
- **The layered habitat settles positions**: `move_object` projects the requested position
  onto a platform surface, so a requested distance is not an achieved one. The harness
  searches up to 14 attempts and reports the residual; placements that cannot land within
  0.01 m are delivery failures, not silent successes.
- **Arms land on different ticks**, so body state drifts between the two members of a
  "pair" (maximum delta 0.895 between paired trials). Any future design must either match on
  body state at analysis time or treat the body as a covariate; one placement per decision
  boundary is all this mechanic allows.
- **Peers are entities too.** `eat` on a peer fails identically at every distance
  (`rejected_not_edible`), and the creature proposes it often. Those decisions look like
  failures but carry no geometric contrast; `delivered_entity_cells` exists to keep them out
  of the outcome-support count.
- **Two distances, and only one is a classification.** `delivery.realised_distance` is
  measured at the placement command; `classification_distance` is the distance the
  controller saw in the observed decision's own observation
  (`observed_decision.entity_distance_m`). They differ by roughly one decision of walking
  (~0.3 m), so mixing them shifts a whole sweep across the reach boundary.
- **`neural_visible` slots are encoder input, not metres.** `_slots()` divides by the
  encoder's `MAX_DISTANCE_NORMALISER = 15.0`, so a 1.38 m trial is recorded as `0.092`.
  Reading that as metres put every trial "inside reach" in the first version of the
  classification fix. `feas_analysis.classification_distance()` now scales it back
  (`slot × 15`), and across 240 diagnostic trials that reconstruction agrees with the
  metre value read from the observation to 7e-6.
- **The recorded distance can be measured after the decision moved the entity.** A
  successful `push` displaces the target, so a distance computed from the entity's
  post-step position (seed 74 trial 55 → 2.1 m) contradicts the observation (0.9 m). The
  classification now never reads a post-decision position.
- **The frozen run mostly delivered the nest.** 29 of 34 non-NOOP trials placed an
  immovable, non-edible obstacle (§3 E3 was implemented permissively, disclosed in the
  report §1). Those trials cannot construct an edible reach contrast; the diagnostic
  (edible targets only) carries that part.
- **No substitute metric was invented.** When the design could not produce a contrast, the
  result reported is the failure, not a proxy.

## Revision r5 (second review round, 10 findings)

Every finding was real. The five that mattered most for reading the artefacts:

- **Conditions 2–5 were not computed as registered.** Condition 2 counted a reach-requiring
  proposal on *any* entity (3, all peer-directed, now reported separately);
  condition 3 selected eligible pairs by their *post*-placement proposal, which silently
  dropped exactly the pairs that switched away; condition 4 counted unrelated successes and
  pooled strata without arm identity; condition 5 tolerated differences in up to a quarter
  of pairs. Corrected, the FAIL arm has **0** reach-requiring proposals on the delivered
  entity, **0/5** matched pairs, **0/0** arm-specific outcomes, and **5/5** pairs with a
  forbidden input difference. Condition 3's circularity was the load-bearing one: it made
  the condition pass whenever the creature switched away.
- **NOOP pairing was not time-matched.** Pairing used the NOOP trial's ordinal instead of
  the actor's decision index, and pooled the natural reference across seeds by actor id
  although ids restart at `mochi-1` per seed. Pairing is now
  `(seed, actor, observed tick)`. Result: **0 of 48** NOOP decisions have a counterpart
  (the fresh reference covers ~132 ticks, the intervened session ~2,000), so
  `total_variation_distance` is `null` and the control is inconclusive rather than an
  equivalence claim.
- **`green_herb_<n>` was not counted as food.** `_spawn_replenished_entity()` creates
  `green_herb_<n>` alongside `red_berry_<n>`; matching only the bare `green_herb` id
  dropped 26 decisions (seeds 53, 54, 57, 59). Totals: 3,268 → **3,294** food decisions,
  2,829 → **2,838** at ≥ 1.0 m; band rates 0.662 → 0.642, 0.672 → 0.670.

Verdict unchanged: all five conditions fail. No correction moved any condition towards a
pass, at any point in the review cycle.
