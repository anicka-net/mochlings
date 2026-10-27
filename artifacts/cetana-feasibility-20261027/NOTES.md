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
| `support-analysis.json` | the `delivered_entity_cells` split for both trial sets, plus the re-analysis of PR #21's stored confirmatory streams by target distance |
| `harness/feas_analysis.py` | pure analysis functions: delivery, availability, matching, support, input deltas, NOOP comparison, decision rule, sweep summary, delivered-entity cells. Unit-tested in `tests/terrarium/test_cetana_feasibility.py` |
| `harness/feasibility.py` | the frozen-protocol runner (`--reanalyze` re-derives the report from saved trials without re-simulating) |
| `harness/diagnostic.py` | the post-hoc sweep runner |
| `harness/support_analysis.py` | reads saved artefacts + PR #21 streams, writes `support-analysis.json` |

## What the numbers say

- **Frozen protocol:** all five conditions fail; verdict `design cannot support a
  confirmatory study`. 78 trials (30 non-NOOP, 48 NOOP) over 8,000 boundaries across the
  four exploratory seeds.
- **The decisive cell:** 19 trials kept a reach-requiring verb on the entity the harness
  moved *inside* reach; **0** kept one *beyond* reach. Placement changes the verb, not the
  outcome.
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
- **No substitute metric was invented.** When the design could not produce a contrast, the
  result reported is the failure, not a proxy.
