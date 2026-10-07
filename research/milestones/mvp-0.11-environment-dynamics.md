# Project Mochi — MVP-0.11 Milestone Report
## Environment Dynamics: Event Novelty, Need-Modulated Reward, Seeded Worlds

**Date:** October 7, 2026  
**Status:** Complete & Verified on CPU  
**Ancestral Model:** `qyxu1994/instanton-childes-heavy` (~27M parameters, frozen bit-identical; ancestor hash `a46ef8a6c119f733`)  
**Trained Bridge Checkpoint:** `checkpoints/grounding/childes_mvp011_bridge.pt`  
**Base Checkpoint:** `childes_mvp010_bridge.pt` (sha256 `768e4767…`, verified before training)  
**World Dynamics Profile:** `mvp-0.11`  
**HF Publication:** Published at commit `df4a18ac71a883885fd43cb77e7b423c2cd2f164` (`anicka/mochlings`)

---

## 1. Executive Summary & Milestone Objectives

Until MVP-0.11, the `ToyWorld` grounding environment used flat consumption
reward, LOOK-action-based novelty, and a single fixed default entity layout.
All closed-loop "seed" variations therefore reused one identical world. MVP-0.11
introduces a versioned environment-dynamics profile with three changes:

1. **Event-Based Novelty:** an entity counts as a novel stimulus exactly once,
   on the first tick it is perceived (`seen_entity_ids`), mirroring the
   `TerrariumHabitat` design from MVP-0.10. Curiosity is driven by perceptual
   *events*, not by the absence of a LOOK action.
2. **Need-Modulated EAT Reward:** consumption value now scales with the
   pre-action hunger level:
   `reward = (1.0 + 2.0 · nutrition) · (0.25 + 0.75 · hunger)`.
   A fully hungry creature receives the legacy reward; a fully satiated one
   receives 25% of it. LOOK (+0.05) and PUSH (+0.15) rewards are unchanged.
3. **Seeded Entity Layouts:** each world seed spawns a distinct, reproducible
   layout (2–4 foods, 1–3 toys, 1–2 obstacles) with cue combinations inside
   the curriculum's affordance-cue mapping (foods: red/green circles or
   triangles, nutrition 0.25–0.6; toys: blue/yellow stars or squares;
   obstacles: yellow squares; no entity within 1.5 m of the creature or
   1.0 m of another entity).

**Backward compatibility is structural:** the profile is an explicit
constructor argument (`ToyWorld(dynamics=…)`), the default `legacy` profile
preserves the pre-0.11 stepping behavior exactly, and every historical result
and replay tooling path uses the default. (The `to_dict()` ground-truth
serialization now includes `dynamics_profile` and `seen_entity_ids` keys for
legacy worlds too; these are additive logging fields, not behavior.) The full
suite passes with the legacy profile untouched (271 passed, 4 xfailed at
commit time).

## 2. Training Setup

The canonical childes controller **continues from the MVP-0.10 bridge** (not
from scratch), so the 6-verb vocabulary, caretaker responses, and language
grounding are preserved and must survive retraining under the new dynamics.
Fresh `instanton-baseline` and `SimpleMLP` controllers are trained as
controlled comparisons.

| Component | Value |
|---|---|
| Training samples | 2,119 |
| — benchmark train split (seed 42) | 600 |
| — boundary states (seed 1042) | 300 |
| — on-policy rollouts, MVP-0.10 bridge, mvp-0.11 worlds (3 × 35 steps) | 71 |
| — exploration rollouts, fresh MLP, mvp-0.11 worlds (3 × 35 steps) | 102 |
| — MVP-0.10 curriculum rehearsal (social + caretaker + anchors) | 1,046 |
| Epochs / batch / lr | 5 / 16 / 1e-3 |
| Shuffle seed | 42 (all three models; seeded constructions) |
| Backbone | frozen, verified bit-identical after training |

Rehearsal of the MVP-0.10 curricula (same seeds and counts as
`train_mvp010_bridge`) is included specifically to protect PUSH and language
conditioning against catastrophic forgetting during adaptation.

## 3. Results

### 3.1 Offline Holdouts (dynamics-agnostic splits)

Action accuracy on the untouched benchmark suite (same generator seeds as
MVP-0.7b; no world stepping involved, so these splits do not measure the new
dynamics):

| Model | val | test | compositional | counterfactual |
|---|---|---|---|---|
| childes-011 (from 0.10 bridge) | 0.960 | 0.980 | 0.987 | 0.980 |
| baseline-011 (fresh) | 0.947 | 0.987 | 0.973 | 0.980 |
| simple_mlp-011 (fresh) | 0.913 | 0.920 | 0.900 | 0.967 |

Childes-011 pointer evaluation: overall target accuracy 0.993, multi-entity
0.96, distractor 0.96. Memory sensitivity: 0.975 with memory vs 0.257
memory-ablated — behaviour remains memory-dependent, not memorized.

### 3.2 Closed-Loop under mvp-0.11 Dynamics (10 seeds, distinct layouts per seed)

| Metric | childes-011 | baseline-011 | simple_mlp-011 | teacher |
|---|---|---|---|---|
| survival rate | 0.90 | 0.40 | 0.20 | 1.00 |
| homeostatic success rate | 0.90 | 0.50 | 0.80 | 1.00 |
| exploratory competence rate | 1.00 | 1.00 | 1.00 | 1.00 |
| avg nutrition gained | 0.577 | 0.269 | 0.478 | 0.468 |
| avg reward per episode | 2.082 | 0.891 | 0.972 | 3.108 |
| causal memory use rate | 1.00 | 1.00 | 0.90 | 0.00 |
| avg CPU decision latency | 52.5 ms | 40.0 ms | 0.82 ms | 0.05 ms |

Unlike every earlier closed-loop measurement, each episode here runs in a
**different seeded layout**. In this run, the continued Childes controller
survived 9/10 and homeostatically succeeded in 9/10 held-out seeded layouts,
compared with 4/10 survival (5/10 homeostatic) for the fresh
baseline-ancestor controller and 2/10 survival (8/10 homeostatic) for the
fresh MLP.

This is a **descriptive** result, not an isolated causal one: the Childes
bridge carries unmatched prior training — the MVP-0.10 supervised bridge
(PUSH, caretaker, referential language) on a different pretrained ancestor —
while the baseline and MLP are fresh. Backbone, pretraining history, and
accumulated bridge supervision are not held constant, and there is one run
per condition. The comparison therefore cannot attribute the advantage to
continued training per se; a same-ancestor continuation ablation would be
required for a causal claim about the training procedure. It is also a
single-seed-family comparison (10 layouts), not a distribution-level claim.

### 3.3 Cold-Start Acceptance Gate (mvp-0.11 dynamics)

All six learned-Mochling criteria pass **strictly**:

- Samples the unknown object (EAT on `yellow_square_rock`) → rejected.
- Rejection engram written (`eng_00000000`), retrieved later, and causally
  suppresses EAT on the novel-instance rock at phase 2:
  P(eat) real memory **0.0002** vs memory-ablated **0.9949** vs
  positive-counterfactual **1.0000**.
- Positive homeostatic outcome: berry consumed; EAT rewards under the new
  formula: 1.597 (hunger ≈ 0.80 at tick 6) and 1.576 (tick 12), vs flat 1.9
  under legacy — the need modulation is visible in the recorded trace.
- Perceptual generalization to novel instances (`*_2` entities, same cues,
  unseen IDs) holds.

Gate decision: **PASSED** (record: `research/results/mvp-0.11/learned_mochling_trace.json`).

### 3.4 Caretaker & Language Regression (MVP-0.10 thresholds)

| Metric | MVP-0.11 bridge | Threshold |
|---|---|---|
| Mean pointing target delta | +0.9502 | — |
| Pointing responsiveness | 100.0% | ≥ 75% |
| Touch soothe rate | 100.0% | — |
| Mean ΔP(target=red \| "red") | +0.8430 | > 0.05 |
| Mean ΔP(target=green \| "green") | +0.8430 | > 0.05 |
| Language causal rate | 100.0% | ≥ 70% |

**State contract (review findings 3 and re-review 1):** these are
checkpoint-only measurements taken with a cold, empty episodic memory bank
AND an empty rolling dialogue context; the evaluation restores the caller's
bank and context tokens afterwards, including a caller whose bank was
originally absent. The originally committed numbers (+0.5285 / 82.5%) were
measured with the four-engram acceptance-trace bank still attached, and the
re-review additionally showed retained caller dialogue shifting the pointing
delta to +0.4819 and the touch WAIT rate to 5%; both reproduce exactly
without the contract. The cold-contract values match the reviewer's
fresh-brain measurement, are order-independent (verified identical before
and after running the acceptance trace, and with a retained dialogue frame),
and the touch-soothe rate is now recorded alongside the thresholded metrics.
Rehearsal preserved the supervised MVP-0.10 capabilities; all regression
thresholds pass under the contract.
(File: `research/results/mvp-0.11/caretaker_language_metrics.json`, field
`evaluation_state`.)

## 4. Honest Claims and Known Conflounds

- **What is measured:** closed-loop and acceptance-trace behaviour under the
  new dynamics; layout transfer across 10 seeded worlds; preservation of
  0.10-era supervised skills. **What is not:** the offline holdouts are
  dynamics-agnostic by construction and say nothing about the new reward or
  novelty semantics.
- **Formula provenance:** the need-modulation constants (0.25/0.75) and layout
  ranges are design choices, not fitted to data. They are documented,
  deterministic, and testable, but no claim is made that they are optimal.
- **Cross-milestone closed-loop numbers are not like-for-like.** MVP-0.7b
  closed-loop ran the legacy profile with one identical layout for all seeds;
  mvp-0.11 runs 10 distinct layouts with modulated rewards. Reward/nutrition
  figures must not be compared across those milestones.
- **Single-run evidence:** one training run per model, fixed seeds. The
  results are deterministic given the seeds, but seed sensitivity is
  unmeasured.
- **Novelty asymmetry:** legacy novelty persisted until LOOK; event novelty is
  one-shot. Curiosity dynamics therefore differ qualitatively between
  profiles; closed-loop curiosity-dependent metrics are not comparable across
  profiles either.
- **Terrarium runtime untouched:** MVP-0.11 changes `ToyWorld` only.
  `TerrariumHabitat` already implements event novelty; its game feel is
  unchanged. After the authorized publication the terrarium now resolves
  `LATEST_CHECKPOINT_ID` to the published mvp-0.11 bridge.

## 5. Checkpoint Catalog & Publication

New catalog entry `mvp-0.11` (schema `1.1`, 6-action vocabulary):

- `childes_mvp011_bridge.pt`, sha256
  `03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`
- Comparison artifacts (not catalogued): `baseline_mvp011_bridge.pt`,
  `simple_mlp_mvp011.pt`
- `LATEST_CHECKPOINT_ID` is now `mvp-0.11`. The promotion happened together
  with the authorized publication, not before it: the atomic Hub commit was
  recorded first and the default was switched only afterwards. `mvp-0.10`
  remains catalogued as an immutable historical artifact.
- Published atomically to `anicka/mochlings` at commit
  `df4a18ac71a883885fd43cb77e7b423c2cd2f164` (checkpoint + manifest + model
  card). The downloaded artifact was independently re-verified: its SHA-256
  matches both the catalogue entry and the uploaded manifest
  (`03b754aa…`).

## 6. Reproducibility

```bash
# full pipeline (datasets, training, all evaluations)
HF_HUB_OFFLINE=1 .venv/bin/python -m mochi.experiments.mvp011_pipeline

# recompute evaluations from existing checkpoints (no retraining)
RERUN_ONLY=011 .venv/bin/python -u scripts/rerun_evaluations.py

# dynamics unit tests
.venv/bin/python -m pytest tests/test_environment_dynamics.py tests/test_mvp011_pipeline.py -q
```

All evaluation caches are provenance-stamped; the mvp-0.11 closed-loop stamp
binds `world_dynamics="mvp-0.11"` so legacy and dynamics results can never be
silently interchanged.

### 6.1 Determinism Evidence

After the initial pipeline run, all evaluations were recomputed from the saved
checkpoints via `RERUN_ONLY=011` (636 s, force-recompute). Every substantive
result — holdout metrics for all three models, the full closed-loop comparison,
the acceptance trace (including all recorded verb probabilities, rewards, and
replay values) and the summary — was
**bit-identical** to the first run. The only differing fields were the
`avg_cpu_decision_latency_ms` wall-clock measurements (e.g. childes
40.1 → 52.5 ms), which measure host timing, not simulation state; the table
above reports the recomputed values. The strong claim is: given the same
checkpoints and seeds, every behavioural and cognitive metric reproduces
exactly; only latency observations vary between runs.

The caretaker metrics were later re-measured under the cold empty-bank state
contract (review finding 3) and the committed file now records those
values; the acceptance trace was regenerated once more at that point and
remained bit-identical to the committed record. The rerun path now also
refreshes the summary's decision fields from the recomputed reports, so a
failed re-measurement can never sit beside a stale successful summary
(review finding 4).
