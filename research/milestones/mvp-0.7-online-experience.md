# MVP-0.7 Experiment Report: Online Experience Loop & Closed-Loop Recovery

**Milestone:** MVP-0.7  
**Date:** October 3, 2026 (re-measured October 6, 2026 under fixed metric definitions and a reproducible pipeline)  
**Status:** Completed  
**Evaluated Checkpoints:**  
- `checkpoints/grounding/childes_online_final.pt` (MochiCausalBrain with `qyxu1994/instanton-childes-heavy`, 100% frozen backbone)  
- `checkpoints/grounding/baseline_online_final.pt` (MochiCausalBrain with `qyxu1994/instanton-baseline`, 100% frozen backbone)  
- `checkpoints/grounding/simple_mlp_online_final.pt` (SimpleMLPController, 117k params)  
- `checkpoints/grounding/random_transformer_control.pt` (MochiCausalBrain with `GPT2Config` randomly initialized, 100% frozen backbone control)  
**Hardware Target:** 100% CPU execution (PyTorch `cpu`, FP32)  
**Parent Reports:** [`research/milestones/mvp-0.6a-evaluation-repair.md`](mvp-0.6a-evaluation-repair.md), [`research/milestones/mvp-0.6-grounding.md`](mvp-0.6-grounding.md)  
**Authoritative Artifacts:**  
- [`research/results/mvp-0.7/pipeline_summary.json`](../results/mvp-0.7/pipeline_summary.json)  
- [`research/results/mvp-0.7/closed_loop_comparison.json`](../results/mvp-0.7/closed_loop_comparison.json)  
- [`research/results/mvp-0.7/mlp_final_metrics.json`](../results/mvp-0.7/mlp_final_metrics.json)  
- [`research/results/mvp-0.7/childes_final_metrics.json`](../results/mvp-0.7/childes_final_metrics.json)  
- [`research/results/mvp-0.7/baseline_final_metrics.json`](../results/mvp-0.7/baseline_final_metrics.json)  
- [`research/results/mvp-0.7/random_control_metrics.json`](../results/mvp-0.7/random_control_metrics.json)  
- [`research/results/mvp-0.7/canonical_trace.json`](../results/mvp-0.7/canonical_trace.json)  
- [`research/results/mvp-0.7/canonical_trace.md`](../results/mvp-0.7/canonical_trace.md)  

---

## 1. Executive Summary

Milestone MVP-0.6a established that a frozen 27M causal language model equipped with a pure linear bridge achieves **95.33%–96.00%** action accuracy on held-out sensorimotor test splits when conditioned on episodic memory. However, in continuous 2D closed-loop rollouts, all offline-trained controllers suffered fatal **distribution shift collapse**: upon approaching an entity, the distance shrank to zero ($\text{dist} \le 10^{-6}$), but because the training curriculum contained zero samples with $\text{dist} < 0.50$, the policy repeatedly emitted `APPROACH`, yielding zero displacement and trapping the organism in an infinite dead loop until energy was exhausted at tick 32 (survival rate 0.00).

**Milestone MVP-0.7 resolves this closed-loop distribution collapse without modifying the frozen ancestral language models or altering untouched holdout evaluation splits.**

> **Re-measurement note (2026-10-06).** The pipeline tables in sections 4, 5,
> and 6 were re-measured with the fixed metric definitions
> (`tests/test_review_fixes.py`), the fair random-frozen control (trained on
> the identical final dataset), and a fully seeded, reproducible pipeline.
> Section 2's geometry audit and section 3's canonical trace are historical
> artifacts of the original milestone run and are labeled as such below. The
> Round-0 policies are era artifacts predating the working-state and
> caretaker prefix tokens; they load through the documented historical loader
> and behave as a layout port (see
> `mochi/brain/causal.py:load_historical_bridge_checkpoint`), so today's
> Round-0 numbers describe the ported policies, not the era-measured collapse
> (which is preserved in the parent milestone history). The era collapse
> motivated this milestone; the ported Round-0 policies happen to survive the
> 50-step window but with loop fractions of 69–90%.

### Key Experimental Discoveries:
1. **Resolution of Closed-Loop Collapse:**
   - In the final Round 2 closed-loop evaluation, `childes-heavy` and `SimpleMLP` survive **1.00** (100%) of episodes; the `baseline` ancestor and the random control do not (survival 0.00, energy exhaustion under approach-heavy loops).
   - For `childes-heavy`, the repeated-action loop fraction is **31.20%** (vs. the teacher reference at 52.00%), with a maximum loop duration of only 14 ticks.
   - The zero-distance deadlock was addressed at the data level: Round 1 rollouts collected 148–152 zero-distance states per controller; Round 2 rollouts collected **zero**. (Reduced contact *exposure*, not demonstrated contact *escape* — see the caveat below.)
2. **Active Closed-Loop Episodic Learning:**
   - In closed loop, `childes-heavy` proposed **58 EAT actions at contact distance**; each was physically rejected/clamped, written as engrams (**58 written**), and retrieved **255 times** to guide subsequent actions.
3. **No Catastrophic Forgetting on Untouched Holdout Splits:**
   - Offline holdout performance remained state-of-the-art: `childes-heavy` achieved **96.67%** Test Action Accuracy, **91.33%** Compositional Action Accuracy, and **94.00%** Counterfactual Action Accuracy.
   - Target pointer accuracy on complex multi-entity scenes reached **84.00%** for `childes-heavy`.
4. **Resolution of Pretraining Advantage Question (`CLAIM-010`):**
   - We evaluated a **Random Frozen Transformer Control** (`GPT2Config`, 6 layers, 512 embedding, random frozen weights) under the identical bridge, dataset (final Round 2 aggregation, $N=1344$), and training protocol.
   - On offline holdouts, random projections achieved **92.67%** test action accuracy, confirming that linear heads can fit fixed static patterns even with random representations.
   - In closed loop, however, the random control collapsed into an approach-heavy loop (140 `approach`, 100 `look`), failed the survival criterion in every episode (0.00; energy depletion at or before the window boundary), and formed only 10 engrams.
   - In contrast, the language-pretrained `childes-heavy` backbone survived every episode, actively sampled entities at contact (58 EAT proposals), and formed and retrieved engrams continuously. **Scope caveat:** this is one observed comparison between this childes-heavy run and one random-control run under matched data. The two conditions differ in bridge initialization seed (42 vs. 123) and ancestor vocabulary (16k vs. 50,257), and there is one training run per condition, so pretraining is a *suggestive* explanation, not an identified causal effect. Notably the pretrained `baseline` ancestor fails survival in this run, so the contrast is childes-heavy vs. random control specifically.

---

## 2. Geometry Audit & Root-Cause Diagnosis (historical, original milestone run)

> The following audit was performed on the original milestone-era dataset and
> rollout collection. The reproducible re-run's collected counts differ
> (Round 1: 308 states, Round 2: 316; see `pipeline_summary.json`) because
> the rollouts are re-collected from the ported Round-0 policies. The audit's
> structural conclusion — the offline curriculum contained no
> $\text{dist} < 0.50$ states — is a property of the fixed benchmark splits
> and is unchanged.

An audit of the offline training dataset (`data/grounding/train.jsonl`, 600 samples) revealed the underlying structural cause of the closed-loop failure:

| Split / Source | Sample Count | Min Distance | Max Distance | Fraction with $\text{dist} < 0.50$ |
| :--- | :---: | :---: | :---: | :---: |
| `train.jsonl` (Original) | 600 | 0.50 | 3.52 | **0.00% (0 / 600)** |
| `val.jsonl` (Untouched) | 150 | 0.50 | 3.49 | **0.00% (0 / 150)** |
| `test.jsonl` (Untouched) | 150 | 0.50 | 3.50 | **0.00% (0 / 150)** |
| `BoundaryStateGenerator` | 120 | 0.00 | 0.25 | **100.00% (120 / 120)** |
| `RolloutCollector` R1 (MLP + Childes) | 244 | 0.00 | 2.50 | **96.72% (236 / 244)** |
| `RolloutCollector` R2 (MLP + Childes) | 308 | 0.00 | 2.50 | **6.49% (20 / 308)** |

In continuous 2D space, executing `APPROACH` on an entity brings the creature's distance from $> 0.50$ down to $\le 10^{-6}$. Because the offline model had never observed any input state with distance $< 0.50$, it extrapolated out-of-distribution by predicting its dominant navigational action: `APPROACH`. At distance 0, approaching moves the creature 0 units, leaving the observation identical and causing an infinite deadlock loop.

---

## 3. Canonical Cold-Start Online Learning Trace (historical teacher demonstration)

> **Attribution:** this trace was produced by the `InformationLimitedTeacherBrain`
> reference controller (the `online_learning.py` demo, original milestone
> commit era) — **not** by the trained neural controllers. It is preserved as
> a historical demonstration of the `process_experience` pipeline and the
> teacher's foraging competence under the canonical protocol. The neural
> controllers' behavior is measured in sections 4–6; no learned controller
> closes the foraging loop in the fixed-layout closed loop. The trace is not
> regenerated by the re-run.

To verify that the unified `process_experience` pipeline enables real-time adaptation from experience, the teacher reference executed the canonical cold-start protocol ([`research/results/mvp-0.7/canonical_trace.md`](../results/mvp-0.7/canonical_trace.md)):

```mermaid
sequenceDiagram
    participant Creature
    participant World
    participant MemoryBank
    Note over Creature: Phase 1: Cold Start (Hunger = 0.700)
    Creature->>World: APPROACH yellow_square_rock (dist 1.5)
    Creature->>World: LOOK yellow_square_rock
    Creature->>World: EAT yellow_square_rock
    World-->>Creature: Rejection (rejected_not_edible -> WAIT)
    Creature->>MemoryBank: Form Engram eng_00000000 (status=rejected_not_edible, salience=0.34)
    Note over Creature: Memory Retrieved! (Avoids yellow rock)
    Creature->>World: APPROACH red_circle_berry (dist 3.5)
    Creature->>World: LOOK red_circle_berry
    Creature->>World: EAT red_circle_berry
    World-->>Creature: Success (Hunger drops 0.737 -> 0.070)
    Creature->>MemoryBank: Form Engram eng_00000001 (status=success, salience=0.70)
    Note over Creature: Phase 2: Re-encounter Environment (Hunger = 0.750)
    Creature->>MemoryBank: Retrieve eng_00000000, eng_00000001
    Creature->>World: Immediately APPROACH red_circle_berry_2 (ignores yellow rock)
    Creature->>World: EAT red_circle_berry_2 (Hunger drops 0.757 -> 0.090)
```

### Telemetry Summary Table (Cold-Start Experiment)
| Tick | Phase | Internal Hunger | Proposed Action | Target Entity | Status | Memory Retrieved | Memory Written | Homeostatic Delta |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 01 | 1 | 0.700 | `APPROACH` | `yellow_square_rock` | `success` | None | None | $+0.007$ |
| 02 | 1 | 0.707 | `LOOK` | `yellow_square_rock` | `success` | None | None | $+0.007$ |
| 03 | 1 | 0.715 | `EAT` | `yellow_square_rock` | `rejected_not_edible` | None | `eng_00000000` | $+0.007$ (clamped `WAIT`) |
| 04 | 1 | 0.722 | `APPROACH` | `red_circle_berry` | `success` | `eng_00000000` | None | $+0.007$ (switched target) |
| 05 | 1 | 0.730 | `LOOK` | `red_circle_berry` | `success` | `eng_00000000` | None | $+0.007$ |
| 06 | 1 | 0.737 | `EAT` | `red_circle_berry` | `success` | `eng_00000000` | `eng_00000001` | **$-0.667$ (satiated)** |
| 09 | 2 | 0.750 | `APPROACH` | `red_circle_berry_2` | `success` | `eng_00000000`, `eng_00000001` | None | $+0.007$ (preferred food) |
| 10 | 2 | 0.757 | `EAT` | `red_circle_berry_2` | `success` | `eng_00000001`, `eng_00000000` | `eng_00000002` | **$-0.667$ (satiated)** |

---

## 4. Multi-Round Online Experience Retraining Protocol

We executed a 2-round online data aggregation protocol (DAgger-style disagreement collection + boundary generation):
- **Round 0:** Era offline models loaded via the historical loader and evaluated in closed loop ($N=5$ episodes, 50 steps). The ported policies survive the window (1.00) but remain loop-dominated (69–90% loop fractions); the era-measured collapse (survival 0.00, approach deadlock) is preserved in the parent milestone history.
- **Round 1 Aggregation:** 120 boundary states + 308 policy rollout disagreement states added to base training set ($N=1028$). All models retrained for 5 epochs.
- **Round 2 Aggregation:** Refined Round 1 policies rolled out; 316 additional states collected ($N=1344$ final dataset). Final models trained for 5 epochs.

### Rollout Disagreement Dynamics Across Rounds
| Controller | Round 1 Ticks | R1 Disagreement Rate | R1 Zero-Dist States | Round 2 Ticks | R2 Disagreement Rate | R2 Zero-Dist States |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SimpleMLPController` | 160 | 50.0% | 152 | 160 | 97.5% | 0 |
| `MochiCausalBrain (childes-heavy)` | 160 | 55.0% | 148 | 160 | 100.0% | 0 |

In Round 1, zero-distance states accounted for over 90% of rollout ticks. In Round 2, zero-distance states dropped to **0 ticks for both controllers**.

**Interpretation caveat (review finding 6).** Zero contact states in Round 2 mean *reduced observed contact exposure*, not demonstrated escape from contact. A replay of the Round-1 policies through the Round-2 collection seed shows both controllers performing one `APPROACH` and then sitting in a distant `LOOK` loop (nearest distance 1.33–2.89 m, 38/40 looped ticks, 39–40/40 teacher disagreements) — they avoid contact by never re-approaching, which is a degenerate stationary policy, not evidence of a learned transition out of contact. The near-100% Round-2 disagreement rates reflect exactly this: every looped `LOOK` step disagrees with the teacher. The defensible claims from this table are (a) reduced contact exposure in the collected data and (b) the separately measured closed-loop survival of the final controllers.

---

## 5. Comprehensive Benchmark on Untouched Holdouts

To guarantee that online experience aggregation did not induce catastrophic forgetting or degrade sensorimotor routing, all final models were evaluated across the untouched test splits ($N=150$ per split):

| Benchmark Metric | SimpleMLP Online | Childes-Heavy Online | Baseline Online | Random Frozen Control |
| :--- | :---: | :---: | :---: | :---: |
| **Test Action Accuracy** | 94.67% | **96.67%** | **97.33%** | 92.67% |
| **Test Verb Accuracy** | **99.33%** | 98.67% | 98.67% | 98.67% |
| **Test Target Pointer Accuracy** | 95.33% | 97.33% | **98.67%** | 93.33% |
| **Val Action Accuracy** | 94.00% | 92.00% | **96.67%** | 89.33% |
| **Compositional Action Accuracy** | 92.00% | **91.33%** | 88.00% | 92.00% |
| **Compositional Verb Accuracy** | 96.00% | 94.67% | 91.33% | **96.67%** |
| **Compositional Target Accuracy** | 94.67% | 95.33% | 95.33% | **94.00%** |
| **Counterfactual Action Accuracy** | 95.33% | 94.00% | **98.00%** | 90.67% |
| **Counterfactual Verb Accuracy** | **97.33%** | 98.00% | 98.00% | 97.33% |
| **Counterfactual Target Accuracy** | 97.33% | 96.00% | **100.00%** | 92.00% |
| **Memory Sensitivity ($\Delta_{\text{ablation}}$)** | +69.62% | **+73.84%** | +72.16% | +64.13% |
| **Multi-Entity Target Accuracy** | 72.00% | 84.00% | **92.00%** | 60.00% |
| **Distractor Target Accuracy** | 72.00% | 84.00% | **92.00%** | 60.00% |
| **Macro-Averaged Target Accuracy** | 88.26% | 93.18% | **95.56%** | 75.09% |

The random frozen control now trains on the identical final dataset ($N=1344$) as the other finals; its **92.67%** test action accuracy under data parity confirms that linear heads can fit fixed static patterns even with random representations. Its pointer accuracies (60.00% multi-entity) remain clearly below the pretrained models.

---

## 6. Closed-Loop Performance Comparison

The table below contrasts initial Round 0 performance (era policies loaded via the historical layout port) against final Round 2 closed-loop performance in `ToyWorld` ($N=5$ episodes, 50 steps per episode):

| Metric | Round 0 (ported era policies) | MLP Final | Childes-Heavy Final | Baseline Final | Random Control | Teacher (Oracle) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Survival Rate** | 1.00 (port) / 0.00 (era) | **1.00** | **1.00** | 0.00 | 0.00 | **1.00** |
| **Avg Steps Survived** | 50.0 (port) / 32.0 (era) | 50.0 | 50.0 | 39.4 | 50.0 | 50.0 |
| **Avg Reward / Episode** | 2.35–2.48 (port) | 2.00 | 1.70 | 0.39 | 1.00 | 3.60 |
| **Action Distribution** | `look`-dominated | `look`: 200, `app`: 40, `wait`: 10 | `look`: 170, `wait`: 58, `app`: 22 | `app`: 153, `look`: 39, `wait`: 5 | `app`: 140, `look`: 100, `wait`: 10 | `look`: 170, `app`: 65, `wait`: 10, `eat`: 5 |
| **Zero-Distance Proposals** | `look`-heavy | `look`: 200, `eat`: 10, `app`: 5 | `look`: 170, **`eat`: 58**, `app`: 6 | `look`: 39, `eat`: 5, `app`: 72 | `look`: 100, `eat`: 10, `app`: 65 | `look`: 170, `eat`: 15, `app`: 10 |
| **Repeated Action Loops** | 5–13 loops | 9 loops | 10 loops | 4 loops | 9 loops | 10 loops |
| **Max Loop Duration** | 27–47 ticks | 38 ticks | **14 ticks** | 10 ticks | 18 ticks | 17 ticks |
| **Loop Fraction** | 68.8%–90.0% | 68.8% | **31.2%** | 13.2% | 28.8% | 52.0% |
| **Memories Written** | 0–1 | 10 | **58** | 5 | 10 | 15 |
| **Memories Retrieved** | 0 | 179 | **255** | 72 | 191 | 360 |
| **Causal Memory Use Rate (aggregate)** | 0 | **1.00** | **1.00** | **1.00** | **1.00** | 0.00 |
| **Causal Memory Use Count (aggregate steps)** | — | 144 | 120 | 72 | 121 | 0 |
| **— of which neural-prefix rate** | — | **1.00** (144 steps) | **1.00** (120 steps) | **1.00** (13 steps)* | **1.00** (121 steps) | 0.00 |
| **— of which external-gating rate** | — | 0.00 (0 steps) | **1.00** (50 steps) | 0.00 (0 steps) | **1.00** (20 steps) | 0.00 |
| **Learning Events Count** | 0 | 149 | **120** | 72 | 126 | 145 |
| **CPU Decision Latency** | 36–37 ms (port) | 0.70 ms | **37.83 ms** | 38.85 ms | 72.36 ms | 0.08 ms |

\* Rates are per-episode; step counts are in parentheses. The baseline's aggregate directional steps (72) exceed its neural-only (13) and gating-only (0) step counts: most of its full-memory effects require the neural prefix and the authored gating mask *together* to cross the directional threshold. The decomposition is reported honestly rather than forced to sum.

The aggregate counts and CPU decision latencies above match the current
`closed_loop_comparison.json` and its synchronized pipeline-summary section.
These are the recorded re-measurement values; reconciling this report does
not constitute a new latency benchmark.

### Metric definitions (as re-measured)
`causal_memory_use_rate` now requires a **deterministic probability replay** on the identical observation (real vs. memory-ablated), for every controller type: the previous MLP fallback re-ran a stochastic `decide()`, consumed selector RNG, and counted independent draws as memory effects. The replay's target selection applies the same physical validity masking as the acting selector, so target-change credit reflects changes in the *valid* motor policy; the raw pointer is reported separately as neural evidence. The aggregate rate includes both the neural memory-prefix route and the authored external gating route; the two indented rows decompose it. A memory-blind stochastic controller scores zero on the aggregate.

### Key Behavioral Observations:
1. **Loop Breaking:** `childes-heavy` achieves a **31.2%** loop fraction — substantially below the teacher reference's 52.0% — with a max loop duration of 14 ticks. The `baseline` ancestor shows the lowest raw loop fraction (13.2%) but at the cost of an approach-dominant policy that exhausts its energy before the episode window closes (survival 0.00), so low looping alone is not competence.
2. **Exploratory Tasting & Memory Utilization:** `childes-heavy` is the only surviving learned model that actively proposes eating interactions at contact distance (58 proposals, all physically rejected or clamped), converting them into 58 engrams retrieved 255 times during episode rollouts. No learned controller gained nutrition in this fixed-layout world; only the teacher reference closed the foraging loop (2.25 nutrition).
3. **Random Control Failure:** The random control fits the offline task (92.67% test accuracy) under data parity yet fails the closed-loop survival criterion (0.00): its energy reaches zero at or before the end of every episode (avg 50.0 steps — depletion lands exactly at the window boundary), with an approach-heavy loop (140 proposals, 28.8% loop fraction) and only 10 engrams. `childes-heavy` shows the more dynamic exploratory policy in this comparison; the contrast is an observed single-run difference between this childes-heavy run and one random-control run (bridge seeds 42 vs. 123, one training run per condition), not an identified causal effect of pretraining. The `baseline` ancestor shares the random control's failure mode.
4. **Memory-Effect Attribution:** All four learned controllers show genuine neural-prefix memory effects under the deterministic probability replay (neural rates 1.00), including the random-frozen control — its *bridge* is trained, so it can read memory slots even on random representations. The authored rejection-gating route additionally contributes for childes-heavy and the random control. The aggregate `causal_memory_use_rate` includes both routes; only the decomposed rows above support any claim about learned (neural) memory use.

---

## 7. Computational Runtime & Invariant Compliance

1. **CPU Runtime Invariant (`CLAIM-001`):**
   - Mean CPU decision latency for `childes-heavy` was **37.83 ms** in the recorded re-measurement.
   - Mean CPU decision latency for `baseline` was **38.85 ms**.
   - Both recorded means are below the 333 ms cognitive budget (~3 decisions/sec); this measures the complete `decide()` path, including encoding, memory retrieval and action selection.
   - No GPU or CUDA code was invoked.
2. **Ancestral Freezing Invariant:**
   - 100% of the 27,442,176 ancestral parameters remained strictly frozen.
   - Verification via `trainer.verify_backbone_unchanged()` confirmed bitwise identity before and after retraining.
3. **No Privileged Semantics Invariant:**
   - Observations fed to the models contained strictly observable categorical attributes (`shape`, `color`, `distance`, `rel_x`, `rel_y`, body drives).
   - Simulator affordances (`is_edible`, nutrition value, entity category) remained completely hidden from policy inputs.

---

## 8. Summary of Scientific Claims

| Claim ID | Title | Status Prior to MVP-0.7 | Status Post MVP-0.7 | Key Evidence |
| :--- | :--- | :---: | :---: | :--- |
| `CLAIM-007` | Frozen-LM Sensorimotor Grounding | Established | **Established & Expanded** | Retained 96.67% test action accuracy and 84.00% multi-entity target accuracy after online retraining. |
| `CLAIM-010` | Pretraining Advantage for Sensorimotor Tasks | Open / Neutral | **Suggestive single-run comparison** | Random frozen Transformer matches offline fit under data parity (92.67%) but fails closed-loop survival (0.00) with an approach-heavy loop, while `childes-heavy` survives every episode and actively samples entities at contact (58 EAT proposals). Not an identified causal effect: bridge seeds differ (42 vs. 123), vocabularies differ, one training run per condition, and the pretrained `baseline` ancestor also fails survival. |
| `CLAIM-012` | Closed-Loop Distribution Shift Recovery | Unclaimed | **Partially: reduced contact exposure** | Boundary states and DAgger aggregation reduce collected zero-distance states from 152/148 (Round 1) to 0/0 (Round 2), and `childes-heavy` and MLP survive 100% of closed-loop episodes. This is *not* demonstrated contact-escape learning: replayed Round-1 policies avoid contact via distant `LOOK` loops rather than transitioning out of it. |
| `CLAIM-013` | Closed-Loop Online Episodic Plasticity | Unclaimed | **Established (neural route)** | `childes-heavy` forms 58 engrams from physical rejections and retrieves 255 engrams in closed loop; the deterministic probability replay attributes directional shifts to the neural memory prefix (rate 1.00, 120 steps) in addition to authored gating (50 steps). |

### Caveats (re-measurement):
1. No learned controller gains nutrition in the fixed-layout `ToyWorld` closed loop; only the teacher reference closes the foraging loop. Homeostatic success in closed loop remains a teacher-only property in this milestone.
2. The `baseline` ancestor fails the survival window in this reproducible run (it did not in the era run); survival differences between runs of the training pipeline are now reproducible per-seed rather than ambient.
3. Round-0 comparisons describe the historical policies loaded through the documented layout port; the era-measured collapse numbers (survival 0.00 at tick 32) are preserved in the parent milestone history and are not re-measurable under the current architecture.
