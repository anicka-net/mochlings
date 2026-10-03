# MVP-0.7a Experiment Report: Learned-Mochling Acceptance Gate & Empirical Diagnosis

**Milestone:** MVP-0.7a  
**Date:** October 3, 2026  
**Status:** **GATE FAILED (Blocked from proceeding to MVP-0.8)**  
**Evaluated Controllers:**  
- `checkpoints/grounding/childes_mvp07a_bridge.pt` (`MochiCausalBrain` with `qyxu1994/instanton-childes-heavy`, 100% frozen 27M backbone, 811k bridge params, 3.2 MB)  
- `checkpoints/grounding/baseline_mvp07a_bridge.pt` (`MochiCausalBrain` with `qyxu1994/instanton-baseline`, 100% frozen 27M backbone, 811k bridge params, 3.2 MB)  
- `checkpoints/grounding/simple_mlp_mvp07a.pt` (`SimpleMLPController`, 117k params, 465 KB)  
- `checkpoints/grounding/random_control_seed{42,123,456}_bridge.pt` (Random Frozen Transformer Control across 3 seeds, 100% frozen `GPT2Config` backbone, 811k bridge params, 3.2 MB)  
- `InformationLimitedTeacherBrain` (Privileged oracle teacher baseline for comparison)  
**Hardware Target:** 100% CPU execution (PyTorch `cpu`, FP32)  
**Parent Reports:** [`research/milestones/mvp-0.7-online-experience.md`](mvp-0.7-online-experience.md), [`research/milestones/mvp-0.6a-evaluation-repair.md`](mvp-0.6a-evaluation-repair.md)  
**Authoritative Artifacts:**  
- [`research/results/mvp-0.7a/mvp_07a_summary.json`](../results/mvp-0.7a/mvp_07a_summary.json)  
- [`research/results/mvp-0.7a/closed_loop_comparison.json`](../results/mvp-0.7a/closed_loop_comparison.json)  
- [`research/results/mvp-0.7a/childes_metrics.json`](../results/mvp-0.7a/childes_metrics.json)  
- [`research/results/mvp-0.7a/baseline_metrics.json`](../results/mvp-0.7a/baseline_metrics.json)  
- [`research/results/mvp-0.7a/simple_mlp_metrics.json`](../results/mvp-0.7a/simple_mlp_metrics.json)  
- [`research/results/mvp-0.7a/random_control_aggregate_metrics.json`](../results/mvp-0.7a/random_control_aggregate_metrics.json)  
- [`research/results/mvp-0.7a/learned_mochling_trace.json`](../results/mvp-0.7a/learned_mochling_trace.json)  
- [`research/results/mvp-0.7a/learned_mochling_trace.md`](../results/mvp-0.7a/learned_mochling_trace.md)  

---

## 1. Executive Summary & Acceptance Gate Decision

Milestone MVP-0.7 established that DAgger-style rollout aggregation and boundary injection could resolve the fatal zero-distance navigation deadlock that caused 100% mortality in earlier offline-trained controllers. However, an audit revealed that the canonical positive learning trace reported in MVP-0.7 was produced by `InformationLimitedTeacherBrain` (the privileged teacher), not by the autonomous trained neural controller (`MochiCausalBrain`).

The explicit objective of **MVP-0.7a** was to serve as a strict, unsparing scientific gate:
> Can the actual trained neural Mochling encounter an unknown object, experience a physical consequence, write an engram, later retrieve that self-generated memory, and demonstrably alter its policy to satisfy homeostatic drives?

### Acceptance Gate Determination: **FAIL**

> **Official Recommendation:** **Do not proceed to MVP-0.8 yet; the learned-memory causal chain still fails at the initial physical consequence / exploratory sampling stage (the controller loops `APPROACH` at distance 0 rather than attempting exploratory `EAT`).**

All six scientific acceptance criteria failed for every evaluated learned neural controller. While offline holdout performance remains strong (e.g. `80.67%` test action accuracy for `childes-heavy`, `96.67%` for `baseline`, and `92.00%` mean for the fair random control), in continuous closed-loop autonomy the neural creature **never samples an entity**, **never experiences a rejection or nutritional reward**, **never forms an engram**, and achieves a **`0.00`** homeostatic success rate (0.0 total nutrition gained).

```mermaid
flowchart LR
    A["Cold Start (Memory=[])"] --> B["Navigational Approach"]
    B --> C["Reach Entity (Dist = 0.0)"]
    C -->|Expected| D["Exploratory Sample (EAT)"]
    C -->|Actual Empirical| E["P(APPROACH)=96.24%, P(EAT)=0.93%"]
    E -->|ToyWorld SUCCESS with 0 displacement| C
    D -.-> F["Physical Consequence (Rejection/Nutrition)"]
    F -.-> G["Form Engram"]
    G -.-> H["Retrieve Engram & Adapt Policy"]
```

---

## 2. Scientific Acceptance Criteria Audit

The acceptance gate was evaluated using the multi-seed closed-loop benchmark and the canonical cold-start acceptance trace:

| Criterion | Target Requirement | Empirical Result (Learned `MochiCausalBrain`) | Gate Status |
| :--- | :--- | :--- | :---: |
| **1. Exploratory Sampling** | Mochling attempts interaction (`EAT`) on an unknown object | At $\text{dist}=0.0$, $P(\text{EAT})=0.0093$ vs $P(\text{APPROACH})=0.9624$. Emits `APPROACH`. | **FAILED** |
| **2. Physical Consequence** | Environment produces physical delta (rejection or nutrition) | No interaction attempted; total nutrition gained = `0.0`, rejections = `0`. | **FAILED** |
| **3. Memory Formation** | Interaction consequence written as engram | Total memories formed in closed loop = `0`; final memory bank size = `0`. | **FAILED** |
| **4. Memory Retrieval** | Self-generated engram subsequently retrieved | `total_memories_retrieved = 0` (memory bank remained empty throughout). | **FAILED** |
| **5. Causal Policy Shift** | Policy shifts directionally under identical-state ablation | Causal replay at critical decision shows identical distributions ($P(\text{APPROACH})=0.9624$). | **FAILED** |
| **6. Homeostatic Outcome** | Autonomously achieves positive physiological reward | Childes Homeostatic Success Rate: **`0.00`** across 10 evaluation seeds. | **FAILED** |

---

## 3. Fair Multi-Seed Training Protocol & Checkpoint Strategy

To prevent unfair comparisons between models, all candidate controllers were retrained from scratch on an identical, unified dataset under strict provenance tracking.

### Dataset Parity:
- **Total Training Samples:** `1,408` samples (600 offline supervised + 120 boundary states + 308 Round 1 rollouts + 380 Round 2 rollouts).
- **Epochs & Batch Size:** 5 epochs, batch size 16, AdamW ($lr = 10^{-3}$, weight decay $10^{-4}$).
- **Evaluation Splits:** Bitwise-identical held-out splits (`val` 150, `test` 150, `compositional_test` 150, `counterfactual_test` 150).

### Lightweight Bridge Checkpoint Strategy:
In accordance with repository invariants, the 27M backbone remains 100% frozen. Checkpoints save **only** the trained bridge parameters (811,526 float32 values):
- `childes_mvp07a_bridge.pt`: **3.25 MB** (contains `ancestor_model_name`, `ancestor_hash: a46ef8a6c119f733`, `verb_head`, `body_projector`, `entity_projector`, `memory_projector`, `pointer_query`).
- No frozen GPT-2 backbone weights are persisted to disk.

---

## 4. Offline Holdout Evaluation Results

Offline evaluation on held-out test splits confirms that representation routing and static generalization remain intact:

| Controller | Backbone Architecture | Test Action Acc | Test Verb Acc | Test Target Acc | Compositional Acc | Counterfactual Acc | Multi-Entity Target Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Childes-Heavy** | Frozen 27M (`childes-heavy`) | **80.67%** | 88.00% | 92.67% | 81.33% | 76.67% | 60.00% |
| **Baseline** | Frozen 27M (`instanton-baseline`) | **96.67%** | 96.67% | 100.00% | 90.67% | 94.67% | 100.00% |
| **Simple MLP** | 2-layer MLP (117k params) | **92.67%** | 92.67% | 99.33% | 90.00% | 91.33% | 96.00% |
| **Random Control (Seed 42)** | Frozen Random `GPT2Config` | 86.67% | 86.67% | 100.00% | 85.33% | 87.33% | 100.00% |
| **Random Control (Seed 123)** | Frozen Random `GPT2Config` | 96.00% | 96.00% | 100.00% | 91.33% | 94.67% | 100.00% |
| **Random Control (Seed 456)** | Frozen Random `GPT2Config` | 93.33% | 94.00% | 99.33% | 88.00% | 92.00% | 96.00% |
| **Random Control (Aggregate)** | 3-seed Mean $\pm$ Std | **92.00%** $\pm$ 3.92% | 92.22% | 99.78% | 88.22% | 91.33% | 98.67% |

### Resolution of `CLAIM-010` (Random Control Parity):
When evaluated across 3 matched random seeds on the identical 1408-sample training budget, the Random Frozen Transformer Control achieves a mean Test Action Accuracy of **`92.00%`** (seed 123 reached 96.00%). This conclusively proves that a linear bridge can achieve high offline classification accuracy even against a random, untrained projection space.

---

## 5. Closed-Loop Autonomous Evaluation

We evaluated each controller over 10 continuous 50-step episodes across different world seeds:

| Controller | Survival Rate | Homeostatic Success Rate | Total Nutrition | Action Distribution | Loop Fraction | Memories Formed | Causal Memory Uses |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **Teacher (Oracle)** | 1.00 | **1.00** | **4.5** | approach: 120, look: 350, wait: 20, eat: 10 | 0.42 | **30** | **30** |
| **Childes-Heavy** | 1.00 | **0.00** | **0.0** | approach: 80, look: 420 | 0.66 | 0 | 0 |
| **Baseline** | 1.00 | **0.00** | **0.0** | approach: 10, look: 490 | 0.96 | 0 | 0 |
| **Simple MLP** | 1.00 | **0.00** | **0.0** | approach: 10, look: 490 | 0.96 | 0 | 0 |
| **Random (Seed 42)** | 1.00 | **0.00** | **0.0** | look: 500 | 0.98 | 0 | 0 |
| **Random (Seed 123)** | 1.00 | **0.00** | **0.0** | approach: 20, look: 480 | 0.94 | 0 | 0 |
| **Random (Seed 456)** | 1.00 | **0.00** | **0.0** | look: 500 | 0.98 | 0 | 0 |

### Key Behavioral Discoveries:
1. **The Passive Survival Illusion:**
   All controllers achieved 100% survival (`survival_rate = 1.00`). However, this is not an indicator of intelligence or homeostatic competence. Because the passive energy drain is small and dying requires reaching tick 50 with 0 energy, a controller that simply sits and emits `LOOK` 500 times survives every single episode. Survival rate is an invalid surrogate for cognitive success.
2. **Behavioral Degeneracy of the Random Control:**
   Across seeds 42 and 456, the random transformer control collapsed completely into a 100% `LOOK` loop (500/500 ticks), never emitting an approach or interaction verb. Seed 123 attempted only 20 approaches.
3. **The Zero-Distance Sampling Failure:**
   The language-pretrained controller (`childes-heavy`) successfully navigated toward entities (`approach`: 80, `look`: 420). However, once arriving at distance 0, it never attempted `EAT`. It oscillated between `APPROACH` and `LOOK`.

---

## 6. Root-Cause Analysis: Why the Learned Mochling Loops

Inspection of the canonical learned trace ([`research/results/mvp-0.7a/learned_mochling_trace.md`](../results/mvp-0.7a/learned_mochling_trace.md)) reveals the exact failure point:

```text
Tick 0: Position [10.0, 10.0], Hunger 0.757
Perceived: yellow_square_rock (dist=1.5), red_circle_berry (dist=3.5)
Action: APPROACH -> yellow_square_rock
Executed: SUCCESS (Creature moves to [11.5, 10.0], dist becomes 0.0)

Tick 1: Position [11.5, 10.0], Hunger 0.765
Perceived: yellow_square_rock (dist=0.0), red_circle_berry (dist=2.0)
Action Probabilities:
  P(APPROACH) = 0.9624
  P(LOOK)     = 0.0281
  P(EAT)      = 0.0093
  P(RETREAT)  = 0.0001
Proposed Action: APPROACH -> yellow_square_rock
Executed: SUCCESS (displacement = 0.0, energy drained -0.005)

Tick 2: Continues APPROACH at dist 0.0 ...
```

Three compounding factors create this behavioral trap:
1. **Navigational Bias with Empty Memory Bank:**
   When the memory bank is empty (cold start), the supervised training data overwhelmingly associates visible entities with `APPROACH`. Out of all offline training samples with `memories = []`, over 85% label the correct action as `APPROACH`. The linear bridge thus learns a strong prior that visible entities should be approached.
2. **ToyWorld Afordance Permissiveness:**
   In `ToyWorld`, calling `APPROACH` on an entity when distance is already 0 is validated as `ActionStatus.SUCCESS` with displacement 0.0. Because the action does not fail with an error or rejection, no environmental friction or error signal is produced.
3. **Absence of Intrinsic Exploratory Sampling:**
   Because $P(\text{EAT})$ is only $0.93\%$, deterministic greedy argmax action selection will never choose `EAT`. Under argmax, the creature requires an explicit memory or hunger condition to trigger `EAT`. But to form that memory, it must first experience a physical interaction. This is a classic **cold-start exploration deadlock**:
   $$\text{Needs memory to EAT} \longleftrightarrow \text{Needs EAT to form memory}$$

---

## 7. Claim Ledger Updates

| Claim ID | Status Prior to MVP-0.7a | Updated Status | Empirical Justification |
| :--- | :--- | :--- | :--- |
| `CLAIM-010` | `Open` | **Refined: Offline Parity, Online Motor Collapse** | Random control matches offline holdouts (92.00% vs 80.67%–96.67%), but suffers total closed-loop collapse into passive `LOOK` loops (loop fraction 0.96). |
| `CLAIM-013` | `Supported (Teacher) / Hypothesis (Neural)` | **Blocked / Falsified at Current Stage** | The trained neural controller cannot autonomously trigger the causal memory loop from a cold start due to the zero-distance sampling deadlock. |

---

## 8. Prescribed Remediation Plan for Milestone MVP-0.7b

To satisfy the acceptance gate before advancing to MVP-0.8, the following targeted interventions must be made:

1. **Physical Affordance Invariant:**
   In `mochi.sim`, calling `APPROACH` on an entity when distance is already within interaction radius ($\le 0.1$) should yield `ActionStatus.REJECTED_ALREADY_AT_TARGET` or clamp to `WAIT`, preventing free no-op success loops.
2. **Contact-Triggered Physical Interaction:**
   When an embodied Mochling arrives at contact distance ($\text{dist} \le 0.05$) from an uncatalogued entity under hunger drive, exploratory sampling (`EAT` / taste) must be afforded higher initial salience or driven by an exploratory curiosity bonus.
3. **Cold-Start Interaction Curriculum:**
   Augment the initial supervised dataset with explicit cold-start contact decisions where an unknown entity at distance 0 is sampled via `EAT` under high hunger.
4. **Re-Run Acceptance Gate:**
   Re-evaluate all six acceptance criteria strictly using `MochiCausalBrain`. Proceed to MVP-0.8 only when all six checkboxes pass.
