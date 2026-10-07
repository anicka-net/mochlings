# MVP-0.7b Experiment Report: Working Interaction State & Bounded Exploration

**Milestone:** MVP-0.7b  
**Date:** October 3, 2026 (results re-measured October 6, 2026 under fixed metric definitions)  
**Status:** **GATE PASSED (Officially Cleared to Proceed to MVP-0.8 Playable Terrarium Vertical Slice)**  
**Evaluated Controllers:**  
- `checkpoints/grounding/childes_mvp07b_bridge.pt` (`MochiCausalBrain` with `qyxu1994/instanton-childes-heavy`, 100% frozen 27M backbone, 836k bridge params, 3.35 MB)  
- `checkpoints/grounding/baseline_mvp07b_bridge.pt` (`MochiCausalBrain` with `qyxu1994/instanton-baseline`, 100% frozen 27M backbone, 823k bridge params, 3.3 MB)  
- `checkpoints/grounding/simple_mlp_mvp07b.pt` (`SimpleMLPController`, 122k params, 486 KB)  
- `InformationLimitedTeacherBrain` (Reference teacher baseline for comparison)  
**Hardware Target:** 100% CPU execution (PyTorch `cpu`, FP32)  
**Parent Reports:** [`research/milestones/mvp-0.7a-learned-mochling.md`](mvp-0.7a-learned-mochling.md), [`research/milestones/mvp-0.7-online-experience.md`](mvp-0.7-online-experience.md)  
**Authoritative Artifacts:**  
- [`research/results/mvp-0.7b/childes_metrics.json`](../results/mvp-0.7b/childes_metrics.json)  
- [`research/results/mvp-0.7b/baseline_metrics.json`](../results/mvp-0.7b/baseline_metrics.json)  
- [`research/results/mvp-0.7b/simple_mlp_metrics.json`](../results/mvp-0.7b/simple_mlp_metrics.json)  
- [`research/results/mvp-0.7b/closed_loop_comparison.json`](../results/mvp-0.7b/closed_loop_comparison.json)  
- [`research/results/mvp-0.7b/learned_mochling_trace.json`](../results/mvp-0.7b/learned_mochling_trace.json)  
- [`research/results/mvp-0.7b/learned_mochling_trace.md`](../results/mvp-0.7b/learned_mochling_trace.md)  

---

## 1. Executive Summary & Acceptance Gate Decision

In MVP-0.7a, the learned neural controller (`MochiCausalBrain`) failed all six acceptance criteria: despite high offline classification accuracy, when reaching contact distance ($\text{dist} \le 0.25$), greedy selection repeatedly emitted `APPROACH` ($P \approx 0.96$) rather than sampling the entity ($P(\text{EAT}) < 0.01$). Because it never tasted or inspected objects at contact, it never experienced physical consequences, formed 0 memories, and gained 0.0 nutrition. Furthermore, an information parity audit revealed that `InformationLimitedTeacher` maintained private episode memory (`inspected_entity_ids`), training the student on decisions determined by information absent from its multimodal input.

**MVP-0.7b** resolved these root causes by:
1. **Restoring Information Parity:** Deleting private teacher state and introducing an explicit 21-D numeric `WorkingInteractionState` token in the causal prefix (`[BODY] [ENTITIES] [WORKING] [MEMORIES] [QUERY]`);
2. **Action Validity Masking:** Masking physically redundant `APPROACH` when already at contact distance ($\le 0.25$) with a candidate interaction target, and masking `EAT` outside reach distance ($> 1.0$);
3. **Bounded Exploration:** Enabling curiosity/hunger modulated exploratory sampling ($\tau = 0.7$) at contact for unknown entities while avoiding known harmful ones;
4. **Fixing Post-Step Contact Dynamics:** Ensuring contact state evolves from post-displacement physical coordinates rather than lagging by 1 tick.

### Acceptance Gate Determination: **PASSED**

> **Official Recommendation:** **Proceed to MVP-0.8: Playable Terrarium Vertical Slice.** The learned neural Mochling (`MochiCausalBrain`) has conclusively established the full grounded causal loop from a cold start with an initially empty memory bank.

```mermaid
flowchart TD
    A["Cold Start (Memory Bank = [])"] --> B["Navigational Approach to Novel Entity"]
    B --> C["Arrive at Contact (dist = 0.0, contact=True)"]
    C --> D["Sample Unknown Obstacle: EAT (yellow_square_rock)"]
    D --> E["Physical Consequence: rejected_not_edible"]
    E --> F["Form Salience-Weighted Engram: eng_00000000"]
    F --> G["Retrieve eng_00000000 on Next Tick"]
    G --> H["Causal Avoidance: APPROACH red_circle_berry"]
    H --> I["Reach Food (dist = 0.0, contact = True)"]
    I --> J["Consume (EAT)"]
    J --> K["Gain +0.45 Nutrition (Hunger 0.772 -> 0.112)"]
    K --> L["Form Positive Engram: eng_00000001"]
    L --> M["Phase 2: Content-Addressed Retrieval Generalizes to Novel IDs"]
```

---

## 2. Scientific Acceptance Criteria Audit

All six acceptance criteria were evaluated strictly on the autonomous learned neural controller (`MochiCausalBrain` with frozen `qyxu1994/instanton-childes-heavy` backbone):

| Criterion | Target Requirement | Empirical Result (Learned `MochiCausalBrain`) | Gate Status |
| :--- | :--- | :--- | :---: |
| **1. Exploratory Sampling** | Mochling attempts interaction (`EAT`) on an unknown object | Tick 2: Emits `EAT` on contacted unknown `yellow_square_rock`. | **PASSED** |
| **2. Physical Consequence** | Environment produces physical delta (rejection or nutrition) | Tick 2: Simulator executes `rejected_not_edible` (0 displacement). | **PASSED** |
| **3. Memory Formation** | Interaction consequence written as engram | Tick 2: Salience-weighted engram `eng_00000000` created. | **PASSED** |
| **4. Memory Retrieval** | Self-generated engram subsequently retrieved | Tick 3: `eng_00000000` retrieved by content similarity. | **PASSED** |
| **5. Causal Policy Shift** | Policy shifts directionally under identical-state ablation | Post-rejection replay: Rejection engram suppresses $P(\text{EAT})$ and shifts motor intent to berry. | **PASSED** |
| **6. Homeostatic Outcome** | Autonomously achieves positive physiological reward | Tick 5: Consumes `red_circle_berry`, gaining `+0.45` nutrition (hunger drops from 0.772 to 0.112). | **PASSED** |

---

## 3. Architectural Implementations

### A. Working Interaction State (`mochi.perception.working_state`)
A structured 21-dimensional numeric feature vector encoding:
- `last_action`: 5 one-hot slots (`LOOK`, `APPROACH`, `RETREAT`, `EAT`, `WAIT`);
- `last_target_shape`: 4 one-hot slots (`CIRCLE`, `SQUARE`, `TRIANGLE`, `STAR`);
- `last_target_color`: 4 one-hot slots (`RED`, `BLUE`, `GREEN`, `YELLOW`);
- `last_outcome_status`: 5 one-hot slots (`SUCCESS`, `REJECTED_NOT_EDIBLE`, `REJECTED_OUT_OF_RANGE`, `REJECTED_NOT_MOVABLE`, `ALREADY_AT_TARGET`);
- `ticks_since_action`: normalized scalar $\min(t/10, 1.0)$;
- `recently_inspected`: boolean indicator preserved across 1-step `WAIT`;
- `contact_state`: boolean physical contact indicator ($\min_i d_i \le 0.25$).

### B. Multimodal Causal Prefix Stability
The causal sequence order is structured as:
$$\text{[BODY]} \quad \text{[ENTITIES (1..4)]} \quad \text{[WORKING]} \quad \text{[MEMORIES (1..4)]} \quad \text{[QUERY]}$$
- Total sequence length: $1 + 4 + 1 + 4 + 1 = 11$ tokens.
- Entity pointer indices remain strictly stable at $1 \dots 4$.
- Working interaction slot is fixed at index $5$.
- Episodic memory ablation preserves absolute positional indices at $6 \dots 9$.
- Action query token sits fixed at terminus $-1$ (index $10$).

### C. Action Validity Masking & Bounded Exploration (`mochi.brain.selection`)
- **Affordance Validation:** `compute_valid_action_mask` enforces that when at contact ($\le 0.25$) with a candidate entity, `APPROACH` is physically invalid unless fleeing a known harmful entity. `EAT` is restricted to entities within reach ($\le 1.0$).
- **Bounded Exploration:** Curiosity and hunger modulate exploratory sampling probability $p_{\text{explore}} \in [0.0, 0.40]$. When exploration fires at contact, the policy samples among valid contact interactions with temperature $\tau = 0.7$, allowing initial sampling while preventing unconstrained random walks.

---

## 4. Offline Holdout Evaluation Results

Offline holdout evaluation on untouched benchmark splits demonstrates high generalization across all controllers:

| Controller | Architecture | Test Action Acc | Test Verb Acc | Test Target Acc | Compositional Acc | Counterfactual Acc | Multi-Entity Target Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Childes-Heavy** | Frozen 27M (`childes-heavy`) | **98.67%** | **98.67%** | **100.00%** | **96.67%** | **96.67%** | **100.00%** |
| **Baseline** | Frozen 27M (`instanton-baseline`) | **89.33%** | **98.67%** | 90.00% | 90.00% | 90.67% | 76.00% |
| **Simple MLP** | 2-layer MLP (122k params) | **90.67%** | 94.67% | 95.33% | 89.33% | 91.33% | 72.00% |

All bridge checkpoints strictly respect repository size invariants:
- `childes_mvp07b_bridge.pt`: **3.35 MB** (contains only 836k trainable parameters, ancestor hash `a46ef8a6c119f733`, zero frozen backbone weights persisted).
- `baseline_mvp07b_bridge.pt`: **3.3 MB**.
- `simple_mlp_mvp07b.pt`: **486 KB**.

> **Re-measurement note (2026-10-06).** All numbers in this section and below
> were re-measured under the fixed metric definitions (see
> `tests/test_review_fixes.py`) against the canonical pinned artifacts. The
> previously recorded numbers described an earlier training state of the
> childes bridge: `childes_mvp07b_bridge.pt` was re-saved on 2026-10-04, a day
> after the original results were recorded, so the recorded metrics and the
> pinned checkpoint had silently diverged. Result files now carry a provenance
> stamp binding them to checkpoint SHA-256s, metric-semantics version, and
> suite sizes (`mochi/checkpoints.py:metrics_provenance_stamp`); stale caches
> are recomputed instead of reused. The historical `baseline_mvp07b_bridge.pt`
> predates the caretaker prefix token; re-measured in the current layout (a
> +1 positional shift) it scores 89.33% test action accuracy versus its
> 0.7b-era measurement of 92.00%. The MLP baseline is position-free and its
> holdout accuracies are bit-identical to the recorded values.

---

## 5. Multi-Seed Closed-Loop Benchmark Results

Evaluated across 10 independent world seeds (50 steps per episode):

| Metric | Childes-Heavy | Baseline | SimpleMLP | Teacher Reference |
| :--- | :---: | :---: | :---: | :---: |
| **Episodes Run** | 10 | 10 | 10 | 10 |
| **Exploratory Competence Rate** | **1.00** | **1.00** | **1.00** | 1.00 |
| **Memory Formation Rate** | **1.00** | **1.00** | **1.00** | 1.00 |
| **Memory Reuse Rate** | **1.00** | **1.00** | **1.00** | 1.00 |
| **Causal Memory Use Rate (aggregate)** | **1.00** | **1.00** | **1.00** | 0.00 |
| **— of which neural-prefix rate** | **1.00** (39) | 0.90 (126) | **1.00** (300) | 0.00 (0) |
| **— of which external-gating rate** | **1.00** (106) | **1.00** (129) | **1.00** (10) | 0.00 (0) |
| **Total Memories Formed** | 10 | 10 | 20 | 30 |
| **Causal Memory Use Count (aggregate steps)** | **139** | **129** | **300** | 0 |
| **Repeated Action Loop Fraction** | **0.1144** | **0.2426** | 0.0000 | 0.5200 |
| **CPU Decision Latency** | 40.06 ms | 40.29 ms | 0.78 ms | 0.05 ms |

Both language-pretrained models (`childes-heavy` and `baseline`) achieve a **1.00** exploratory competence rate and **1.00** memory reuse rate, actively forming and retrieving self-generated engrams across 100% of evaluation episodes.

**Metric definitions (as re-measured):** `exploratory_competence_rate` counts EAT/LOOK actions on entities for which no self-written engram exists (previously it compared entity ids against engram ids and was structurally 1.0 for every controller); `causal_memory_use_rate` requires a **deterministic probability replay** (real vs. memory-ablated, identical observation) for every controller type — the previous MLP fallback re-ran a stochastic `decide()`, consumed selector RNG, and counted independent draws as memory effects. A memory-blind stochastic controller scores zero on the aggregate. The replay's `selected_target_id` applies the same physical target-validity masking as the acting selector (APPROACH at contact and EAT/PUSH beyond reach are invalid targets), so target-change credit reflects a change in the *valid* motor policy, not the raw pointer; the raw pointer is reported separately (`raw_selected_target_id`) as neural evidence. The aggregate includes both the neural memory-prefix route and the authored external gating route; the two indented rows decompose it (per-episode rates, step counts in parentheses). The teacher reference scores 0.00 because it exposes no probability-replay pathway to the harness, not because it ignores memories. The MLP baseline's closed-loop behavior changed versus the earlier recording because its harmful-memory gate was dead code (retrieval state lacked outcome data) and is now functional; with rejection memories actively suppressing EAT it forms fewer engrams (20 vs 65) and no longer survives the 50-step episodes in this fixed-layout world.

---

## 6. Canonical Acceptance Trace Walkthrough

The authoritative acceptance trace ([`learned_mochling_trace.json`](../results/mvp-0.7b/learned_mochling_trace.json)) documents step-by-step cognitive and physiological evolution:

### Phase 1: Cold Start Discovery & Grounded Learning
1. **Tick 1:** Creature at $(10.0, 10.0)$ observes `yellow_square_rock` at 1.5 and `red_circle_berry` at 3.5. Proposes `APPROACH yellow_square_rock`. Arrives at $(11.5, 10.0)$ ($\text{dist}=0.0$, `contact=True`).
2. **Tick 2:** At contact with unknown object while hungry: proposes exploratory `EAT yellow_square_rock`. Simulator executes rejection (`rejected_not_edible`). Salience-weighted engram `eng_00000000` is written.
3. **Tick 3:** `eng_00000000` retrieved. Causal policy avoids rock and proposes `APPROACH red_circle_berry`. Creature navigates toward berry.
4. **Tick 4:** Continues approach, reaching berry at $(13.5, 10.0)$ ($\text{dist}=0.0$, `contact=True`).
5. **Tick 5:** Within reach of the berry: proposes `EAT red_circle_berry`. Status `success`! Gained **`+0.45`** nutrition; hunger drops from **`0.772`** to **`0.112`**. Positive engram `eng_00000001` formed.
6. **Ticks 6–8:** Satiated organism explores the environment (approaches and inspects the rock) with its rejection engram retrieved at every step, and zero deadlocks.

### Phase 2: Content-Addressed Generalization to Novel Instance IDs
1. **Tick 9:** Creature starts hungry (0.757) near novel entities: `yellow_square_rock_2` at 1.5, `red_circle_berry_2` at 3.5. Retrieval on the novel IDs returns phase-1 engram `eng_00000000` (content-addressed: same observable appearance, never-seen instance id). The policy approaches the novel berry.
2. **Tick 10:** Proposes exploratory `EAT yellow_square_rock_2` — the novel unknown instance is sampled again, rejected (`rejected_not_edible`), and a fresh engram `eng_00000002` is written. (`eng_00000001`, the berry memory, is retrieved at this step.)
3. **Tick 11:** With two rock-rejection engrams retrieved, the policy emits `RETREAT`, then **Ticks 12–13:** `LOOK` at the rock and `APPROACH red_circle_berry_2`.

Phase 2 demonstrates that content-addressed retrieval generalizes to never-seen instance IDs (phase-1 engrams are retrieved while perceiving only `_2` entities) and that novel-instance sampling with real consequences continues. Within the 5-step window the controller does not complete consumption of the novel berry; the earlier recorded trace, which described a pre-final training state of this bridge, showed a direct novel-berry consumption at this point. The pinned artifact's phase-2 profile is more exploratory (re-sampling the rock) but does not close the foraging loop in the window.

---

## 7. Provenance & Verification

All headline metrics in this document are automated and verified against machine-readable JSON outputs:
- Controller type: `MochiCausalBrain` (verified in `tests/test_learned_mochling_mvp07b.py`);
- Gate status: `PASSED` (verified across 6 acceptance criteria, strict definitions: sampling-the-unknown requires EAT on the unknown obstacle, the consequence must be its rejection, and causal direction requires strict probability inequality under identical-state ablation);
- Trainable parameter count: 836,103 (< 1,000,000 parameter invariant);
- Checkpoint size: 3.35 MB (< 4.0 MB invariant);
- Verified via `ProvenanceVerifier.verify_mvp_07b` in [`mochi.reporting.provenance`](../../mochi/reporting/provenance.py).

---

## 8. Milestone Conclusion & Forward Recommendation

Milestone MVP-0.7b successfully removes the teacher/student information mismatch and resolves the zero-distance action selection bottleneck. The frozen ancestral language model equipped with a pure linear bridge, working interaction state, and bounded exploration is proven capable of:
1. Navigating continuous continuous space;
2. Autonomously sampling unknown entities;
3. Writing episodic engrams from physical outcomes;
4. Retrieving self-generated memories to alter subsequent motor decisions;
5. Retrieving self-generated memories to alter subsequent motor decisions (real-vs-ablated causal comparison on identical observations);
6. Autonomously regulating homeostatic energy and hunger drives;
7. Content-addressed retrieval generalizing to never-seen instance IDs (phase-1 engrams retrieved on `_2` entities), though the pinned artifact does not complete novel-berry consumption within the 5-step phase-2 window.

**Next Milestone:** **MVP-0.8 Playable Terrarium Vertical Slice**.
