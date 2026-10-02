# MVP-0.6 — Frozen-Ancestor Sensorimotor Grounding

**Milestone:** MVP-0.6  
**Status:** Completed & Audited  
**Date:** October 2, 2026  
**Lead Engineer:** Project Mochi Team  

---

## 1. Research Questions

This milestone investigated whether a small (~27M parameter), naturally pretrained causal language model can serve as a frozen cognitive substrate into which non-linguistic sensorimotor perception and episodic memory can be grounded through lightweight adapter heads.

Specifically, this experiment tests four questions:
1. **Feasibility of Frozen-Backbone Grounding:** Can an autoregressive language model with 100% frozen attention and feedforward weights be conditioned via continuous prefix embeddings to output discrete motor actions (`verb` and spatial `target`)?
2. **Behavioral Utility of Episodic Memory:** Does injecting retrieved episodic memory traces (`[MEMORY]`) enable the agent to systematically flip its decision (e.g. from `EAT`/`APPROACH` to `RETREAT`) when encountering visually ambiguous stimuli?
3. **Language Pretraining vs. Simple Baseline:** Does the pretrained language model provide any measurable inductive advantage over a shallow, randomly initialized non-transformer baseline (`SimpleMLPController`) receiving the identical inputs?
4. **Developmental Checkpoint Contrast:** Does a child-directed language checkpoint (`qyxu1994/instanton-childes-heavy`) show superior grounding efficiency or generalization compared to an adult-distribution checkpoint (`qyxu1994/instanton-baseline`)?

---

## 2. Hypotheses & Falsification Criteria

*Note on Provenance: These hypotheses reflect the original design expectations established prior to training execution.*

- **Hypothesis 1 (Frozen Substrate Utility):** The self-attention mechanisms of a 27M causal LM will naturally route non-linguistic prefix information into the sequence terminus, allowing linear bridge heads to achieve $\ge 70\%$ action accuracy on structured sensorimotor tasks.
  - *Falsification Criterion:* Action accuracy on held-out test splits remains below $50\%$ or fails to exceed a chance baseline.
- **Hypothesis 2 (Causal Memory Influence):** Retrieved episodic memories will actively modulate action choice, demonstrated by an ablation drop $\Delta_{\text{ablation}} = \text{Acc}_{\text{with\_mem}} - \text{Acc}_{\text{no\_mem}} \ge 0.30$.
  - *Falsification Criterion:* $\Delta_{\text{ablation}} \approx 0.0$, indicating that the model ignores memory tokens.
- **Hypothesis 3 (Pretraining Advantage):** The pretrained Transformer will exhibit superior zero-shot compositional generalization on unseen visual attribute pairs compared to a shallow MLP baseline.
  - *Falsification Criterion:* The simple MLP baseline matches or outperforms the pretrained Transformer on compositional generalization splits.
- **Hypothesis 4 (Childes-Heavy Advantage):** `instanton-childes-heavy` will ground sensorimotor concepts more readily than `instanton-baseline` due to simpler syntactic structures and concrete lexical grounding.
  - *Falsification Criterion:* `instanton-baseline` achieves equal or higher action accuracy under identical training budgets.

---

## 3. Repository & Model State

- **Git Commit SHA:** [`0bd326833e1058698f9f50caf933b9a9cb040957`](https://github.com/anicka-net/mochlings/commit/0bd326833e1058698f9f50caf933b9a9cb040957)
- **Base Checkpoints Evaluated:**
  - `qyxu1994/instanton-childes-heavy` (HF Hub, cached locally)
    - Weight Tensor SHA-256: `a46ef8a6c119f7331500303dce2cb934326f71de837637741f683479c9d66d63`
  - `qyxu1994/instanton-baseline` (HF Hub, cached locally)
    - Weight Tensor SHA-256: `7e3bf2d8a82e0aac3d251861e754803203b013295581efef5289d8285869eff8`
- **Trained Bridge Checkpoints (Saved locally, verified):**
  - `checkpoints/grounding/qyxu1994_instanton-childes-heavy_bridge.pt` (SHA-256: `7c23eddaf51955aff917ed417259e2eebc26928a124d3a39bcd0e5c40630f98f`)
  - `checkpoints/grounding/qyxu1994_instanton-baseline_bridge.pt` (SHA-256: `39fc1fc9ff8d2a62d3588591045df045bcd83a2dbd9962a7a9056b4c5fa26b3b`)
  - `checkpoints/grounding/simple_mlp_bridge.pt` (SHA-256: `4f8ffc8b0a4c253005542f0917264bdcbcdb091621716447a06a7660156f0b61`)

---

## 4. Architecture Under Test

### 4.1 Parameter Budget
The experiment enforced strict parameter freezing on the ancestral Transformer:

| Module | Parameters | Trainable? | Status / Description |
| :--- | :---: | :---: | :--- |
| **Ancestral Transformer** | **27,369,472** | **No (0%)** | 100% frozen GPT-2 small variant (6 layers, $d_{\text{model}}=512$, 8 heads, context 512, ~27.4M params) |
| `BodyPrefixProjector` | 3,584 | Yes | Linear($4 \to 512$) + LayerNorm |
| `EntityPrefixProjector` | 265,728 | Yes | Shape embed ($4 \times 128$) + Color embed ($4 \times 128$) + Spatial linear ($3 \to 256$) + Out proj + LayerNorm |
| `MemoryPrefixProjector` | 13,824 | Yes | Linear($23 \to 512$) + LayerNorm |
| `action_query_embed` | 512 | Yes | Learned query token embedding in $\mathbb{R}^{512}$ |
| `verb_head` | 2,565 | Yes | Linear($512 \to 5$) over ActionVerb primitives |
| `target_query_proj` | 262,656 | Yes | Linear($512 \to 512$) for pointer query projection |
| `target_entity_proj` | 262,656 | Yes | Linear($512 \to 512$) for pointer key projection |
| `null_target_logit` | 1 | Yes | Learned scalar bias for null target pointer (slot 0) |
| **Total Bridge Parameters** | **811,526** | **Yes (100%)** | **2.88% of total model parameters** |
| **Total Model Parameters** | **28,180,998** | **2.88%** | Entire embodied causal architecture |

### 4.2 Sequence Layout
Multimodal input sequences were concatenated in causal order:
$$\left[\text{BODY}\right] \circ \left[\text{ENTITY}_1 \dots \text{ENTITY}_N\right] \circ \left[\text{MEMORY}_1 \dots \text{MEMORY}_K\right] \circ \left[\text{ACTION\_QUERY}\right]$$
- $\text{BODY} \in \mathbb{R}^{1 \times 512}$
- $\text{ENTITIES} \in \mathbb{R}^{8 \times 512}$ (padded, masked with `entity_mask`)
- $\text{MEMORIES} \in \mathbb{R}^{4 \times 512}$ (padded, masked with `memory_mask`)
- $\text{ACTION\_QUERY} \in \mathbb{R}^{1 \times 512}$ (terminus position)

### 4.3 Action Pointer Mechanics
- **Verb Head:** Predicts logits across the 5 action primitives (`look`, `approach`, `retreat`, `eat`, `wait`) from the last hidden state of the terminus `ACTION_QUERY` token:
  $$\mathbf{z}_{\text{verb}} = W_{\text{verb}} \mathbf{h}_{\text{query}} + \mathbf{b}_{\text{verb}}$$
- **Target Pointer Head:** Computes scaled dot-product attention between the projected query state and the intermediate hidden states of the entity prefix tokens ($\mathbf{h}_{\text{ent}, 1 \dots N}$):
  $$s_i = \frac{\left(W_q \mathbf{h}_{\text{query}}\right)^T \left(W_k \mathbf{h}_{\text{ent}, i}\right)}{\sqrt{d_{\text{model}}}}$$
  Prepended with learned scalar $s_0 = \text{null\_target\_logit}$ for actions with no target (`WAIT`).

---

## 5. Dataset Generation & Provenance

Procedural datasets were generated via `ProceduralDatasetGenerator` across 6 balanced curriculum families:
1. `body_conditioned` (16.7%): Explores varied internal drives (energy, hunger, fatigue, curiosity).
2. `geometry_sequencing` (16.7%): Decouples approaching distant entities from consuming near entities.
3. `memory_conditioned` (16.7%): Conditions on useful, harmful, or absent past interactions.
4. `distractor_robustness` (16.7%): Presents target entities alongside visual distractors with randomized distances to avoid nearest-slot shortcuts.
5. `compositional_held_out` / `standard_exploration` (16.7%): Evaluates held-out attribute combinations and cautious exploration.
6. `counterfactual` (16.7%): Inverted outcome memory contrast pairs.

### Dataset File Checksums & Sample Counts
- Master generation seed: `42`
- Files stored in `data/grounding/` (gitignored, reproducible from seed):
  - `train.jsonl`: 600 samples, SHA-256: `7ce7fcc492b95f1c40af563ab97a3ee4ae81f1492943e2582df500cb959e8c78`
  - `val.jsonl`: 150 samples, SHA-256: `7087eeca59307fe5879fdfa93c205d6f58d7c0287e0cc268a3f35f87f648e54b`
  - `test.jsonl`: 150 samples, SHA-256: `3ff25bfe6b87e2fea524e98695c510e18e50cf242b4215e4c56a1c76098c4123`
  - `compositional_test.jsonl`: 150 samples, SHA-256: `ef6c5dbacacffd3fa5d83325cb252181a4d2a5e590e66ab1db91b0109ec38b9e`
  - `counterfactual_test.jsonl`: 150 samples, SHA-256: `f1d3cd63ae740bf0f9cd6f577206b78caaf3eb5ee9a359c709cd74b380f69bf3`

---

## 6. Training Configuration

- **Optimizer:** AdamW ($\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$)
- **Learning Rate:** $1.0 \times 10^{-3}$
- **Weight Decay:** $1.0 \times 10^{-4}$
- **Batch Size:** 16
- **Epochs:** 6 (38 optimization steps per epoch, 228 total steps)
- **Loss:** $\mathcal{L}_{\text{total}} = \text{CrossEntropy}(\hat{\mathbf{y}}_{\text{verb}}, \mathbf{y}_{\text{verb}}) + \text{CrossEntropy}(\hat{\mathbf{y}}_{\text{target}}, \mathbf{y}_{\text{target}})$
- **Hardware:** Commodity x86_64 CPU (4 cores, 16 GB RAM, no GPU utilized)
- **Model Precision:** Float32
- **Training Budget:** $n=1$ controlled comparative run across models on identical data.

---

## 7. Baselines & Controls

1. **Information-Limited Teacher:** Non-privileged reference policy implementing optimal reasoning over observable state and memories (100% action accuracy reference).
2. **Untrained Causal Bridge:** `MochiCausalBrain` with randomly initialized bridge parameters attached to the frozen ancestral LM.
3. **`SimpleMLPController`:** Shallow 2-layer MLP (117k params, hidden dimension 256) taking flattened structured features (4 body + 88 entity + 92 memory = 184 dims) directly into linear verb and target heads.
4. **Ancestral Contrast:** `qyxu1994/instanton-childes-heavy` vs. `qyxu1994/instanton-baseline`.

---

## 8. Empirical Results

All metrics recovered directly from `research/results/mvp-0.6/run_manifest.json` and associated result files.

### 8.1 Primary Evaluation Benchmark

| Metric | Heuristic Teacher | `MochiCausalBrain` (childes-heavy) | `MochiCausalBrain` (baseline) | `SimpleMLPController` (Shallow Baseline) |
| :--- | :---: | :---: | :---: | :---: |
| **Backbone Frozen?** | N/A | **Yes (100% Bitwise)** | **Yes (100% Bitwise)** | N/A |
| **Trainable Params** | 0 | 811,526 | 811,526 | **117,774** |
| **Validation Action Acc** | 1.000 | 0.2800 | 0.3000 | **0.9000** |
| **Test Action Acc** | 1.000 | 0.2800 | 0.3200 | **0.9133** |
| - *Test Verb Acc* | 1.000 | 0.3467 | 0.3933 | **0.9533** |
| - *Test Target Pointer Acc* | 1.000 | 0.9067 | 0.9133 | **0.9533** |
| **Compositional Held-Out Acc** | 1.000 | 0.2733 | 0.2667 | **0.9000** |
| - *Compositional Verb Acc* | 1.000 | 0.3133 | 0.3533 | **0.9400** |
| - *Compositional Target Acc* | 1.000 | 0.9333 | 0.9067 | **0.9600** |
| **Counterfactual Test Acc** | 1.000 | 0.2533 | 0.2667 | **0.9067** |

*Sample size: $N=150$ per evaluation split. Results represent $n=1$ controlled comparative evaluation run.*

### 8.2 Curriculum Family Breakdown (Test Set Action Accuracy)

| Curriculum Family | Sample Count | `MochiCausalBrain` (childes) | `MochiCausalBrain` (baseline) | `SimpleMLPController` |
| :--- | :---: | :---: | :---: | :---: |
| `body_conditioned` | 25 | 0.3600 | 0.3600 | **1.0000** |
| `counterfactual` | 25 | 0.0000 | 0.0000 | **1.0000** |
| `distractor_robustness` | 25 | 0.2400 | 0.4800 | **0.6800** |
| `geometry_sequencing` | 25 | 0.0000 | 0.0000 | **1.0000** |
| `memory_conditioned` | 25 | 0.2800 | 0.2800 | **1.0000** |
| `standard_exploration` | 25 | **0.8000** | **0.8000** | **0.8000** |

---

## 9. Memory & Invariance Ablations

### 9.1 Memory Sensitivity Analysis

| Model | Memory Samples ($N$) | Acc (With Memory) | Acc (No Memory) | Memory Ablation $\Delta$ | Counterfactual Shift Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `MochiCausalBrain` (childes) | 237 | 0.1139 | 0.1139 | **0.0000** | 0.9933 |
| `MochiCausalBrain` (baseline) | 237 | 0.1477 | 0.1477 | **0.0000** | 1.0000 |
| `SimpleMLPController` | 237 | **0.9283** | **0.2278** | **+0.7005** | **1.0000** |

- **Interpretation:** In the frozen causal models, zeroing out memory tokens produced exactly 0.0 change in accuracy ($\Delta_{\text{ablation}} = 0.0000$). The frozen causal LM failed to attend to the `[MEMORY]` prefix slots to alter its verb predictions.
- In contrast, the simple MLP demonstrated extreme causal dependence on memory: accuracy collapsed from **92.8% to 22.8%** when memory was ablated, proving the task requires memory and that the representation is learnable.

### 9.2 Shortcut & Leakage Invariance Checks

Evaluated across $N=50$ multi-entity samples:
- **Entity Shuffle Consistency:** `1.0000` (100% invariant across models; distance-sorting preserves slot identity).
- **Entity ID Scrambling Consistency:** `1.0000` (100% invariant across models; models do not memorize raw ID strings).
- **Hidden Affordance Invariance:** `1.0000` (100% bitwise invariant; mutating `is_edible`, `entity_type`, and nutrition in the simulator produces 0.000 change in logits).

---

## 10. Closed-Loop Simulation Results

Evaluated over 5 deterministic episodes (50 ticks each) in `ToyWorld`:

| Controller | Episodes | Survival Rate | Avg Steps | Nutrition Gained | Invalid Actions | CPU Decision Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Heuristic Teacher** | 5 | **1.00** | 50.0 | 2.25 | 0.000 | <0.01 ms |
| **Untrained CausalBrain** | 5 | **1.00** | 50.0 | 0.00 | 0.000 | 46.24 ms |
| **SimpleMLPController** | 5 | 0.00 | 32.0 | 0.00 | 0.000 | **0.46 ms** |
| **Trained CausalBrain (childes)** | 5 | 0.00 | 32.0 | 0.00 | 0.000 | 40.78 ms |
| **Trained CausalBrain (baseline)** | 5 | 0.00 | 32.0 | 0.00 | 0.000 | 36.78 ms |

### The Online Exploration-Starvation Trap
Both the trained causal models and the trained MLP starved at step 32 in closed-loop evaluation (surviving 0% of episodes).
- **Root Cause Analysis:** In offline training datasets, samples were pre-seeded with positive eating memories. In an online episode starting from scratch, the memory bank begins empty.
- When encountering an unknown entity while hungry, the cautious teacher policy emitted `LOOK` (inspect) rather than `EAT`.
- Because `LOOK` does not consume the item, the organism never experienced nutritional relief ($\Delta_{\text{hunger}} < 0$). Consequently, it never formed an engram recording that the object was food.
- The organism repeatedly approached and inspected the item until its energy depleted completely at step 32 ($0.8 - (32 \times 0.025) = 0.0$).
- *Note:* The untrained causal brain "survived" solely because its random initialization favored stationary `LOOK` actions, expending less energy per tick than movement.

---

## 11. Results Interpretation

### 11.1 What This Experiment Establishes
1. **Target Pointing is Functionally Grounded:** The dot-product pointer mechanism successfully maps the query representation against entity prefix representations, achieving **>90% target pointer accuracy** even through a completely frozen causal LM.
2. **Verb Routing Fails in the Frozen Linear Bridge:** Connecting a linear projection head to the sequence terminus of a 100% frozen text-pretrained LM fails to route continuous, non-linguistic body and memory prefix signals to the verb logits, plateauing at 35–39% verb accuracy.
3. **The Task is Fully Learnable:** The shallow MLP baseline achieved **91.3% test action accuracy**, **90.0% compositional accuracy**, and **+70.1% memory sensitivity**, establishing that the structured inputs and supervision contain sufficient information to solve the task.

### 11.2 What This Experiment Does NOT Establish
- **It does NOT establish that language pretraining is useless for artificial life:** The models were evaluated on a purely non-linguistic sensorimotor mapping task without natural language tokens.
- **It does NOT prove that causal Transformers cannot learn sensorimotor control:** Only a linear prefix bridge with 100% frozen backbone weights was evaluated.
- **It does NOT establish that IA³/FiLM is the only solution:** Other factors (query token representation, learning rate, training duration, or prefix cross-attention) could explain the failure.
- **It does NOT prove superiority between childes-heavy and baseline:** Both frozen checkpoints performed similarly poorly on the motor-verb routing task (28% vs 32%).

---

## 12. Limitations & Discrepancies

1. **Single Comparative Run ($n=1$):** While reproducible under fixed seeds, confidence intervals across multiple training initializations were not computed due to CPU training budgets.
2. **Discrepancy in Early Architecture Notes:** Early prose in `docs/architecture.md` stated that the trainable bridge had "~525k parameters". The actual parameter count of the implemented bridge is **811,526 parameters**, due to bidirectional target projection layers ($W_q$ and $W_k$ each taking $512 \times 512 = 262,144$ weights plus bias).
3. **Exploration Trap in Closed Loop:** The closed-loop evaluation demonstrates an exploration failure in the reference policy, requiring a dedicated exploratory sampling mechanism during cold-start online life.

---

## 13. Claim Ledger Updates

The following claims in [`research/claims.md`](../claims.md) are updated based on this experiment:
- `CLAIM-007` (*Frozen-LM sensorimotor grounding via linear bridge*): Updated to **Contradicted** (in tested regime).
- `CLAIM-008` (*Pointer vs. verb learning asymmetry*): Updated to **Supported**.
- `CLAIM-009` (*Simple learned baseline superiority*): Updated to **Established**.
- `CLAIM-010` (*Natural language pretraining advantage for motor tasks*): Set to **Open**.
- `CLAIM-011` (*IA³/FiLM parameter-efficient adaptation requirement*): Set to **Hypothesis**.

---

## 14. Next Discriminating Experiments

To resolve the competing hypotheses explaining the verb routing failure:

1. **Experiment E-1 (Query Terminus vs. Bilinear Verb Head):**
   - *Question:* Does verb selection fail because the frozen LM cannot route prefixes into the terminus query, or because the verb head is a scalar linear classifier?
   - *Intervention:* Test a bilinear verb head that computes dot-products directly against body and memory states, matching the pointer head architecture.
2. **Experiment E-2 (Selective Unfreezing vs. IA³):**
   - *Question:* Can unfreezing only the final Transformer block or adding IA³ key/value multipliers ($<0.1\%$ params) restore verb routing without full model fine-tuning?
   - *Control:* Compare frozen LM, IA³-adapted LM, and unfrozen Layer 3 on the identical 600-sample dataset.
3. **Experiment E-3 (Language-Mediated Grounding — Training B):**
   - *Question:* Does supplying a natural language communicative prompt (e.g. `"I feel hungry, where is food?"`) activate pretrained attention pathways to route memory and entity information into the output?

---

## 15. MVP-0.6a Evaluation Audit & Confound Resolutions

A subsequent methodological audit (Milestone MVP-0.6a) identified critical confounds in the original MVP-0.6 evaluation protocols and documentation:

### 15.1 Target Pointer Accuracy Confound (Target Slot 1 Imbalance)
- **Observation:** In the procedural test split, target slot 1 accounted for **85.33%** (128/150) of all sample targets, with slot 0 (null/WAIT) accounting for **6.00%** (9/150). Slots 2+ accounted for only 8.67% of targets combined.
- **Empirical Baseline:** A trivial heuristic predicting `null_aware_nearest` (slot 0 if WAIT, else slot 1) achieves **91.33% target accuracy** without any model parameters or training.
- **Correction:** The original reported pointer accuracy of ~90.7%–91.3% was largely an artifact of distance-sorting aligning target entities into slot 1. When evaluated strictly on multi-entity scenes ($\ge 2$ perceived entities) or distractor robustness splits where targets are placed at non-nearest slots, true target pointing accuracy must be evaluated and macro-averaged across unique slot indices.

### 15.2 Memory Sensitivity & Counterfactual Shift Confound
- **Observation:** In MVP-0.6, memory ablation showed zero action difference ($\Delta_{\text{ablation}} = 0.0000$), yet counterfactual shift rate was reported as ~99%.
- **Methodological Flaw:** The original counterfactual metric counted *any* action change away from appetitive actions (`EAT`/`APPROACH`) as a counterfactual shift, even if the model fell back to arbitrary actions or stayed at `WAIT`.
- **Correction:** Paired prediction analysis under 4 controlled conditions (correct memory, ablated memory, outcome-inverted memory, shuffled memory) is required. Valid causal control requires:
  1. Directional shift specifically toward avoidance (`RETREAT`) on inverted memories;
  2. Monotonic probability rank ordering: $P(y \mid \text{correct}) > P(y \mid \text{no\_mem}) > P(y \mid \text{inverted})$.

### 15.3 Closed-Loop Memory Formation Disconnection
- **Observation:** Telemetry in MVP-0.6 reported 0 memories formed across closed-loop episodes.
- **Root Cause:** The `ClosedLoopEvaluator` instantiated an `EngramMemoryBank` but failed to invoke `SalienceCalculator` and `memory_bank.insert(...)` during the transition loop. No memories were ever written to the bank by construction.
- **Resolution:** Production salience calculation and engram formation are now integrated into every closed-loop transition, tracking both engrams written and engrams retrieved.

### 15.4 Cold-Start Exploration Policy & Infinite Inspection Loop
- **Observation:** In cold-start episodes where memory begins empty, the reference teacher policy repeatedly emitted `LOOK` for unknown items in reach. Because `LOOK` never consumed food or produced physiological changes, the creature starved at step 32 in an infinite inspection loop.
- **Resolution:** Implemented bounded exploratory sampling: an unknown entity in reach is inspected on first encounter (`LOOK`), and if still unknown and the creature remains hungry on the next encounter, the creature takes a cautious exploratory sample (`EAT`) to discover its nutritional affordance and record an engram.

### 15.5 De-Privileging Authorial Reward & Somatic Grounding
- In adherence to Project Mochi core invariants, exogenous simulator `reward` is classified as researcher telemetry rather than an organism-accessible signal. Future milestones establish endogenous drive deltas and a dedicated `discomfort` (nociception) physiological variable to ground negative conditioning in somatic homeostasis rather than authorial integers.

