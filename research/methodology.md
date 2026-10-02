# Project Mochi — Research Methodology & Invariants

This document establishes the scientific standards, experimental boundaries, and reporting requirements for empirical research in Project Mochi. All contributors and coding agents must adhere strictly to these principles before drawing or publishing scientific conclusions.

---

## 1. Epistemic Trust Boundary

The core scientific premise of Project Mochi is grounded, non-omniscient artificial life. To maintain experimental validity, the perceptual and supervision boundary must be strictly enforced:

### 1.1 Permitted Model Inputs (Information State)
A learned controller (student model) may observe only legitimate, physical cues:
- **Observable Sensory Features:** Categorical shape, categorical color, and relative spatial geometry ($\Delta x, \Delta y, \text{distance}$) from creature perception;
- **Internal Physiological Drives:** Normalized continuous body state variables (energy, hunger, fatigue, curiosity);
- **Experienced Outcomes:** Physiological deltas ($\Delta \text{energy}, \Delta \text{hunger}, \text{reward}$) resulting from its *own* physically validated past actions;
- **Episodic Memories:** Engrams legitimately formed and retrieved from its internal memory bank;
- **Legitimate Dialogue:** Text tokens explicitly uttered in recent interaction context.

### 1.2 Prohibited Features (Simulator Truth)
The simulator layer retains complete ground truth for physics, auditing, and privileged oracle baselines. However, learned controllers must **never** receive:
- Semantic entity types (`EntityType.FOOD`, `EntityType.TOY`, `EntityType.OBSTACLE`);
- Affordance flags (`is_edible`, `is_movable`, `is_inspectable`);
- Nutritional or metabolic values;
- Entity names, IDs, or linguistic descriptors.

### 1.3 Target Leakage in Supervision
An omniscient supervision label leaks privileged simulator truth just as destructively as an omniscient input feature.
- Teacher policies generating training demonstrations must operate strictly on the creature's unprivileged information state.
- A teacher policy that consults `is_edible` or hidden nutrition creates an illicit shortcut, teaching the student to correlate observable noise with privileged labels.

---

## 2. Baseline Honesty

Every experimental evaluation must clearly distinguish between the following five categories:
1. **Privileged Heuristic / Oracle:** A hand-crafted reference policy with access to full ground truth or explicit rules. Serves as an upper bound, never as a "learned" creature capability.
2. **Learned Simple Baseline:** A non-transformer architecture (e.g. `SimpleMLPController`) trained on the identical inputs and training budget. Essential for testing whether language-model scale contributes any actual inductive value.
3. **Learned Causal Transformer:** The model under test (`MochiCausalBrain`), combining the ancestral LM with learned bridge or adapter modules.
4. **Untrained / Random Control:** The identical model architecture with randomly initialized weights (or frozen LM with random bridge), establishing the true baseline chance level.
5. **Controlled Ablations:** Systematically isolating individual components (e.g., zeroing memory tokens, shuffling entity slots, permuting labels).

*Rule: Never report performance in isolation without an untrained control and a simple non-transformer baseline.*

---

## 3. Frozen-Backbone Invariants

When an experiment claims that an ancestral language model is "frozen":
1. **Zero Gradients:** Every parameter $p \in W_{\text{ancestor}}$ must have `p.requires_grad = False`.
2. **Programmatic Assertion:** The trainer must iterate over `named_parameters()` and assert that no ancestral parameter requires gradients before optimizer creation.
3. **Bitwise Pre/Post Check:** An in-memory snapshot of all ancestral parameter tensors must be recorded before training, and verified via `torch.equal(t_before, t_after)` post-training.
4. **Cryptographic Fingerprint:** The SHA-256 checksum of the serialized ancestral weight tensors must be persisted in every bridge checkpoint.
5. **Plain-Text Language Invariance:** Evaluating the frozen model on the standard language benchmark (`mochi-eval`) before and after training must produce bit-identical conditional target perplexity.

---

## 4. Representation & Intervention Methodology

Lessons derived from earlier milestones (MVP-0.4 and MVP-0.5) must guide all representational probing and activation steering:
1. **Hidden State Layer Indexing:** In Hugging Face GPT-2 architectures, `hidden_states[0]` contains the initial token embedding output (prior to any Transformer block). The output of Transformer block $k$ ($0$-indexed) is located at `hidden_states[k + 1]`.
2. **Permutation Controls for Probes:** High probe accuracy on small datasets ($N < 500$) is easily achieved through linear memorization. All linear probes must be evaluated against a matched permutation null control (labels shuffled randomly).
3. **Matched Controls for Steering:** Activation steering vectors must be contrasted against matched random Gaussian directions and shuffled activation vectors of identical norm.
4. **Epistemic Modesty in Generation:** Qualitative continuations (e.g. model outputting words related to fruit) are suggestive anecdotes, not quantitative evidence of semantic specificity. Controlled likelihoods, probe accuracies, and statistical significance tests are required.

---

## 5. Dataset Split Discipline

To prevent shortcut learning and spurious generalization:
1. **Split by World Seeds, Not Rows:** Supervised training, validation, and test datasets must be generated from disjoint procedural world seeds and configurations. Randomly splitting individual rows from identical worlds leaks spatial templates and object configurations.
2. **Appearance-to-Outcome Randomization:** Across episodes and worlds, visual appearance (e.g., red circle) must not have a static mapping to food or harm. The outcome must vary across world seeds so that the agent is forced to condition on episodic memory.
3. **Slot Ordering Invariance:** Distance-sorted slots must be tested with distractors appearing both closer and farther than the target, ensuring that the model does not learn a trivial "always pick slot 1" shortcut.
4. **Held-Out Compositional Sets:** Training splits must exclude specific attribute combinations (e.g., `circle-yellow`, `square-red`) to explicitly evaluate zero-shot compositional binding at test time.

---

## 6. Claim Strength Hierarchy

All scientific statements in Project Mochi must be explicitly assigned a strength level:

| Strength Category | Definition | Required Evidence Standard |
| :--- | :--- | :--- |
| **Established** | Directly and repeatedly supported by reproducible empirical evidence across seeds and controls. | Controlled experiment with baselines, ablations, and passing regression tests. |
| **Supported** | Evidence is solid and reproducible, but scope or regime is bounded. | Replicated run with appropriate controls, though limited to specific hyperparameters or scales. |
| **Preliminary** | Observed under limited conditions, single-seed runs ($n=1$), or smoke evaluations. | Initial run data available; requires replication and broader parameter sweeps. |
| **Hypothesis** | Plausible mechanistic model or interpretation proposed to explain observations. | Grounded in architectural analysis, but pending a discriminating experiment. |
| **Contradicted** | Tested empirically and failed to produce the predicted outcome in the tested regime. | Controlled experiment where the model underperformed baselines or failed falsification criteria. |
| **Open** | Unresolved scientific question where evidence is conflicting or nonexistent. | Systematic comparative experiments have not yet been executed. |

---

## 7. Observation vs. Interpretation vs. Hypothesis

Experimental reporting must explicitly separate three cognitive levels:

- **Observation (Fact):** A verifiable, reproducible measurement.
  > *Example:* "In MVP-0.6, `MochiCausalBrain` achieved 34.7% verb accuracy and 90.7% target pointer accuracy on the test set, while `SimpleMLPController` achieved 95.3% verb accuracy and 95.3% target accuracy."
- **Interpretation (Analysis):** The deduction or synthesis drawn directly from comparing observations.
  > *Example:* "The frozen causal Transformer successfully learned dot-product pointer matching against entity prefixes, but failed to route continuous prefix information into the sequence terminus to alter the scalar verb logits."
- **Hypothesis (Prediction):** A testable conjecture proposed to explain the interpretation, to be tested by a future experiment.
  > *Example:* "The failure of verb routing is caused by self-attention weights being 100% frozen; introducing low-rank key/value modulation (IA³) in upper layers will allow continuous prefix signals to propagate into the terminus token."

*Rule: Never state an interpretation or hypothesis as an observation.*

---

## 8. Reusable Experiment-Report Template

All future milestone experiment reports (e.g. in `research/milestones/`) should follow this standardized template:

```markdown
# [Milestone / Experiment Title]

## 1. Research Question
What specific scientific question does this experiment test?

## 2. Hypotheses & Falsification Criteria
- Primary Hypothesis: [Explicit statement]
- Falsification Criterion: [What outcome will disprove this hypothesis?]

## 3. Repository & Model State
- Git Commit SHA: [Exact commit]
- Base Model / Checkpoints: [HF checkpoint names and weight hashes]
- Trainable Parameter Count: [Exact count and percentage]

## 4. Dataset & Splits
- Generator & Seed: [Details]
- Split sizes: [train / val / test / compositional / counterfactual]
- Provenance / SHA-256 Checksums: [File hashes]

## 5. Intervention & Training Configuration
- Optimizer, LR, Schedule, Batch Size, Epochs, Hardware, Wall-clock time.

## 6. Baselines & Controls
- Oracle / Heuristic:
- Simple Non-Transformer Baseline:
- Untrained / Random Control:

## 7. Metrics Definition
Mathematical definition of each reported metric.

## 8. Results
Complete empirical tables with verified numbers from run artifacts.
Note sample sizes and number of runs (e.g., n=1).

## 9. Ablations & Shortcut Checks
- Memory ablation delta:
- Counterfactual shift rate:
- Leakage invariance (affordance, order, ID):

## 10. Interpretation
- What this experiment establishes:
- What this experiment does NOT establish:

## 11. Limitations & Unresolved Questions
Known flaws, hyperparameter bounds, or missing evidence.

## 12. Claim Ledger Updates
Changes to claim status in `research/claims.md`.

## 13. Next Discriminating Experiment
What specific experiment distinguishes competing explanations for the observed results?
```
