# Project Mochi — Living Scientific Claim Ledger

This ledger tracks the empirical claims, theoretical hypotheses, and established results of Project Mochi. Each entry maintains explicit evidence status, scope boundaries, and falsification criteria.

---

## Claim Taxonomy

Claims are classified according to the standard defined in [`methodology.md`](methodology.md):
- `Established`: Directly supported by reproducible, controlled empirical evidence.
- `Supported`: Evidence is strong and reproducible within a bounded scope.
- `Preliminary`: Initial observation ($n=1$ or limited exploration); requires replication.
- `Hypothesis`: Plausible theoretical explanation awaiting a discriminating experiment.
- `Contradicted`: Tested empirically and disproven within the tested regime.
- `Open`: Unresolved question; insufficient evidence to decide.

---

## 1. Computational & Infrastructure Claims

### `CLAIM-001`: CPU Runtime Feasibility
- **Statement:** The ~27M parameter causal language model architecture (BabyLM / GPT-2 small variant) is fully viable for interactive cognitive inference (1–3 ticks/sec) on commodity quad-core laptop CPUs without discrete GPU or CUDA acceleration.
- **Status:** **Established**
- **Evidence:** CPU benchmark harness runs consistently at ~25–40 ms per cognitive forward pass on standard Linux CPU; memory retrieval operates in <100 µs for 256 engrams; total memory footprint is <250 MB RAM.
- **Scope:** Bounded to sequence lengths $\le 128$ tokens and batch size 1. Does not claim high-throughput training feasibility on CPU.
- **Relevant Reports / Commits:** [`docs/causal_ancestral_models.md`](../docs/causal_ancestral_models.md), commit `0bd3268`, [`tests/test_cpu_runtime.py`](../tests/test_cpu_runtime.py).
- **Falsification Criteria:** An embodied cognitive tick requiring $>333\text{ ms}$ on standard laptop CPU hardware without GPU acceleration.

### `CLAIM-002`: Deterministic Simulation Reproducibility
- **Statement:** The 2D continuous physical world simulation, physiology engine, and action validation pipeline are 100% deterministic under fixed integer seeds.
- **Status:** **Established**
- **Evidence:** Automated integration tests confirm bit-identical trajectories across multi-step episodes under identical seeds, and divergent trajectories under distinct seeds.
- **Scope:** Determinism holds within identical OS/PyTorch versions; floating-point divergence across distinct CPU architectures is unstudied.
- **Relevant Reports / Commits:** [`tests/test_determinism.py`](../tests/test_determinism.py), commit `0bd3268`.
- **Falsification Criteria:** Any variation in simulation state, audited record, or engram storage when executing identical seed configurations.

---

## 2. Ancestral Language Model Claims

### `CLAIM-003`: Provisional Selection of `instanton-childes-heavy`
- **Statement:** `qyxu1994/instanton-childes-heavy` is the best provisional ancestral checkpoint among candidates, but is not definitively superior across all dimensions.
- **Status:** **Supported**
- **Evidence:** Achieved conditional target perplexity of 84.44 (vs 111.45 for `instanton-baseline`) and superior elementary dialogue / child-directed continuation, while `instanton-baseline` exhibited slightly lower target perplexity on simple spatial prompts (35.63 vs 43.17).
- **Scope:** Evaluated on the curated 14-prompt language sanity battery; does not evaluate full language distribution or formal BabyLM benchmark batteries.
- **Relevant Reports / Commits:** [`docs/causal_ancestral_models.md`](../docs/causal_ancestral_models.md), commit `fe423d8`.
- **Falsification Criteria:** Demonstration that another candidate checkpoint provides superior dialogue grounding and higher zero-shot task transfer without increased compute overhead.

### `CLAIM-004`: Linear Semantic Probing in Untrained Representations
- **Statement:** Linear probes on intermediate hidden layers of tiny (~27M) untrained or pre-grounded BabyLM checkpoints do not establish robust, isolated semantic directions for physical visual concepts.
- **Status:** **Supported**
- **Evidence:** Linear probes on 4-class shape and color concepts did not reliably separate from permutation null controls once probe overfitting was penalized.
- **Scope:** Evaluated on small synthetic prompt sets; does not rule out non-linear probing or rich contrastive probe designs.
- **Relevant Reports / Commits:** [`docs/causal_ancestral_models.md`](../docs/causal_ancestral_models.md), commit `fe423d8`.
- **Falsification Criteria:** Demonstration of a linear probing direction that generalizes zero-shot across varied grammatical syntactic frames significantly above permutation nulls ($p < 0.001$).

### `CLAIM-005`: Activation Steering Specificity
- **Statement:** Simple mean-difference activation steering on the frozen ~27M ancestral backbones does not produce semantically specific behavioural or lexical changes without disrupting language fluency.
- **Status:** **Contradicted** (in the linear addition regime)
- **Evidence:** Adding concept difference vectors directly to intermediate layer hidden states resulted in degenerate repetitive token loops or generic punctuation collapse rather than controlled concept steering.
- **Scope:** Tested with static linear steering addition; does not rule out contrastive steering, projection-clamping, or learned steering vectors.
- **Relevant Reports / Commits:** [`docs/causal_ancestral_models.md`](../docs/causal_ancestral_models.md).
- **Falsification Criteria:** A steering intervention that increases target concept continuation probability by $\ge 30\%$ while maintaining perplexity within $1.5\times$ of baseline.

---

## 3. Memory Subsystem Claims

### `CLAIM-006`: Episodic Persistence Across Context Resets
- **Statement:** Bounded in-process engram memory banks successfully preserve structured episodic experiences across complete working-context resets and correctly reinject them into causal prefix slots.
- **Status:** **Established** (Structural persistence only)
- **Evidence:** Automated integration test (`test_context_reset_experiment_demonstrates_episodic_persistence`) verifies that an organism experiencing an event, undergoing total working-memory purge, retrieves the engram upon re-encountering the stimulus.
- **Scope:** Strictly establishes structural persistence and cosine similarity retrieval; **does not** claim that the frozen causal Transformer naturally uses this memory to change its motor behavior.
- **Relevant Reports / Commits:** [`tests/test_memory.py`](../tests/test_memory.py), commit `fe423d8`.
- **Falsification Criteria:** Failure of the memory bank to retrieve the correct engram after context purge, or corruption of engram contents during serialization.

---

## 4. Sensorimotor Grounding Claims (MVP-0.6)

### `CLAIM-007`: Frozen-LM Sensorimotor Grounding via Pure Linear Bridge
- **Statement:** A completely frozen 27M causal language model equipped with trainable linear prefix projectors and output heads can effectively learn full non-linguistic sensorimotor control (verb selection + target selection).
- **Status:** **Contradicted** (in the linear-bridge, 100% frozen regime)
- **Evidence:** Across 6 epochs of AdamW training on 600 procedural samples, `MochiCausalBrain` achieved only 34.7% verb accuracy (childes-heavy) and 39.3% (baseline), resulting in an overall action accuracy of 28.0%–32.0%.
- **Scope:** Evaluated on the current multimodal prefix architecture (`[BODY] [ENTITIES] [MEMORIES] [ACTION_QUERY]`) with frozen self-attention.
- **Relevant Reports / Commits:** [`milestones/mvp-0.6-grounding.md`](milestones/mvp-0.6-grounding.md), commit `0bd3268`.
- **Falsification Criteria:** Demonstrating that hyperparameter tuning, longer training, or prefix normalization allows the 100% frozen linear bridge to achieve $\ge 80\%$ full action accuracy.

### `CLAIM-008`: Pointer vs. Verb Learning Asymmetry
- **Statement:** In the frozen causal LM bridge, spatial entity pointing (target selection via query-key dot products against entity states) is learned rapidly and accurately, while scalar action-verb selection fails to route effectively.
- **Status:** **Supported**
- **Evidence:** Target pointer accuracy reached **90.7%** (childes-heavy) and **91.3%** (baseline) across test splits, whereas verb selection accuracy plateaued at **34.7%** and **39.3%**, showing 0% accuracy on counterfactual and geometry sequencing subsets.
- **Scope:** Observed in both tested ancestral checkpoints on $n=1$ controlled comparative evaluation.
- **Relevant Reports / Commits:** [`milestones/mvp-0.6-grounding.md`](milestones/mvp-0.6-grounding.md), [`results/mvp-0.6/childes_heavy_metrics.json`](results/mvp-0.6/childes_heavy_metrics.json).
- **Falsification Criteria:** Demonstrating that verb selection can match or exceed target selection accuracy under the identical frozen architecture.

### `CLAIM-009`: Simple Learned Baseline Superiority
- **Statement:** A shallow non-transformer baseline (`SimpleMLPController`, 117k params) trained on the identical structured inputs and budget significantly outperforms the frozen 27M causal Transformer bridge on the current sensorimotor task.
- **Status:** **Established**
- **Evidence:** `SimpleMLPController` achieved **91.3% test action accuracy**, **90.0% compositional held-out accuracy**, and **+70.1% accuracy gain from episodic memory** ($\Delta_{\text{ablation}} = 0.701$), outperforming the frozen causal Transformer by over 60 percentage points.
- **Scope:** Evaluated on the structured 184-dimensional non-linguistic input space. Does not evaluate dialogue or natural-language comprehension tasks.
- **Relevant Reports / Commits:** [`milestones/mvp-0.6-grounding.md`](milestones/mvp-0.6-grounding.md), [`results/mvp-0.6/mlp_metrics.json`](results/mvp-0.6/mlp_metrics.json).
- **Falsification Criteria:** Demonstrating that the causal Transformer matches or exceeds the MLP's accuracy and memory sensitivity on this non-linguistic task.

### `CLAIM-010`: Natural-Language Pretraining Advantage for Pure Sensorimotor Tasks
- **Statement:** Pretraining on natural human language provides a beneficial inductive bias for learning non-linguistic sensorimotor mappings over non-pretrained architectures.
- **Status:** **Open** (Unproven, with current evidence leaning negative in the frozen regime)
- **Evidence:** The text-pretrained models failed to route continuous prefix vectors into action verbs, while the randomly initialized shallow MLP learned the mappings effortlessly. A controlled comparison against an untrained causal Transformer with the same bridge is required to isolate pretraining effects.
- **Scope:** Non-linguistic sensorimotor control; does not address language-mediated tasks (Training B).
- **Relevant Reports / Commits:** [`milestones/mvp-0.6-grounding.md`](milestones/mvp-0.6-grounding.md).
- **Falsification Criteria:** Demonstrating that a frozen language-pretrained LM achieves superior sensorimotor learning speed or generalization compared to an identically configured frozen random-weight Transformer.

### `CLAIM-011`: Parameter-Efficient Adaptation (IA³ / FiLM) is Required
- **Statement:** Parameter-efficient modulation of upper attention heads (e.g. IA³ or FiLM keys/values) is necessary to enable effective sensorimotor prefix routing in the causal LM.
- **Status:** **Hypothesis**
- **Evidence:** Theoretical deduction based on the failure of the 100% frozen attention mechanism and the success of the target pointer's direct bilinear query. Not yet directly tested empirically.
- **Competing Hypotheses:** Poor verb performance may instead be explained by:
  1. Suboptimal `ACTION_QUERY` token placement or initialization;
  2. Learning rate / optimizer mismatch between projectors and heads;
  3. Loss weighting imbalance between verb and target heads;
  4. Insufficient training budget (6 epochs);
  5. Inherent representational limitations of the ~27M BabyLM scale.
- **Relevant Reports / Commits:** [`milestones/mvp-0.6-grounding.md`](milestones/mvp-0.6-grounding.md).
- **Falsification Criteria:** Demonstrating that an architectural or hyperparameter change *without* parameter-efficient adaptation enables the frozen LM to achieve $\ge 80\%$ action accuracy.
