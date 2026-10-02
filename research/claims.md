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
- **Evidence:** CPU benchmark harness runs consistently at ~25–40 ms per cognitive forward pass on standard Linux CPU; memory retrieval operates in <100 µs for 256 engrams; process memory footprint is ~512 MB RSS, with ~110 MB FP32 model weights (total memory footprint was previously understated as <250 MB).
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
- **Evidence:** Achieved conditional target perplexity of 84.44 (vs 85.95 for `instanton-baseline`). `childes-heavy` showed markedly superior grounding on spatial relations (43.17 vs 74.37) and shape concepts (126.34 vs 174.12), whereas `instanton-baseline` was actually superior on elementary dialogue (53.30 vs 109.64) and pronoun consistency (12.14 vs 38.65). Childes-heavy is provisionally preferred for physical sensorimotor grounding, but does not dominate across dialogue or pronoun categories.
- **Scope:** Evaluated on the curated 14-prompt language sanity battery; does not evaluate full language distribution or formal BabyLM benchmark batteries.
- **Relevant Reports / Commits:** [`docs/causal_ancestral_models.md`](../docs/causal_ancestral_models.md), commit `fe423d8`.
- **Falsification Criteria:** Demonstration that another candidate checkpoint provides superior dialogue grounding and higher zero-shot task transfer without increased compute overhead.

### `CLAIM-004`: Linear Semantic Probing in Untrained Representations
- **Statement:** Linear probes on intermediate hidden layers of tiny (~27M) untrained or pre-grounded BabyLM checkpoints do not establish robust, isolated semantic directions for physical visual concepts.
- **Status:** **Supported**
- **Evidence:** Linear probes on binary shape (round vs angular) and color (red vs blue) concept contrasts did not reliably separate from permutation null controls once probe overfitting was penalized (LOOCV $p > 0.05$ across all concepts under 500 permutations).
- **Scope:** Evaluated on small synthetic prompt sets; does not rule out non-linear probing or rich contrastive probe designs.
- **Relevant Reports / Commits:** [`docs/causal_ancestral_models.md`](../docs/causal_ancestral_models.md), commit `fe423d8`.
- **Falsification Criteria:** Demonstration of a linear probing direction that generalizes zero-shot across varied grammatical syntactic frames significantly above permutation nulls ($p < 0.001$).

### `CLAIM-005`: Activation Steering Specificity
- **Statement:** Simple mean-difference activation steering on the frozen ~27M ancestral backbones does not produce semantically specific behavioural or lexical changes without disrupting language fluency.
- **Status:** **Supported** (in the linear addition regime)
- **Evidence:** Testing confirmed the negative claim: adding concept difference vectors directly to intermediate layer hidden states resulted in degenerate repetitive token loops or generic punctuation collapse rather than controlled concept steering.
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

## 4. Sensorimotor Grounding Claims (MVP-0.6 & MVP-0.6a)

### `CLAIM-007`: Frozen-LM Sensorimotor Grounding via Pure Linear Bridge
- **Statement:** A completely frozen 27M causal language model equipped with trainable linear prefix projectors and output heads can effectively learn full non-linguistic sensorimotor control (verb selection + target selection).
- **Status:** **Established / Supported** (in the linear-bridge, 100% frozen regime)
- **Evidence:** In MVP-0.6a, evaluation repair discovered that `MochiCausalBrain` had been evaluated offline with `memory_bank=None`, withholding retrieved memories. When evaluated with sample memories passed identically to `SimpleMLPController`, the bitwise-identical MVP-0.6 frozen checkpoints achieve **95.33% action accuracy / 96.00% verb accuracy / 99.33% pointer accuracy** (`instanton-childes-heavy`) and **96.00% action accuracy / 96.00% verb accuracy / 100.0% pointer accuracy** (`instanton-baseline`) on held-out test splits. On compositional held-out combinations, action accuracy reaches 91.33% and 86.67%.
- **Scope:** Evaluated on the multimodal prefix architecture (`[BODY] [ENTITIES] [MEMORIES] [ACTION_QUERY]`) with 100% frozen self-attention across 600 training samples.
- **Relevant Reports / Commits:** [`milestones/mvp-0.6a-evaluation-repair.md`](milestones/mvp-0.6a-evaluation-repair.md), [`results/mvp-0.6a/childes_heavy_repaired_metrics.json`](results/mvp-0.6a/childes_heavy_repaired_metrics.json), [`results/mvp-0.6a/baseline_repaired_metrics.json`](results/mvp-0.6a/baseline_repaired_metrics.json).
- **Falsification Criteria:** Demonstrating a curriculum or distribution where the frozen linear bridge fundamentally fails to route multimodal prefix representations into correct discrete action heads ($\le 50\%$ action accuracy) while a trainable backbone succeeds.

### `CLAIM-008`: Pointer vs. Verb Learning Asymmetry
- **Statement:** In the frozen causal LM bridge, spatial entity pointing is learned rapidly and accurately, while scalar action-verb selection fails to route effectively.
- **Status:** **Refuted as Evaluation Artifact**
- **Evidence:** The severe asymmetry reported in MVP-0.6 (90.7% pointer vs. 34.7% verb) was an artifact of evaluating verb selection without memory conditioning. With memories supplied, verb accuracy reaches **96.00%**, matching or exceeding target pointer accuracy across splits. Furthermore, pointer accuracy evaluation revealed a high baseline floor: trivial heuristic baselines (`always_slot_1` at 85.33%, `null_aware_nearest` at 91.33%) achieve high apparent accuracy due to slot sorting. However, `MochiCausalBrain` achieves **96.0%–100.0%** target accuracy on multi-entity distractor scenes, demonstrating true non-trivial selective attention.
- **Scope:** The apparent routing bottleneck was completely resolved once memory inputs were properly supplied during evaluation.
- **Relevant Reports / Commits:** [`milestones/mvp-0.6a-evaluation-repair.md`](milestones/mvp-0.6a-evaluation-repair.md), [`results/mvp-0.6a/summary_audit.json`](results/mvp-0.6a/summary_audit.json).
- **Falsification Criteria:** Demonstrating an experimental condition where pointer heads learn but verb heads consistently fail despite correct conditioning.

### `CLAIM-009`: Simple Learned Baseline Superiority
- **Statement:** A shallow non-transformer baseline (`SimpleMLPController`, 117k params) trained on the identical structured inputs and budget significantly outperforms the frozen 27M causal Transformer bridge on the sensorimotor task.
- **Status:** **Refuted / Contradicted**
- **Evidence:** With evaluation methodology repaired, `MochiCausalBrain` outperforms `SimpleMLPController` across all primary benchmarks:
  - Test Action Accuracy: **95.33% / 96.00%** (Causal LM) vs. **91.33%** (MLP).
  - Multi-Entity Target Accuracy: **96.0% / 100.0%** (Causal LM) vs. **72.0%** (MLP).
  - Distractor Robustness Target Accuracy: **96.0% / 100.0%** (Causal LM) vs. **84.0%** (MLP).
  - Macro-Averaged Target Accuracy: **90.00% / 100.00%** (Causal LM) vs. **66.82%** (MLP).
  The transformer's cross-attention mechanisms provide superior spatial routing in multi-entity environments.
- **Scope:** Evaluated on the structured 184-dimensional non-linguistic input space.
- **Relevant Reports / Commits:** [`milestones/mvp-0.6a-evaluation-repair.md`](milestones/mvp-0.6a-evaluation-repair.md), [`results/mvp-0.6a/mlp_repaired_metrics.json`](results/mvp-0.6a/mlp_repaired_metrics.json).
- **Falsification Criteria:** Demonstrating a non-transformer architecture of comparable scale that consistently outperforms the causal LM transformer across complex multi-entity tasks.

### `CLAIM-010`: Natural-Language Pretraining Advantage for Pure Sensorimotor Tasks
- **Statement:** Pretraining on natural human language provides a beneficial inductive bias for learning non-linguistic sensorimotor mappings over non-pretrained architectures.
- **Status:** **Open / Neutral**
- **Evidence:** Both `instanton-childes-heavy` and `instanton-baseline` achieve high sensorimotor performance (~95.3%–96.0% action accuracy). In closed loop, both models suffer identical continuous rollout compounding error (running out of energy at step 32 due to repeating `approach` at zero distance). Demonstrating a distinct benefit from pretraining requires controlled comparisons against a randomly initialized frozen transformer backbone.
- **Scope:** Non-linguistic sensorimotor control.
- **Relevant Reports / Commits:** [`milestones/mvp-0.6a-evaluation-repair.md`](milestones/mvp-0.6a-evaluation-repair.md).
- **Falsification Criteria:** Demonstrating that an untrained frozen causal transformer matches or exceeds language-pretrained backbones in convergence speed, sample efficiency, or out-of-distribution transfer.

### `CLAIM-011`: Parameter-Efficient Adaptation (IA³ / FiLM) is Required for Sensorimotor Grounding
- **Statement:** Parameter-efficient modulation of upper attention heads (e.g. IA³ or FiLM keys/values) is necessary to enable effective sensorimotor prefix routing in the causal LM.
- **Status:** **Refuted for Non-Linguistic Grounding; Retained as Hypothesis for Genetic Modulation (MVP-1)**
- **Evidence:** The hypothesis that frozen self-attention could not route continuous prefixes into discrete action choices was directly falsified: the pure linear bridge achieves 95.33%–96.00% action accuracy without any adapter weights, LoRA, IA³, or FiLM layers. However, parameter-efficient modulation remains the primary candidate architecture for heritable genetic traits in MVP-1.
- **Scope:** Non-linguistic sensorimotor routing.
- **Relevant Reports / Commits:** [`milestones/mvp-0.6a-evaluation-repair.md`](milestones/mvp-0.6a-evaluation-repair.md).
- **Falsification Criteria:** Demonstrating that genome-conditioned phenotypic variation cannot be realized via IA³/FiLM modulation layers.
