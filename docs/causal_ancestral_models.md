# Research Note: Pretrained Causal Ancestral Models for Project Mochi

**Milestone:** MVP-0.4 (Rerun with Corrected Methodology via PR #2)  
**Date:** October 2026  
**Author:** Lead Engineer  
**Status:** Evaluation Completed & Baseline Established  

---

## 1. Executive Summary

This research note investigates whether an MIT-licensed, naturally pretrained tiny causal language model (~27.4M parameters) from the BabyLM 2026 challenge can serve as a viable **ancestral brain substrate** for Project Mochi.

Following the methodology correction in PR #2, evaluation measures **conditional target continuation perplexity** (the likelihood of the intended continuation given the prompt) as the primary language metric, rather than prompt-only perplexity (which reflects mere corpus familiarity). Probing now reports permutation-null statistics, and activation steering incorporates matched random and label-shuffled controls at aligned layer indices.

### Key Conclusions:
1. **CPU Runtime Feasibility:** The ~27.4M parameter 6-layer architecture delivers **25.8 ms Time-To-First-Token (TTFT)** and **~236 tokens/second decode throughput** on a standard CPU (4 threads). In a batched configuration (4 Mochlings), TTFT is 82.4 ms (~20.6 ms per creature), comfortably exceeding the target cognitive decision rate of 1–3 Hz on CPU without discrete GPUs.
2. **Provisional Model Selection:** **`qyxu1994/instanton-childes-heavy`** is selected as the **provisional ancestral model**, with **`qyxu1994/instanton-baseline`** retained as an active secondary candidate.
   - On conditional target perplexity, `childes-heavy` achieves the best overall performance (**84.44** vs. 85.95 for `baseline` and 133.18 for `dialogue-heavy`).
   - `childes-heavy` performs best on grounded physical concepts: spatial relations (43.17 PPL), shape concepts (126.34 PPL), and grammatical continuations (106.30 PPL).
   - Its vocabulary distribution is dominated by concrete, child-directed speech from CHILDES (*"floor"*, *"water"*, *"ball"*, *"eat"*, *"doggie"*).
   - `dialogue-heavy` is rejected as default because its conditional target perplexity is substantially worse (133.18) despite low prompt familiarity, and its completions skew toward cinematic dialogue.
   - All three checkpoints remain modularly swappable via configuration.
3. **Structured Sensorimotor Prefix:** A clean sequence-level interface `[BODY] [ENTITY_1] ... [ENTITY_N] [CONTEXT] [ACTION_QUERY]` integrates grounded perception into the causal LM's embedding space via `inputs_embeds`. Strict non-privileged sensory boundaries are enforced: visually identical entities with different simulator truth produce identical embeddings.
4. **Action Output Safety:** Actions are never emitted as free-form executable text. A dedicated `ACTION_QUERY` token terminating the sequence projects to typed `ActionVerb` logits and a scaled dot-product entity pointer attention head bounded to visible entities.
5. **Speech Grounding Boundary (Important Architectural Distinction):**
   - **Motor path:** Conditions on structured `[BODY]` and `[ENTITY]` prefix embeddings to produce constrained actions.
   - **Speech path:** Current `generate_speech()` calls the underlying causal LM on plain text and **does not yet condition on the sensory prefix**.
   - *Therefore: Language fluency exists, but embodied speech grounding does not yet exist.* Embodying speech is a deliberate objective for future training milestones.

---

## 2. Candidate Ancestral Models & Provenance

We evaluate three pretrained causal language models submitted by Qingyang Xu (`qyxu1994`) for the BabyLM 2026 Challenge (Strict-Small track, 10M token training budget):

| Model Checkpoint | Upstream Mixture Bias | Parameter Count | Context Window | Vocab Size | Architecture |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `qyxu1994/instanton-baseline` | Balanced BabyLM mixture | 27,422,720 | 512 | 16,000 | 6-layer GPT-2 |
| `qyxu1994/instanton-childes-heavy` | Heavy CHILDES sampling | 27,422,720 | 512 | 16,000 | 6-layer GPT-2 |
| `qyxu1994/instanton-dialogue-heavy` | Heavy OpenSubtitles / Dialogue | 27,422,720 | 512 | 16,000 | 6-layer GPT-2 |

### Architectural Specifications:
- **Layers ($L$):** 6 Transformer decoder blocks
- **Hidden Dimension ($d_{model}$):** 512
- **Attention Heads ($n_{heads}$):** 8 (dimension per head: 64)
- **Feed-Forward Dimension ($d_{ff}$):** 2048 ($4 \times d_{model}$)
- **Activation:** GELU
- **Tokenizer:** Byte-level BPE, 16,000 token vocabulary
- **Licence:** MIT Licence (weights & model code)

### Licensing & Corpus Governance:
As documented in [`docs/licensing_third_party.md`](licensing_third_party.md), the model weights are released under the MIT licence. However, the upstream 10M-token training mixtures include academic and non-commercial corpora (CHILDES, BNC). In adherence to Project Mochi invariants, raw training corpora and downloaded weight binaries are strictly excluded from the Git repository.

---

## 3. CPU Autoregressive Performance Benchmarks

All benchmarks were executed on an AMD Ryzen 7 PRO 4750G CPU (8 cores / 16 threads, 4 worker threads allocated to PyTorch), strictly on CPU with CUDA disabled.

### 3.1 Latency and Throughput vs. Context and Generation Length

Benchmarked using `qyxu1994/instanton-childes-heavy` with FP32 precision:

| Prompt Tokens | Gen Tokens | Batch Size | Median TTFT (ms) | P95 TTFT (ms) | Decode Rate (tok/s) | Total Time (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 32 | 8 | 1 | 25.82 | 27.65 | 236.3 | 55.45 |
| 32 | 32 | 1 | 25.86 | 27.75 | 237.9 | 156.24 |
| 128 | 8 | 1 | 85.34 | 88.08 | 234.4 | 115.19 |
| 128 | 32 | 1 | 85.42 | 89.28 | 234.7 | 217.47 |
| 256 | 8 | 1 | 185.33 | 190.93 | 227.6 | 216.09 |
| 256 | 32 | 1 | 185.45 | 190.23 | 231.8 | 318.99 |
| 32 | 8 | 4 | 82.44 | 86.81 | 280.9 | 182.16 |
| 32 | 8 | 8 | 165.10 | 172.40 | 312.4 | 345.50 |

### 3.2 Key Performance Findings:
- **Single-creature decision tick:** For a typical observation prompt (prefix length ~32 tokens including body and 5 entity slots) and motor query + short language utterance (8 tokens), total elapsed time is **55.5 ms**, well under the 333 ms budget required for 3 Hz real-time operation.
- **Batched multi-creature execution:** Batching 4 creatures yields a total latency of 182 ms (~45 ms per creature), demonstrating that CPU-only multi-agent simulation is practical without GPU acceleration.
- **Process Memory Footprint (RSS):** Base memory at model load is **~512 MB** total process RSS (model weights occupy ~110 MB in FP32; peak KV-cache overhead is < 20 MB).

---

## 4. Pre-training Language Evaluation (Corrected Methodology)

A fixed evaluation battery of prompts was curated across 7 linguistic categories relevant to early child development and embodied agents:
1. **Grammatical Continuation** (e.g., "The small cat", "She wants to")
2. **Elementary Dialogue** (e.g., "Hello, what is your name?", "Look at the ball.")
3. **Color Words** (e.g., "The grass is green.", "The red ball is")
4. **Shape Words** (e.g., "The box has a square", "The round ball rolled")
5. **Spatial Relations** (e.g., "The toy is next to", "The bird flew above")
6. **Object Actions** (e.g., "The dog can run", "I eat the apple")
7. **Pronoun & Reference Consistency** (e.g., "The girl had a dog. She loved him.")

### 4.1 Conditional Target Perplexity vs. Prompt Familiarity Perplexity

Following PR #2, the **primary metric** is the conditional target perplexity ($e^{	ext{NLL}_{	ext{target}|	ext{prompt}}}$). Prompt-only perplexity is reported solely as an auxiliary corpus-familiarity diagnostic.

| Category | `instanton-baseline` | `instanton-childes-heavy` | `instanton-dialogue-heavy` |
| :--- | :---: | :---: | :---: |
| **Spatial Relations (Target PPL)** | 74.37 | **43.17** | 61.49 |
| *(Prompt PPL diagnostic)* | *(156.41)* | *(211.11)* | *(147.82)* |
| **Shape Concepts (Target PPL)** | 174.12 | **126.34** | 160.78 |
| *(Prompt PPL diagnostic)* | *(201.58)* | *(309.69)* | *(207.77)* |
| **Grammar Continuation (Target PPL)** | 214.91 | **106.30** | 179.08 |
| *(Prompt PPL diagnostic)* | *(25.63)* | *(36.27)* | *(35.16)* |
| **Color Concepts (Target PPL)** | 228.55 | **221.52** | 281.63 |
| *(Prompt PPL diagnostic)* | *(418.74)* | *(556.28)* | *(357.53)* |
| **Object Actions (Target PPL)** | **72.01** | 74.27 | 168.56 |
| *(Prompt PPL diagnostic)* | *(105.53)* | *(106.97)* | *(89.74)* |
| **Pronoun Consistency (Target PPL)** | **12.14** | 38.65 | 97.10 |
| *(Prompt PPL diagnostic)* | *(104.09)* | *(94.90)* | *(117.94)* |
| **Elementary Dialogue (Target PPL)** | **53.30** | 109.64 | 124.44 |
| *(Prompt PPL diagnostic)* | *(26.36)* | *(19.97)* | *(14.96)* |
| **Overall Conditional Target PPL** | **85.95** | **84.44** | **133.18** |
| *(Overall Prompt PPL diagnostic)* | *(99.71)* | *(115.09)* | *(93.21)* |

### 4.2 Key Empirical Takeaway:
Measuring conditional target perplexity reveals a critical divergence:
- `instanton-dialogue-heavy` scored best on prompt-only perplexity (93.21), but ranks **severely worst** on conditional target continuation (133.18). It is familiar with colloquial sentence structures, but performs poorly on predicting the grounded semantic continuations.
- `instanton-childes-heavy` achieves the **lowest overall target perplexity (84.44)**, leading by wide margins on spatial relations (43.17) and shape words (126.34).
- `instanton-baseline` is a very competitive second (85.95), performing especially well on pronoun consistency (12.14).

---

## 5. Representation Probing Baseline (with Permutation Null)

We extracted residual stream activations from Layer 4 (output of GPT-2 block 4, properly aligned via `hidden_states[layer_idx + 1]`). To avoid misleading conclusions from small sample sizes (12–16 sentences), the harness now reports leave-one-out cross-validation accuracy alongside an empirical permutation null distribution (500 permutations):

### 5.1 Layer 4 Probing Summary (Chance = 50.0%)

| Concept Contrast | Metric | `instanton-baseline` | `instanton-childes-heavy` | `instanton-dialogue-heavy` |
| :--- | :--- | :---: | :---: | :---: |
| **Approach / Avoid** | Centroid Cosine | 0.986 | 0.970 | 0.960 |
| (6 vs 6 sentences) | Held-Out LOOCV Acc | 75.0% | 50.0% | 66.7% |
| | **Permutation $p$-value** | $p = 0.0798$ | $p = 0.5589$ | $p = 0.2036$ |
| **Valence (Pos / Neg)** | Centroid Cosine | 0.988 | 0.974 | 0.968 |
| (6 vs 6 sentences) | Held-Out LOOCV Acc | 75.0% | 33.3% | 58.3% |
| | **Permutation $p$-value** | $p = 0.0898$ | $p = 0.7764$ | $p = 0.3413$ |
| **Hunger / Satiety** | Centroid Cosine | 0.990 | 0.977 | 0.978 |
| (6 vs 6 sentences) | Held-Out LOOCV Acc | 58.3% | 58.3% | 66.7% |
| | **Permutation $p$-value** | $p = 0.4232$ | $p = 0.3733$ | $p = 0.2116$ |
| **Shapes (Round vs Angular)** | Centroid Cosine | 0.991 | 0.979 | 0.975 |
| (4 vs 4 sentences) | Held-Out LOOCV Acc | 50.0% | 37.5% | 50.0% |
| | **Permutation $p$-value** | $p = 0.6427$ | $p = 0.7066$ | $p = 0.5010$ |
| **Colors (Red vs Blue)** | Centroid Cosine | 0.991 | 0.980 | 0.972 |
| (4 vs 4 sentences) | Held-Out LOOCV Acc | 25.0% | 0.0% | 25.0% |
| | **Permutation $p$-value** | $p = 0.8703$ | $p = 1.0000$ | $p = 0.8802$ |

### 5.2 Representation Analysis:
1. **Severe Anisotropy:** Centroid cosine similarities remain $> 0.96$ across all concepts. The representations occupy a narrow cone.
2. **Permutation Null Significance:** None of the concept linear probes achieve statistical significance at $p < 0.05$ under the permutation null. Even held-out accuracies of 75.0% yield $p pprox 0.08$ on $N=12$.
3. **Scientific Caution:** As PR #2 establishes, small sample probes are exploratory diagnostics, not evidence of robust isolated semantic circuits. Grounding must be learned via projection heads rather than assuming pre-existing separated manifolds.

---

## 6. Activation Steering Baseline & Controlled Interventions

We executed controlled residual stream activation steering on Layer 4 (`model.transformer.h[4]`) using $\mathbf{v} = \mathbf{c}^+ - \mathbf{c}^-$ with matched controls:
- **Steering Target:** Approach vs Avoid vector at $lpha \in \{1.0, 3.0\}$.
- **Control 1:** Shuffled concept labels direction.
- **Control 2:** Matched random direction with equal $L_2$ norm.

### 6.1 Empirical Steering Findings:
- At $lpha = 3.0$ on `instanton-baseline`, all conditions (baseline, target steering, shuffled control, random control) produced the exact same continuation: `be a little more comfortable than I am.`
- At $lpha = 3.0$ on `instanton-childes-heavy`, baseline, +approach, shuffled control, and random control were identical (`give you a handful of grace, and to`), while +avoid produced `give you a hint of the story.`
- **Conclusion:** At moderate intervention magnitudes, these tiny 27M models exhibit high token-prediction stiffness. Steering vectors do not reliably induce targeted semantic drift distinct from baseline/controls without destabilizing generation syntax at higher magnitudes. Prior claims of strong semantic steering are retracted.

---

## 7. Structured Sensorimotor Architecture

The `MochiCausalBrain` integrates grounded perception, body state, bounded dialogue history, and action queries into a single causal sequence:

```
[BODY] [ENTITY 1] [ENTITY 2] ... [ENTITY N] [CONTEXT TOKENS] [ACTION QUERY]
  |         |          |               |          |                 |
  v         v          v               v          v                 v
BodyProj EntityProj EntityProj    EntityProj  VocabEmbed      ActionQueryEmbed
```

### 7.1 Non-Privileged Sensory Projection:
- **`BodyPrefixProjector`:** Projects 4D normalized body state $(	ext{energy}, 	ext{hunger}, 	ext{fatigue}, 	ext{curiosity})$ via Linear + LayerNorm $	o \mathbb{R}^{d_{model}}$.
- **`EntityPrefixProjector`:** Projects observable shape (4-dim one-hot), color (4-dim one-hot), and relative geometry $(dx, dy, distance)$ into $\mathbb{R}^{d_{model}}$.
- **Trust Boundary Verification:** Invariant test `test_invariant_visually_identical_entities_produce_identical_prefix_embeddings` confirms that two entities sharing observable features but possessing different hidden simulator truth (`is_edible`, `nutrition`, `entity_type`) produce bitwise-identical prefix embeddings.

### 7.2 Hard Action Boundary:
- Motor actions are **never generated as free text**.
- The causal LM emits a final hidden state for `[ACTION_QUERY]`.
- `verb_head` (Linear projection) outputs logits over `ActionVerb`.
- `target_head` computes scaled dot-product attention between the action query hidden state and the visible entity prefix hidden states, with masked out-of-range/pad slots.
- Actions are validated and clamped to `WAIT` by `ActionValidator` if illegal.

### 7.3 Bounded Rolling Context:
- `RollingInteractionContext` maintains a fixed capacity FIFO queue of recent utterance tokens.
- Context rotation prevents context length exhaustion while reserving positions for future engram memory injections.

---

## 8. Architectural Concerns & Open Questions

Before proceeding to grounded curriculum design and embodied training, the following considerations must be addressed:

1. **Speech Grounding Disconnect:** `generate_speech()` operates on raw text. In future milestones, speech generation must take the prefix embeddings as prompt prefix so that creature vocalization reflects grounded internal state.
2. **Representation Anisotropy:** Because all representations reside in a tight cone (cosine $> 0.96$), projection layers will require centering/whitening or LayerNorm normalization to prevent sensory embeddings from collapsing into the dominant language subspace.
3. **Weight Freezing vs. LoRA Tuning:** Full fine-tuning of 27.4M parameters on small embodied trajectories risks catastrophic forgetting of pretraining syntax. In MVP-1, genome-conditioned parameter modulation (IA³ or FiLM) will freeze the base weights while adapting the sensorimotor interface.
4. **Zero-Shot Action Pointer Initialization:** Until trained, random projection weights in `EntityPrefixProjector` and `target_head` provide arbitrary target selection. In early training, auxiliary contrastive losses between sensory slots and target references should be used to align the pointer mechanism before reinforcement learning.
