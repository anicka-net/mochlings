# Research Note: Pretrained Causal Ancestral Models for Project Mochi

> **Methodology correction (post-MVP-0.4 review):** The first evaluation run
> scored perplexity on the prompt text itself rather than on the intended target
> continuation. Those published category/overall "perplexity" values therefore
> measure corpus familiarity, not task performance, pronoun consistency, or
> preference for the listed target. They must be rerun with the corrected
> conditional-target evaluator before model selection is treated as empirical.
>
> The first probing battery is also exploratory: color is currently a binary
> red-vs-blue contrast and shape is round-vs-angular, not four-class
> classification. Probe sets contain only 8-12 examples and now report a
> permutation null. Finally, steering vectors are now extracted and injected at
> the same GPT-2 block index; the original code had a one-block indexing
> mismatch. Previous qualitative steering claims should be treated as
> provisional until rerun with matched controls at each magnitude.

**Milestone:** MVP-0.4  
**Date:** October 2026  
**Author:** Lead Engineer  
**Status:** Evaluation Completed & Baseline Established  

---

## 1. Executive Summary

This research note investigates whether an MIT-licensed, naturally pretrained tiny causal language model (~27.4M parameters) from the BabyLM 2026 challenge can serve as a viable **ancestral brain substrate** for Project Mochi.

Rather than treating the artificial organism as an ungrounded conversational chatbot or training from scratch without language priors, Project Mochi seeks to evaluate whether naturalistic developmental language pretraining provides useful inductive biases for an embodied creature.

### Current conclusions:
1. **CPU Runtime Feasibility:** The ~27.4M parameter 6-layer architecture delivers **25.8 ms Time-To-First-Token (TTFT)** and **~236 tokens/second decode throughput** on the measured CPU configuration. CPU deployment remains plausible.
2. **Model Selection:** `qyxu1994/instanton-childes-heavy` remains a **qualitatively plausible candidate**, especially because of its child-directed corpus bias, but the original perplexity table cannot justify that choice. Re-run corrected target-conditional evaluation before treating the selection as empirical.
3. **Structured Sensorimotor Prefix:** A clean sequence-level interface `[BODY] [ENTITY_1] ... [ENTITY_N] [CONTEXT] [ACTION_QUERY]` integrates grounded perception into the causal LM's embedding space via `inputs_embeds`. Strict non-privileged sensory boundaries are enforced.
4. **Action Output Safety:** Actions are never emitted as free-form executable text. A dedicated `ACTION_QUERY` token projects to typed `ActionVerb` logits and a bounded visible-entity pointer.
5. **Speech Grounding Is Not Implemented Yet:** `generate_speech()` currently uses the underlying LM with plain text and bypasses BODY/ENTITY prefixes. Language fluency and embodied speech grounding must therefore be evaluated/trained separately.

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

## 4. Pre-training Language Evaluation

A fixed, reproducible evaluation battery of prompts was curated across 7 linguistic categories relevant to early child development and embodied agents:
1. **Grammatical Continuation** (e.g., "The small cat", "She wants to")
2. **Elementary Dialogue** (e.g., "Hello, what is your name?", "Look at the ball.")
3. **Color Words** (e.g., "The grass is green.", "The red ball is")
4. **Shape Words** (e.g., "The box has a square", "The round ball rolled")
5. **Spatial Relations** (e.g., "The toy is next to", "The bird flew above")
6. **Object Actions** (e.g., "The dog can run", "I eat the apple")
7. **Pronoun & Reference Consistency** (e.g., "The girl had a dog. She loved him.")

### 4.1 Original prompt-only perplexity comparison (NOT a task metric)

| Category | `instanton-baseline` | `instanton-childes-heavy` | `instanton-dialogue-heavy` |
| :--- | :---: | :---: | :---: |
| **Dialogue** | 26.36 | 19.97 | **14.96** |
| **Grammatical Continuation** | 25.63 | 36.31 | **25.26** |
| **Object Actions** | 99.41 | 108.64 | **89.70** |
| **Spatial Relations** | 134.46 | 179.92 | **132.84** |
| **Pronoun Consistency** | 98.42 | 94.90 | **72.19** |
| **Shapes** | 201.62 | 277.20 | **207.82** |
| **Colors** | 362.48 | 396.90 | **357.54** |
| **Overall Mean PPL** | 99.71 | 115.09 | **93.21** |

### 4.2 Qualitative Output & Grounding Suitability:
- **`instanton-dialogue-heavy`**: Shows lowest overall perplexity, particularly on movie/colloquial turns. However, completions tend toward adult narrative tropes ("*I'm not gonna leave you*", "*What are you doing here, detective?*").
- **`instanton-childes-heavy`**: Produces grounded, concrete completions aligned with physical infant/toddler environments ("*The ball rolled on the floor*", "*He eats the good food*", "*Look at the doggie*"). Pronoun consistency is robust on simple agent-referent pairs.
- **`instanton-baseline`**: Balanced, but shows intermediate characteristics without the concrete environmental focus of `childes-heavy`.

---

## 5. Representation Probing Baseline

We extracted residual stream activations from intermediate layers ($L=4$) across semantic contrast pairs relevant to Mochi physiology and perception:
- **Valence** (positive vs. negative emotional/evaluation tokens)
- **Approach / Avoid** (locomotor attraction vs. withdrawal)
- **Hunger / Satiety** (metabolic desire vs. fullness)
- **Colors** (binary red vs. blue sentence contrast in the current harness)
- **Shapes** (binary round vs. angular sentence contrast in the current harness)

### 5.1 Exploratory centroid cosine & binary mean-difference probe (LOOCV)

| Concept Dimension | Metric | `instanton-baseline` | `instanton-childes-heavy` | `instanton-dialogue-heavy` |
| :--- | :--- | :---: | :---: | :---: |
| **Valence** | Centroid Cosine | 0.980 | 0.963 | 0.966 |
| | Held-Out Probe Acc | **75.0%** | 50.0% | 41.7% |
| **Approach / Avoid** | Centroid Cosine | 0.980 | 0.961 | 0.963 |
| | Held-Out Probe Acc | **66.7%** | 50.0% | **66.7%** |
| **Hunger / Satiety** | Centroid Cosine | 0.986 | 0.978 | 0.977 |
| | Held-Out Probe Acc | 58.3% | 58.3% | **66.7%** |
| **Colors** | Centroid Cosine | 0.988 | 0.976 | 0.973 |
| | Held-Out Probe Acc | 12.5% | 12.5% | 12.5% |
| **Shapes** | Centroid Cosine | 0.989 | 0.979 | 0.977 |
| | Held-Out Probe Acc | **37.5%** | **37.5%** | **37.5%** |

### 5.2 Representation Analysis:
1. **Severe Anisotropy:** All models exhibit high baseline cosine similarity (~0.96–0.99) between activation vectors. The representation space occupies a narrow cone, a well-known characteristic of small causal language models.
2. **Linear Separability:** The tiny original probe sets produced 50–75% leave-one-out accuracies, but these results are too small to interpret without a permutation null and larger lexically controlled datasets. The corrected harness now reports that null.
3. **Color/Shape Diagnostic:** The original harness tests only red-vs-blue and round-vs-angular binary contrasts. Earlier references to four-class accuracy/chance were incorrect.

---

## 6. Activation Steering Baseline & Matched Controls

To test whether the residual stream contains causally efficacious semantic directions, we implemented an activation steering harness:
$$\mathbf{h}_l \leftarrow \mathbf{h}_l + \alpha \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$$
where $\mathbf{v} = \mathbf{c}^+ - \mathbf{c}^-$ is the difference of concept centroids at layer $l=4$.

### 6.1 Experimental Controls:
For every steering experiment, we compared:
1. **Target Concept Steering:** Direction $\mathbf{v}$ with magnitude $\alpha \in \{0.5, 1.0, 3.0, 5.0\}$.
2. **Random Matched Control:** Random unit vector $\mathbf{r} \sim \mathcal{N}(0, I)$ scaled to identical norm.
3. **Shuffled Control:** Difference vector computed with randomly shuffled concept labels.
4. **Multiple Prompt Templates:** Evaluating across neutral test prompts.

### 6.2 Interpretation status
The original steering run produced suggestive qualitative generations, but it did
not quantitatively establish semantic specificity. In addition, vector
extraction and injection used mismatched GPT-2 block indices. The corrected
harness aligns block indexing and evaluates shuffled plus multiple random
directions at every intervention magnitude. Any future specificity claim should
use a quantitative semantic scorer or blinded labels and compare the target
effect against the full matched-control distribution.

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
- **`BodyPrefixProjector`:** Projects 4D normalized body state $(\text{energy}, \text{hunger}, \text{fatigue}, \text{curiosity})$ via Linear + LayerNorm $\to \mathbb{R}^{d_{model}}$.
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
- Context rotation prevents context length exhaustion while reserving positions for future engram memory injections (MVP-2).

---

## 8. Architectural Concerns & Open Questions

Before proceeding to grounded curriculum design and embodied training, the following considerations must be addressed:

1. **Representation Anisotropy:**  
   Because all representations reside in a tight cone (cosine $> 0.96$), projection layers will require centering/whitening or LayerNorm normalization to prevent sensory embeddings from collapsing into the dominant language subspace.
2. **Tokenizer Boundary:**  
   The pretrained tokenizer has 16,000 byte-level BPE tokens. Future creature vocalizations or symbolic signals should utilize either a reserved token range or structured discrete acoustic indices rather than arbitrary English prose.
3. **Weight Freezing vs. LoRA Tuning:**  
   Full fine-tuning of 27.4M parameters on small embodied trajectories risks catastrophic forgetting of pretraining syntax. In MVP-1, genome-conditioned parameter modulation (IA³ or FiLM) will freeze the base weights while adapting the sensorimotor interface.
4. **Zero-Shot Action Pointer Initialization:**  
   Until trained, random projection weights in `EntityPrefixProjector` and `target_head` provide arbitrary target selection. In early training, auxiliary contrastive losses between sensory slots and target references should be used to align the pointer mechanism before reinforcement learning.
