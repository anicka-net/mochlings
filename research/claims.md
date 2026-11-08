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
- **Status:** **Refined: Offline Representation Parity, Online Motor Collapse**
- **Evidence:** In MVP-0.7a, evaluating a fair Random Frozen Transformer Control (`GPT2Config`, 6 layers, 512 hidden dimension, randomly initialized frozen weights) across 3 seeds on an identical 1,408-sample training budget demonstrated that a linear bridge can fit static sensorimotor mappings even on random projections: mean test action accuracy reached **92.00% ± 3.92%** (with seed 123 reaching 96.00%), comparable to pretrained models. However, in continuous closed-loop autonomy, the random controls suffered severe motor degeneracy: seeds 42 and 456 collapsed into 100% passive `LOOK` loops (500/500 ticks, loop fraction 0.98), and seed 123 attempted only 20 approaches. In contrast, language-pretrained controllers (`childes-heavy`) exhibited active motor navigation (`approach`: 80, `look`: 420), demonstrating superior spatial motor intent. In MVP-0.7b, equipping `childes-heavy` and `baseline` with short-term working state and action validity masking enabled 100% exploratory competence and memory reuse rates in closed loop without passive collapse.
- **Scope:** Embodied sensorimotor control in 2D continuous ToyWorld.
- **Relevant Reports / Commits:** [`milestones/mvp-0.7-online-experience.md`](milestones/mvp-0.7-online-experience.md), [`milestones/mvp-0.7a-learned-mochling.md`](milestones/mvp-0.7a-learned-mochling.md), [`milestones/mvp-0.7b-working-state-exploration.md`](milestones/mvp-0.7b-working-state-exploration.md).
- **Falsification Criteria:** A randomly initialized frozen transformer backbone with matched training budget achieving equal or superior exploratory diversity, homeostatic competence, and active memory formation in closed loop.

### `CLAIM-011`: Parameter-Efficient Adaptation (IA³ / FiLM) is Required for Sensorimotor Grounding
- **Statement:** Parameter-efficient modulation of upper attention heads (e.g. IA³ or FiLM keys/values) is necessary to enable effective sensorimotor prefix routing in the causal LM.
- **Status:** **Refuted for Non-Linguistic Grounding; Retained as Hypothesis for Genetic Modulation (MVP-1)**
- **Evidence:** The hypothesis that frozen self-attention could not route continuous prefixes into discrete action choices was directly falsified: the pure linear bridge achieves 95.33%–96.00% action accuracy without any adapter weights, LoRA, IA³, or FiLM layers. However, parameter-efficient modulation remains the primary candidate architecture for heritable genetic traits in MVP-1.
- **Scope:** Non-linguistic sensorimotor routing.
- **Relevant Reports / Commits:** [`milestones/mvp-0.6a-evaluation-repair.md`](milestones/mvp-0.6a-evaluation-repair.md).
- **Falsification Criteria:** Demonstrating that genome-conditioned phenotypic variation cannot be realized via IA³/FiLM modulation layers.

---

## 5. Online Experience & Closed-Loop Dynamics Claims (MVP-0.7, MVP-0.7a, MVP-0.7b)

### `CLAIM-012`: Closed-Loop Distribution Shift Recovery via Boundary Augmentation and On-Policy Rollouts
- **Statement:** The compounding error deadlock (`APPROACH -> APPROACH` at zero distance) caused by absence of $\text{dist} < 0.50$ training data can be substantially reduced by targeted boundary state injection and DAgger-style on-policy disagreement collection without degrading offline holdout generalization.
- **Status:** **Supported**
- **Evidence:** Targeted boundary augmentation and on-policy rollout collection substantially reduced a specific zero-distance behavioural-cloning failure in MVP-0.7, but MVP-0.7a demonstrated that robust contact interaction still required additional working-state and exploration mechanisms. In MVP-0.7, injecting 120 boundary states ($\text{dist} \in [0.0, 0.25]$) and 2 rounds of policy rollouts broke the zero-distance deadlock across all controllers. Closed-loop survival rate increased from **0.00** to **1.00** across all 50-step episodes. For `instanton-childes-heavy`, repeated-action loop fraction dropped from **78.12%** to **46.00%** and max loop duration dropped from 27 to 18 ticks, while offline test action accuracy remained at **96.00%** (100.00% multi-entity target accuracy) with zero catastrophic forgetting.
- **Scope:** Bounded to 2D continuous navigation and interaction in ToyWorld.
- **Relevant Reports / Commits:** [`milestones/mvp-0.7-online-experience.md`](milestones/mvp-0.7-online-experience.md), [`milestones/mvp-0.7a-learned-mochling.md`](milestones/mvp-0.7a-learned-mochling.md), [`milestones/mvp-0.7b-working-state-exploration.md`](milestones/mvp-0.7b-working-state-exploration.md).
- **Falsification Criteria:** Failure of boundary state augmentation to prevent policy deadlocks in continuous environments under varied entity configurations.

### `CLAIM-013`: Grounded Online Episodic Plasticity from Physical Consequence Feedback
- **Statement:** An organism starting from a cold state can perceive novel objects, experience physical interaction rejections, form salience-weighted episodic engrams via a unified memory pipeline (`process_experience`), retrieve those engrams upon subsequent encounters, and alter future behavior to satisfy homeostatic drives.
- **Status:** **Established for Learned Neural Controller (`MochiCausalBrain`)**
- **Evidence:** In MVP-0.7b, with working interaction state parity, contact validity masking, and bounded exploration, the cold-start `MochiCausalBrain` (with 100% frozen ancestral transformer and empty initial memory bank) strictly passed all 6 Learned-Mochling acceptance criteria:
  1. Autonomously samples unknown object (`EAT yellow_square_rock` at contact, Tick 2);
  2. Experiences physical consequence (`rejected_not_edible`);
  3. Forms salience-weighted engram `eng_00000000`;
  4. Retrieves engram on subsequent steps (Tick 3);
  4. Retrieves engram on subsequent steps (Tick 3);
  5. Causal replay confirms directional suppression of `P(EAT)` by rejection memory in raw neural logits;
  6. Successfully reaches food (`red_circle_berry`), inspects (`LOOK`), consumes (`EAT`), and gains +0.45 nutrition, reducing hunger from 0.787 to 0.120. In Phase 2, generalizes zero-shot to novel entity IDs through content-addressed memory retrieval.
  *Scientific Qualification (Sol 6.1 Audit):* Behavioural avoidance in `MochiCausalBrain` is a combined result of (a) continuous neural memory prefix modulation (which shifts raw action logits) and (b) external action-selection gating (`is_known_harmful` suppresses exploratory sampling and permits fleeing via APPROACH from contact). The API explicitly supports decoupled evaluation via `memory_mode: ("full", "none", "neural_only", "gating_only")`.
- **Scope:** Episodic engram bank with cosine retrieval and linear multimodal prefix projection in `MochiCausalBrain`.
- **Relevant Reports / Commits:** [`tests/test_learned_mochling_mvp07b.py`](../tests/test_learned_mochling_mvp07b.py), [`tests/test_memory_ablations.py`](../tests/test_memory_ablations.py), [`results/mvp-0.7b/learned_mochling_trace.json`](results/mvp-0.7b/learned_mochling_trace.json), [`milestones/mvp-0.7b-working-state-exploration.md`](milestones/mvp-0.7b-working-state-exploration.md).
- **Falsification Criteria:** Inability of the trained neural controller to demonstrate directional policy shifts when comparing identical states with real self-generated memory versus ablated memory.

### `CLAIM-014`: Authoritative Science Core Decoupling in Interactive Embodiment
- **Statement:** An embodied artificial organism can be hosted in an interactive real-time game presentation tier (Godot 4) while maintaining 100% authoritative physical simulation, biological dynamics, and neural inference in an isolated Python science core without privileged-label leakage, without scripted animation cheats, and with sub-millisecond IPC latency.
- **Status:** **Established**
- **Evidence:** Delivered in MVP-0.8. `TerrariumServer` communicates over localhost TCP via line-delimited JSON (Protocol v1.0). Godot 4 renders procedural chibi phenotype and diegetic caretaker interactions at 60 FPS while Python executes `MochiCausalBrain` on CPU (~40 ms decision latency) at 2.5 Hz with 20 Hz continuous authoritative physics. Zero privileged simulator answer keys (`is_edible`, `nutrition`, `EntityType`) cross the IPC boundary. Real-time F1 science overlay and F2 engram card viewer confirm live neural logits, working interaction state, and episodic retrieval directly in the client.
- **Scope:** Godot 4 client + Python 3 server over localhost TCP.
- **Relevant Reports / Commits:** [`docs/playable_terrarium.md`](../docs/playable_terrarium.md), [`research/milestones/mvp-0.8-playable-terrarium.md`](milestones/mvp-0.8-playable-terrarium.md), [`tests/terrarium/`](../tests/terrarium/).
- **Falsification Criteria:** Any cognitive decision, affordance calculation, or physiological transition executed by the client rather than the authoritative backend, or simulator answer keys leaked across the protocol.

---

## 6. Caretaker Embodiment & Grounded Language Claims (MVP-0.8.2, MVP-0.10, MVP-0.10.2)

### `CLAIM-015`: Caretaker Embodiment and Grounded Referential Pointing
- **Statement:** A human caretaker can become an embodied sensory and physical agent within the Mochling's perception without privileged affordance overrides: pointing gestures enter the neural prefix as geometric continuous coordinates, causally redirecting attention and locomotion toward distant pointed targets across independently randomized held-out scenes.
- **Status:** **Established on Randomized Holdouts**
- **Evidence:** In MVP-0.10.2, on independently generated counterpoint holdouts pairing closer entity A (0.7–1.1 m) with distant entity B (1.8–2.6 m) under matched caretaker presence controls, `MochiCausalBrain` achieves **+0.4754** mean probability increase toward the distant pointed entity, **87.5%** directional pointing responsiveness, **82.5%** target selection shift rate, and zero privileged semantic leakage (`zero_semantic_leakage = True`).
- **Scope:** 2D continuous terrarium with structured `CaretakerPercept` vector in `SensoryEncoder`.
- **Relevant Reports / Commits:** [`mochi/grounding/caretaker_curriculum.py`](../mochi/grounding/caretaker_curriculum.py), [`tests/terrarium/test_caretaker_embodiment.py`](../tests/terrarium/test_caretaker_embodiment.py).

### `CLAIM-016`: Language-Conditioned Referential Motor Grounding
- **Statement:** Multimodal token sequences incorporating frozen ancestral BabyLM language tokens causally modulate physical target-selection distributions in the embodied motor head: color tokens ("red" vs "green") shift pointer probabilities toward matching perceived entities even when shape is independently decoupled and randomized.
- **Status:** **Established (Qualified: Supervised Referential Visual Routing)**
- **Evidence:** In MVP-0.10.2, across 40 randomized-shape trials holding prompt length constant ("Caretaker: red\nMochi:" vs "Caretaker: green\nMochi:"), color tokens produce **+0.4721** counterfactual probability shift, **100%** directional shift rate, **75.0%** target selection accuracy for red, and **95.0%** for green. This demonstrates referential visual attention routing without claiming general language understanding or an advantage from ancestral pretraining.
- **Scope:** Grounded multimodal transformer bridge with frozen BabyLM ancestor.
- **Relevant Reports / Commits:** [`mochi/grounding/social_curriculum.py`](../mochi/grounding/social_curriculum.py).

### `CLAIM-017`: Prefix-Conditioned Speech and Limited State Vocabulary
- **Statement:** A separately supervised neural body classifier chooses one of three first tokens; the prefix-conditioned frozen language model completes the corresponding body-state word.
- **Status:** **Supported (Qualified: Closed Three-Word Vocabulary; No Conversational Claim)**
- **Evidence:** The selected local 2026-10-10 checkpoint uses a 131-parameter body classifier with a closed first-step vocabulary (Hungry., Sleepy., Play.). Complete greedy words matched 36/36 fixtures per class on previously unused seeds 10301..10306, crossing two greetings and empty/one/three-turn synthetic histories. These 108 fixtures share six worlds and are not independent replications. Integration reused an independently trained classifier with zero new optimizer steps; every other parameter and all 28 plain-text target losses remained exact. The earlier full-vocabulary logit-bias mode failed Hungry acceptance (32/36) on an earlier reserved set, now development. The first word is selected entirely by the tiny classifier, so these results establish neither ancestral semantic understanding nor an advantage from language-model scale. Motor training excludes speech parameters. General conversation remains unestablished. See [the care report](results/terrarium-care-20261010/REPORT.md) for provenance and combined-runtime checks.
- **Scope:** Explicit local checkpoint installed in the caretaker MCP; published catalogue weights remain unchanged. Body-class labels are supervised using declared thresholds, with no runtime threshold-to-string rule or system-prompt roleplay. The first-token restriction is explicit; subsequent tokens use the frozen LM.
- **Relevant Reports / Commits:** [`mochi/brain/causal.py`](../mochi/brain/causal.py), [`mochi/terrarium/session.py`](../mochi/terrarium/session.py), [local care report](results/terrarium-care-20261010/REPORT.md).

### `CLAIM-018`: L0 language-system baseline (frozen checkpoints, measurement only)
- **Statement:** With the default checkpoint `mvp-0.11`, the runtime cannot speak: replies are ancestral continuations (`Hi!` → `]`, body questions loop). With `dialogue-20261011`, polar body questions are answered correctly, including fresh phrasings, but nothing about the perceived world is reported, no follow-up uses its opener, and text changes motor choice without any semantic direction.
- **Status:** **Supported (Qualified: one scene, effective n small)**
- **Evidence:** `docs/LANGUAGE-L0-AUDIT-20261107.md`; evidence files `artifacts/language-l0-20261107/audit-{mvp011,dialogue20261011}.json`. Body `state_directed` 16/24 for A1 (8/24 for fresh phrasings), object 0/16, action 0/16, outcome 0/16, greeting 8/8; post-mask verb TV mean 0.0135 (A1) / 0.000588 (A0) with no semantically correct direction; context chain 0/24 with a declared stoplist.
- **Qualification (2026-11-08 review):** the eight "held-out" seeds produce *one* world layout, so every per-seed rate is a repeat of a single scene and the effective sample size is the number of distinct answers, not the number of rows. Object/action claims are therefore single trials, not 16 independent ones.
- **Scope:** Measurement only; no runtime change, no training, no promotion. `CLAIM-003` (CPU feasibility) is unaffected.
- **Relevant Reports / Commits:** [`docs/LANGUAGE-L0-AUDIT-20261107.md`](LANGUAGE-L0-AUDIT-20261107.md), PR #44.

### `CLAIM-019`: L1 exploratory speech-adapter run (harness evidence, not a capability claim)
- **Statement:** A 140,544-parameter adapter on the existing speech modules can be trained inside one CPU hour on a frozen ancestor with bitwise-identical motor weights; the resulting answers partially generalise body content words to fresh wording, and do not report the perceived world.
- **Status:** **Preliminary (harness/feasibility only; dataset defective)**
- **Evidence:** `docs/LANGUAGE-L1-RESULTS-20261107.md`, `docs/LANGUAGE-CORRECTIONS-20261108.md`; `artifacts/language-l1-20261107/{training-report.json, eval-*.json}`. One run: 160 authored rows, 1,200 steps, 296 s, loss 4.29 → 0.038, frozen identity clean. Body fresh-wording conformance 24/32 vs 16/32 for `dialogue-20261011`; object 16/16 and attempt 16/16 but as constant strings; outcome 0/16; 53 % of answers self-repeat; utterance median 658 ms.
- **Qualification (2026-11-08 review):** the dataset contained 20 distinct supervision triples (6 distinct observations) and the evaluation produced 12 distinct answer strings, so the reported rates are repeats. Scene, attempt and outcome supervision had zero variance; follow-up rows carried no preceding turn; the adapter's file hash and the loaded artefact's hash differed (tensor-level equivalence established separately via content digest `941db496…`). No gate was met; nothing was promoted.
- **Scope:** Harness only (`0` `mochi/` files). Not evidence for or against any programme hypothesis; the falsifiable successor is specified in `docs/LANGUAGE-CORRECTIONS-20261108.md` §9.
- **Relevant Reports / Commits:** [`docs/LANGUAGE-L1-RESULTS-20261107.md`](LANGUAGE-L1-RESULTS-20261107.md), PR #44, commit `c7e8ea3`.
