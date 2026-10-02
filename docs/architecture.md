# Project Mochi: MVP-0 Architecture & Engineering Design

**Status:** Approved & Implemented for MVP-0  
**Author:** Lead Engineer  
**Date:** October 2026  

---

## 1. Executive Summary & Critical Review

Project Mochi is a spiritual successor to *Creatures* (1996), framed as an artificial-life simulation powered by tiny embodied Transformers rather than a roleplaying LLM driven by system prompts.

### 1.1 Critical Review of the Specification (`project_mochi_spec_v0.1.md`)

1. **Model Scaling vs. Simulation Throughput:**
   - *Spec position:* Target 30–50M parameter decoder Transformer with 8–10 layers, width ~512, GQA.
   - *Engineering critique:* While 30–50M is a sensible upper bound for rich sensorimotor pretraining, running a 50M parameter dense model per cognitive tick on CPU or in multi-agent test environments causes severe latency bottlenecks during test cycles and rapid iteration.
   - *Design decision:* For MVP-0, decouple the **architectural contract** from fixed hyperparameter scales. Implement a configurable `MochiTransformerBrain` (defaulting to a fast, lightweight 72,375 parameter configuration suitable for sub-millisecond CPU testing and deterministic simulation) while supporting scaling up to the 21.3M–50M parameter architecture via configuration flags without changing interface code. Also provide a deterministic `HeuristicBrain` stub to validate simulation dynamics in isolation.

2. **Perception Grounding vs. Language:**
   - *Spec position:* Perception must be grounded in structured sensory features rather than prose text (e.g. no "You see a red ball").
   - *Engineering refinement:* The simulator may retain semantic type and physical affordance truth for execution, audit logs, and explicitly privileged oracle baselines, but learned neural controllers must not receive answer-key fields such as `EntityType.FOOD`, `is_edible`, nutrition, or object names by default. The MVP-0 neural path encodes only shape, color, relative geometry, and body state. Useful affordances must therefore be learned from observable cues and outcomes.

3. **Strict Action Typing & Code Safety:**
   - *Spec position:* Constrained action tokens and separate target selection. Never execute model text as arbitrary commands.
   - *Engineering agreement:* Strict schema enforcement using Python `dataclasses` and `Enum` validations. The action space is strictly bounded to `(verb: ActionVerb, target_id: Optional[str])`. The simulation strictly validates preconditions (e.g., target visibility, proximity, affordance) and rejects or clamps invalid actions into no-ops (`WAIT`), logging the failure.

4. **Physiology as Autonomous Dynamics:**
   - *Spec position:* Explicit bodily states (energy, hunger, fatigue, curiosity/arousal) that evolve independently of linguistic narrative.
   - *Engineering agreement:* Physiology updates run on an explicit numerical state machine. The brain observes its body state as normalized features, but cannot directly write to its physiology.

5. **Scientific Logging & Epistemic Boundaries:**
   - *Spec position:* Maintain strict separation between world state, perceived state, internal body state, model inputs, proposed actions, executed actions, and outcomes. Never claim internal consciousness from behavioural outputs.
   - *Engineering agreement:* Every simulation step produces an auditable, serializable `StepRecord` tracking these seven dimensions separately.

6. **Deferred Systems (Scope Discipline):**
   - In accordance with the MVP-0 brief: No genetics/breeding, no LoRA/IA³ parameter modulation, no sparse engram memory banks, no multi-module global workspace competition, no free-form speech decoding, and no Godot UI dependencies. Clean interfaces are established so these can be dropped in at MVP-1 through MVP-5.

---

## 2. Architectural Boundaries (8 Subsystems)

```
+--------------------------------------------------------------------------+
|                            EXPERIMENT RUNNER                             |
|  - Controls episode loop, random seeds, and stepping                     |
+------------------------------------+-------------------------------------+
                                     |
                +--------------------+--------------------+
                |                                         |
                v                                         v
+-------------------------------+         +--------------------------------+
|       WORLD SIMULATION        |         |       PHYSIOLOGY ENGINE        |
| - Toy 2D continuous space     |         | - Energy, Hunger, Fatigue,     |
| - Entities (food, toys, etc.) |         |   Curiosity dynamics           |
| - Affordances & spatial state |         | - Autonomous metabolic rates   |
+---------------+---------------+         +---------------+----------------+
                |                                         |
                | (ground truth)                          | (body state)
                v                                         v
+--------------------------------------------------------------------------+
|                      SENSORY OBSERVATION & ENCODING                      |
| - Field of view & occlusion filtering                                    |
| - Neural slots: color, shape, relative position only                     |
| - Body drive normalization                                               |
+------------------------------------+-------------------------------------+
                                     | (model input tensors)
                                     v
+--------------------------------------------------------------------------+
|                               BRAIN MODEL                                |
| - Abstract interface: observe(observation) -> ProposedAction             |
| - MochiTransformerBrain: PyTorch Transformer encoder/decoder             |
| - HeuristicBrain: baseline deterministic rule policy                     |
+------------------------------------+-------------------------------------+
                                     | (proposed action)
                                     v
+--------------------------------------------------------------------------+
|                      ACTION VALIDATION & EXECUTION                       |
| - Validates verb and target_id against current affordances               |
| - Clamps / rejects illegal actions to WAIT                               |
| - Applies state transitions to World & Body                              |
+------------------------------------+-------------------------------------+
                                     |
                                     v
+--------------------------------------------------------------------------+
|                        SCIENTIFIC RECORDER & LOGS                        |
| - Discrete audit trail: world, perception, body, input, proposed,        |
|   executed, outcome                                                      |
+------------------------------------+-------------------------------------+
                                     |
                                     v
+--------------------------------------------------------------------------+
|                        HEADLESS DEMO / VISUALIZER                        |
| - Deterministic ASCII / text summary of episode ticks                    |
+--------------------------------------------------------------------------+
```

---

## 3. Core Data Schemas

### 3.1 Entities and World
- **Position:** `Vec2D(x: float, y: float)`
- **ShapeType:** `CIRCLE`, `SQUARE`, `TRIANGLE`, `STAR`
- **ColorType:** `RED`, `BLUE`, `GREEN`, `YELLOW`
- **EntityType:** `FOOD`, `TOY`, `CREATURE`, `OBSTACLE`
- **Affordances:** `is_edible: bool`, `is_movable: bool`, `is_inspectable: bool`, `nutrition: float`

### 3.2 Physiology State
- `energy: float` in `[0.0, 1.0]` (burns over time + movement, restored by food)
- `hunger: float` in `[0.0, 1.0]` (increases as energy depletes, decreased by food)
- `fatigue: float` in `[0.0, 1.0]` (accumulates on movement, recovers on wait/rest)
- `curiosity: float` in `[0.0, 1.0]` (arousal toward novel objects, decays when familiar)

### 3.2.1 De-Privileging Reward & Moving to Organism-Accessible Feedback
In classic reinforcement learning, an exogenous scalar `reward` is fed directly to the agent from an omniscient environment oracle. In Project Mochi artificial organisms, exogenous `reward` is treated strictly as an external authorial telemetry metric for the researcher, **not an endogenous signal accessible to the organism's brain**.

A biologically grounded artificial creature cannot directly "read" an exogenous reward meter. Instead, its learning and memory formation must be governed purely by:
1. **Interoceptive Physiological Deltas:** Real changes in endogenous bodily state:
   $$\Delta \text{energy}, \quad \Delta \text{hunger}, \quad \Delta \text{fatigue}, \quad \Delta \text{curiosity}$$
2. **Somatic Markers:** Immediate sensory outcomes of interaction (e.g. taste reception, mechanical resistance, metabolic relief).
3. **Homeostatic Equilibrium:** Drive satisfaction as the primary reinforcement mechanism.

While early prototypes (MVP-0 to MVP-0.6) used `reward` in the salience calculator and episodic outcome delta as a temporary scaffolding convenience, future milestones will progressively de-privilege this field until memory writing and behavioral adaptation are 100% endogenous.

### 3.2.2 Design Note: Future Nociception / Discomfort Variable
To replace negative authorial reward (e.g. `reward = -1.0` upon consuming poison or colliding with hazards) with an organism-accessible physiological mechanism, future milestones will introduce a dedicated bounded variable to `BodyState`:
- `discomfort: float` in `[0.0, 1.0]` (representing nociception, physical strain, or toxic malaise).

**Mechanics of Discomfort:**
- **Baseline:** Maintains a low basal level ($0.0$).
- **Triggers:** Spikes rapidly upon adverse physical events (ingesting toxins, thermal extremes, physical collision, or extreme energetic exhaustion).
- **Decay:** Decays gradually via autonomous somatic recovery dynamics.
- **Cognitive Influence:** A high `discomfort` delta ($\Delta \text{discomfort} > 0$) triggers high episodic memory salience and conditions aversive avoidance (e.g. `RETREAT`), grounding aversion in felt bodily trauma rather than an arbitrary negative integer from the simulator.

### 3.3 Action Schema
- `ActionVerb`: `LOOK`, `APPROACH`, `RETREAT`, `EAT`, `WAIT`
- `Action`:
  - `verb: ActionVerb`
  - `target_id: Optional[str]`

### 3.4 Scientific Step Record (Seven Epistemic Dimensions)
- `tick: int`
- `world_state: Dict[str, Any]` (all entities and true locations)
- `sensory_observation: Dict[str, Any]` (entities within sensory cone)
- `body_state: Dict[str, float]` (energy, hunger, fatigue, curiosity)
- `model_input: Dict[str, Any]` (slot tensors & drive vector representation)
- `proposed_action: Dict[str, Any]` (action requested by brain)
- `executed_action: Dict[str, Any]` (validated action executed by world)
- `outcome: Dict[str, Any]` (action status, delta energy, reward, events)

---

## 4. Model Architecture (PyTorch)

- **Input Slots:** Fixed capacity $N$ entity slots (observed entities sorted by proximity, padded/masked) + 1 body state token.
- **Entity Embedding (learned-controller trust boundary):**
  - Shape embedding $\in \mathbb{R}^{d/4}$
  - Color embedding $\in \mathbb{R}^{d/4}$
  - Spatial projection of observable $(dx, dy, distance)$ into the remaining entity width
  - **Excluded from neural input:** semantic `EntityType`, edibility, nutrition, movability, inspectability, and object name
  - Fused via linear projection and LayerNorm $\to \mathbb{R}^{d}$.
- **Body Embedding:**
  - Linear projection of $(\text{energy}, \text{hunger}, \text{fatigue}, \text{curiosity}) \in \mathbb{R}^{4} \to \mathbb{R}^{d}$ + LayerNorm.
- **Backbone:**
  - Multi-layer Transformer Encoder with self-attention across entity slots and body token.
  - This is intentionally a reactive, memoryless MVP-0 embodiment baseline. It is retained as an ablation and is not assumed to be the eventual causal language-capable ancestral Mochling brain.
- **Output Heads:**
  - `verb_head`: Linear projection from body token (slot 0) to logits over `ActionVerb`.
  - `target_slot_head`: Linear score projection over entity tokens + scalar parameter for `None` target.
- **Parameter Configurations:**
  - *Fast / Test Default:* $d=64$, $L=2$, $H=4$, $d_{ff}=128$ $\to$ **72,327 parameters**.
  - *Target Scale:* $d=512$, $L=8$, $H=8$, $d_{ff}=1536$ $\to$ **21,293,063 parameters** (~21.3M parameters).

---

## 5. Milestone Checklist for MVP-0

- [x] **Milestone 0:** Architecture critique, design document, and Git repo initialization.
- [x] **Milestone 1:** Repository structure, packaging, dependencies, `.gitignore`, `README.md`, `AGENTS.md`.
- [x] **Milestone 2:** Strongly-typed domain schemas (world geometry, entities, physiology, actions).
- [x] **Milestone 3:** Deterministic 2D toy world simulation with autonomous physiology updates.
- [x] **Milestone 4:** Sensory encoding pipeline (perceptual filtering, tensor slot construction).
- [x] **Milestone 5:** Brain interfaces: `HeuristicBrain` (baseline) and `MochiTransformerBrain` (PyTorch).
- [x] **Milestone 6:** Action validation and dispatch engine with strict safety clamps.
- [x] **Milestone 7:** Scientific audit recorder with 7-dimension tracking and JSONL serialization.
- [x] **Milestone 8:** Experiment runner and deterministic headless episode demo.
- [x] **Milestone 9:** Comprehensive test suite covering determinism, action safety, physiology, perception, and integration.
- [x] **Milestone 10:** Final documentation, clean commit history, and completion report.

---

## 6. Hard Architectural Invariant: CPU-Only Gameplay & Runtime

> Project Mochi may use GPU acceleration for training and development experiments, but the distributed game/runtime must function without CUDA or any discrete GPU. GPU support is an optional acceleration path only.

### 6.1 Design Targets & Hardware Budget
- **Baseline Hardware Target:** Standard modern 4-core laptop, 8 GB system RAM, integrated graphics (no discrete GPU).
- **Cognitive Decision Rate:** ~1–3 Hz per active creature. Idle or sleeping creatures run on event-driven / lower frequency ticks.
- **Throughput Target:** A standard quad-core CPU should sustain 1 active Mochling at $\ge 1$ decision/sec, and multiple Mochlings via batched inference (batch size 4–8) or staggered execution.
- **Memory Budget:** Bounded RAM footprint; model weights and KV states must comfortably reside within system memory without swap pressure.

### 6.2 Implementation Invariants
- `MochiTransformerBrain` explicitly parameterizes `device=torch.device("cpu")`.
- Batch encodings and forward tensors are bound to the controller's configured device.
- Model persistence (`save_weights`, `load_weights`) defaults to `map_location="cpu"`.
- Automated tests and CI run strictly on CPU without CUDA dependencies.

---

## 7. Causal Ancestral Brain Architecture (`MochiCausalBrain`)

Introduced in MVP-0.4, `MochiCausalBrain` incorporates pretrained causal language models (~27.4M parameter 6-layer GPT-2 from BabyLM 2026) as an ancestral substrate for embodied artificial life:

### 7.1 Unified Sequence Prefix Structure
The causal model operates over a unified token embedding sequence constructed via `inputs_embeds`:
```
[BODY] [ENTITY 1] [ENTITY 2] ... [ENTITY N] [ROLLING CONTEXT TOKENS] [ACTION QUERY]
```
1. **`[BODY]` Token:** Projected from normalized body drives $(\text{energy}, \text{hunger}, \text{fatigue}, \text{curiosity}) \in \mathbb{R}^4 \to \mathbb{R}^{d_{model}}$ via `BodyPrefixProjector`.
2. **`[ENTITY i]` Tokens:** Projected from observable shape (4-dim one-hot), color (4-dim one-hot), and relative spatial geometry $(dx, dy, \text{distance}) \in \mathbb{R}^{11} \to \mathbb{R}^{d_{model}}$ via `EntityPrefixProjector`. Crucially, privileged simulator truth (`is_edible`, `nutrition`, `entity_type`, names) is strictly excluded.
3. **`[ROLLING CONTEXT]` Tokens:** Pretrained vocabulary token embeddings representing recent interaction/dialogue history managed by `RollingInteractionContext`.
4. **`[ACTION QUERY]` Token:** Dedicated learned query embedding position that gathers causal self-attention across body, sensory entities, and context tokens.

### 7.2 Constrained Action Head & Pointer Mechanism
Actions are strictly non-textual:
- **`verb_head`:** Linear projection from the final hidden state of `[ACTION_QUERY]` to categorical logits over `ActionVerb`.
- **`target_head`:** Scaled dot-product attention between the `[ACTION_QUERY]` representation and the visible `[ENTITY i]` representations, masked for valid visible entity slots.
- **Safety Clamp:** The emitted `Action(verb, target_id)` passes through the simulation's `ActionValidator` and is clamped to `WAIT` if physically unaffordant or out of range.

---

## 8. Pre-Grounding Evaluation & Benchmarking Tooling

Project Mochi provides a dedicated evaluation suite for measuring pretrained causal models prior to embodied grounding:

- **`mochi-causal-benchmark`:** Measures CPU autoregressive generation latency (median and p95 TTFT, decode throughput tokens/sec) and process RSS across batch sizes and prompt lengths.
- **`mochi-eval`:** Evaluates token perplexity across a curated 7-category battery (dialogue, grammar, colors, shapes, spatial relations, actions, pronouns).
- **`mochi-probe`:** Extracts intermediate residual activations ($L=4$) and evaluates linear separability (LOOCV) and centroid cosine geometry across semantic concept pairs.
- **`mochi-steer`:** Executes residual stream activation steering with matched controls (random direction, label shuffle, varying magnitudes).

---

## 9. Multiscale Mind Architecture: Separation of Timescales

A mature Mochling organism integrates cognition, adaptation, and state across five fundamentally distinct temporal layers:

$$\mathcal{M} = W_{\text{ancestor}} + \Delta W_{\text{genome}} + \Delta W_{\text{life}} + M_{\text{episodic}} + C_t$$

### 9.1 Species / Ancestral Knowledge ($W_{\text{ancestor}}$)
- **Nature:** Pretrained 6-layer causal language model (~27.4M parameters) containing language fluency, semantic structure, physical/spatial priors, and developmental inductive biases.
- **Timescale:** Evolutionary / phylogenetic (immutable across an individual's lifetime).
- **Rule:** **Zero online SGD on $W_{\text{ancestor}}$ during gameplay.** The pristine ancestral checkpoint is permanently preserved as a frozen reference for ablations, regression testing, and semantic preservation.

### 9.2 Genetic Cognitive Phenotype ($\Delta W_{\text{genome}}$)
- **Nature:** Inherited, evolvable cognitive modulation vector. Modulates attention persistence, novelty seeking, social approach, global workspace ignition thresholds, physiological receptor sensitivity, and consolidation tendencies.
- **Implementation (Future):** Genome-conditioned IA³ scaling vectors, FiLM modulation, or coordinates in a low-rank adapter basis.
- **Rule:** Inherited and mutated across generations; **not** an autobiographical memory store.

### 9.3 Working State / Working Memory ($C_t$)
- **Nature:** Transient, fast-fading operational state active within the current cognitive tick.
- **Contents:** Current sensory observations, internal body drives, attended entities, bounded recent dialogue tokens (`RollingInteractionContext`), and global workspace contents.
- **Rule:** Bounded and evanescent; disappears upon context reset or tick turnover unless consolidated into episodic memory. Never an unbounded chat history.

### 9.4 Episodic Memory / Engrams ($M_{\text{episodic}}$)
- **Nature:** Sparse, content-addressable episodic memory traces formed from salient single experiences without mutating neural weights.
- **Capacity:** Bounded CPU bank (256–1024 traces per organism).
- **Lookup:** Exact CPU tensor cosine similarity matching against perceptual/physiological cues.
- **Rule:** Provides one-shot learning (e.g. remembering that a specific red berry caused intense nausea or satiety) that survives working context resets.

### 9.5 Slow Lifetime Learning ($\Delta W_{\text{life}}$)
- **Nature:** Acquired personal procedural and semantic knowledge distilled from repeated episodic consolidation (e.g. discovering that "blue round things generally relieve hunger").
- **Implementation (Future):** Low-rank fast weights, tiny lifetime adapters, or associative prototype memory.
- **Rule:** Never applies unconstrained SGD to the full causal LM.

### 9.6 Physiology & Transient Activation Modulation
- **Nature:** Autonomous biological state machine (`energy`, `hunger`, `fatigue`, `curiosity`).
- **Modulation:** Fast transient steering affecting decision thresholds and drive urgency. Independent of linguistic narrative and distinct from episodic memory.

### 9.7 Global Workspace: Implicit vs. Explicit Retrieval Paths
Memory retrieval supports two operational pathways:
1. **Implicit Path:** Retrieved memories weakly modulate attention scores, familiarity metrics, action likelihoods, and affective tendencies without entering explicit reportable state.
2. **Explicit Path:** High-salience memories win competition for workspace access, entering language context, deliberate planning, and verbal recall.

### 9.8 Sleep & Consolidation Dynamics
Sleep is an explicit computational phase executing deterministic consolidation:
1. **Redundancy Merging:** Candidate traces require both similar retrieval cues and compatible action/outcome polarity. Similar-looking experiences with conflicting outcomes must remain distinct.
2. **Reinforcement:** Similarity lookup itself is pure and does not strengthen memory. Future explicit rehearsal/workspace use may reinforce a trace; high-salience traces may be marked `CONSOLIDATED`.
3. **Decay & Pruning:** Unused traces decay exponentially; traces falling below prune thresholds are deleted.
4. **Distillation (Future):** Distills recurring episodic associations into slow lifetime adapters ($\Delta W_{\text{life}}$).

### 9.9 Salience Evaluation & Memory Formation
Engrams are written selectively, never on every tick:
$$S = w_{\text{drive}} \cdot |\Delta\text{drive}| + w_{\text{outcome}} \cdot \text{outcome} + w_{\text{novelty}} \cdot \text{novelty} + w_{\text{social}} \cdot \text{social}$$
Only events exceeding threshold ($S \ge 0.25$) trigger engram formation with logged, auditable reasons. The calculator already accepts novelty/social/surprise inputs, but the current MVP-0.5 episode runner supplies only drive and action-outcome signals; the remaining channels are intentionally not claimed as active yet.

### 9.10 Prediction Error & Surprise
Auxiliary predictors estimate expected sensory and physiological outcomes; prediction error provides an intrinsic surprise signal driving salience and curiosity while strictly respecting non-privileged perception boundaries.

### 9.11 Darwinian Inheritance Boundaries
- **Inherited:** Ancestral species weights ($W_{\text{ancestor}}$), cognitive genotype ($\Delta W_{\text{genome}}$), and consolidation rate parameters.
- **Non-Inherited:** Episodic engrams ($M_{\text{episodic}}$), rolling dialogue context ($C_t$), autobiographical identity, and lifetime adapters ($\Delta W_{\text{life}}$). Hatchlings start with pristine individual memory banks.

---

## 10. Architectural Boundary: Speech Path vs. Motor Path

The `MochiCausalBrain` currently exhibits an intentional and documented separation:
1. **Motor Action Path:** Strictly conditioned on grounded non-linguistic prefixes (`[BODY]`, `[ENTITY]`, `[MEMORY]`) and emits constrained typed actions (`ActionVerb`, entity pointer).
2. **Speech Path:** `generate_speech()` executes autoregressive generation on text prompts without conditioning on the sensorimotor prefix.
> **Key Finding:** *Language fluency exists, but embodied speech grounding does not yet exist.* Future training phases will explicitly bridge this boundary so creature vocalizations emerge from grounded internal state.

---

## 11. Episodic Memory Subsystem (MVP-0.5 Implementation)

- **`Engram` Schema (`mochi.memory.engram`):** Explicit dataclass separating normalized retrieval key (15 dims), structured content vector (23 dims: 11 perception + 4 body + 5 verb + 3 outcome), and lifecycle metadata.
- **`EngramMemoryBank` (`mochi.memory.bank`):** Bounded CPU-first tensor memory bank supporting $O(N)$ vectorized similarity retrieval, passive decay, and sleep consolidation.
- **`MemoryPrefixProjector` (`mochi.memory.projector`):** Projects retrieved engrams into $\mathbb{R}^{d_{model}}$ as dedicated `[MEMORY]` prefix slots with learned slot bias.
- **Multimodal Sequence Layout:**
  `[BODY] [ENTITY 1 ... N] [MEMORY 1 ... K] [ROLLING CONTEXT] [ACTION QUERY]`
- **Context-Reset Persistence:** The integration test verifies that episodic traces survive complete working-context purges, are retrieved again, and enter dedicated causal prefix slots. Meaningful behavioural influence is deliberately not claimed until the memory projector/action bridge is trained.

---

## 12. Future Training Roadmap

- **Training A — Frozen-Backbone Motor Grounding:** Freeze $W_{\text{ancestor}}$. Train body projector, entity projector, action query embed, verb head, and entity pointer on synthetic simulator transitions.
- **Training B — Multimodal / Semantic Grounding:** Align grounded perceptual representations with human linguistic concepts while anchoring to natural language distributions to prevent catastrophic forgetting.
- **Training C — Embodied Speech:** Condition speech generation directly on `[BODY]`, `[ENTITY]`, and `[MEMORY]` prefix embeddings without system-prompt roleplay.
- **Training D — Limited Backbone Adaptation:** Parameter-efficient low-rank adaptation (LoRA / IA³) of upper Transformer layers under continuous regression evaluation against the ancestral benchmark battery.
- **Training E — Lifetime Learning:** Introduce individual plastic lifetime adapters ($\Delta W_{\text{life}}$) driven by sleep consolidation replay.

---

## 13. Future Genome Architecture Compatibility

Future genomic modulation will parameterize individual variations without overwriting memories:
$$\Delta W_{\text{genome}} = \sum_i g_i B_i$$
The low-dimensional inherited vector $\mathbf{g}$ modulates receptor sensitivity, memory write thresholds, and consolidation rates, while jointly seeding the reaction-diffusion visual coat phenotype.

---

## 14. Sensorimotor Grounding Subsystem (MVP-0.6 Architecture)

### 14.1 Information-Limited Teacher Policy (`mochi.grounding.teacher`)
The reference teacher policy operates strictly on an unprivileged information state:
- Observable sensory cues (shape, color, relative distance/angle);
- Internal body drives (energy, hunger, fatigue, curiosity);
- Legitimate episodic memories retrieved from past interactions.
The policy strictly respects the architectural trust boundary: no access to `EntityType`, `is_edible`, nutrition values, or simulator answer keys.

### 14.2 Procedural Curriculum & Split Discipline (`mochi.grounding.dataset`)
Generates balanced, procedural worlds with randomized appearance-to-outcome mappings across 6 curriculum families:
1. `body_conditioned`: Varying physiological drive combinations (hunger, fatigue, satiation).
2. `geometry_sequencing`: Varying relative distances and approach-vs-eat thresholds.
3. `memory_conditioned`: Useful vs harmful vs absent memory conditioning.
4. `distractor_robustness`: Visual target selection amidst distractors with distance-sorted slot permutations.
5. `compositional_held_out`: Generalization across unseen shape-color pairings.
6. `counterfactual`: Paired contrast worlds verifying that outcome memory flips action decisions.

### 14.3 Frozen-Backbone Training Architecture (`mochi.grounding.trainer`)
- All parameters of the ancestral language model ($W_{\text{ancestor}}$) are strictly frozen (`requires_grad = False`).
- Programmatic assertions and bitwise tensor equality (`torch.equal`) guarantee zero parameter drift before and after training.
- Checkpoints persist only the 811,526 trainable bridge parameters (`BodyPrefixProjector`, `EntityPrefixProjector`, `MemoryPrefixProjector`, `action_query_embed`, `verb_head`, `target_query_proj`, `target_entity_proj`, `null_target_logit`) along with the SHA-256 fingerprint of the ancestral backbone.

### 14.4 Shallow Baseline Controller (`mochi.grounding.baselines`)
The `SimpleMLPController` serves as a non-transformer scientific control. It processes the identical structured 184-dimensional sensory and memory inputs through a 2-layer MLP (117,774 parameters) into verb and pointer heads, enabling direct attribution of cognitive capabilities between linguistic and non-linguistic substrates.

### 14.5 Empirical Findings & Full Research Report
Empirical evaluation reveals a distinct asymmetry in the fully frozen causal LM: target pointer scoring trains rapidly (>90% accuracy), but terminus verb selection plateaus at 35–39%, whereas the simple MLP baseline achieves 91.3% test action accuracy and a +70.1% accuracy gain from episodic memory.

For complete empirical metrics, closed-loop telemetry, ablation tables, and analysis of competing hypotheses, refer to the full research report:
- **Experiment Report:** [`research/milestones/mvp-0.6-grounding.md`](../research/milestones/mvp-0.6-grounding.md)
- **Claims Ledger:** [`research/claims.md`](../research/claims.md)
- **Methodology & Invariants:** [`research/methodology.md`](../research/methodology.md)


