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
