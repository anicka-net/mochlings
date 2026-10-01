# Project Mochi: MVP-0 Architecture & Engineering Design

**Status:** Approved for MVP-0  
**Author:** Lead Engineer  
**Date:** October 2026  

---

## 1. Executive Summary & Critical Review

Project Mochi is a spiritual successor to *Creatures* (1996), framed as an artificial-life simulation powered by tiny embodied Transformers rather than a roleplaying LLM driven by system prompts.

### 1.1 Critical Review of the Specification (`project_mochi_spec_v0.1.md`)

1. **Model Scaling vs. Simulation Throughput:**
   - *Spec position:* Target 30–50M parameter decoder Transformer with 8–10 layers, width ~512, GQA.
   - *Engineering critique:* While 30–50M is a sensible upper bound for rich sensorimotor pretraining, running a 50M parameter dense model per cognitive tick on CPU or in multi-agent test environments causes severe latency bottlenecks during test cycles and rapid iteration.
   - *Design decision:* For MVP-0, decouple the **architectural contract** from fixed hyperparameter scales. Implement a configurable `MochiTransformerBrain` (defaulting to a fast, lightweight ~200k–500k parameter configuration suitable for sub-millisecond CPU testing and deterministic simulation) while supporting scaling up to the 50M parameter architecture via configuration flags without changing interface code. Also provide a deterministic `HeuristicBrain` stub to validate simulation dynamics in isolation.

2. **Perception Grounding vs. Language:**
   - *Spec position:* Perception must be grounded in structured sensory features (color, shape, position, affordances) rather than prose text (e.g. no "You see a red ball").
   - *Engineering agreement:* This is an essential architectural invariant. World state must be emitted as strongly-typed numeric and categorical tensors (entity slots), embedded via categorical embedding tables and continuous linear projections.

3. **Strict Action Typing & Code Safety:**
   - *Spec position:* Constrained action tokens and separate target selection. Never execute model text as arbitrary commands.
   - *Engineering agreement:* Strict schema enforcement using Python `dataclasses` / `Enum` validations. The action space is strictly bounded to `(verb: ActionVerb, target_id: Optional[str])`. The simulation strictly validates preconditions (e.g., target visibility, proximity, affordance) and rejects or clamps invalid actions into no-ops (`WAIT`), logging the failure.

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
| - Structured slot vectors (color, shape, relative position, affordance)  |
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
- **ShapeType:** `CIRCLE`, `SQUARE`, `TRIANGLE`
- **ColorType:** `RED`, `BLUE`, `GREEN`, `YELLOW`
- **EntityType:** `FOOD`, `TOY`, `CREATURE`, `OBSTACLE`
- **Affordances:** `is_edible: bool`, `is_movable: bool`, `is_inspectable: bool`

### 3.2 Physiology State
- `energy: float` in `[0.0, 1.0]` (burns over time + movement)
- `hunger: float` in `[0.0, 1.0]` (inverse of energy / digestion curve)
- `fatigue: float` in `[0.0, 1.0]` (accumulates on movement, clears on wait)
- `curiosity: float` in `[0.0, 1.0]` (arousal toward novel objects)

### 3.3 Action Schema
- `ActionVerb`: `LOOK`, `APPROACH`, `RETREAT`, `EAT`, `WAIT`
- `Action`:
  - `verb: ActionVerb`
  - `target_id: Optional[str]`

### 3.4 Scientific Step Record
- `tick: int`
- `world_state: Dict[str, Any]` (all entities and true locations)
- `perceived_entities: List[PerceivedEntity]` (entities in sensory cone)
- `body_state: BodyState`
- `model_input: Dict[str, Any]` (slot tensors & drive vector)
- `proposed_action: Action`
- `executed_action: Action`
- `action_status: str` (`EXECUTED`, `REJECTED_OUT_OF_RANGE`, `REJECTED_UNAFFORDABLE`, etc.)
- `outcome: Dict[str, Any]` (delta energy, reward, events)

---

## 4. Model Architecture (PyTorch)

- **Input Slots:** Fixed capacity $N$ entity slots (observed entities padded/masked) + 1 body state slot.
- **Entity Embedding:**
  - Shape embedding $\in \mathbb{R}^{d}$
  - Color embedding $\in \mathbb{R}^{d}$
  - Affordance projection $\in \mathbb{R}^{d}$
  - Relative displacement $(dx, dy, distance)$ projection $\in \mathbb{R}^{d}$
  - Summed / fused into single slot token $\in \mathbb{R}^{d}$.
- **Body Embedding:**
  - Linear projection of $(\text{energy}, \text{hunger}, \text{fatigue}, \text{curiosity}) \in \mathbb{R}^{4} \to \mathbb{R}^{d}$.
- **Backbone:**
  - Multi-layer Transformer Encoder/Decoder with self-attention across entity slots and body token.
- **Output Heads:**
  - `verb_head`: Linear projection to logits over `ActionVerb` enum.
  - `target_head`: Cross-attention / dot-product pointer head over input entity slots to select target entity ID.
- **Safety Guarantee:** Target selection is strictly bounded to indices of valid perceived entities or `None`.

---

## 5. Milestone Checklist for MVP-0

- [x] **Milestone 0:** Architecture critique, design document, and Git repo initialization.
- [ ] **Milestone 1:** Repository structure, packaging, dependencies, `.gitignore`, `README.md`, `AGENTS.md`.
- [ ] **Milestone 2:** Strongly-typed domain schemas (world geometry, entities, physiology, actions).
- [ ] **Milestone 3:** Deterministic 2D toy world simulation with autonomous physiology updates.
- [ ] **Milestone 4:** Sensory encoding pipeline (perceptual filtering, tensor slot construction).
- [ ] **Milestone 5:** Brain interfaces: `HeuristicBrain` (baseline) and `MochiTransformerBrain` (PyTorch).
- [ ] **Milestone 6:** Action validation and dispatch engine with strict safety clamps.
- [ ] **Milestone 7:** Scientific audit recorder with 7-dimension tracking and JSONL serialization.
- [ ] **Milestone 8:** Experiment runner and deterministic headless episode demo.
- [ ] **Milestone 9:** Comprehensive test suite covering determinism, action safety, physiology, perception, and integration.
- [ ] **Milestone 10:** Final documentation, clean commit history, and completion report.
