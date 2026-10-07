# Project Mochi — MVP-0.10 Milestone Report
## Consequential Sandbox & Language-Conditioned Motor Control

**Date:** October 4, 2026  
**Status:** Complete & Verified on CPU  
**Ancestral Model:** `qyxu1994/instanton-childes-heavy` (~27M parameters, frozen bit-identical)  
**Trained Bridge Checkpoint:** `checkpoints/grounding/childes_mvp010_bridge.pt`  
**Protocol Version:** `v1.2`  

---

## 1. Executive Summary & Milestone Objectives

The central achievement of **MVP-0.10** is bridging conversational language and physical embodiment inside a consequential, dynamic habitat without turning the Mochling into an ungrounded chatbot persona.

Prior to this milestone, the Mochling inhabited a static terrarium with limited distinct physical consequences and zero linguistic grounding. MVP-0.10 delivers:

1. **Pre-Training Language Ablation:** An empirical quantification of how dialogue tokens alter internal representations of the frozen ancestral LM prior to grounding.
2. **Consequential Sandbox Dynamics:**
   - **Useful Nest:** A homeostatic refuge providing 3x accelerated fatigue recovery during rest (`WAIT`).
   - **Autonomous Environmental Stimulus:** A slow (~0.31 m/s) wandering mote with physical boundary reflection.
   - **Event-Based Curiosity Redesign:** Replacement of continuous per-tick novelty saturation with event-driven discovery tracking (`seen_entity_ids`).
3. **Physical Action Vocabulary Expansion (`PUSH`):** Exactly one new physical action verb (`[LOOK, APPROACH, RETREAT, EAT, PUSH, WAIT]`), complete with reach affordance validation, displacement physics (~0.8 m), and engram outcome tracking.
4. **Language-Conditioned Motor Cognition + Experimental Speech:**
   - A validated dialogue input command (`SayCommand`, protocol v1.2) entering bounded rolling context.
   - Supervised referential-language grounding that causally conditions subsequent physical target choice.
   - An experimental autoregressive speech path from the multimodal embodied prefix via `SPEECH_QUERY`. MVP-0.10 does **not** train a next-token speech objective, so this path must not be described as a separately trained grounded speech policy.
5. **Breeding Architecture Design Spike:** A complete 32-gene structured genome design specification (`research/design/breeding-genome-v0.md`), with zero reproduction code implemented prior to Sol 6.1 review.

---

## 2. Pre-Training Language Ablation Findings

Before training any sensorimotor language bridge, we executed a rigorous matched-state ablation on the baseline model (`checkpoints/grounding/childes_mvp07b_bridge.pt`) using `scripts/ablate_language_baseline.py` (results stored in `research/ablation_language_baseline.json`).

### 2.1 Quantitative Representation Shift
Because GPT-2 uses absolute learned position embeddings, introducing dialogue tokens into `RollingInteractionContext` shifts the absolute sequence position of `ACTION_QUERY`, altering the final-layer representation:

| Utterance Tested | Mean Cosine Similarity to Baseline | Mean L2 Distance | $\Delta P(\text{target}=\text{red})$ | $\Delta P(\text{target}=\text{green})$ |
|---|---|---|---|---|
| *(No text baseline)* | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| `"red"` | 0.6633 | 26.9486 | -0.0320 | +0.0320 |
| `"green"` | 0.7583 | 22.9256 | +0.0029 | -0.0028 |
| `"look at red"` | 0.5701 | 30.6191 | -0.0306 | +0.0305 |
| `"look at green"` | 0.6380 | 28.1072 | +0.0646 | -0.0647 |

### 2.2 Core Scientific Takeaway
Pre-training text tokens perturb the hidden states substantially, but produce **zero semantic or directional motor alignment** ($\Delta P(\text{target}=\text{red} \mid \text{"red"})$ was actually negative). This confirmed that an explicit grounded social-language curriculum is scientifically required to teach the organism that spoken cues correspond to perceived physical entities.

---

## 3. Consequential Sandbox Mechanics

### 3.1 Useful Nest Refuge
- **Location:** Anchored at $(2.5, 2.5)\text{m}$ with radius $1.8\text{m}$.
- **Physiological Effect:** When a fatigued Mochling executes `WAIT` while inside the nest region, fatigue recovery is boosted by **3.0x** ($\Delta \text{fatigue} = -0.15$ vs $-0.05$ on open floor).
- **Perceptual Invariant:** The creature receives no privileged "you are in nest" brain bit. The nest is perceived as an ordinary environmental anchor entity, allowing the organism to learn spatial resting utility purely through physiological outcome feedback.

### 3.2 Autonomous Environmental Stimulus (`wandering_mote`)
- **Dynamics:** A slow, softly glowing entity moving at $0.20\text{--}0.35\text{ m/s}$ along a deterministic trajectory with elastic boundary bouncing.
- **Cognitive Invariant:** No scripted chase behavior. The Mochling perceives the mote through ordinary visual channels and decides autonomously whether to ignore, observe (`LOOK`), follow (`APPROACH`), or manipulate (`PUSH`).

### 3.3 Event-Based Curiosity Novelty Redesign
- **Problem in MVP-0.9:** Novelty reward was computed as $(+0.05 \times \text{number of visible uninspected items})$ on every cognitive tick, causing curiosity to saturate at 1.0 indefinitely.
- **MVP-0.10 Solution:** Transitioned to event-based novelty via `seen_entity_ids`. An entity awards novelty **once** upon initial perception. Remaining near familiar objects yields zero novelty, allowing natural curiosity decay ($0.02$ per tick) and creating a healthy exploration-rest cycle.

---

## 4. Physical Action Vocabulary Expansion: `PUSH`

The action vocabulary was expanded from 5 to 6 verbs:
$$\mathcal{V} = \{\text{LOOK},\; \text{APPROACH},\; \text{RETREAT},\; \text{EAT},\; \text{PUSH},\; \text{WAIT}\}$$

### 4.1 Physics and Affordances
- **Validation Rule:** `PUSH` is affordant only if the target entity is within reach distance ($\le 0.6\text{ m}$) and has `is_movable == True`.
- **Physical Displacement:** Successful execution displaces the target object by $0.8\text{ m}$ away from the Mochling along the line of contact.
- **Rejection Dynamics:** Pushing an immovable heavy obstacle (or wall) is rejected with `ActionStatus.REJECTED_NOT_MOVABLE`, causing no displacement, a modest energy expenditure, and a physical recoil animation in the frontend.
- **Outcome Delta & Memory Salience:** `ActionOutcome` records `displacement: float`. Displacing an object contributes to outcome salience, enabling episodic memory formation for physical interaction.

---

## 5. Language-Conditioned Motor Cognition & Experimental Speech

### 5.1 Protocol v1.2 Dialogue Interface
- **Command:** `{"command": "say", "text": "look at red"}` (length bounded to 128 characters).
- **Speaker Boundaries:** Formatted cleanly as:
  ```text
  Caretaker: look at red
  Mochi: red!
  ```
- **Context Management:** Maintained in `RollingInteractionContext` (bounded 128-token FIFO buffer). Stale dialogue naturally rolls off without cluttering permanent storage.

### 5.2 Experimental Embodied Speech Generation Architecture
Speech is generated through the same frozen ancestral LM using a dedicated `SPEECH_QUERY` token:
$$\mathbf{X}_{speech} = [\mathbf{e}_{body},\; \mathbf{e}_{entities},\; \mathbf{e}_{caretaker},\; \mathbf{e}_{working},\; \mathbf{e}_{memories},\; \mathbf{e}_{text},\; \mathbf{q}_{speech}]$$
Autoregressive sampling runs with $T=0.7$, $\text{top-}k=40$, and maximum 16 new tokens.

**Important limitation:** the MVP-0.10 `SensorimotorTrainer` optimizes only verb and target-pointer cross-entropy. There is no next-token language loss, and `SPEECH_QUERY` does not receive a supervised speech-training gradient. The generated text is therefore ancestral BabyLM generation conditioned on the grounded sensory projectors and dialogue context. This is an interesting experimental readout, not evidence that a grounded speech policy has been trained.

### 5.3 Illustrative BabyLM Speech Output Examples
Because the ancestor is a ~27M parameter language model trained on developmental CHILDES transcript corpora, the experimental generation path can produce toddler-like linguistic fragments. These examples are qualitative samples, not a speech-grounding evaluation:
- Input: `Caretaker: red` $\rightarrow$ Mochi: `look red.`
- Input: `Caretaker: see the star` $\rightarrow$ Mochi: `star blue!`
- Input: `Caretaker: green triangle` $\rightarrow$ Mochi: `the green.`
- Input: `Caretaker: hello little one` $\rightarrow$ Mochi: `what is that?`

No system-prompt persona or external LLM API is used. Output reflects the actual learned distribution of the embodied tiny ancestor.

---

## 6. Quantitative Evaluation & Verification Summary

### 6.1 Trained Bridge Metrics (`checkpoints/grounding/childes_mvp010_bridge.pt`)
Evaluated across matched 40-trial test sets on CPU:

| Metric | Target Gate | Evaluated Value | Status |
|---|---|---|---|
| **Pointing Target Delta** | $> +0.50$ | **+0.9897** | Passed |
| **Pointing Responsiveness** | $\ge 75.0\%$ | **100.0%** | Passed |
| **Touch Soothing Rate** | $\ge 75.0\%$ | **100.0%** | Passed |
| **Mean $\Delta P(\text{target}=\text{red} \mid \text{"red"})$** | $> +0.05$ | **+0.4310** (+43.1%) | Passed |
| **Mean $\Delta P(\text{target}=\text{green} \mid \text{"green"})$** | $> +0.05$ | **+0.4310** (+43.1%) | Passed |
| **Language Causal Directional Rate** | $\ge 70.0\%$ | **100.0%** | Passed |
| **Bridge Parameters Stored** | $< 1.0\text{M}$ | **836,103** | Passed |
| **Parameters Receiving MVP-0.10 Supervised Motor Loss** | $< 1.0\text{M}$ | **835,591** | Passed |
| **Speech Query Supervised by Next-Token Loss** | Must be reported honestly | **No** | N/A |
| **Ancestral Backbone Weight Drift** | $0.0$ (bit-identical) | **0.0** (sha256 preserved) | Passed |

### 6.2 Test Suite & In-Engine Validation
1. **Full Pytest Suite:** 132 passed, 4 xfailed (legacy exploration baselines), 0 failed across all milestones on CPU.
2. **In-Engine Godot Playtest Validator (`scripts/run_playtest_validation.sh`):**
   - TEST 1: Caretaker cursor follows mouse motion (Passed)
   - TEST 2: Drag red circle from A to B with backend position update (Passed)
   - TEST 3: Click-and-hold visible Mochling sets touch state (Passed)
   - TEST 4: Right-click yellow square sets pointed state and highlight (Passed)
   - TEST 5: Right-click empty ground clears pointed state (Passed)
   - TEST 6: Sequence tracking and stale snapshot reconciliation (Passed)
   - TEST 7: Caretaker supplies shelf drag-drop spawning (Passed)
   - TEST 8: Continuous locomotion without teleportation jumps (Passed)
   - TEST 9: Dialogue protocol + conditioned speech-generation plumbing (`say` command with speech bubble) (Passed)

