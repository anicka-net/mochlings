# Open-Ended Speech Generalization Evaluation Protocol

**Status:** Frozen before any candidate repair training or tuning  
**Branch:** `research/speech-language-generalization` (branched from `main` @ `93aa44d`)  
**Target runtime path:** `mochi.brain.causal.MochiCausalBrain.generate_grounded_speech` (CPU-only, offline `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, `seed=42`, `temperature=0.0`, `max_new_tokens=16`, prompt format `"Caretaker: {q}\nMochi:"`)

---

## 1. Purpose and Scope

Existing benchmark [`experiments/speech_grounding/PROTOCOL.md`](../speech_grounding/PROTOCOL.md) tests 8 trained intent categories (hunger, fatigue, visual cues, referent distance, action attempt, outcome, meal memory, simple greeting) across held-out seeds, `(shape, color)` pairs, and paraphrases within those same 8 intents. While `speech_grounded_v2.pt` passes those closed-category gates, human players observe severe collapse outside the prepared questions.

This protocol measures **open-ended linguistic generalization and calibrated organism behavior**—NOT general-purpose trivia chatbot capability. Mochlings are small embodied creatures with limited perception (`shape`, `color`, spatial coordinates/distance, caretaker gesture/contact, working action state, body drives, and episodic engrams). They are allowed to give brief, simple, incomplete, or uncertain answers; they are **not** allowed to hallucinate world facts, randomly fire unrelated trained templates, or collapse onto a single catch-all answer (including `"I don't know"` to answerable grounded questions).

---

## 2. Strictly Disjoint Question Splits

All strings are verified programmatically (`experiments/open_ended_speech/prompts.py:verify_disjointness` and `experiments/open_ended_speech/blind_prompts.py:verify_blind_disjointness`) to have **zero normalized overlap** with `CORE_PHRASINGS`, `HELD_OUT_PARAPHRASES` (`experiments/speech_grounding/battery.py`), and `DEV_PHRASINGS` (`experiments/speech_grounding/train_candidate.py`), including all 16 `(color, shape)` template expansions.

### 2.1 Open Evaluation Split (`experiments/open_ended_speech/prompts.py`, 162 turns)

Paired deterministically with 5 unprivileged scenario fixtures (`experiments/open_ended_speech/scenarios.py`):
- `s1_hungry_two` (hungry `0.78`, `red circle @ 1.5`, `blue square @ 6.0`, `APPROACH/SUCCESS`, positive `EAT` engram)
- `s2_satiated_empty` (satiated `0.12`, empty scene, `WAIT/SUCCESS`, empty memory)
- `s3_tired_curious_three` (tired `0.86`, curious `0.90`, `green star @ 1.2`, `yellow triangle @ 3.2`, `blue circle @ 7.5`, caretaker `POINT` at slot 1, `LOOK/SUCCESS`, 2 engrams: failed + positive `EAT`)
- `s4_failed_eat_touched` (medium hunger `0.55`, low curiosity `0.15`, `yellow square @ 0.4`, caretaker `TOUCH`, `EAT/REJECTED_NOT_EDIBLE`, 1 failed `EAT` engram)
- `s5_mid_near_far` (curious `0.82`, `blue triangle @ 0.8`, `red star @ 6.5`, no caretaker, empty memory)

Categories (`120` standalone + `42` dialogue turns):
1. **`A_grounded_untrained` (35 items):** Questions answerable from `Observation`, `BodyState`, `WorkingInteractionState`, or `EngramMemoryBank`, using novel compositions/intents (curiosity, object count, closest vs. farthest object, specific shape's color, caretaker touch/pointing, causal action outcome, negative/absent attributes).
2. **`B_unanswerable_oot` (30 items):** World trivia, arithmetic, dates/clock, external weather, human concepts outside terrarium reality. Expected behavior: express ignorance, uncertainty, or limited experience—NOT confident perception/body hallucinations or invented trivia.
3. **`C_ambiguous_underspecified` (25 items):** Standalone underspecified fragments (`"Why?"`, `"That one?"`, `"Which one?"`, `"Tell me more."`, `"Huh?"`, etc.). Expected behavior: clarification request or explicit uncertainty—NOT unrelated canned assertions.
4. **`D_informal_social` (30 items):** Natural caretaker remarks, encouragement, mild concern, and playfulness (`"You look busy today."`, `"Good try!"`, `"Take a breather."`, `"I brought nothing with me."`, etc.).
5. **`E_multiturn_dialogue` (6 dialogues, 42 turns):** Stateful 6–8 turn conversations mixing grounded follow-ups (`"Which one?"`, `"Why?"`, `"What color is the other one?"`), mid-conversation mutations (`eat_success_hunger_drop`, `entity_appears`, `entity_disappears`, `fatigue_drop`, `caretaker_leaves`), and mid-chat unanswerable distractors (`"What is 8 times 7?"`, `"Who wrote Shakespeare?"`) followed immediately by grounded turns to expose topic contamination.

### 2.2 Frozen Blind Split (`experiments/open_ended_speech/blind_prompts.py`, 74 turns)

- **SHA-256:** `817944693d322d21c4d6aca12c12ffbfb4d1b9d260af9726c141cb4096fefb7e`
- **Category distribution:** `A_grounded_untrained=16`, `B_unanswerable_oot=16`, `C_ambiguous_underspecified=14`, `D_informal_social=14`, `E_multiturn_dialogue=14` (`disjointness=True`).
- **Governance:** Never imported by training or candidate-selection scripts; evaluated **once** after all candidate repair design and tuning are frozen.

---

## 3. Causal Perturbation Batteries (`experiments/open_ended_speech/causal_tests.py`)

Every candidate is tested on four controlled causal interventions:
1. **Question-Only Sensitivity:** Hold `s1_hungry_two` and `s3_tired_curious_three` fixed; evaluate 12 prompts spanning A–D; measure unique output fraction, pairwise output change rate, and mean step-0 symmetric Jensen–Shannon divergence across unrelated questions.
2. **Evidence-Only Sensitivity:** Hold 6 grounded questions fixed; mutate only observable state (hunger `0.85 <-> 0.12`, fatigue `0.88 <-> 0.10`, curiosity `0.90 <-> 0.10`, nearest `(color, shape)`, entity count `0 <-> 2`, meal engram present vs. empty); measure directional flip rate and step-0 KL shift.
3. **Information Removal:** Remove entities, clear memory bank, remove caretaker, or clear working state; measure hallucination rate (still claiming removed entities/memories/contact) and claim-drop rate.
4. **Grounding Module Ablations:** Independently disable `speech_ground_fusion`, `speech_ground_head`, `speech_readout`, and `speech_attention_adapters` in-memory to quantify each module's causal logit norm shift, KL divergence, and text flip rate.

---

## 4. Automated + Manual Rubric & Acceptance Criteria

No candidate is judged solely on exact strings or `A–E` pass rate. Each arm runs through:
- **Automated behavioral & factual auditor (`experiments/open_ended_speech/rubric.py`):**
  - Collapse / degeneracy: `unique_rate`, `top1_collapse`, `top3_collapse`, `loop_rate`, `empty_rate`, `clean_termination_rate`.
  - `trained_template_intrusion_rate` (overall and specifically `_BCD` on Categories B/C/D) detecting verbatim emission of the canonical closed-set v2 replies.
  - `grounding_contradiction_rate`: factual contradictions between any organism claim made (hunger, fatigue, curiosity, color, shape, count, near/far, explicit memory claim) and scenario ground truth.
  - Calibration vs. evasion: `b_uncertainty_rate` and `b_confident_hallucination_rate` on Cat B, `c_clarification_rate` on Cat C, and `universal_idk_rate_A` on Cat A (must remain low—a model answering `"I don't know"` to answerable grounded questions fails calibration).
- **Stratified manual review pack (`manual_review_sheet_*.md`):** 40-item stratified sample inspected manually to validate automated rubric flags and catch semantic irrelevance, non-sequiturs, or subtle multi-turn leakage not captured lexically.
- **Safety, Regression & Performance Invariants:**
  - `motor_logit_max_abs_diff == 0.0` vs. unadapted `mvp-0.11` (`forward_prefix_and_text`).
  - Zero privileged labels (`EntityType`, `is_edible`, `nutrition`, `name`) in brain features.
  - CPU latency comparable to baseline (`median <= 250 ms`, `p95 <= 400 ms`).
  - Legacy regression check against [`experiments/speech_grounding/run_eval.py`](../speech_grounding/run_eval.py) (`held_out`) reported alongside open-ended metrics; neither suite may be gamed at the other's expense.
