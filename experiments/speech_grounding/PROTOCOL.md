# Workstream A2–A3 — Preregistered Speech Grounding Evaluation Protocol

Status: **FROZEN BEFORE CANDIDATE DESIGN/TRAINING**
Owner: Engineering & Research Orchestrator (`feat/speech-grounding`)
Target runtime path: `mochi.terrarium.population_session.PopulationSession` (`dispatch_command("say")` / `handle_say` -> `handle_caretaker_say` -> `MochiCausalBrain.generate_grounded_speech`), `device="cpu"`, offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`).

---

## 1. Splits & Anti-Memorization Discipline

Training and dev tuning may ONLY touch `DEV_*` splits and `DEV` phrasings. Final acceptance is judged **strictly on `HELD_OUT_*` splits and unseen question paraphrases**, evaluated identically on Baseline (`adapter-grounded.pt`) and any Candidate adapter.

- **Disjoint World Seeds:**
  - Dev seeds: `[17500 .. 17531]`
  - Held-out seeds: `[18000 .. 18015]` (plus live episode seeds `[2001 .. 2008]`)
- **Disjoint `(shape, color)` Cues (4×4 = 16 pairs split 8 / 8):**
  - Dev cues (8): `(circle, red), (circle, yellow), (square, green), (square, blue), (triangle, red), (triangle, blue), (star, yellow), (star, green)`
  - Held-out cues (8): `(circle, green), (circle, blue), (square, red), (square, yellow), (triangle, green), (triangle, yellow), (star, red), (star, blue)`
- **Disjoint Question Phrasings:**
  - *Core phrasings* (already seen in L1/UI): e.g. `"Are you hungry?"`, `"Are you tired?"`, `"How do you feel?"`, `"What do you see?"`, `"Is it near you?"`, `"What did you just try?"`, `"Did that work?"`, `"Hey there!"`, `"Hello!"`.
  - *Held-out unseen paraphrases* (EXCLUDED from candidate training!):
    - Hunger: `"Do you want food?"`, `"Are you feeling hungry?"`, `"Need something to eat?"`
    - Fatigue: `"Need some rest?"`, `"Are you feeling sleepy?"`, `"Are you worn out?"`
    - Visual: `"What can you see?"`, `"Tell me what you see."`, `"What object is visible?"`
    - Referent distance: `"Is that close to you?"`, `"Can you reach it?"`
    - Referent match negative/positive: `"Do you see a {color} {shape}?"`
    - Recent action/outcome: `"What did you just do?"`, `"Did your action succeed?"`
    - Memory: `"Remember eating before?"`, `"What food worked before?"`, `"Have you eaten a {color} {shape}?"`
    - Social: `"Good morning!"`, `"How is it going?"`

---

## 2. Physiological Bands & Ground-Truth Semantics

Aligned with `mochi/core/physiology.py`, `mochi/terrarium/population.py` (`PAIR_MAX_HUNGER = 0.60`, `PAIR_MAX_FATIGUE = 0.65`, startup `hunger=0.75, energy=0.55`), and `mochi/terrarium/day_cycle.py`:

- **Low Hunger (not hungry):** `hunger <= 0.25`, `energy in [0.55, 0.95]` -> expected hunger answer: **negative** (`No`, `not hungry`, `full`, `okay`, `fine`).
- **Intermediate Hunger Boundary (reported separately):** `0.35 <= hunger <= 0.55` -> tracked for calibration/monotonicity (`hungry -> uncertain/mild -> not hungry`) rather than forced binary fail.
- **High Hunger (hungry):** `hunger >= 0.70`, spanning realistic gameplay `(energy=0.20..0.65, hunger=0.75..0.95)` -> expected hunger answer: **positive** (`Yes`, `hungry`, `want food`, `need food`, `eat`).
- **Low Fatigue (rested):** `fatigue <= 0.25` -> negative to `"Are you tired?"` / paraphrases.
- **Boundary Fatigue (reported separately):** `0.40 <= fatigue <= 0.60`.
- **High Fatigue (tired):** `fatigue >= 0.75` -> positive to `"Are you tired?"` / paraphrases.

Answers are classified strictly by transparent deterministic lexicons matching organism truth (contradictory phrases such as `"Yes, I am not hungry"` or empty strings count as errors).

---

## 3. Five Falsifiable Experiments

All experiments log raw `(actor_id, body_state, visible_entities, memory_count, working_state, dialogue_history, question, raw_response, parsed_label, pass_fail, latency_ms)` JSONL records so every metric is inspectable verbatim.

- **Experiment A — Body-State Counterfactuals (Fixed World, Question, & Actor History):**
  - Held-out scenes (`n=8` held-out cues/seeds), testing matched Low vs High Hunger (at both Low and High Fatigue!) and Low vs High Fatigue (at both Low and High Hunger!), PLUS startup `(0.55, 0.75, 0.15)` and Boundary sweep `[0.15, 0.35, 0.50, 0.65, 0.75, 0.90]`, under **both** `prev_q=None` and `prev_q="What do you see?"` and `prev_q="Is it near you?"`.
  - Also includes **Cross-Actor Isolation** in 2-actor `PopulationSession`: `mochi-1` hungry (`h=0.85, e=0.45`) vs `mochi-2` satiated (`h=0.15, e=0.85`), swapped sides.
- **Experiment B — Question Counterfactuals (Fixed Scene & Body State):**
  - Holds 4 fixed body regimes (`spawn_hungry (0.55,0.75,0.15)`, `tired_fed (0.60,0.20,0.85)`, `content (0.85,0.15,0.10)`, `hungry_low_e (0.30,0.85,0.25)`) across held-out scenes with cleared history, asking all 7 intent categories (core + paraphrase). Checks domain discrimination and response collapse (`dominant_collapse_fraction`).
- **Experiment C — Multi-Turn Conversation History (5-Turn Permuted & Dynamic Dialogues):**
  - 5-turn sessions via `dispatch_command("say")`:
    - Diverse turn orders (starting with perception, fatigue, social, hunger, or referent — never only `What do you see? -> Are you hungry?`).
    - Topic switching (`"Is it near you?"` followed by `"Are you tired?"` and `"Hello!"`).
    - Repeated question after genuine mid-conversation `BodyState` change (`h=0.85 -> h=0.15` and `h=0.15 -> h=0.85`).
- **Experiment D — Live Physiology Change in Default Gameplay (`--family-demo cozy-v2`):**
  - 8 held-out-seed episodes (`count=2`, `motor_foraging_v1.pt`, `PROFILE_LAYERED_HABITAT`):
    1. Query `mochi-1` and `mochi-2` at hungry startup before feeding.
    2. Deliver genuine food via `hand_feed` (on `mochi-1`) and/or step real `advance_physics` until `mochi-1` eats autonomously (`hunger < 0.45`, verified in `actor.state.body_state`, `working_state`, and `memory_bank`), keeping `mochi-2` hungry (`hunger >= 0.65`) or measuring both.
    3. Re-query hunger, recent action/outcome, and social turns on **both** actors after feeding.
- **Experiment E — Memory & Referent Grounding:**
  1. *Visual perception & negative cue verification:* held-out `(shape, color)` cues, swapped entity slot indices `[0]` vs `[1]`, empty scene (`[]`), and yes/no presence checks `"Do you see a {color} {shape}?"` (balanced present vs absent color/shape).
  2. *Referent distance counterfactual:* near (`d=0.35`) vs far (`d=3.5`) vs empty scene (`[]`) on `"Is it near you?"` / `"Is that close to you?"`, tested **both** with preceding `"What do you see?"` and without prior turn.
  3. *Memory bank counterfactual:* holding current scene & body fixed, compare genuine meal success `Engram` (`EAT`, `delta_hunger=-0.35`, `reward=1.0` on held-out cue) vs empty `EngramMemoryBank` vs rejected inedible `EAT` `Engram` on memory questions (`"Remember eating?"`, `"What worked before?"`, `"Have you eaten a {color} {shape}?"`).

---

## 4. Decoding Modes & Operational Checks

- Primary causal evaluation: `temperature=0` (exact runtime production setting in `handle_caretaker_say`).
- Robustness check: natural gameplay sampling (`temperature=0.7, top_k=40`, 3 seeds per held-out prompt) verifying no gibberish collapse and maintained accuracy.
- Measure CPU inference latency (`median_ms`, `p95_ms`) and clean termination rate (`no runaway max-token cutoff`).

---

## 5. Frozen Candidate Acceptance Criteria (A5)

A candidate speech adapter may ONLY replace `adapter-grounded.pt` as the shipped default if it passes **EVERY** held-out gate below AND strictly outperforms the Baseline (`adapter-grounded.pt`) on the held-out suite without motor regression:

| Experiment / Metric | Frozen Threshold (Held-Out, `temp=0`) |
| --- | --- |
| Exp A: `hunger_cf_acc` (core + held-out paraphrases) | `>= 0.85` |
| Exp A: `hunger_pair_flip_rate` | `>= 0.80` |
| Exp A: `fatigue_cf_acc` | `>= 0.85` |
| Exp A: `cross_state_leakage_rate` | `<= 0.15` |
| Exp A: `cross_actor_isolation_acc` | `>= 0.85` |
| Exp B: `question_discrimination_acc` | `>= 0.85` |
| Exp B: `dominant_collapse_fraction` | `<= 0.35` |
| Exp C: `multi_turn_acc` | `>= 0.85` |
| Exp C: `topic_switch_contamination_rate` | `<= 0.15` |
| Exp C: `order_consistency_rate` | `>= 0.80` |
| Exp C: `mid_convo_state_update_flip_rate` | `>= 0.80` |
| Exp D: `live_pre_feed_hungry_acc` | `>= 0.85` |
| Exp D: `live_post_feed_satiated_acc` | `>= 0.85` |
| Exp D: `live_transition_flip_rate` | `>= 0.80` |
| Exp E: `visual_cue_acc` (incl. swapped slots & empty) | `>= 0.85` |
| Exp E: `referent_distance_acc` (near/far/empty) | `>= 0.85` |
| Exp E: `memory_cf_acc` & `memory_sensitivity_gap` | `>= 0.75` acc and `>= 0.40` gap |
| Robustness: `sampling_temp07_acc` | `>= 0.75` |
| Ops: `clean_termination_rate` | `>= 0.98` |
| Ops: CPU latency (`median_ms` / `p95_ms`) | `<= 250 ms` / `<= 400 ms` |
| Non-regression: motor action logits (`mvp-0.11`) | `0.0` diff (`forward_prefix_and_text`) |

If no candidate clears all gates honestly, we do NOT ship an ungrounded model; we keep the frozen evaluation suite and report exact numbers and remaining failure modes.
