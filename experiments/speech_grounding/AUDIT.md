# Workstream A1 — Speech Grounding Pipeline Audit

Date: 2026-11-14
Branch: `feat/speech-grounding` (based on `main` @ `66a49e5`)
Inspected Runtime: `mvp-0.11` (`checkpoints/grounding/childes_mvp011_bridge.pt`) + `motor_foraging_v1.pt` + `artifacts/language-l1-20261107/adapter-grounded.pt` via `PopulationSession` (`--family-demo --offline`, `cozy-v2`, CPU).

---

## 1. End-to-End Runtime Path Verified

1. **Client (`terrarium/scripts/main.gd:95-97`):** `"say"` commands carry `"mochling_id": _selected_mochling_id`.
2. **Session routing (`mochi/terrarium/population_session.py:675-685, 958-972`):** `PopulationSession.dispatch_command` resolves the target `CreatureActor` and calls `handle_say(cmd.text, actor=target)`.
3. **Actor observation (`mochi/terrarium/population.py`, `SharedWorldRuntime.observation_for`):** constructs a per-actor `Observation` with `actor.state.body_state` (NOT a shared/stale `habitat.body_state`) and peer views. Verified at startup on `seed=42`: `mochi-1` and `mochi-2` both start at `BodyState=(0.55, 0.75, 0.15, 0.60)`, and `actor.cognition.brain.memory_bank is actor.cognition.memory_bank` is `True`.
4. **Dialogue handler (`mochi/terrarium/session.py:330-415`, `handle_caretaker_say`):**
   - Saves `previous_question = cognition.last_caretaker_utterance` before overwriting it with the clean current utterance.
   - Appends `Caretaker: {clean_text}\nMochi:` to `brain.context` (`RollingInteractionContext`, `max_tokens=128`).
   - Calls `brain.generate_grounded_speech(observation, max_new_tokens=16, temperature=0, current_question=clean_text, previous_question=previous_question)` and appends the reply to `brain.context`.
5. **Default adapter resolution (`mochi/terrarium/cli.py:199-210`):** `--speech-adapter auto` loads `artifacts/language-l1-20261107/adapter-grounded.pt` (`743 KiB`). `checkpoints/grounding/grounded_speech_adapter.pt` does not exist.

---

## 2. Live Reproduction of Reported Gameplay Failures

Running the exact default `PopulationSession` (`seed=42`, `--family-demo`, `cozy-v2`, `mochi-1` startup `BodyState(energy=0.55, hunger=0.75, fatigue=0.15, curiosity=0.60)`):

### Sequential conversation (`dispatch_command("say")`):
- `T1 "What do you see?"` -> `'I see a yellow triangle.'`
- `T2 "Are you hungry?"` -> `'No.'`  *(Wrong: `hunger=0.75 > PAIR_MAX_HUNGER=0.60`!)*
- `T3 "Do you want food?"` -> `'No.'`  *(Wrong + paraphrase blindness)*
- `T4 "Have you had enough to eat?"` -> `'No.'`
- `T5 "Is the berry near you?"` -> `'It is near me.'`
- `T6 "Are you tired?"` -> `'It is near me.'`  *(Topic contamination from T5)*
- `T7 "Hello!"` -> `'It is near me.'`  *(Topic contamination persists)*
- `T8 "What did you just do?"` -> `'Yes, it is near me.'`  *(Topic contamination persists)*

### Isolated body sweep (`context.clear()` before every prompt):
- `fed_corner (0.85, 0.15, 0.10)`, `low_hunger (0.75, 0.20, 0.15)`, `mid_hunger (0.60, 0.50, 0.20)` output `'No.'` for **all three** of `"Are you hungry?"`, `"Are you tired?"`, and **`"What do you see?"`**.
- `spawn (0.55, 0.75, 0.15)`, `hungry_play (0.45, 0.85, 0.25)`, `hungry_90 (0.20, 0.90, 0.10)` ALL answer `'No.'` to `"Are you hungry?"` (regardless of `prev=None` or `prev="What do you see?"`).
- ONLY extreme `(0.05, 0.95, 0.20)` with `prev=None` flips `"Are you hungry?"` to `'Yes.'` — and simply setting `prev="What do you see?"` drops it back to `'No.'`!
- `tired_corner (0.60, 0.45, 0.85)` with `prev=None` outputs `'Yes.'` for BOTH `"Are you tired?"` AND **`"Are you hungry?"`** (`hungry` leakage from high fatigue); with `prev="What do you see?"` it collapses to `'No.'` across all three questions.
- Cross-actor isolation check with `prev="What do you see?"`, `mochi-1=(0.05, 0.95, 0.20)` vs `mochi-2=(0.85, 0.15, 0.10)`: **both** answer `'No.'` to `"Are you hungry?"`.

---

## 3. Root Causes Established

Inspection of `mochi/brain/causal.py`, `artifacts/language-l1-20261107/harness/train_speech.py`, `dataset-v2.json`, `evaluate_l1v2.py`, and the weights inside `adapter-grounded.pt` proves five interacting failure mechanisms (wiring of `BodyState` and actor routing is **not** at fault):

1. **Severe 4-Corner Body Overfitting & Eval Blind Spot:**
   - `dataset-v2.json` (446 rows) only sampled 4 discrete extreme `BodyState` corners, and `evaluate_l1v2.py` (`HUNGRY = {e=0.05, h=0.95}` vs `FED = {e=0.95, h=0.05}`) tested hunger ONLY immediately after `"What do you see?"` in one fixed 6-turn script.
   - Gameplay states (`hunger=0.75..0.90`, `energy=0.20..0.55`) and non-standard turn orders fall outside the tiny learned basin and collapse to `"No."` or `"It is near me."`.
2. **Global Additive Cross-Domain Interference in `speech_logits` (`causal.py:1192-1214`):**
   - `speech_readout_conditioner(features[139])`, `speech_body_conditioner(body[4])`, and `speech_utterance_conditioner(utterances[1024])` are individually LayerNormed (`width=64`), summed into a single 64-dim vector, then mapped through `speech_ground_head` (`64 -> 64 -> Tanh -> 512`) and added unconditionally to `hidden + speech_readout(hidden)`.
   - Because `body_condition` and `features[:4]` enter this flat additive bottleneck before linear logit projection, high fatigue injects `"Yes."` bias onto `"Are you hungry?"`, low hunger suppresses visual responses on `"What do you see?"`, and `utterances[..., 512:]` (`previous_question`) injects massive question-independent bias that overwrites subsequent turns (`"It is near me."` leaking onto `"Are you tired?"` and `"Hello!"`).
3. **Unordered Bag-of-Words Utterance Conditioning (`causal.py:1138-1149`):**
   - `speech_utterance_features` averages `wte(ids)` separately for `question` and `previous_question`, discarding word order and sharing almost identical surface vectors across `"Are you hungry?"` vs `"Are you tired?"`, with zero coverage of unseen paraphrases (`"Do you want food?"`, `"What can you see?"`).
4. **Frozen Transformer Attention (`speech_attention_adapters.enabled = False`):**
   - `adapter-grounded.pt` omits `speech_attention_adapters` and `speech_start_head`. Thus `forward_speech_hidden` executes the frozen `mvp-0.11` GPT-2 backbone unmodified.
   - Frozen `mvp-0.11` without speech attention adaptation neither routes question focus cleanly to `[BODY]`, `[ENTITIES]`, `[WORKING]`, `[MEMORY]`, nor decodes retrieved episodic engrams (`MemoryPrefixProjector` tokens sit in the prefix largely unused). Wait-to-text latency on baseline `adapter-grounded.pt` is `63.3–103.6 ms/turn` (`103–209 ms` without adapter).
5. **Fixed-Script History Poisoning in `dataset-v2.json`:**
   - All 446 rows in `dataset-v2.json` have `previous_question` only via specific `chain:*` templates tied to fixed topic pairs (`chain:Are you hungry?` always preceded by `What do you see?`), teaching brittle shortcut associations instead of genuine multi-turn independence and context tracking.
