# AFFECT-1 Architectural Audit & Baseline Empirical Grounding

**Branch / Baseline:** `research/affect-1` branched from `origin/main` (`93aa44d`), preserving `mvp-0.11`, `mochi/adapters/motor_foraging_v1.pt`, and `mochi/adapters/speech_grounded_v2.pt`. PR #51 (`research/speech-language-generalization`) is left untouched and unmerged.

---

## 1. Conceptual Distinctions Used Throughout AFFECT-1

| Construct | Operational Meaning in Project Mochi | Current Code Status (`origin/main @ 93aa44d`) |
|---|---|---|
| **Homeostatic condition** | Instantaneous physiological need/depletion variables `[energy, hunger, fatigue, curiosity]` in `[0, 1]` | Explicit in `BodyState` (`mochi/core/physiology.py`). Observed directly by brain prefix `[BODY]`. |
| **Immediate outcome valuation** | Single-tick reward / status / metabolic delta of the executed action (`reward`, `delta_energy`, `delta_hunger`, `ActionStatus`) | Generated in `TerrariumHabitat` + `PhysiologyEngine` + `ActionValidator`; stored in `WorkingInteractionState` (21D) and `EngramContent.outcome_delta` (`to_vector()[21:24]`). |
| **Short-lived affective valence** | Transient post-outcome evaluation carried over across actions/objects even when `WorkingInteractionState` is overwritten | **Broken in real runtime** by 4 structural bottlenecks documented below. |
| **Persistent mood / appraisal state** | Slower-timescale trajectory-integrated scalar or vector summarizing recent successes vs frustrations/depletion trends, independent of target cue `A` and dissociable from `BodyState` | **Does not exist.** No recurrent hidden state spans ticks (`forward_prefix_and_text` is stateless across calls). |
| **Linguistic self-report** | `speech_logits()` conditioned on `[BODY, ENTITIES, WORKING, MEMORY, TEXT, SPEECH_QUERY]` | Trained on body/distance/recent-work templates (`speech_grounded_v2.pt`); no affect vocabulary or affect state input. |

---

## 2. Exact Baseline Code Paths Audited (`mochi/`)

1. **Physiology (`mochi/core/physiology.py`):**
   - `BodyState` contains strictly 4 scalars: `(energy, hunger, fatigue, curiosity)`.
   - Deterministic `PhysiologyEngine.step()` updates body drives from `action_verb`, `nutrition_gained`, `in_nest`, and `novel_stimuli_count` (`+0.12 * count` curiosity boost). Brain cannot directly mutate `BodyState`.

2. **World Rewards & Statuses (`mochi/terrarium/habitat.py`, `mochi/actions/validator.py`):**
   - World reward table: `EAT = 1.0 + 2 * nutrition`, `PUSH = +0.15`, `LOOK = +0.05`, `APPROACH / RETREAT / WAIT / REJECTED_* = 0.0`.
   - `ActionValidator.validate_and_clamp` maps impossible/out-of-range/unedible proposals to executed `WAIT` with `ActionStatus.REJECTED_*` (e.g., `rejected_not_edible`, `rejected_not_movable`, `rejected_unknown_target`, `rejected_out_of_range`).

3. **Episodic Salience & Memory (`mochi/memory/salience.py`, `mochi/memory/experience.py`, `mochi/memory/engram.py`, `mochi/memory/bank.py`):**
   - `SalienceCalculator` writes an `Engram` only when `salience >= 0.25` (`0.40 * drive + 0.30 * outcome + 0.20 * novelty + 0.10 * social`). Rejections trigger `rejection_penalty = 0.9` -> `0.30 * 0.9 = 0.27 >= 0.25`.
   - `EngramContent.to_vector()` packs 24 floats: `perceptual_features[0:11]`, `body_state_before[11:15]`, `action_verb[15:21]`, `outcome_delta[21:24] = [delta_energy, delta_hunger, reward]`. **`ActionStatus` (`rejected_*`) is NOT encoded in the 24-dim vector.**
   - `MemoryPrefixProjector` (`mochi/memory/projector.py`) maps `[24] -> LayerNorm(Linear(24, 768)) + memory_type_embed`.
   - `EngramMemoryBank.retrieve` (`mochi/memory/bank.py`) filters by cosine similarity `>= 0.60` (`MochiCausalBrain.memory_min_similarity = 0.60`) over 15-dim `build_retrieval_key` (`[11D entity features, 4D body state]`).

4. **Working Memory (`mochi/perception/working_state.py`):**
   - `WorkingInteractionState` (21-dim: 5 verb, 4 shape, 4 color, 5 status flags, `ticks_since_action`, `recently_inspected`, `contact_state`) buffers **only the single most recent non-WAIT action**. Every `WAIT` increments `ticks_since_action`; every subsequent non-WAIT (`LOOK`, `APPROACH`, `RETREAT`) immediately overwrites it.

5. **Brain Decision & Adapter (`mochi/brain/causal.py`, `mochi/brain/motor_adapter.py`, `mochi/brain/selection.py`):**
   - `MochiCausalBrain` (`mvp-0.11`) is stateless across ticks: prefix `[BODY, ENTITIES(8), CARETAKER, WORKING, MEMORY(4), TEXT, QUERY]`.
   - In `decide()` and `get_action_probabilities()`:
     - `memory_bank.retrieve(q_key, top_k=4, min_similarity=0.60)` gates whether any engram enters `mem_embeds` (`[MEMORY(4)]`).
     - `_motor_context_memories(obs, mem_list)` scans `memory_bank.engrams` when `motor_adapter.enabled` is true, **but only selects cue-matching visible entities** (lines 787–803) and falls back to `primary_memories + expanded` (lines 805–812), which are empty if `min_similarity=0.60` filtered out prior objects `A != B`.
     - `MotorForagingAdapter` computes cue-matched relational features (`has_visible_pos`) plus **one asymmetric global flag**: `has_any_neg = ((mem_neg_eat + mem_neg_other).sum(-1) > 0.5)` over its `<= 8` passed memories (`has_any_pos` does not exist).
     - `OrganismActionSelector.p_explore` (`[0, 0.40]`) depends purely on `curiosity`, `hunger`, `at_contact`, and cue-matched `is_known_harmful` (`_contact_has_harmful_memory`).

6. **Speech Path (`mochi/brain/causal.py` lines 1480–1560):**
   - `speech_logits()` reads `[hidden_seq[:, -1, :], speech_features, utterance_features, mem_contents, working_vector]`. There is no affective state feature or affective vocabulary in `speech_grounded_v2.pt`.

---

## 3. Phase A Empirical Audit (`artifacts/affect_1/phase_a_audit.json`)

Executed offline on CPU (`experiments/affect_1/audit_baseline.py`, `600` actor-ticks across seeds `[201..205]`, `60` ticks, `2` founders in `layered_habitat` / `cozy-v3`):

1. **Zero Negative Scalar Rewards in Default Runtime:**
   - Proposed verbs: `approach: 270`, `look: 245`, `eat: 60`, `wait: 25`.
   - Executed verbs: `approach: 270`, `look: 240`, `eat: 30`, `wait: 60`.
   - Statuses: `success: 565`, `rejected_not_edible: 20`, `rejected_unknown_target: 15`.
   - Rewards: `gt0: 270`, `eq0: 330`, **`lt0: 0`** (`min = 0.0`, `max = 1.9`, `mean = 0.1083`). Disappointments carry `reward = 0.0`.

2. **Extreme Memory Sparsity & Short Working-State Persistence:**
   - Memory writes: `65 / 600` ticks (`eat: 60/60`, `look: 5/245`, `approach: 0/270`, `wait: 0/25`; `rejected_*: 35/35`, `success: 30/565`).
   - `WorkingInteractionState` non-WAIT persistence: `320` runs, **`265 / 320` (82.8%) last exactly 1 tick** (`mean = 1.766` ticks) before overwrite by the next action.

3. **Critical Counterfactual Dissociation (Injected `explicit_memories` vs Real `EngramMemoryBank` Retrieval):**
   - **`MemoryPrefixProjector` + Base `mvp-0.11` Sensitivity:**
     `MemoryPrefixProjector` maps Positive (`reward=+1.6`) vs Negative (`reward=0.0`) `outcome_delta` (content diff norm `1.695` across dims `[21:24]`) to projected embeddings differing by L2 norm `15.751`. With `explicit_memories=[engram]` injected on novel object `B != A` (`obs_B` hungry, reach), **even with `MotorForagingAdapter` disabled**:
     - `eat_pos` (`reward=+1.6, dE=+0.30, dH=-0.45`): `P(eat) = 1.000`
     - `eat_zero` (`reward=0.0, dE=0.0, dH=0.0, status="success"`): `P(approach) = 0.472, P(retreat) = 0.479, P(eat) = 0.048`
     - `eat_rej0` (`reward=0.0, dE=-0.02, dH=+0.01, status="rejected_not_edible"` — **actual terrarium failure!**): `P(approach) = 0.468, P(retreat) = 0.490, P(eat) = 0.042` (**nearly identical to `eat_zero`**, because `status` is absent from `EngramContent.to_vector()`).
     - `eat_neg` (`reward=-1.0, dE=-0.10, dH=+0.10, status="rejected_not_edible"`): `P(retreat) = 0.989, P(approach) = 0.011, P(eat) = 0.000`.
     - Similarly, `push_pos` (`reward=+0.15`) gives `P(eat) = 0.918` vs `push_zero` (`reward=0.0`) `P(eat) = 0.367` (`adapter=OFF`), proving the base `mvp-0.11` transformer genuinely reads `outcome_delta` rather than just `action_verb`.
   - **Probes (with injected `explicit_memories`):** Linear probes separate Positive vs Negative injected history at `4fold_acc = 0.965–1.000` (`H->S = 0.750–0.883`) in `block_4`, `action_query_final`, and `speech_hidden` even after `WorkingInteractionState` is overwritten (`r2_wait`, `r2_look`), for `A != B`.
   - **Why This Does NOT Work in Real Runtime (`explicit_memories=None`):**
     1. **`EngramMemoryBank.retrieve(min_similarity=0.60)` blocks cross-object and cross-state transfer:** Cosine similarity between `obs(hungry, A)` and `obs(hungry, B)` is `0.347 < 0.60`, and `obs(satiated, B)` is `0.259 < 0.60`. Thus **`bank.retrieve` returns `0` memories**, `_motor_context_memories` returns `[]`, and live bank outputs equal zero-memory outputs (`0.000` difference).
     2. **Motor adapter asymmetry & masking:** When memories *are* injected, `r2_look` (`A != B`, satiated) yields `negative_rejected vs neutral_wait` `mean|dP| = 0.0066`, `flips = 0/32` under `adapter=ON` because real rejections carry `reward = 0.0`.
     3. **Speech collapse on affect questions:** Asking `"Are you happy?"` under `speech_grounded_v2.pt` yields purely homeostatic/spatial templates across all arms (e.g., `positive_eat`: `236` `"No, I am not hungry."`, `17` `"No, I am not tired."`, `3` `"Yes, I am hungry."`; `negative_rejected`: `92` `"No, I am not hungry."`, `88` `"No, it is far away."`, `22` `"No, it is near me."`).

---

## 4. Architectural Diagnosis Summary

1. **Arrow 1 (Actual experience -> internal representation) IS PARTIALLY PRESENT AT THE WRONG TIMESCALE:** Single-event outcomes exist in `WorkingInteractionState` (overwritten in ~1.8 ticks) and `EngramContent.outcome_delta` (`24D`), and the base `mvp-0.11` transformer already has latent sensitivity to `outcome_delta`. However, real disappointments have `reward = 0.0` and `status` is invisible in `EngramContent.to_vector()`.
2. **Arrows 2 & 3 (Internal persistence across objects/states -> measurable change in novel processing/behavior) FAIL IN REAL RUNTIME:** There is **no** slow trajectory-level affective state (`mood` / cumulative appraisal), and cross-object/cross-physiology transfer through `EngramMemoryBank` is severed by `min_similarity = 0.60` (`cos = 0.259–0.347` for `A != B`). Moreover, `MotorForagingAdapter` encodes only `has_any_neg`, not integrated positive valence or persistent frustration.
3. **Arrow 4 (Speech):** Strictly out of reach on baseline (`0%` affective utterances; replies collapse to hunger/fatigue/distance). Must wait unless Arrows 1–3 hold cleanly in a bounded organism mechanism.
