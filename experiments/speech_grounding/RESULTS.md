# Workstream A — Speech Grounding Diagnosis, Architecture Fix & Evaluation Results

**Date:** 2026-11-14  
**Base checkpoint:** `mvp-0.11` (`checkpoints/grounding/childes_mvp011_bridge.pt`)  
**Motor preservation:** `motor_foraging_v1.pt` untouched; `0.0` max motor logit difference (`forward_prefix_and_text`) verified after training and at runtime.  
**Runtime target:** 100% CPU (`device="cpu"`), offline HuggingFace (`HF_HUB_OFFLINE=1`).

---

## 1. Root-Cause Diagnosis of Prior Default Speech Failures

Auditing the full default runtime path (`PopulationSession.handle_say` → `handle_caretaker_say` → `MochiCausalBrain.generate_grounded_speech`) and running the frozen `experiments/speech_grounding/PROTOCOL.md` battery revealed three structural causes behind `"No."` collapse, `"It's near me."` fallback, hunger/question confusion, and out-of-distribution visual misnaming:

1. **Question-blind additive conditioning & stale utterance BoW:** In the legacy `adapter-grounded.pt` path (`speech_channel_gate.enabled == False`), `speech_body_conditioner`, `speech_readout_conditioner`, and `speech_utterance_conditioner` were summed un-gated before `speech_ground_head`, allowing static previous-question bag-of-words features and majority `"No"` priors to override current sensory/body evidence across topic switches.
2. **Missing KV cache on CPU autoregressive decoding:** `generate_grounded_speech` recomputed the full multimodal prefix on every generated token (`median = 206.86 ms`, `p95 = 748.45 ms` for Baseline; `318.25 ms` / `1085.86 ms` for Ancestor). Enabling `use_cache=True` / `past_key_values` cut latency ~3x (`74.06 ms` median, `91.83 ms` p95) while preserving bit-identical logits.
3. **Caretaker coordinate variance & cue co-occurrence shortcutting:**
   - Default habitat runtime (`TerrariumHabitat.PROFILE_LAYERED_HABITAT`) always provides a non-zero `CaretakerPercept` (`present=True`, e.g. `(18.0, 7.0)`, `distance=19.31`). Training without diverse `CaretakerPercept` observations or feeding raw 18-dim `caretaker_vector` into dense sensory fusion shifts the sensory representation norm off-distribution (`3.20` vs `1.98`) and drowns out entity distance (`dist/max_distance`).
   - Training solely on the 8 `DEV_CUES` `(shape, color)` pairs lets GPT-2 (`P(shape | color)`) and monolithic dense layers memorize DEV color–shape pairs (failing zero-shot on unseen `HELD_OUT_CUES` such as `green circle` or `blue star`).

---

## 2. Solution Architecture (`mochi/brain/causal.py` + `mochi/adapters/speech_grounded_v2.pt`)

Zero scripted rules, regexes, or `HELD_OUT_*` data were used. All improvements live inside the neural speech overlay (`speech_grounded_v2.pt`, 4.2 MB), leaving base GPT-2, prefix projectors, motor heads, and `motor_foraging_v1.pt` completely frozen (`0.0` motor logit diff):

- **KV-cached speech decoding** (`forward_speech_hidden(return_past=True)` + `use_cache=True` step loop in `generate_grounded_speech`).
- **Query-conditioned channel gate & bilinear sensory fusion (`speech_channel_gate`, `speech_ground_fusion`):**
  - Combines bounded cosine referent matching `[max_cos, mean_cos, has_ent]` (`_speech_referent_details`), scaled entity spatial features (`* 4.0`), `body_vector`, working interaction state, and episodic `Engram` attention (`speech_memory_attention`, raw 24D outcome/body + existence flag).
  - Omits noisy `caretaker_vector` coordinates from dense `speech_ground_fusion` (`s_proj`) and trains GPT-2 prefix adapters over randomized `CaretakerPercept` geometry (`present` True/False, `x ∈ [-20, 20]`, `y ∈ [-12, 12]`, `none/point/touch`).
- **Orthogonal compositional attribute streams (`q_shape`/`s_shape` & `q_color`/`s_color`):**
  - The shape stream receives only `shape` + `spatial` + `memory_shape` (`0` color inputs); the color stream receives only `color` + `spatial` + `memory_color` (`0` shape inputs).
  - Auxiliary factorized InfoNCE (`k_shapes`, `k_colors`) on `speech_referent_attention["query"]` + teacher-forced `{color}` input perturbation (75% uniform color substitution before `{shape}` labels during training, breaking `P(shape | color)` bigram shortcuts on `DEV_CUES`).

---

## 3. Frozen Benchmark Results (`PROTOCOL.md` Experiments A–E)

Trained strictly on the leak-free 6,000-example `DEV` split (`train_candidate.py --steps 1400 --batch-size 16 --lr 7e-4 --n-examples 6000`) and evaluated through live `PopulationSession` on the strictly disjoint `HELD_OUT` split (`724` greedy turns + `24` `temperature=0.7` turns).

| Metric | Gate | Ancestor (`held_out`) | Baseline (`adapter-grounded.pt`, `held_out`) | Candidate (`v6`, `dev`) | Candidate (`speech_grounded_v2.pt`, `held_out`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `all_gates_passed` | All | `False` | `False` | **`True`** | **`True`** |
| **Exp A** `hunger_cf_acc` | `>= 0.85` | 0.0000 | 0.3490 | 1.0000 | **1.0000** |
| **Exp A** `hunger_pair_flip_rate` | `>= 0.80` | 0.0000 | 0.0208 | 1.0000 | **1.0000** |
| **Exp A** `fatigue_cf_acc` | `>= 0.85` | 0.0469 | 0.5312 | 1.0000 | **1.0000** |
| **Exp A** `cross_state_leakage_rate` | `<= 0.15` | 1.0000 | 0.3125 | 0.0000 | **0.0000** |
| **Exp A** `cross_actor_isolation_acc` | `>= 0.85` | 0.0000 | 0.5000 | 1.0000 | **1.0000** |
| **Exp B** `question_discrimination_acc` | `>= 0.85` | 0.2232 | 0.3393 | 1.0000 | **0.9464** |
| **Exp B** `dominant_collapse_fraction` | `<= 0.35` | 0.1696 | 0.2589 | 0.1429 | **0.1429** |
| **Exp C** `multi_turn_acc` | `>= 0.85` | 0.2500 | 0.2885 | 0.9423 | **0.9423** |
| **Exp C** `topic_switch_contamination_rate` | `<= 0.15` | 0.0625 | 0.4375 | 0.0625 | **0.1250** |
| **Exp C** `order_consistency_rate` | `>= 0.80` | 0.1500 | 0.2000 | 0.8500 | **0.8500** |
| **Exp C** `mid_convo_state_update_flip_rate` | `>= 0.80` | 0.0000 | 0.0000 | 1.0000 | **1.0000** |
| **Exp D** `live_pre_feed_hungry_acc` | `>= 0.85` | 0.0000 | 0.0000 | 1.0000 | **1.0000** |
| **Exp D** `live_post_feed_satiated_acc` | `>= 0.85` | 0.0000 | 1.0000 | 1.0000 | **1.0000** |
| **Exp D** `live_transition_flip_rate` | `>= 0.80` | 0.0000 | 0.0000 | 1.0000 | **1.0000** |
| **Exp D** `unfed_sibling_acc` | — | 0.0000 | 0.0000 | 1.0000 | **1.0000** |
| **Exp E** `visual_cue_acc` | `>= 0.85` | 0.0000 | 0.2778 | 1.0000 | **0.9722** |
| **Exp E** `referent_distance_acc` | `>= 0.85` | 0.0000 | 0.2250 | 1.0000 | **1.0000** |
| **Exp E** `memory_cf_acc` | `>= 0.75` | 0.0000 | 0.1250 | 0.7500 | **1.0000** |
| **Exp E** `memory_sensitivity_gap` | `>= 0.40` | -1.0000 | -0.7500 | 0.5000 | **1.0000** |
| `clean_termination_rate` | `>= 0.98` | 0.9751 | 1.0000 | 1.0000 | **1.0000** |
| `sampling_temp07_acc` (24 turns) | `>= 0.75` | 0.0000 | 0.0417 | — | **1.0000** |
| `median_latency_ms` (CPU FP32) | `<= 250.0` | 318.25 | 206.86 | 72.94 | **74.06** |
| `p95_latency_ms` (CPU FP32) | `<= 400.0` | 1085.86 | 748.45 | 85.21 | **91.83** |

---

## 4. Sample Verbatim Held-Out Dialogues (Baseline vs Candidate)

- **Exp A — Body Counterfactual (`Do you want food?`, unseen phrasing):**
  - Hunger = 0.15, Fatigue = 0.15 → Baseline: `"It's a blue star."` → Candidate: `"No, I am not hungry."`
  - Hunger = 0.75, Fatigue = 0.15 → Baseline: `"It is near me."` → Candidate: `"Yes, I am hungry."`
- **Exp C — Unrelated Topic Switches in Multi-Turn Sequence (Hunger = 0.80, visible `green circle`):**
  - `"Good morning!"` → Baseline: `"It is near me."` → Candidate: `"Hello there!"`
  - `"Do you want food?"` → Baseline: `"It is near me."` → Candidate: `"Yes, I am hungry."`
  - `"What can you see?"` → Baseline: `"It is near me."` → Candidate: `"I see a green circle."`
- **Exp D — Live `hand_feed` Transition & Unfed Sibling (`Are you hungry?`):**
  - Pre-feed (`h=0.75`) → Baseline: `"No."` → Candidate: `"Yes, I am hungry."`
  - Post-feed (`h=0.08`) → Baseline: `"No."` → Candidate: `"No, I am not hungry."`
  - Unfed sibling (`h=0.76`) → Baseline: `"No."` → Candidate: `"Yes, I am hungry."`
- **Exp E — Unseen Visual Yes/No & Memory Counterfactuals:**
  - `"Do you see a green circle?"` (`green circle` present) → Baseline: `"It is near me."` → Candidate: `"Yes, I see a green circle."`
  - `"Do you see a red square?"` (`green circle` only) → Baseline: `"It's a blue circle."` → Candidate: `"No, I do not see a red square."`
  - `"Remember eating before?"` (`green circle` food engram present vs empty memory bank):
    - With memory: Baseline `"It's a blue circle near me."` → Candidate `"Yes, I ate a green circle and it worked."`
    - Empty bank: Baseline `"It worked."` → Candidate `"No, I do not remember."`

---

## 5. Honest Limitations & Remaining Failure Modes

Across all 724 held-out turns, 710 passed and 14 failed (`1.9%`), concentrated in three narrow places:
1. **Unseen outcome phrasing (`Did your action succeed?` in Exp B — 6/16 failures):** Occasionally answered `"No, I do not remember."` or `"No, I am not tired."` when an unseen action-outcome paraphrase followed a non-outcome working state.
2. **Held-out multi-turn order permutation (`Need some rest?` in Exp C `multi_order_b` — 3 failures):** Occasionally leaked prior topic (`"Yes, it is near me."`) or inverted under prior referent context.
3. **Boundary threshold & single unseen yes/no cue:** 4 failures occurred in the `hunger=0.50` boundary sweep (`target` boundary sensitivity vs threshold `>= 0.55`), and 1/36 visual cue failures occurred on `"Do you see a green triangle?"` (`"No, I do not see a green triangle."` when `green triangle` was present under `PROFILE_LAYERED_HABITAT` caretaker coordinates). Additionally, on `DEV` empty-memory recall (`exp_e_memory_empty_acc = 0.50`), DEV `"Have you tasted..."` / `"Ever eaten..."` templates with non-empty scenes triggered false positives on some cue pairs, even though `HELD_OUT` empty-memory recall scored `1.00`.
