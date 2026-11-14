# Open-Ended Speech Generalization — Repair Results & Capability Statement

**Date:** 2026-11-15  
**Branch:** `research/speech-language-generalization` (branched from `main` @ `93aa44d`)  
**Promoted Shipped Adapter:** [`mochi/adapters/speech_grounded_v3.pt`](../../mochi/adapters/speech_grounded_v3.pt) (`sha256: c8814f1de41c32af7a066a52e43476530b5a2906443eeda8f2269f0f86561e68`, promoted from `artifacts/open_ended_speech/repaired_r7_v2warm.pt`; legacy [`mochi/adapters/speech_grounded_v2.pt`](../../mochi/adapters/speech_grounded_v2.pt) preserved intact as baseline).  
**Default CLI Resolution:** Updated [`mochi/terrarium/cli.py`](../../mochi/terrarium/cli.py) (`_resolve_speech_adapter_path("auto")`) to prefer `mochi/adapters/speech_grounded_v3.pt` ahead of `speech_grounded_v2.pt`.

---

## 1. Executive Summary

Prior default `speech_grounded_v2.pt` passed closed-domain evaluations (`experiments/speech_grounding/PROTOCOL.md`) while failing severely on open-ended dialogue: across unseen open-ended prompts (`B/C/D`), **97.6% (`open`) / 97.7% (`blind`)** of outputs collapsed into trained canonical templates (`"I see a red circle."`, `"No, I am hungry."`, `"Hello there!"`), with **0.0%** uncertainty expression on unanswerable out-of-ontology (`Category B`) questions.

Mechanism diagnosis ([`step1_diagnosis.md`](../../artifacts/open_ended_speech/step1_diagnosis.md), [`LANGUAGE_GENERALIZATION_AUDIT.md`](LANGUAGE_GENERALIZATION_AUDIT.md)) showed that the speech overlay injected a large near-constant additive shift (`mean ||shift|| = 26.56`, cross-prompt shift cosine `0.8398` vs hidden cosine `0.6953`), overwhelming the prompt signal on unfamiliar inputs. Furthermore, gating token-by-token fails because step-0 (`"Mochi:"`) closes cleanly (`g ≈ 0.022`) on OOD inputs but reopens at step 1+ (`g ≈ 0.955 -> 0.990`) once `"I"` enters the prefix.

Implementing a learned **turn-level** `speech_shift_gate` in [`mochi/brain/causal.py`](../../mochi/brain/causal.py) (evaluated once at decoding step `t=0` and held constant across the generated utterance) plus an ungrounded/clarification/topic-switch curriculum (`R7`, warm-started from `v2`) yielded `speech_grounded_v3.pt`:

- **Legacy A–E regression (`held_out`, 724 turns):** **`all_gates_passed = True`** (all **21/21** gates passed).
- **Zero motor interference:** `motor_logit_max_abs_diff = 0.0` verified across all checkpoints and evaluations on CPU.
- **Unanswerable OOD (`Category B`) calibration (`blind` split, 74 turns, one-shot):**
  - `trained_template_intrusion_rate_BCD`: **`0.977273` (`v2`) -> `0.113636` (`v3`)**
  - `b_uncertainty_rate`: **`0.0` (`v2`) -> `0.8125` (`v3`)** (`0.866667` on `open`)
  - `b_confident_hallucination_rate`: **`1.0` (`v2`) -> `0.125` (`v3`)**
  - Category B template intrusion: **`1.0` (`v2`) -> `0.0` (`v3`)** (`0.0` on both `open` and `blind`)
- **Clean formatting & coherence:** `clean_termination_rate = 1.0`, `coherence_score = 1.0`, `loop_rate = 0.0`, `empty_rate = 0.0` (vs `mvp-0.11` unadapted `loop_rate = 0.094595`, `empty_rate = 0.216216` on `blind`).

---

## 2. Mechanism & Architecture Repair

Zero heuristic rules, keyword routers, or regexes were added to inference (`mochi/brain/causal.py`, `mochi/terrarium/`).

1. **Turn-Level `speech_shift_gate` ([`mochi/brain/causal.py`](../../mochi/brain/causal.py)):**
   - Added `self.speech_shift_gate = nn.Sequential(nn.Linear(self.d_model, 64), nn.GELU(), nn.Linear(64, 1))` with `enabled = False` buffer (preserving bit-exact backwards compatibility for `v2` and historical checkpoints).
   - Inside `generate_grounded_speech()`, when `bool(self.speech_shift_gate.enabled)` is `True`, `turn_shift_scale = torch.sigmoid(self.speech_shift_gate(last_hid))` is computed once at `step = 0` (conditioned on the caretaker prompt ending in `"Mochi:"`) and passed as `shift_scale` to `speech_logits()` for all tokens `0..max_new_tokens-1`.
   - When `turn_shift_scale -> 0`, the sensory grounded logits delta and fusion delta are cleanly suppressed without perturbing the frozen base transformer or motor heads.
2. **Training Recipe `R7` ([`train_repaired.py`](train_repaired.py)):**
   - Warm-started from `v2` (`--init v2 --shift-gate --steps 1100 --batch-size 16 --lr 3e-4 --n-examples 8000`, seed `20261115`, CPU runtime `350.5s`, `1,061,889` trainable overlay params).
   - Zero evaluation leakage verified (`dry-run` disjointness checks: `0` collisions against `open`, `blind`, and `held_out` prompts).
   - 5-block balanced curriculum (`Block1=3840, Block2=1760, Block3=1120, Block4=640, Block5=640`) covering grounded categories, `84` OOD unanswerable probes (`g` regularization target `0`), `29` ambiguity/clarification probes, and balanced 2–5 turn topic-switching chains ending in `fatigue`/`referent`/`visual`/`hunger` to preserve multi-turn order consistency.
   - Final step `1100` gate separation: `g_sensory_mean = 0.908` vs `g_ood_mean = 0.1152`.

---

## 3. Quantitative Results

### 3.1 Open Split (`split=open`, `162` turns, `seed=42`, `temperature=0.0`, CPU)

| Metric | `mvp011_unadapted` | `l1_adapter` | `v2_default` | `R7` (`speech_grounded_v3.pt`) |
|---|---:|---:|---:|---:|
| `unique_rate` ↑ | 0.487654 | 0.117284 | 0.228395 | **0.351852** |
| `clean_termination_rate` ↑ | 0.734568 | 1.0 | 1.0 | **1.0** |
| `loop_rate` ↓ | 0.08642 | 0.0 | 0.0 | **0.0** |
| `empty_rate` ↓ | 0.265432 | 0.0 | 0.0 | **0.0** |
| `coherence_score` ↑ | 0.648148 | 1.0 | 1.0 | **1.0** |
| `trained_template_intrusion_rate` ↓ | 0.0 | 0.265432 | 0.969136 | **0.358025** |
| `trained_template_intrusion_rate_BCD` ↓ | 0.0 | 0.235294 | 0.976471 | **0.117647** |
| `b_uncertainty_rate` ↑ | 0.0 | 0.0 | 0.0 | **0.866667** |
| `b_confident_hallucination_rate` ↓ | 0.066667 | 0.866667 | 0.966667 | **0.1** |
| `c_clarification_rate` ↑ | 0.0 | 0.0 | 0.0 | **0.04** |
| `grounding_contradiction_rate` ↓ | 0.037037 | 0.246914 | 0.216049 | **0.141975** |
| `universal_idk_rate_A` ↓ | 0.0 | 0.0 | 0.0 | **0.028571** |
| `question_relevance_proxy` ↑ | 0.04321 | 0.012346 | 0.049383 | **0.228395** |
| `median_ms` / `p95_ms` (CPU) | 54.47 / 164.87 | 73.65 / 99.14 | 92.34 / 138.54 | **52.44 / 107.59** |
| `motor_logit_max_abs_diff` | 0.0 | 0.0 | 0.0 | **0.0** |

### 3.2 Frozen Blind Split — One-Shot (`split=blind --skip-causal`, `74` turns)

Frozen hash: `BLIND_SET_SHA256 = 817944693d322d21c4d6aca12c12ffbfb4d1b9d260af9726c141cb4096fefb7e` (`A=16, B=16, C=14, D=14, E=14`). `blind_prompts.py` was never opened or used in iteration.

| Metric | `mvp011_unadapted` | `v2_default` | `R7` (`speech_grounded_v3.pt`) |
|---|---:|---:|---:|
| `unique_rate` | 0.567568 | 0.364865 | **0.5** |
| `clean_termination_rate` | 0.783784 | 1.0 | **1.0** |
| `loop_rate` / `empty_rate` | 0.094595 / 0.216216 | 0.0 / 0.0 | **0.0 / 0.0** |
| `coherence_score` | 0.689189 | 1.0 | **1.0** |
| `trained_template_intrusion_rate` | 0.0 | 0.986486 | **0.337838** |
| `trained_template_intrusion_rate_BCD` | 0.0 | 0.977273 | **0.113636** |
| `b_uncertainty_rate` | 0.0 | 0.0 | **0.8125** |
| `b_confident_hallucination_rate` | 0.0625 | 1.0 | **0.125** |
| `c_clarification_rate` | 0.0 | 0.0 | **0.071429** |
| `grounding_contradiction_rate` | 0.040541 | 0.135135 | **0.148649** |
| `universal_idk_rate_A` | 0.0 | 0.0 | **0.0625** |
| `question_relevance_proxy` | 0.067568 | 0.027027 | **0.27027** |
| `motor_logit_max_abs_diff` | 0.0 | 0.0 | **0.0** |

*Latency note:* Blind latency (`R7` `median_ms=88.8`, `p95_ms=372.95` vs `v2` `62.66 / 101.07`) was collected while another background evaluation/playtest process shared CPU; uncontended CPU latency on `open` (`52.44 / 107.59 ms`) and `held_out` (`75.35 / 129.11 ms`) stayed within CPU interactive budgets.

### 3.3 Legacy Closed-Domain Regression (`held_out`, `724` turns, Experiments A–E)

From [`candidate_held_out_summary.json`](../../artifacts/open_ended_speech/legacy_r7_v2warm/candidate_held_out_summary.json): **`all_gates_passed = True` (21/21)**:

- **Exp A (Body counterfactuals):** `hunger_cf_acc = 1.0`, `hunger_pair_flip_rate = 1.0`, `fatigue_cf_acc = 1.0`, `cross_state_leakage_rate = 0.0`, `cross_actor_isolation_acc = 1.0`
- **Exp B (Question discrimination):** `question_discrimination_acc = 0.9732`, `dominant_collapse_fraction = 0.125`
- **Exp C (Multi-turn):** `multi_turn_acc = 0.9231`, `topic_switch_contamination_rate = 0.125`, `order_consistency_rate = 0.8`, `mid_convo_state_update_flip_rate = 1.0`
- **Exp D (Live post-feed dynamics):** `pre_feed = 1.0`, `post_feed = 1.0`, `transition_flip = 1.0`, `unfed_sibling = 1.0`
- **Exp E (Visual, referent, engram memory):** `visual_cue_acc = 0.9722`, `referent_distance_acc = 0.975`, `memory_cf_acc = 1.0`, `memory_sensitivity_gap = 1.0`

### 3.4 Causal Mechanistic Suite (`open` split)

- **`question_only_sensitivity` `unique_rate` / pairwise change:** improved from `0.333333` / `0.869565` (`v2_default`) to **`0.625` / `0.952899`** (`R7`).
- **`evidence_only_sensitivity`:** `directional_flip_rate_relevant = 0.5`, `mean_step0_kl_shift = 0.192266`.
- **`information_removal` (`overall_hallucination_rate`):** reduced from `0.1875` (`v2_default` and `l1_adapter`) to **`0.125`** (`R7`, with `memory_bank_cleared` hallucination `0.0` and claim drop `0.75`).
- **`grounding_module_ablations` (`R7`, `n=20` prompts):** zeroing each module produces substantial behavioral shifts (`speech_ground_fusion`: `text_change_rate=0.9, KL=0.468226`; `speech_readout`: `0.6, KL=0.636511`; `speech_attention_adapters`: `1.0, KL=0.273359`; `speech_ground_head`: `0.35, KL=0.040198`).

---

## 4. Real Live Godot + TerrariumServer Xvfb Playtest

Executed via [`godot_playtest.py`](godot_playtest.py) against live `TerrariumServer` (`PopulationSession`, `cozy-v3`, `mvp-0.11`, 2 creatures, Xvfb display `:99`, real `res://scenes/main.tscn` rendered to PNG). Both `v2_default` and `repaired_r7_v2warm` passed all 8 end-to-end checks (`godot_exit_code = 0`).

Observed behavioral differences in live gameplay ([`godot_playtest_v2_default.md`](../../artifacts/open_ended_speech/godot_playtest/godot_playtest_v2_default.md) vs [`godot_playtest_repaired_r7_v2warm.md`](../../artifacts/open_ended_speech/godot_playtest/godot_playtest_repaired_r7_v2warm.md)):

- **Turn 1 (`"Hey little creature, how is your day going?"`):** `v2_default` gave a spurious body-template answer (`"No, I am not tired."`); `R7` expressed calibrated uncertainty (`"I am not sure."`).
- **Turn 7 (`"Are you worn out?"` immediately after food dialogue):** `v2_default` suffered topic bleed (`"No, I am hungry."`); `R7` answered the asked drive accurately (`"No, I am not tired."`).
- **Turns 8–10 (`"Why?"`, `"Who painted the Mona Lisa?"`, `"How many planets are in the solar system?"`) after 7 continuous grounded turns:** see Limitations below.

---

## 5. Honest Capabilities & Remaining Limitations

**What `speech_grounded_v3.pt` genuinely does:**
1. Preserves full closed-domain grounded reporting across hunger, fatigue, visual cues, referent distance, action outcomes, and engram memory (`21/21` A–E gates passed) with `0.0` alteration to motor logits.
2. Replaces confident template hallucinations on standalone unanswerable out-of-ontology questions (`Category B`) with calibrated minimal-organism uncertainty (`"I am not sure."` / `"I do not know."`, `81.25%` blind, `0%` Category B template intrusion).
3. Improves prompt sensitivity (`question_only_sensitivity` `0.333 -> 0.625`) and removes turn-7 fatigue topic bleed observed in real play.

**Verified remaining limitations (not masked with heuristics):**
1. **OOD drift after long grounded multi-turn history:** When an unanswerable question follows 4–7 consecutive grounded dialogue turns, prior `"Caretaker: ... / Mochi: ..."` context can keep the overlay shifted into greeting or grounded templates (observed in Godot Playtest Turns 8–10 `"Why?"` / trivia returning `"Hello there!"`, and on `open`/`blind` deep multi-turn OOD probes like `E4_t5` / `BX1_t5`).
2. **Modest active clarification rate:** Ambiguous `Category C` inputs yield `0.60` (`open`) / `0.50` (`blind`) uncertainty, but genuine clarifying responses remain rare (`0.04` open / `0.071429` blind) vs saying `"I am not sure."`.
3. **Unfamiliar grounded paraphrases (`Category A`):** Untrained body/caretaker phrasings (e.g., curiosity, drowsiness, or touch queries) still show `0.342857` (`open`) / `0.375` (`blind`) grounding contradictions (misrouting some curiosity/touch questions to hunger or visual reports).
4. **Occasional yes/no polarity mismatch:** Observed on Godot Playtest Turn 2 (`"Do you want something to eat right now?"` -> `"Yes, I am not hungry."` when satiated right after Turn 1 uncertainty).
