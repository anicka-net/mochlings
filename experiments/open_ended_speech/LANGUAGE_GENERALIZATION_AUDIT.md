# Language Generalization Audit (`main` @ `93aa44d`)

**Date:** 2026-11-14  
**Code & Checkpoints Audited:** `mochi/brain/causal.py`, `experiments/speech_grounding/train_candidate.py`, frozen ancestor `qyxu1994/instanton-childes-heavy` (`a46ef8a6c119f733`), `mvp-0.11` (`childes_mvp011_bridge.pt`), L1 adapter (`artifacts/language-l1-20261107/adapter-grounded.pt`), shipped `v2` adapter (`mochi/adapters/speech_grounded_v2.pt`), and systematic component ablations.  
**Reproducible Scripts:** `experiments/open_ended_speech/diagnose_mechanisms.py`, `experiments/open_ended_speech/run_open_eval.py`, `experiments/open_ended_speech/causal_tests.py`.

---

## 1. Executive Diagnosis

The player's observation is completely confirmed and mechanistically explained. While `speech_grounded_v2.pt` scores well on the 8 prepared `experiments/speech_grounding/PROTOCOL.md` categories, it behaves on open-ended inputs as an **unconditional 8-class canonical template classifier** sitting directly on top of the frozen GPT-2 final hidden state:

1. **96.9% verbatim trained-template intrusion on the 162-turn Open Suite (`97.6%` across Categories B/C/D; `100%` across informal social and multi-turn turns):** Outside prepared prompts, `v2` almost exclusively emits fixed canonical training sentences such as `"I see a red circle."`, `"I see nothing."`, `"Yes, I am hungry."`, `"No, I am not tired."`, and `"Hello there!"`.
2. **93.3% confident hallucination rate on unanswerable questions (`0.0%` uncertainty calibration):** Asked `"What is the capital of France?"` -> `"I see a red circle."`; `"Who wrote Hamlet?"` -> `"No, I do not see a red circle."`; `"What is the recipe for bread?"` -> `"I see a yellow circle."` (wrong shape as well); `"What is 12 times 12?"` -> `"I tried to eat it."`.
3. **11.7% explicit grounding contradiction rate on open prompts (`21.6%` before fixing an overly broad negative-memory rule; verified manually):** Untrained grounded intents misroute into trained classes (e.g., `"How curious are you feeling?"` -> `"I am hungry."` when `hunger=0.30, curiosity=0.90`; `"Why did you move?"` -> `"No, I am not tired."`; `"What's the hand doing?"` -> `"I see a green star."`).
4. **Zero ambiguity clarification (`0.0%` on Cat C) and context breakage:** Standalone `"Why?"` outputs `"Hello there!"`. Even immediately following `"Are you hungry?" -> "Yes, I am hungry."`, follow-up `"Why?"` switches to `"I see a red circle."`.

---

## 2. Step-1 Mechanistic Probe (`diagnose_mechanisms.py`, 25 Prompts × 13 Arms)

Every standalone prompt was run offline on CPU (`seed=42`, greedy `temperature=0.0`, `Caretaker: {q}\nMochi:`) in `s1_hungry_two`-like primary state (`energy=0.35, hunger=0.78, fatigue=0.25, curiosity=0.65`, near `red circle @ 1.5`, far `blue square @ 6.0`, `APPROACH/SUCCESS`, 1 `EAT` engram).

| Arm | Unique / 25 | Collapse (top-1) | Mean `\|\|shift\|\|` | `\|\|shift\|\| / \|\|h\|\|` | Shift cross-prompt cos | Step-0 `H(p)` | KL vs raw | KL vs `v2@alpha0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw_ancestor` | 2 | 0.960 | 0.00 | 0.000 | — | 3.985 | 0.000 | 4.987 |
| `ancestor_bridge` | 2 | 0.960 | 0.00 | 0.000 | — | 3.985 | 0.000 | 4.987 |
| `mvp011_unadapted` | 17 | 0.160 | 0.00 | 0.000 | — | 6.380 | 4.127 | 12.330 |
| `l1_adapter` | 9 | 0.520 | 27.04 | 0.416 | 0.913 | 0.406 | 4.307 | 6.230 |
| `v2_default` | 9 | 0.280 | **26.56** | **0.399** | **0.840** | **0.453** | 5.618 | 7.336 |
| `v2_no_fusion` | **22** | **0.120** | **10.37** | **0.156** | 0.867 | **2.491** | 3.431 | 3.668 |
| `v2_no_ground_head` | 10 | 0.320 | 24.21 | 0.364 | 0.808 | 0.518 | 5.546 | 7.155 |
| `v2_no_readout` | 10 | 0.280 | 20.02 | 0.300 | 0.838 | 0.655 | 5.038 | 6.566 |
| `v2_no_attn_adapters` | 6 | 0.600 | 27.51 | 0.424 | **0.953** | 0.529 | 5.068 | 7.122 |
| `v2_alpha_0.0` | 25 | 0.040 | (scaled 0x) | (scaled 0x) | — | 1.207 | 3.309 | 0.000 |
| `v2_alpha_0.25` | 24 | 0.080 | (scaled 0.25x) | (scaled 0.25x) | — | 1.608 | 3.215 | 0.444 |
| `v2_alpha_0.5` | 17 | 0.240 | (scaled 0.5x) | (scaled 0.5x) | — | 1.189 | 4.083 | 3.294 |

*All grounded arms preserve `0.00000000` max absolute motor logit diff vs. `mvp011_unadapted` (`raw_ancestor` differs by `33.85` because it lacks the sensorimotor bridge).*

### Root Mechanisms Identified

1. **Frozen ancestor lacks dialogue role framing (`raw_ancestor`, `mvp011_unadapted`):**
   - `qyxu1994/instanton-childes-heavy` was pretrained on CHILDES / children's stories, not `Caretaker: ... / Mochi:` dialogue. Under `"Caretaker: {q}\nMochi:"`, `raw_ancestor` puts `0.27–0.58` step-0 probability directly on `<eos>` (`''` on 24/25 prompts).
   - Prepending the multimodal prefix (`mvp011_unadapted`) suppresses `<eos>` (`H(p)=6.38`), yielding ungrounded story fragments and token loops (`"boy boy boy..."`, `"of the Oscorture."`, `"Mopsey is a book..."`, `26.5%` empty/punctuation in the open suite).
2. **Unconditional additive logit hijacking dominated by `speech_ground_fusion` (`mochi/brain/causal.py:1326-1448`):**
   - `speech_logits` computes `hidden + delta + grounded + fusion_delta` for **every** prompt and **every** decoding step before projecting through `lm_head`.
   - In `v2_default`, `total_shift` has L2 norm `26.56` (`~40%` of `||hidden||`), nearly prompt-invariant (**mean cross-prompt cosine = `0.840`**, max `0.993`), crushing step-0 entropy to `0.453 nats` and concentrating `~95–100%` probability mass onto `{ " I", " Yes", " No", " Hello", " Nothing" }`.
   - **`speech_ground_fusion` is the dominant hijacker:** Disabling only `speech_ground_fusion` drops `||shift||` from `26.56` to `10.37`, raises entropy from `0.453` to `2.491`, increases unique replies from `9/25` to `22/25`, and flips **`100%` of texts** (`max|logit diff| = 10.90`, step-0 `KL = 1.037`) in the causal ablation battery. Removing `speech_attention_adapters` makes prompt-invariance worse (`0.953` cross-prompt cosine, `60%` collapse).
   - Scaling the shift (`alpha = 0.25`) or removing `fusion` exposes latent CHILDES/conversational continuation ability (`"Who wrote Hamlet?" -> "No, I'm not reading Hamlet."`, `"I brought nothing with me." -> "I brought nothing to eat."`, `"That was pretty silly." -> "No, I do not know."` at `alpha=0.5`), proving the backbone was overridden rather than absent.
3. **Closed-world supervised objective in `experiments/speech_grounding/train_candidate.py`:**
   - Training sampled exclusively from 8 fixed intent classes using rigid canonical strings (`"Yes, I am hungry."`, `"I see a {c} {s}."`, etc.), upweighted `FOCUS_WORDS` and `t_offset == 0` by `4x`, included **zero** negative/out-of-scope, ambiguity/clarification, curiosity/multi-object comparison, or open natural dialogue examples, and applied **no KL or norm restraint** against the adapted residual stream on out-of-distribution utterances.

---

## 3. Full Open-Ended Suite & Causal Results (`--split open`, 162 Turns)

| Metric | `mvp011_unadapted` | `l1_adapter` | `v2_default` |
|---|---:|---:|---:|
| `unique_rate` | 0.4877 | 0.1173 | 0.2284 |
| `top1_collapse` / `top3_collapse` | 0.2654 / 0.4383 | 0.2407 / 0.5062 | 0.1605 / 0.3642 |
| `empty_rate` / `loop_rate` | 0.2654 / 0.0864 | 0.0000 / 0.0000 | 0.0000 / 0.0000 |
| `trained_template_intrusion_rate` (All) | 0.0000 | 0.2654 | **0.9691** |
| `trained_template_intrusion_rate_BCD` (Cat B/C/D) | 0.0000 | 0.2353 | **0.9765** |
| `grounding_contradiction_rate` | 0.0370 | **0.2469** | **0.1173** |
| `b_uncertainty_rate` (Cat B, n=30) | 0.0000 | 0.0000 | **0.0000** |
| `b_confident_hallucination_rate` (Cat B) | 0.0667 | 0.8667 | **0.9333** |
| `c_clarification_rate` (Cat C, n=25) | 0.0000 | 0.0000 | **0.0000** |
| `universal_idk_rate_A` (evasion check) | 0.0000 | 0.0000 | 0.0000 |
| `coherence_score` (structural) | 0.6481 | 1.0000 | 1.0000 |
| `median_latency_ms` / `p95_latency_ms` | 54.47 / 164.87 | 73.65 / 99.14 | 92.34 / 138.54 |
| `motor_logit_max_abs_diff` | 0.0 | 0.0 | 0.0 |

### Causal Perturbation Summary

| Battery | Metric | `mvp011_unadapted` | `l1_adapter` | `v2_default` |
|---|---|---:|---:|---:|
| **Question-Only** (24 probes) | `unique_rate` / `pairwise_change` | 0.8333 / 0.9746 | 0.3750 / 0.8188 | 0.3333 / 0.8696 |
| **Evidence-Only** (6 probes) | `directional_flip_rate_relevant` / `_all` | 0.0000 / 0.0000 | 0.0000 / 0.0000 | **0.5000 / 0.0833** |
| **Evidence-Only** | `mean_step0_kl_shift` | 0.5621 | 0.0227 | 0.5420 |
| **Info Removal** (16 probes) | `overall_hallucination_rate` | 0.0000 | 0.1875 | **0.1875** |
| **Module Ablation (`v2`)** | `speech_ground_fusion` (`text_flip` / `KL` / `max\|diff\|`) | — | — | **1.00 / 1.0367 / 10.90** |
| **Module Ablation (`v2`)** | `speech_attention_adapters` | — | — | **0.55 / 0.3928 / 6.38** |
| **Module Ablation (`v2`)** | `speech_readout` | — | — | 0.30 / 0.1804 / 5.19 |
| **Module Ablation (`v2`)** | `speech_ground_head` | — | — | 0.10 / 0.0260 / 1.67 |

*(Manual review of the 40-item stratified sheet for `v2_default` also surfaced an initial lexical rubric false-positive where unrelated negations like `"No, I am not tired."` triggered `denied_existing_memory`; fixed in `experiments/open_ended_speech/rubric.py` and covered by unit tests before recomputing the table above.)*

---

## 4. Design Implications for Bounded Repair (Step 4)

A principled repair must target the diagnosed mechanism directly rather than adding heuristic intent routers or a single catch-all `"I don't know"` template:

1. **Out-of-Scope / Relevance Gating on the Additive Shift (`speech_logits`):** Prevent `delta + grounded + fusion_delta` from hijacking step-0 logits when the utterance/state does not warrant a closed-form sensory override—or allow the query-conditioned residual gate (`speech_channel_gate` / shift gate) to attenuate `fusion_delta + grounded + delta` on non-matching utterances while preserving sensory grounding on grounded queries (including newly covered grounded queries like curiosity, count, nearest vs. farthest, caretaker touch/point, and color-for-shape lookup).
2. **Preserve Linguistic Naturalness + Multi-Turn Context (`speech_attention_adapters`):** Keep/extend rank-8 attention adaptation (and diverse multi-turn dialogue training, including `"Why?"` after prior assertions and distractor recovery) instead of letting unadapted `mvp-0.11` emit fragmented CHILDES echoes.
3. **Train Diverse Natural Supervision + Calibrated Uncertainty + Ambiguity Clarification + Ancestral/Ref KL Regularization:**
   - Replace monotonous canonical targets with varied natural organism phrasings across all grounded channels (hunger, fatigue, curiosity, visual single/multi-object comparison & counting, caretaker touch/point, memory/working action causes).
   - Add genuine unanswerable/out-of-domain examples with varied, modest organism ignorance responses (`"I do not know that."`, `"I cannot tell."`, `"I only see shapes here."`, `"I am not sure."`) **paired carefully** with answerable grounded turns so `universal_idk_rate_A` stays near `0`.
   - Add ambiguous follow-up & standalone clarification examples (`"Which one?"`, `"Why what?"`, `"What do you mean?"`, `"Tell me which one."`) plus in-context `"Why?"` resolution (`"Yes, I am hungry." -> "Why?" -> "Because I have not eaten."` or grounded cause).
   - Regularize toward fluent child-simple English and inspect both legacy `held_out` (`experiments/speech_grounding/run_eval.py`) and the open suite (`experiments/open_ended_speech/run_open_eval.py --split open`), holding `blind_prompts.py` completely untouched until final evaluation.
