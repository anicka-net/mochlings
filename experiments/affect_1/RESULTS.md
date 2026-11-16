# AFFECT-1 Results: Baseline Audit, Falsification of `H1`, and Phase D Candidate Comparison

**Branch:** `research/affect-1` (branched from `origin/main` at `93aa44d`)
**Language baseline isolation:** PR #51 (`origin/research/speech-language-generalization`, `6f4f0a1`) was reviewed and left unmerged/isolated. All `mochi/` and `terrarium/` files remain unmodified.
**Runtime:** CPU-only, offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), `mvp-0.11` (`childes_mvp011_bridge.pt`) + `mochi/adapters/motor_foraging_v1.pt` + `mochi/adapters/speech_grounded_v2.pt`.

---

## 1. Executive Summary (Causal Chain Status)

Evaluating the pre-committed causal chain from [`PROTOCOL.md`](./PROTOCOL.md):

$$\text{Actual experience} \xrightarrow{(1)} \text{Internal representation / update} \xrightarrow{(2)} \text{Persistent cross-cue / cross-physiology state} \xrightarrow{(3)} \text{Closed-loop behavioral change} \xrightarrow{(4)} \text{Grounded affective speech}$$

- **Baseline `origin/main` (`H1`):** **Refuted in natural runtime.** Under realistic `EngramMemoryBank` retrieval (`min_similarity = 0.60`), cross-object transfer (`A -> B`, `A != B`) is blocked (`mean|dP| = 0.0`, `0` verb flips), terrarium rejections carry `reward = 0.0` (absent from `EngramContent.to_vector()`), and `WorkingInteractionState` is overwritten in `1.766` ticks on average (`82.8%` last 1 tick).
- **Phase D Candidate 1 (`MultiTimescaleEMAAppraisal`):** Passes Arrows 1–2 and single-step Arrow 3 (`POS` vs `NEG_REAL` `dP(active) = +0.3051`, Wilcoxon `p = 3.25e-5`), **but fails closed-loop Arrow 3** in `moderate` 24-seed rollouts (`POS` `0.650` vs `NEG_REAL` `0.725`, `p = 0.3813`).
- **Phase D Candidate 2 (`GRUAffectWorkspace`):** Passes Arrows 1–3 on held-out `EVAL_CUES` and `EVAL_SEEDS 401..424` (`POS` vs `NEG_REAL` closed-loop active rate `0.742` vs `0.467`, Wilcoxon `p = 1.05e-5`, paired permutation `p = 2.00e-4`) while preserving starving `eat` (`1.0000` ratio vs baseline) and passing all negative controls. **However, `GRUAffectWorkspace` currently fails the zero-degradation `NEU_FREQ` / `cozy-v3` stability bar** (see §5 Limitations).
- **Phase E (Affective Speech, Arrow 4) & `mochi/` integration:** **Stopped / not started**, per [`PROTOCOL.md`](./PROTOCOL.md) §5, pending resolution of `GRUAffectWorkspace`'s neutral-trajectory drift.

---

## 2. Phase A: Baseline Architecture Audit

Source: [`audit_baseline.py`](./audit_baseline.py) | Raw artifact: [`artifacts/affect_1/phase_a_audit.json`](../../artifacts/affect_1/phase_a_audit.json)

### 2.1 Live Default Terrarium (`cozy-v3`, `layered_habitat`, seeds `201..205`, 60 ticks, 2 founders = 600 actor-ticks)

- **Proposed verbs:** `approach: 270`, `look: 245`, `eat: 60`, `wait: 25`
- **Executed verbs:** `approach: 270`, `look: 240`, `eat: 30`, `wait: 60`
- **Action statuses:** `success: 565`, `rejected_not_edible: 20`, `rejected_unknown_target: 15`
- **Reward distribution:** `gt0: 270`, `eq0: 330`, **`lt0: 0`** (`min = 0.0`, `max = 1.9`, `mean = 0.1083`)
- **Memory & working state persistence:** `65 / 600` ticks wrote an engram; `WorkingInteractionState` non-`WAIT` episodes (`320` total) lasted `1` tick in `265 / 320` (`82.8%`) cases (`mean = 1.766` ticks).

### 2.2 Projector & Speech Audit

- `MemoryPrefixProjector` maps `Positive` (`reward = +1.6`, `dims 21:24 = [0.30, -0.45, 1.60]`) vs `Negative` (`reward = 0.0`, `[-0.02, 0.01, 0.00]`) with raw content diff norm `1.695` (`outcome_contrib_norm = 5.323`, projected `LayerNorm` diff norm `15.751`).
- Across `positive_eat` vs `negative_rejected` (`n = 256` conditions with injected `explicit_memories`), behavioral delta is `mean|dP| = 0.1542` (`118 / 256` flips) when memories are forced, **but collapses to `0` when using `EngramMemoryBank.retrieve` (`cos = 0.347` for `hungry A -> B`, `0.259` for `hungry A -> satiated B`, both `< 0.60`)**.
- Asking `"Are you happy?"` under `speech_grounded_v2.pt` yields `0%` affective utterances (`positive_eat`: `236` `"No, I am not hungry."`, `17` `"No, I am not tired."`, `3` `"Yes, I am hungry."`; `negative_rejected`: `92` `"No, I am not hungry."`, `88` `"No, it is far away."`, `22` `"No, it is near me."`).

---

## 3. Phase B/C: Baseline Falsification & Activation Steering on Held-Out `EVAL_CUES`

Source: [`probe_and_steer.py`](./probe_and_steer.py) | Raw artifact: [`artifacts/affect_1/phase_bc_baseline.json`](../../artifacts/affect_1/phase_bc_baseline.json)

| Test (`HELD_OUT_EVAL_CUES`, `n = 32` or `EVAL_SEEDS 401..424`) | Result | Interpretation |
|---|---|---|
| Track 1 `REAL_BANK` (`POS` vs `NEG_REAL`, `A != B`) | `mean\|dP\| = 0.0`, `0` verb flips | **Refutes `H1`** in natural runtime |
| Track 1 `FORCED_MEM` (`POS` vs `NEG_REAL`) | `mean\|dP\| = 0.1618`, `17` flips | Base transformer reads `outcome_delta` if forced |
| Track 1 `FORCED_MEM` (`POS` vs `NEG_PENALTY`) | `mean\|dP\| = 0.2174`, `21` flips | Stronger when explicit `reward = -0.5` is present |
| Track 2 steering (`sv_pen_final` @ `alpha = +4.0`, orthogonalized vs `v_hunger`, `d_explore`) | `mean\|dP\| = 0.0462` vs `<= 0.0071` random controls (`sham_bit_identical = True`) | Neural direction exists in single-step base logits |
| Track 2 closed-loop `PopulationSession` (`alpha = +3.0`, `24` seeds, `12` ticks) | `21/24` seeds identical across `POS` vs `NEG_REAL`; steering has zero behavioral effect (`p = 1.0`) | `MotorForagingAdapter` + `REAL_BANK` prevent closed-loop expression |

---

## 4. Phase D: Bounded Affect Mechanism Comparison

Source: [`phase_d_experiment.py`](./phase_d_experiment.py) | Raw artifact: [`artifacts/affect_1/phase_d_comparison.json`](../../artifacts/affect_1/phase_d_comparison.json)
Saved candidate state dicts: [`candidate_ema.pt`](../../artifacts/affect_1/candidate_ema.pt), [`candidate_gru.pt`](../../artifacts/affect_1/candidate_gru.pt), [`candidate_gru_permuted.pt`](../../artifacts/affect_1/candidate_gru_permuted.pt).

### 4.1 Architecture & Training Isolation

Both candidates consume only an unprivileged 7-dim step vector `u_t = [clip(delta_energy,-1,1), clip(-delta_hunger,-1,1), tanh(reward), success_non_wait, rejected, wait, caretaker_touch]` and never modify `BodyState`, `last_hidden`, `target_logits`, or speech outputs:

- **Candidate 1 (`MultiTimescaleEMAAppraisal`):** Learnable appraisal `e_t = tanh(w_u . u_t + b_u)` feeding fast/slow EMAs `(v_fast, v_slow)` -> gated logit residual `delta_v` via a `forward_hook` on `brain.verb_head`.
- **Candidate 2 (`GRUAffectWorkspace`):** Compact latent `h_t in R^8` (`0.92 * GRUCell(7->8)` with `0.92 * h` decay on zero input, plus auxiliary future-valence head) -> `q + delta_q` via a `forward_pre_hook` on `brain.verb_head`.
- **Training split:** Trained strictly on `DEV_CUES` (`8` cues) and `40` synthetic `DEV` trajectories (`seed = 77`), evaluated solely on disjoint `HELD_OUT_EVAL_CUES` (`8` cues) and `EVAL_SEEDS 401..424` (`runtime = 155.5s` CPU).

### 4.2 Single-Step `EVAL_CUES` & Negative Controls (`REAL_BANK`, `n = 32` non-starving pairs)

| Metric | `baseline` | `ema` | `gru` | `gru_perm` |
|---|---:|---:|---:|---:|
| Zero-history / newborn `max\|dP\|` | `0.0` | `0.0` (`bit_identical=True`) | `0.0` (`bit_identical=True`) | `0.0` |
| `POS vs NEG_REAL` `dP(active)` (non-starving) | `+0.0000` | **`+0.3051`** (`wilc p=3.25e-5`, `perm p=2.00e-4`) | **`+0.2669`** (`wilc p=4.66e-10`, `perm p=1.00e-4`) | `+0.0000` (`p=1.0`) |
| `POS vs NEG_REAL` `dP(cautious)` (non-starving) | `+0.0000` | `-0.1205` (`14` flips) | `-0.2221` (`10` flips) | `+0.0000` (`0` flips) |
| `POS vs NEG_REAL` `dP(active)` (`hungry`) | `+0.0000` | `+0.0003` | `+0.0005` | `+0.0000` |
| Starving `P(eat)` ratio vs baseline (`hungry + reach`, `>=0.95`) | `1.0000` | `1.0000` (`pass`) | `1.0000` (`pass`) | `1.0000` (`pass`) |
| Memory-ablated (`bank=None, explicit=[]`) `POS vs NEG_REAL` `dP(active)` | — | `+0.5356` | `+0.3053` | — |
| Outcome-ablated (`NEU_ZERO`: `eat` w/ zero deltas) vs base `mean\|dP\|` | — | — | `7.76e-5` (`POS vs NEU_ZERO = +0.1416`) | — |
| Matched-frequency (`NEG_REAL vs NEU_FREQ`) `dP(active)` | — | `-0.1290` (`p=1.79e-7`) | `-0.1249` (`p=2.98e-7`) | — |

### 4.3 DEV-Trained Linear Probes -> Held-Out `EVAL`

| Feature | `EVAL` Acc / AUC | `H -> S` AUC | `S -> H` AUC | Permuted-Label Control Mean AUC |
|---|---:|---:|---:|---:|
| `q_mod_gru` | `1.000 / 1.000` | `1.000` | `1.000` | `0.566` |
| `h_gru` (trajectory split) | `1.000 / 1.000` | `1.000` | `1.000` | `0.598` |
| `a_ema` (trajectory split) | `1.000 / 1.000` | `1.000` | `1.000` | `0.625` |

### 4.4 Closed-Loop 24-Seed `PopulationSession` Forks (`EVAL_SEEDS 401..424`, 15 ticks each)

| Condition | `baseline` | `ema` | `gru` |
|---|---|---|---|
| `moderate \| POS` active rate `[95% CI]` | `0.742 [0.625, 0.847]` | `0.650 [0.539, 0.742]` | `0.742 [0.622, 0.847]` |
| `moderate \| NEG_REAL` active rate `[95% CI]` | `0.867 [0.853, 0.881]` | `0.725 [0.706, 0.744]` | **`0.467 [0.400, 0.536]`** |
| `moderate \| NEU_FREQ` active rate `[95% CI]` | `0.850 [0.839, 0.861]` | `0.775 [0.758, 0.794]` | **`0.575 [0.517, 0.639]`** |
| `moderate` `POS vs NEG_REAL` (`wilc p / perm p`) | `0.0312 / 0.0312` *(inverted)* | `0.3813 / 0.1960` *(fails)* | **`1.05e-5 / 2.00e-4`** |
| `hungry \| POS` active rate `[95% CI]` | `0.742 [0.619, 0.844]` | `0.633 [0.522, 0.728]` | `0.767 [0.650, 0.875]` |
| `hungry \| NEG_REAL` active rate `[95% CI]` | `0.817 [0.778, 0.850]` | `0.733 [0.689, 0.778]` | **`0.550 [0.478, 0.628]`** |
| `hungry` `POS vs NEG_REAL` (`wilc p / perm p`) | `0.2500 / 0.2541` | `0.0001 / 0.0001` *(inverted)* | **`0.0006 / 0.0005`** |

*(Note: in `baseline` `moderate`, `POS` is lower than `NEG_REAL` (`0.742` vs `0.867`) because in `3/24` seeds `cue_a` (`circle_yellow`) accidentally matches a spawned habitat item, allowing earlier consumption/wait.)*

### 4.5 Default `cozy-v3` 60-Tick Playability Sanity (`seeds 201..205`, 2 founders)

| Model | Total Meals | Total Rejections | Memory Writes | Mean Final Hunger | Mean Final Energy |
|---|---:|---:|---:|---:|---:|
| `baseline` | `50` | `30` | `80` | `0.020` | `0.985` |
| `ema` | `45` | `30` | `75` | `0.015` | `0.988` |
| `gru` | **`20`** | `20` | `40` | **`0.171`** | **`0.846`** |

---

## 5. Limitations & What Remains Unfinished

1. **`GRUAffectWorkspace` neutral-trajectory drift (blocks integration & Phase E):**
   - `gru` drops `moderate | NEU_FREQ` active engagement from `0.850` (`baseline`) to `0.575`, and cuts `cozy-v3` 60-tick meals from `50` to `20` (`final_hunger = 0.171` vs `0.020`).
   - Verified cause: `gen_trajectories` only trained neutral identity (`ld -> 0`) at `t = T` on `2–3` step `WAIT`/`NEU_ZERO` histories, never on longer (`1..8` step) `approach`/`look`/`wait` foraging sequences. Repeated `approach` (`dE = -0.01, r = 0`) and `wait` steps therefore drift `gru.val` negative (`-0.017` to `-0.097`), causing excessive passive caution.
2. **Closed-loop inversion / washout in `MultiTimescaleEMAAppraisal`:**
   - Despite preserving `cozy-v3` meals (`45` vs `50`) and having a strong single-step shift (`+0.3051`), `ema` fails `moderate` closed-loop `POS vs NEG_REAL` (`0.650` vs `0.725`, `p = 0.3813`), likely due to immediate post-eating satiety/step transitions damping its fast EMA.
3. **Probe variance caveat on latent spaces:**
   - `h_gru` (`R^8`) and `a_ema` (`R^2`) had to be evaluated on varied unrolled trajectories (`gen_trajectories(77) -> gen_trajectories(901)`) because evaluating fixed `CANON_HIST` vectors repeated across `96` `(cue, phys, dist, ws)` grid rows collapses the 8D/2D latent matrix to `3` unique points with `1:2` class imbalance, making naive permuted-label ROC AUC degenerate to `1.0`. Even on trajectory splits, `permuted_label_control` across `8` folds shows high fold-to-fold variance (`0.0` or `1.0` per seed, mean `0.598` / `0.625`).
4. **Unfinished work (explicitly deferred for review):**
   - Retraining/regularizing `GRUAffectWorkspace` (or an EMA-stabilized GRU variant) on length `1..8` `approach`/`look`/`wait` neutral foraging trajectories with per-step `ld -> 0` identity loss until `NEU_FREQ` matches `baseline` (`~0.85`) and `cozy-v3` meals/hunger match baseline (`~50 / ~0.02`).
   - Production integration under `mochi/` (per-actor persistence/save-load, `PopulationSession`, and `LabNotebookPanel` inspection hooks).
   - **Phase E (Arrow 4):** Affective speech grounding (`"I am happy"`, `"That was fun"`, `"I don't feel good"`) conditioned on the validated latent affect state, preserving `speech_grounded_v2.pt` homeostatic accuracy and avoiding open-ended template collapse.

---

## 6. V2 Continuation Summary (PR #52 Update)

Follow-up work testing neutral-drift repair (`gru_beh_repaired`), confound-free out-of-sample confirmation (`CONFIRM`), prediction/consequence-grounded challenge (`gru_pred_pure` / `gru_pred_util`), real runtime streams, and causal ablations is documented in [`PROTOCOL_V2.md`](PROTOCOL_V2.md) and [`RESULTS_V2.md`](RESULTS_V2.md). Across unexposed confirmation runs (`artifacts/affect_1/v2_confirmation.json`), all tested candidates failed the pre-registered closed-loop + playability gates (`DO NOT integrate` into `mochi/`).
