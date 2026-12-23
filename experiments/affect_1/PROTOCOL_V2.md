# AFFECT-1 V2 Protocol (Pre-Registered Before Confirmation Runs)

**Branch / Baseline:** Continue from `research/affect-1` @ `84b4fac` (PR #52, based on `origin/main` `93aa44d`). Production `mochi/` and `terrarium/` remain untouched; PR #51 remains isolated.

---

## 1. Exposed vs. Fresh Evaluation Split (Strict Isolation)

- **Exposed / Contaminated (DO NOT reuse as final holdout):**
  - `EVAL_SEEDS = 401..424` and `COZY_SEEDS = 201..205` (used to diagnose baseline and Phase D mechanisms).
- **Training / Discovery Corpus ONLY (`DEV`):**
  - Cues: `DEV_CUES` (`8` Latin-balanced pairs from `PROTOCOL.md`).
  - Seeds: `DEV_SEEDS = 301..332` (`32` procedurally varied worlds across `layered_habitat` and `flat_debug`), plus synthetic `DEV` trajectory seed `77`.
- **Fresh Unexposed Confirmation Sets (`CONFIRM` — pre-registered here, run ONLY once models & hypotheses are frozen):**
  - Cues: `EVAL_CUES` (`8` pairs disjoint from `DEV_CUES` — note `4x4=16` cue universe only has 16 total `(shape, color)` pairs, so cross-cue generalization uses `EVAL_CUES`, while **all world seeds, object layouts, arenas, and recorded trajectories below are completely unexposed**):
  - **`CONFIRM_SEEDS = 501..524`** (`24` procedurally varied worlds in `layered_habitat`, verified confound-free).
  - **`CONFIRM_FLAT_SEEDS = 551..566`** (`16` procedurally varied worlds in `flat_debug` — multi-environment confirmation).
  - **`COZY_CONFIRM_SEEDS = 601..610`** (`10` default `cozy-v3` 60-tick worlds with varied actor starting poses/seeds + canonical unperturbed default `seed=42` regression check, `2` founders).
  - **`REAL_CONFIRM_SEEDS = 651..666`** (`16` unexposed worlds from which real unmodified runtime interaction trajectories are recorded for online update & replay tests).

---

## 2. Task 2 — Confound Elimination & Paired-World Verification

Every paired closed-loop test MUST assert all 6 invariants before collecting candidate data:

1. **Non-trivial world diversity across seeds:** `CONFIRM_SEEDS` randomize founder starting coordinates and authored non-colliding world stimuli using `random.Random(seed)` so seeds do not collapse to identical trajectories.
2. **Exact snapshot equivalence:** All counterfactual arms (`POS`, `NEG_REAL`, `NEU_FREQ`, `baseline`) restore from a deep-copied `PopulationSaveManager.save_to_dict` snapshot, matching `BodyState`, entities, `WorkingInteractionState`, `world.rng`, `action_selector.rng`, and `context_tokens`.
3. **Zero cue-A collision:** Prior history cue `A` satisfies:
   - `(A.shape, A.color)` is **strictly absent** from `rt.habitat.entities` at the snapshot tick, and
   - `A.shape != B.shape and A.color != B.color` for the novel test entity `B`.
4. **Baseline bit-identity invariant:** Under the confound-free paired arena, the unmodified `origin/main` baseline MUST exhibit `0 / 24` seed discrepancies across `(POS, NEG_REAL, NEU_FREQ)` (`max |diff| == 0.0`).
5. **Independent test-retest unit:** Paired Wilcoxon signed-rank and two-sided paired sign-flip permutation tests operate over the `N = 24` (`layered_habitat`) and `N = 16` (`flat_debug`) independent world seeds.

---

## 3. Models & Objectives Compared (Task 1 & Task 3)

All neural affect modules take ONLY the unprivileged 7-dim step vector `u_t` (`delta_energy`, `-delta_hunger`, `tanh(reward)`, `success_non_wait`, `rejected`, `wait`, `caretaker_touch`) and hook `verb_head` (`last_hidden`, `target_logits`, `BodyState`, and `speech` untouched):

1. **`baseline`:** Unmodified `origin/main` (`mvp-0.11` + `motor_foraging_v1.pt`).
2. **`ema`:** Phase D `MultiTimescaleEMAAppraisal` (`candidate_ema.pt` baseline reference).
3. **`gru_old`:** Unrepaired Phase D `GRUAffectWorkspace` (`candidate_gru.pt` failure reference showing neutral drift).
4. **`gru_beh_repaired` (Task 1 Repair):** Behavior-supervised `GRUAffectWorkspace` repaired by regularizing on **real `DEV` neutral segments (`1..20` steps of `approach/look/wait` cycles)** + multi-step per-tick `ld -> 0` / `KL(P || P_base) -> 0` identity preservation on neutral histories without disabling affective updates on outcome streaks.
5. **`gru_pred_pure` (Task 3 — Pure Outcome Prediction):** `GRUCell(7 -> 8)` trained strictly on real `DEV_SEEDS 301..332` interaction streams (ZERO action labels `Q_pos/Q_neg`) to predict discounted future reward $V_t$, next-step reward $\hat{r}_{t+1}$, next-step rejection risk $\hat{p}_{\text{rej}}(t+1)$, and online prediction error $\delta_t = r_t - \hat{r}_{t|t-1}$. Used to test **incremental information beyond `(BodyState, last_action, simple_decayed_reward_sum)`** (Task 3) and **expectation/disappointment** (Task 4).
6. **`gru_pred_util` (Task 3 — Consequence-Grounded Appraisal Policy):** Freeze (or jointly preserve) the outcome-predictive `GRUCell` representation from `gru_pred_pure` and learn the `delta_q` readout from **realized `DEV` step consequences** (advantage-weighted outcome utility: upweight actions followed by realized positive reward/relief, downweight actions yielding unrewarded rejections, plus neutral identity stability when predicted deviation from baseline is ~0), with **ZERO manually specified `POS -> approach/push` or `NEG -> wait/retreat` targets**.
7. **`gru_perm`:** Permuted-outcome training control on `DEV`.

---

## 4. Pre-Registered Acceptance Gates

A candidate is considered viable for future integration ONLY if ALL of the following hold on fresh `CONFIRM` sets:

1. **Neutral-Drift & Playability Preservation (Task 1):**
   - Extended real neutral streams (`length 10..20`): single-step `mean|dP|` vs `baseline <= 0.015`.
   - Confound-free closed-loop `NEU_FREQ` active rate within `±0.05` of `baseline` (no passive drift).
   - Fresh `COZY_CONFIRM_SEEDS` (`60` ticks, `layered_habitat` & `flat_debug`) + canonical `seed=42`: meals eaten `>= 90%` of `baseline`, rejections `<= baseline + 2`, final hunger & energy within `±0.05` of `baseline`.
2. **Incremental Information Beyond Trivial Baselines (Task 3):**
   - Out-of-sample `REAL_CONFIRM_SEEDS`: `h_t` adds significant predictive/discriminative signal (`ΔR² > 0` / `ΔAUC > +0.05` or `p < 0.01` paired over seeds) **above** `B_decayed_rew = [BodyState, last_action, last_status, decayed_reward_sum(tau=3,10)]` for distinguishing real positive vs disappointing trajectories and predicting future outcomes/disappointment.
3. **Causal Behavioral Consequence Without Confounds (Tasks 2, 4, 5, 6):**
   - Paired `POS vs NEG_REAL` active-engagement shift (`|Δrate| >= 0.08`, two-sided Wilcoxon & paired permutation `p < 0.01` across `N = 24` `CONFIRM_SEEDS`, and replicated directionally on `CONFIRM_FLAT_SEEDS`), while `hungry+reach` `P(eat)` ratio `>= 0.95`.
   - **Real-trajectory online test (Task 5):** Feeding genuine recorded positive vs disappointing vs matched-neutral/outcome-ablated/permuted runtime trajectories online reproduces the behavioral dissociation, collapsing to `~0` under outcome ablation and time/label permutation.
   - **Valence vs Activity / Expectation Dissociation (Task 4):**
     - Accomplished goal (`satiated` after `POS_EAT`) does NOT induce spurious hyperactivity compared to `moderate`.
     - `DISAPPOINTMENT` (`[POS_EAT, POS_EAT, NEG_REAL]`) vs `RELIEF` (`[NEG_REAL, NEG_REAL, POS_EAT]`) vs `EXPECTED_NEU` (`[NEU_ZERO x3]`) and two-target choice (`rejected B1` vs `novel B2`) reveal whether behavior tracks prediction-error / strategy-shift rather than pure total reward or blanket passivity.
   - **Causal Persistence & Isolation (Task 6):** Persists across `K = 1, 3, 5` neutral steps, decays monotonically toward `0` over `20` neutral steps without reinforcement, recovers after a subsequent `POS_EAT`, isolates per-actor (`mochi-1` manipulated -> `mochi-2` bit-identical to baseline), and collapses under `h_t = 0` ablation / unarmed sham.

If `gru_pred_util` fails to match `gru_beh_repaired` on behavioral shift, report that honestly as evidence distinguishing **outcome-predictive valence** from **engineered history-conditioned control**.
