# AFFECT-1 V2 Results: Drift Repair, Confound-Free Confirmation, Prediction-Grounding Challenge, Online Reality, and Causal Tests

- **Branch / PR context:** `research/affect-1` (continuing PR #52 from commit `84b4fac`), pre-registered in [`PROTOCOL_V2.md`](PROTOCOL_V2.md).
- **Boundary adherence:** Production `mochi/`, `terrarium/`, `MochiCausalBrain` weights, `speech_grounded_v2.pt`, and PR #51 (`research/speech-language-generalization`) remain completely unmodified. All experiments ran CPU-only (`device="cpu"`), offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), with frozen checkpoints evaluated read-only on unexposed `CONFIRM` splits.
- **Scripts & artifacts:**
  - Data collection: [`v2_collect.py`](v2_collect.py) -> `artifacts/affect_1/v2_real_trajectories.json`, `artifacts/affect_1/v2_clean_paired_arena.json`
  - Model architectures: [`v2_models.py`](v2_models.py) (`GRUAffectWorkspace`, `OutcomePredictor`)
  - DEV-only training & probes: [`v2_train_models.py`](v2_train_models.py) -> `artifacts/affect_1/candidate_gru_beh_repaired.pt`, `artifacts/affect_1/candidate_gru_pred_pure.pt`, `artifacts/affect_1/candidate_gru_pred_util.pt`, `artifacts/affect_1/v2_models_dev_audit.json`
  - Unexposed confirmation harness: [`v2_eval_confirm.py`](v2_eval_confirm.py) -> `artifacts/affect_1/v2_confirmation.json`

---

## Executive Summary & Integration Verdict

| Candidate | DEV Grid POS-NEG | Confirm Suite 1 POS-NEG (`N=24`, `layered`) | Confirm Flat POS-NEG (`N=16`, `flat`) | Non-Food Toy `3f` (`N=8`) | `cozy-v3` Meals (`11` worlds, vs `32`) | Pre-Registered `PROTOCOL_V2` Gate Outcome |
|---|---:|---:|---:|---:|---:|---|
| `baseline` (`_affect_controller=None`) | `+0.0000` | `+0.0000` (`p=1.0`) | `+0.0000` (`p=1.0`) | `+0.0000` (`p=1.0`) | `32 / 32 (100%)` | Reference |
| `ema` (`MultiTimescaleEMAAppraisal`, V1) | — | `+0.0694` (`wp=0.0616`, `NEU-base=-0.1278` `wp=1.48e-5`) | `+0.1500` (`wp=0.0010`, `NEU-base=-0.0750` `wp=0.0078`) | **`+0.1000`** (`wp=0.0156`, `NEU-base=-0.0250`) | `29 / 32 (90.6%)` | **FAILS**: strong neutral active-rate drop (`-0.1278`), severe satiated `POS_EAT` interference (`P_eat 0.712 -> 0.015`) |
| `gru_old` (PR #52 `candidate_gru.pt`) | — | **`+0.4083`** (`wp=7.15e-7`, `NEU-base=-0.0139`) | **`+0.3250`** (`wp=0.00024`, `NEU-base=+0.0083`) | `+0.0250` (`wp=0.2500`, `NEU-base=-0.0500`) | `17 / 32 (53.1%)`, `wait=436` | **FAILS**: breaks playability (`53.1%` meals), driven by post-meal passive `WAIT` attractor trap (`t=5..14`), zero carryover without tick-3 meal (`3f`) |
| `gru_beh_repaired` (Task 1) | **`+0.2354`** (4/4 DEV gates pass) | **`-0.0333`** (`wp=0.2079`, `CI=[-0.0861,+0.0167]`, `NEU-base=+0.0333`) | `-0.0333` (`wp=0.1875`, `CI=[-0.0750,+0.0042]`) | `-0.0250` (`wp=0.5000`, `NEU-base=-0.0583`) | `21 / 32 (65.6%)`, `wait=276` | **FAILS BOTH GATES**: eliminates `h=0` drift (`max|dP|=0.0` exact), passes DEV grid, yet produces **null/slightly reversed** closed-loop effect on confirm AND fails playability (`< 90%` meals) |
| `gru_pred_pure` + `gru_pred_util` (Task 3) | `-0.00024` | `+0.0000` (`p=1.0`) | `+0.0000` (`p=1.0`) | `+0.0000` (`p=1.0`) | **`32 / 32 (100%)`**, `|dP|=0.00056` | **NULL BEHAVIORAL EFFECT**: consequence-grounded utility without manual action targets collapses to near-zero `delta_q`, preserving baseline playability trivially without affective modulation |
| `gru_perm` (V1 permuted-label control) | — | `-0.0056` (`wp=0.5000`, `NEU-base=-0.4028` `wp=9.54e-7`) | `-0.0125` (`wp=0.2500`, `NEU-base=-0.3042`) | `-0.0417` (`wp=0.5000`, `NEU-base=-0.0750`) | `22 / 32 (68.8%)`, `wait=535` | Confirms `gru_old` non-specific wait suppression when labels are shuffled |

**Recommendation: DO NOT integrate any AFFECT-1 candidate into `mochi/` at this stage.** V2 resolved the methodological confounds of V1 and revealed a fundamental negative scientific finding:
1. **The apparent closed-loop affect effect of `gru_old` in V1 was largely an artifact of a sticky post-meal passive `WAIT=1.0` attractor**, combined with `neu_freq` looking accidentally close to baseline on short forks while actually collapsing `cozy-v3` meals to `53.1%`. Once `gru_beh_repaired` stabilized neutral and post-meal streams (`max|dP(h=0)|=0.0` exact, `DEV` neutral stream `|dP|=0.01413 <= 0.015`), the genuine initial-state shift (`~0.012` at tick 0) was too weak to overcome `MochiCausalBrain`'s near-saturated `approach`/`eat` logits (`~0.99+`) across unexposed closed-loop trajectories (`POS-NEG = -0.0333`, `p=0.2079`). Even with `gru_beh_repaired`, multi-step out-of-distribution trajectories in `cozy-v3` still lost `34.4%` of meals (`21` vs `32`).
2. **Functional affective control did not emerge spontaneously from outcome prediction or consequence-weighted utility (`Task 3`).** Without temporal-leakage bugs, `gru_pred_pure`'s 8D hidden state does **not** carry statistically significant incremental information beyond a 13D observable baseline (`B_decayed_rew`: current body state, last action/rejection, exponentially decayed rewards `tau=3,10`) on unexposed `REAL_CONFIRM` trajectories. Training a `bias=False` residual readout strictly on realized `DEV` consequences (`gru_pred_util`) yielded zero behavioral modulation (`+0.0000`).

---

## 1. Experimental Hygiene & Confound Verification (`Task 2`)

All splits were strictly disjoint across seeds (`DEV` `301..332`, `EVAL` `401..424`, `CONFIRM` `501..524` + `confirm_flat` `551..566`, `COZY_CONFIRM` `601..610` + canonical `42`, `REAL_CONFIRM` `651..666`), cues (`DEV_CUES` vs `CONFIRM_CUES`), and objects (`v2x_<seed>_*`). Before running any confirmation models in [`v2_eval_confirm.py`](v2_eval_confirm.py), programmatic checks in `suite1_paired_closed_loop` verified all four pre-registered invariants on **both** `confirm` (`N=24`, `layered_habitat`) and `confirm_flat` (`N=16`, `flat_debug`):

- **Invariant 1 (Distinct world setups):** `24/24` distinct on `confirm`; `16/16` distinct on `confirm_flat`.
- **Invariant 2 (Zero habitat cue collisions):** `seeds_with_cue_collisions = 0` on both splits (fixing V1's `3/24` `circle_yellow` collision).
- **Invariant 3 (No spurious engram retrieval on cue B):** Maximum cosine similarity between cue B (both cue-slot and full real observation embeddings) and stored history engrams was **`0.4214`** (`confirm`) and **`0.4216`** (`confirm_flat`), well below `retrieval_gate = 0.60`.
- **Invariant 4 (Baseline bit-identity across arms):** `0/24` (`confirm`) and `0/16` (`confirm_flat`) baseline mismatches across `POS`, `NEG_REAL`, and `NEU_FREQ` (`18` forks/seed on `confirm`; `432` paired forks total + `288` on `confirm_flat`).

---

## 2. Task 1 — Neutral-Trajectory Drift Repair (`gru_beh_repaired`)

### Architectural & Training Fix
`GRUAffectWorkspace` in [`v2_models.py`](v2_models.py) enforces `proj = nn.Linear(latent_dim, d_model, bias=False)`, guaranteeing bit-exact zero residual at zero latent state (`delta_q(0) = sigmoid(gate(...)) * proj(0) == 0.0` exactly). During `DEV`-only training ([`v2_train_models.py`](v2_train_models.py)), `gru_beh_repaired` was trained on realistic neutral streams of length `1..20` sampled from `DEV_SEEDS` (`301..332`) plus synthetic streams (`TRAIN_SEED=77`), regularizing `||h||^2`, per-step neutral `|dP|`, and multi-step recovery while passing all four `DEV` gates (`artifacts/affect_1/v2_models_dev_audit.json`):
- `delta_q(0)` & armed zero-state max `|dP|`: **`0.0`** (`exact_h0_max_abs_dP_eq_0 = true`)
- `DEV` neutral real streams (`N=86`, len `10..20`): `mean|dP| = 0.01413` (`<= 0.015` gate passes; `max|dP| = 0.12462`)
- `DEV` grid `POS vs NEG_REAL` non-starving active shift: **`+0.2354`** (`>= 0.12` gate passes; `min = -0.0272`)
- `DEV` hungry + reach eat ratio: **`1.0035`** (`>= 0.98` gate passes; `min = 0.9129`)
- `DEV` grid mean `|dP|` by arm: `NEU_ZERO = 0.00204`, `NEU_FREQ = 0.00295`, `POS = 0.06859`, `NEG_REAL = 0.04492`.

### Why It Failed on Unexposed Closed-Loop Confirmation
In closed-loop forks where `cue_a` conditioning runs before placing a genuinely novel `evalB_food` in `PopulationSession`:
1. **`confirm` (`N=24`, `layered_habitat`):** `baseline` active rate was `0.8583` across all arms. `gru_beh_repaired` yielded `POS = 0.8250`, `NEG_REAL = 0.8583`, `NEU_FREQ = 0.8917`, so **`POS - NEG_REAL = -0.0333`** (`CI95=[-0.0861, +0.0167]`, Wilcoxon `p=0.2079`, perm `p=0.2660`) and `NEU_FREQ - baseline = +0.0333` (`wp=0.0220`).
2. **`confirm_flat` (`N=16`, `flat_debug`):** `baseline = 0.8250`; `gru_beh_repaired` yielded `POS = 0.8250`, `NEG_REAL = 0.8583`, `NEU_FREQ = 0.8667`, so **`POS - NEG_REAL = -0.0333`** (`CI95=[-0.0750, +0.0042]`, `wp=0.1875`, perm `p=0.2014`).
3. **Why `gru_old` appeared huge (`+0.4083` on `confirm`, `+0.3250` on `confirm_flat`) while `gru_beh_repaired` vanished:** Under `NEG_REAL`, after eating the novel berry around tick 3, `gru_old` fell into a post-meal `WAIT=1.0` passive attractor for ticks `5..14` (`NEG_REAL` wait rate `0.4250` vs `POS` `0.0472`, `baseline` `0.0722`). Repairing neutral/post-meal drift eliminated this sticky wait trap (`gru_beh_repaired` `NEG_REAL` wait rate `0.0583`), revealing that the small tick-0 logit modulation (`~0.01`) does not meaningfully alter closed-loop foraging when `MochiCausalBrain` strongly prefers `approach`/`eat` (`P ~ 0.99`).
4. **Even without a tick-3 meal (`3f_nonfood_toy_carryover`, `N=8`):** Using a non-consumable `toy` (`b_type="toy"`, `moderate` physiology, seeds `501..508`), `baseline` active rate was `0.9000`. `gru_beh_repaired` again produced a null result (`POS = 0.8083`, `NEG_REAL = 0.8333`, `NEU_FREQ = 0.8417`; `POS - NEG_REAL = -0.0250`, `wp=0.5000`; `NEU - base = -0.0583`, `wp=0.0625`), and `gru_old` was also non-significant (`+0.0250`, `wp=0.2500`). Only `ema` retained a transient single-trajectory difference (`POS = 0.8917`, `NEG_REAL = 0.7917`, `+0.1000`, `wp=0.0156`), alongside mild neutral reduction (`-0.0250`).

---

## 3. Suite 2 — Default `cozy-v3` 60-Tick Playability (`11` Worlds)

Across canonical `seed=42` (`perturbed=False`) + `10` held-out `COZY_CONFIRM_SEEDS 601..610` (`perturbed=True`, `2` founders each, `1320` actor-ticks total):

| Model | Total Meals (`ALL11` / `% base`) | `seed 42` Meals / Waits | `confirm10` Meals / Waits | Total Rej | Total Wait Ticks | Mean Final Energy | Mean Final Hunger | Mean `|dP|` | `>=90%` Meals Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | `32 (100.0%)` | `6 / 47` | `26 / 177` | `19` | `224` | `0.7636` | `0.2187` | `0.00000` | Reference |
| `ema` | `29 (90.6%)` | `6 / 61` | `23 / 243` | `21` | `304` | `0.7314` | `0.2472` | `0.00790` | Pass (`90.6%`), `rej +2` |
| `gru_old` | `17 (53.1%)` | `2 / 69` | `15 / 367` | `19` | `436` | `0.7224` | `0.2441` | `0.06834` | **FAIL** (`53.1%`) |
| `gru_beh_repaired` | `21 (65.6%)` | `4 / 65` | `17 / 211` | `21` | `276` | `0.7323` | `0.2295` | `0.01686` | **FAIL** (`65.6%`) |
| `gru_pred_util` | **`32 (100.0%)`** | `6 / 47` | `26 / 177` | `18` | `224` | `0.7645` | `0.2176` | `0.00056` | Pass (`100.0%`, trivial) |
| `gru_perm` | `22 (68.8%)` | `6 / 76` | `16 / 459` | `17` | `535` | `0.7590` | `0.2267` | `0.06285` | **FAIL** (`68.8%`) |

Repairing `gru_beh_repaired` cut excess waits vs `gru_old` (`276` vs `436`) and cut mean `|dP|` by `4x` (`0.01686` vs `0.06834`), raising meals from `17` (`53.1%`) to `21` (`65.6%`), yet **still failed** the `>= 90%` (`>= 29`) playability gate in unperturbed/perturbed `cozy-v3` worlds (`DEV` neutral-stream tuning did not hold over `60`-tick real interaction sequences).

---

## 4. Task 3 — Outcome Prediction (`gru_pred_pure`) & Consequence-Grounded Utility (`gru_pred_util`)

### 4.1 Pure Prediction Probe (`REAL_CONFIRM_SEEDS 651..666`, read-only)
`OutcomePredictor` (`gru_pred_pure`, `nn.GRUCell(7, 8)` with `r_next`, `relief_next`, `rej_next_logit`, and unnormalized discounted return `V_t`, `gamma=0.85`) was trained strictly on `DEV_SEEDS 301..332` (`0` action labels used; `26/1920` nonzero reward ticks, `28/1920` rejections in DEV). Linear/logistic probes with 4-fold DEV-CV L2 selection were evaluated strictly out-of-sample on `REAL_CONFIRM_SEEDS 651..666` (`n_test = 960` ticks, `n_test_next = 944`, `11` next-tick rejections; `87` segment endpoints: `13` `natural_pos`, `11` `natural_neg`, `63` `natural_neutral`) with **post-tick-`t` alignment and strictly future `G_future` (excluding `r_t`)**:

| Feature Representation (dim) | `r_next` `R^2` | `V_t` `R^2` | `G_future` `R^2` | `dh_next` `R^2` | `rej_next` AUC | `pos vs neg` AUC | `pos vs neu` AUC | `neg vs neu` AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B_phys` (`4D`: body after `t`) | `-0.0104` | `-0.0047` | `-0.0576` | `+0.0066` | `0.8184` | `0.9231` | `0.9023` | `0.7619` |
| `B_phys_act` (`11D`: + last action & `rejected`) | `+0.0786` | `+0.2764` | `+0.0160` | `+0.0650` | `0.9412` | `0.9021` | `0.9255` | `0.9625` |
| **`B_decayed_rew` (`13D`: + decayed rew `tau=3,10`)** | `+0.0820` | `+0.2756` | `+0.0163` | `+0.0695` | `0.9428` | `0.9580` | `0.9792` | `0.9683` |
| `B_decayed_rew + h_ema` (`15D`) | `+0.0842` | `+0.2906` | `+0.0163` | `+0.0729` | `0.9443` | `1.0000` | `0.9866` | `0.9957` |
| `B_decayed_rew + h_gru_old` (`21D`) | `+0.0824` | `+0.2907` | `+0.0150` | `+0.0697` | `0.9445` | `0.9860` | `0.9853` | `0.9971` |
| `B_decayed_rew + h_gru_beh_repaired` (`21D`) | `+0.0905` | `+0.3056` | `+0.0375` | `+0.0762` | `0.9642` | `1.0000` | `0.9829` | `0.9942` |
| `B_decayed_rew + h_pred` (`21D`) | `+0.0828` | `+0.3031` | `+0.0329` | `+0.0688` | `0.9453` | `0.9441` | `0.9231` | `0.9495` |
| `h_pred` alone (`8D`) | `+0.0096` | `+0.0849` | `+0.0445` | `-0.0027` | `0.4226` | `0.7762` | `0.7424` | `0.8975` |

**Paired per-world incremental delta (`+ h_pred` minus `B_decayed_rew`, `REAL_CONFIRM_SEEDS`):**
- `r_next` (`n=14` valid worlds): `delta_mean = -0.0720`, `CI95=[-0.2843, +0.0982]`, exact Wilcoxon `p=0.1040`.
- `V_t` (`n=14`): `delta_mean = -0.0534`, `CI95=[-0.9085, +0.5301]`, `p=0.4263`.
- `G_future` (`n=14`): `delta_mean = +0.5128`, `CI95=[-0.0897, +1.6326]`, `p=0.1531` (overall `R^2`: `0.0163 -> 0.0329`).
- `dh_next` (`n=10`): `delta_mean = +0.0002`, `CI95=[-0.0003, +0.0006]`, `p=0.7695`.
- `rej_next` (`n=8`): `delta_mean = +0.0087`, `CI95=[-0.0043, +0.0239]`, `p=0.5000`.
- `seg_pos_vs_neg` (`n=4`): `delta_mean = +0.0000`, `p=1.0000`; `seg_pos_vs_neu` (`n=10`): `+0.0139`, `p=1.0000`; `seg_neg_vs_neu` (`n=8`): `-0.0312`, `p=1.0000`.

*Note:* The trivial observable baseline `B_decayed_rew` already accounts for almost all linear predictability (`rej_next AUC=0.9428`, segment AUCs `0.958..0.979`). Only `B_decayed_rew+h_ema` on `dh_next` (`+0.0039`, `n=10`, `p=0.00391`) reached nominal `p<0.05` across any latent addition; `h_pred` added **no statistically significant incremental information** on any target.

### 4.2 Consequence-Grounded Utility (`gru_pred_util`)
Freezing `gru_pred_pure`'s GRU and training a `bias=False` residual readout (`gate + proj`) strictly via realized `DEV` advantage-weighted BC + gated neutral identity anchors (zero manual `POS`/`NEG` action targets) produced essentially `delta_q ~ 0` everywhere:
- `DEV` grid `POS - NEG_REAL`: `-0.00024` (`DEV` neutral stream `|dP| = 0.00093`)
- Confirm Suite 1 (`N=24` & `N=16`): `POS - NEG_REAL = +0.0000` (`p=1.0`)
- Toy carryover `3f`: `+0.0000` (`p=1.0`)
- `cozy-v3`: `32 / 32 (100%)` meals, `|dP| = 0.00056`.

---

## 5. Task 4 — Suite 3 Dissociations (`CONFIRM` Seeds `501..508`, `N=8`)

1. **Satiation vs Hunger (`3a`):** At `satiated | reach`, `baseline` eats at `P_eat=0.712` (`P_act=0.288`). Following `POS_EAT`, `ema` flips to `P_act=0.953, P_eat=0.015`, `gru_old` shifts to `P_act=0.447, P_eat=0.553`, and `gru_beh_repaired` shifts to `P_act=0.807, P_eat=0.193` (suppressing eating when already satiated!). Following `NEG_REAL | satiated | far` (where `baseline` `P_act=1.000`), `ema` drops `P_act` to `0.704` (`P_wait=0.254`), `gru_old` to `0.748` (`0.240`), and `gru_beh_repaired` to `0.659` (`0.307`). At `hungry | far` and `hungry | reach`, all models match `baseline` (`~0.999` / `1.000` eat).
2. **Two-Object Choice (`3b`):** Across `alert` and `tired` states, `target_switches` was `0.000` for every model/arm (`MochiCausalBrain` locks onto the closest target `B1` at `(+0.8, 0)` vs `B2` at `(-0.8, +0.5)`). `gru_beh_repaired` showed no valence difference (`alert POS=0.750` vs `NEG_REAL=0.817`, vs `baseline=0.808`).
3. **Curiosity Low vs High (`3c` & `context_grid`):** On `POS_EAT`, `ema` stayed strongly modulated at both low (`0.105` vs `0.003` base) and high (`0.325` vs `0.000025` base) curiosity at `reach`, whereas `gru_beh_repaired` showed mild elevation only at low curiosity (`0.0287` vs `0.0031`). On `NEG_REAL | high_curiosity | far`, all modulated models suppressed `P_active` vs `baseline` (`0.9915 -> 0.476` `ema`, `0.757` `gru_old`, `0.683` `gru_beh_repaired`).
4. **Same Cue A vs Novel Cue B (`3d`, `64` records):** Under `NEG_REAL | far`, `same_cue_A` (`0.9701` base -> `0.2909` `ema`, `0.4152` `gru_old`, `0.2728` `gru_beh_repaired`) combined episodic cue-specific avoidance with a smaller carryover to `novel_cue_B` (`0.9998` base -> `0.8610` `ema`, `0.9396` `gru_old`, `0.8814` `gru_beh_repaired`). Notice that at single-step `far` under `NEG_REAL`, carryover exists in single-step probabilities, yet fails to sustain across closed-loop Suite 1 trajectories once `gru_beh_repaired`'s post-meal attractor is removed.
5. **Order-Matched Contrasts (`3e`):** Comparing matched outcome sets with opposite recency (`DISAPPOINTMENT = [POS_EAT, POS_EAT, NEG_REAL]` vs `MATCHED_RELIEF_ORDER = [NEG_REAL, POS_EAT, POS_EAT]` vs `RELIEF = [NEG_REAL, NEG_REAL, POS_EAT]` at `moderate | reach`, `baseline P_act=0.0009, P_eat=0.9991`):
   - `ema` tracked recency strongly in `val` (`DISAPPOINTMENT val=+0.0921, P_act=0.0019` vs `MATCHED_RELIEF_ORDER val=+0.4395, P_act=0.1084`; `RELIEF val=+0.0361`).
   - `gru_old` showed strong signed recency in `val` (`-0.9586` vs `+0.8923`, `+0.3356`) with tiny `P_act` differences (`0.0025` vs `0.0015`).
   - `gru_beh_repaired` tracked order in `val` (`+0.0744` vs `+2.8950`, `+1.4577`) with `<0.01` `P_act` shift (`0.0091` vs `0.0076`).
   - `gru_pred_pure` diagnostics reflected sparse-reward base rates: `r_hat` stayed low (`0.031..0.058`), giving smaller negative `delta_t = -0.0579` on unrewarded `NEG_REAL` vs `+1.56..+1.59` when eating occurred.
6. **Non-Food `toy` Closed-Loop Carryover (`3f`):** Reported in Executive Summary above — cleanly separates genuine post-history carryover from tick-3 eating reward resets (`ema` `+0.1000` `p=0.0156`; `gru_beh_repaired` `-0.0250` `p=0.5000`; `gru_old` `+0.0250` `p=0.2500`; `gru_pred_util` `+0.0000`).

---

## 6. Task 5 — Suite 4 Real Unmodified Runtime Experiences (`87` Segments)

Evaluating on `87` real `cozy-v3` runtime segments (`13` `natural_pos`, `11` `natural_neg`, `63` `natural_neutral`) across `4` online integrity conditions (`raw`, `outcome_ablated`, `reversed`, `time_shuffled`):
- **Single-step grid shifts (`P_active` vs `0.00089` baseline at `reach`):**
  - `natural_pos`: `ema` increases `P_active` on `raw` (`0.01026`), drops on `time_shuffled` (`0.00631`), drops further on `reversed` (`0.00247`), and vanishes on `outcome_ablated` (`0.00091`, `|dP|=0.00001`). `gru_beh_repaired` shows weaker but same-ordered ordering (`raw 0.00389 > shuffled 0.00355 > reversed 0.00297 > ablated 0.00100`).
  - `natural_neutral` (`63` segments): `gru_old` shows spurious elevation on `raw` (`0.00247`) and `reversed` (`0.00262`), whereas `gru_beh_repaired` remains near baseline (`0.00106`, `|dP|=0.00007`).
- **Online traces & latent values:** On real segments (`652:natural_pos:0` len `12` with `push` reward `+0.15` at `t=7`; `651:natural_neg:0` len `12`; `651:natural_neutral:7` len `20`), `gru_beh_repaired` `val_t` still drifted strongly positive at the end of a `20`-tick `natural_neutral` stream (`val[0]=-0.0809 -> val[-1]=+0.9834`), explaining why residual `60`-tick `cozy-v3` drift remains (`21/32` meals) even after passing `DEV` neutral regularization.
- **Closed-loop continuations (`6` representative segments x `8` seeds):** Only `gru_old` produced nominally significant continuation shifts under ablation (`651:natural_neg:0` `outcome_ablated vs raw = -0.2500` `p=0.0313`; `651:natural_neutral:27` `+0.3250` `p=0.0234`; `651:natural_neutral:7` `+0.3083` `p=0.0313`), reflecting its outcome/wait drift rather than validated affect. `gru_beh_repaired` and `ema` showed no significant continuation differences (`|diff| <= 0.125`, all `wp >= 0.125`).

---

## 7. Task 6 — Suite 5 Causal Dynamics, Isolation & Ablations (`CONFIRM 501..508`, `N=8`)

1. **Persistence & Decay (`WAITx0..WAITx20` at `moderate | reach`):**
   - `ema` decays smoothly & monotonically: `POS` `P_active`: `0.2213 (t=0) -> 0.0588 (t=1) -> 0.0055 (t=3) -> 0.0015 (t=10) -> 0.0010 (t=20)`; `val`: `0.5359 -> 0.0369` (`POS`) and `-0.5776 -> +0.0316` (`NEG_REAL`).
   - `gru_beh_repaired` exhibits unstable non-monotonic latent oscillation during `WAIT` (`POS` `val`: `+1.2934 (t=0) -> -0.6497 (t=5) -> +0.1038 (t=10) -> -0.6417 (t=15)`), while `P_active` already vanishes by `t=3` (`0.0075 -> 0.0033 -> 0.0010`).
2. **Recovery & Degradation (`moderate | reach`):** `NEG_then_POSx2` partially recovers `ema` `val` (`-0.578 -> -0.049 -> +0.298`) and `gru_beh_repaired` `val` (`-0.046 -> +1.222 -> +2.646`), while `POS_then_NEGx1..3` degrades `val` downward; `P_active` shifts remain tiny (`<= 0.014`).
3. **Cross-Cue & Cross-Physiology:** `gru_beh_repaired` replicates `DEV`-cue vs `CONFIRM`-cue response shape and interacts strongly with `satiated | reach` (`POS P_act=0.9548, P_eat=0.0452` vs `NEG_REAL P_act=0.0139, P_wait=0.6145, P_eat=0.0456` vs `baseline P_act=0.2879, P_eat=0.7119`), whereas `hungry | reach` stays pinned at `P_eat=1.0000` for every model.
4. **Per-Actor Isolation (`2` actors in shared world, `N=8`, `mochi-1` manipulated, `mochi-2` baseline untouched):** `all_controllers_none = True` (`mochi-2._affect_controller` stayed `None` across every arm/seed). `6/8` seeds were bit-identical across all `15` steps (`15/15`). Seeds `503` (`prefix=10/15`) and `508` (`prefix=14/15`) diverged ONLY late in the episode after `mochi-2` targeted/observed `mochi-1` directly in the shared arena (`approach`/`look` at `mochi-1`), confirming zero controller/latent state leakage between actors.
5. **Causal Ablations (`latent_zeroed`, `sham_unarmed`, `random_h_perm` vs `normal`, `N=8`):**
   - `latent_zeroed` and `sham_unarmed` restore exact `baseline` (`0.8500` active, `0.0833` wait, `1.000` eat) for all models (`zero_state_identity` verified in closed-loop), with strong causal restoration on `NEG_REAL | gru_old` (`-0.3000`, `wp=0.00781`), `NEG_REAL | ema` (`-0.1417`, `wp=0.0156`), and `gru_perm` (`-0.3333 / -0.3500`, `wp=0.00781`).
   - Wait/eat shifts in `gru_beh_repaired` under ablation (`POS`: `-0.0917`, `wp=0.1875`; `NEG_REAL`: `-0.0250`, `wp=0.8125`) were not statistically significant.
   - `random_h_perm` (permuting `h` weights for neural readout) had no significant difference vs `normal` on any model (`p >= 0.25`), because the dominant modulation path uses structured latent statistics / gate projection rather than arbitrary latent basis ordering (and effect sizes on `gru_beh_repaired` were null).

---

## 8. Limitations & Open Scientific Questions

1. **Fundamental gap between supervised residual readouts and emergent affective homeostasis:** `MochiCausalBrain` computes sharp `approach`/`eat` action preferences (`P ~ 0.99`). Small safe residual perturbations (`|dP| <= 0.015` on neutral streams) wash out over multi-step closed-loop episodes, whereas stronger supervised perturbations destabilize long `60`-tick `cozy-v3` foraging (`21` vs `32` meals) and corrupt satiated eating (`P_eat` dropping from `0.712` to `0.193` or `0.045`).
2. **Sparse-outcome world limits unsupervised emergence:** In `DEV` `cozy-v3` logs, only `26/1920` ticks carried nonzero external reward and `28/1920` had rejections. Against `B_decayed_rew`, an 8D predictive GRU had almost no unpredicted future-return variance left to discover (`G_future R^2 = 0.0163 -> 0.0329`).
3. **Two-object choice sensitivity (`3b`):** `target_switches` was `0.000` for all models under the `(B1=(+0.8,0), B2=(-0.8,+0.5))` layout; studying affect-driven patch switching or exploration-exploitation trade-offs requires matched equidistant/competing patches rather than asymmetric distances.
4. **Conclusion for PR #52:** Preserve PR #52 (`research/affect-1`) as a completed negative-and-diagnostic research record. **Do not integrate `candidate_gru*.pt` into production `mochi/`**, and do not begin affective speech training on unvalidated latent states.
