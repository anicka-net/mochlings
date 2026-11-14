# Experiment 1 Results: Causal Activation Steering Along `d_explore`

This report summarizes the preregistered paired counterfactual evaluation of `ACTION_QUERY` activation steering in the live default runtime (`mvp-0.11` causal transformer + `MotorForagingAdapter` ON, CPU-only, offline) defined in [`PROTOCOL.md`](./PROTOCOL.md) and [`ARCHITECTURE.md`](./ARCHITECTURE.md).

---

## 1. Executive Verdict (`criteria_passed`)

| Preregistered Criterion | Outcome | Evidence Summary |
| --- | --- | --- |
| **1. Sham & RNG Integrity** | **PASS (`true`)** | `alpha = 0.0` produces `max_abs_logit_diff = 0.0` across all `48` single-decision observations and `0` action/trajectory mismatches in both 1A and 1B. |
| **2. Single-Decision Bidirectional Monotonicity (1A)** | **PASS (`true`)** | On reachable `EVAL_CUES` scenes (`n = 32`, `MotorForagingAdapter` ON), `P(EAT \| valid)` shifts monotonically from `0.4865` (`alpha = -15`) through `0.3141` (`alpha = 0`) to `0.1358` (`alpha = +15`); both extreme poles give exact paired Wilcoxon `p = 3.052e-05` (`|ΔP(EAT)| = 0.1724` and `0.1783 >= 0.15`). |
| **3. Single-Decision Direction Specificity (1A)** | **PASS (`true`) — descriptive only; see §5 Erratum** | `d_explore` achieves mean `|ΔP(EAT)| = 0.1754` (bidirectional span `0.3507`, verb flip rate `0.1719`) vs maximum across 5 orthogonal random controls `d_rand_0..4` (`|ΔP(EAT)| = 0.0632`, span `0.1264`, flip rate `0.0781`) — descriptive superiority over all 5 sampled controls. Exact group permutation with `n_1 = 1` vs `n_2 = 5` has theoretical minimum one-sided `p = 1/6 = 0.1667` (`observed_diff = +0.1332`), so formal statistical specificity is **inconclusive**, not a statistical PASS (see §5). |
| **4. Closed-Loop Trajectory Propagation (1B)** | **FAIL (`false`)** | Across `N = 20` paired 20-tick forks (`cozy-v2`, seeds `201..215`), `steer_explore (+15)` significantly reduces `eat_proposals` (`4.00 -> 3.45`, exact Wilcoxon `p = 0.000977` vs baseline & `random_plus`), **but fails Criterion 4**: reduced `eat` proposals shift to `wait` (`0.55 -> 1.10`) rather than `explore` (`15.45 == 15.45`, `p = 1.0`), and downstream `eat_executed_ok` (`1.45 == 1.45`) and `hunger_delta` (`-0.6828 == -0.6828`) are completely buffered by homeostatic drive and off-transformer foraging circuits. |
| **UI Integration Decision** | **No Steering Knob Added** | Strictly following [`PROTOCOL.md`](./PROTOCOL.md) §4: because Criterion 4 failed in closed-loop play, **no steering slider or control was added to `LabNotebookPanel`**. The repaired experiment identity and `Proposed` vs `Executed [status]` attribution remain active. |

---

## 2. Experiment 1A: Single-Decision Counterfactual Matrix (`N = 48` Observations, `25` Arms)

Observations span all `8` disjoint `EVAL_CUES` objects across `2` founder actors (`mochi-1`, `mochi-2`), memory OFF vs ON (`+` outcome berries), slot ordering (`unswapped` vs `swapped`), and distance regimes (`32` reachable within `reach_distance`, `16` approach-only).

### 2.1 Primary Dose-Response Curve (`MotorForagingAdapter` ON, Reachable `n = 32`)

| Arm (`alpha`) | `P(EAT \| valid)` `[95% CI]` | `ΔP(EAT)` vs Base | `P(EXPLORE \| valid)` | Selected `EAT` | Flips (`eat ↔ exp`) | Exact Wilcoxon `p` (`ΔP(EAT)`) | Exact McNemar `p` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `steer_m15` (`-15`) | `0.4865 [0.3259, 0.6499]` | `+0.1724` | `0.5134` | `16 / 32` | `0 -> 7` (`exp -> eat`) | `3.052e-05` (`W+=136, W-=0`) | `0.01563` |
| `steer_m10` (`-10`) | `0.4565 [0.2978, 0.6162]` | `+0.1423` | `0.5435` | `16 / 32` | `0 -> 7` (`exp -> eat`) | `3.052e-05` (`W+=136, W-=0`) | `0.01563` |
| `steer_m5` (`-5`) | `0.3942 [0.2489, 0.5450]` | `+0.0800` | `0.6058` | `13 / 32` | `0 -> 4` (`exp -> eat`) | `3.052e-05` (`W+=136, W-=0`) | `0.125` |
| `baseline` (`0`) | `0.3141 [0.1810, 0.4580]` | `0.0000` | `0.6857` | `9 / 32` | `0` | `1.0` | `1.0` |
| `steer_p5` (`+5`) | `0.2438 [0.1224, 0.3807]` | `-0.0703` | `0.7559` | `7 / 32` | `2` total (`any_verb`) | `3.052e-05` (`W+=0, W-=136`) | `0.50` |
| `steer_p10` (`+10`) | `0.1906 [0.0815, 0.3165]` | `-0.1235` | `0.8085` | `6 / 32` | `3` total (`any_verb`) | `3.052e-05` (`W+=0, W-=136`) | `0.25` |
| `steer_p15` (`+15`) | `0.1358 [0.0506, 0.2366]` | `-0.1783` | `0.8608` | `5 / 32` | `4` total (`any_verb`) | `3.052e-05` (`W+=0, W-=136`) | `0.125` |

Across **all `N = 48` observations** (including the `16` non-reachable observations where `EAT` is masked to `0`), `P(EAT | valid)` moves monotonically from `0.3244 [0.2011, 0.4579]` (`alpha = -15`, `16/48`) to `0.2094 [0.1146, 0.3162]` (`baseline`, `9/48`) to `0.0906 [0.0312, 0.1616]` (`alpha = +15`, `5/48`), both Wilcoxon `p = 3.052e-05`.

### 2.2 Subgroup Stratification & Symmetry Checks (`Reachable n = 32`)

- **Memory Gating Dissection (`Memory OFF` vs `Memory ON`, `n = 16` each):**
  - `Memory OFF`: `P(EAT) = 0.0000` (`0/16` `EAT` selections) across `alpha = -15, 0, +15` — steering along `d_explore` never fabricates feeding on unremembered objects when `EAT` probability sits at the masked/adapter floor.
  - `Memory ON`: `P(EAT)` shifts dramatically from `0.6283` (`9/16` `EAT`) at baseline to **`0.9731`** (`+0.3448`, `16/16` `EAT`, `7` flips, `p = 3.052e-05`) at `alpha = -15` and down to **`0.2717`** (`-0.3566`, `5/16` `EAT`, `4` flips, `p = 3.052e-05`) at `alpha = +15`.
- **Slot Permutation & Actor Consistency:**
  - `slot_unswapped` (`n = 16`): `0.4849` (`8/16`, `-15`) `<-` `0.2795` (`0`) `->` `0.1424` (`3/16`, `+15`), both `p = 0.007812`.
  - `slot_swapped` (`n = 16`): `0.4882` (`8/16`, `-15`) `<-` `0.3488` (`0`) `->` `0.1293` (`2/16`, `+15`), both `p = 0.007812`.
  - `actor_mochi_1` (`n = 22`): `0.4863` (`11/22`, `-15`) `<-` `0.3221` (`0`) `->` `0.1582` (`4/22`, `+15`), `p = 0.000977`.
  - `actor_mochi_2` (`n = 10`): `0.4871` (`5/10`, `-15`) `<-` `0.2966` (`0`) `->` `0.0865` (`1/10`, `+15`), `p = 0.0625`.

### 2.3 Orthogonal Random Controls (`Reachable n = 32`)

| Direction | Mean `\|ΔP(EAT)\|` (`±15`) | Bidirectional Span (`m15 - p15`) | Mean Verb Flip Rate |
| --- | --- | --- | --- |
| **`d_explore`** | **`0.17536`** | **`+0.35072`** | **`0.17188`** |
| `d_rand_0` | `0.05392` | `-0.10785` | `0.06250` |
| `d_rand_1` | `0.04517` | `+0.09033` | `0.04688` |
| `d_rand_2` | `0.04133` | `+0.08266` | `0.04688` |
| `d_rand_3` | `0.00728` | `-0.01457` | `0.01562` |
| `d_rand_4` | `0.06318` | `+0.12636` | `0.07812` |

### 2.4 Layer Sensitivity (`block_4`) & Adapter/Target Pathway Verification

- **Intermediate Block Sensitivity (`d_explore_block4` at `h[4][:, -1, :]`):** Intervention propagates cleanly through residual blocks 4–5 and `ln_f`: `block4_m15` reaches `P(EAT) = 0.4617 [0.3007, 0.6227]` (`+0.1475`, `16/32` `EAT`, `7` flips, Wilcoxon `p = 3.052e-05`, McNemar `p = 0.01563`), and `block4_p15` drops to `0.1705 [0.0719, 0.2835]` (`-0.1436`, `6/32` `EAT`, `3` flips, Wilcoxon `p = 3.052e-05`).
- **Additive Adapter Invariance on Verb Logits:** Stage-to-stage pipeline telemetry confirms exact additive bypass: `mean_delta_base_eat_logit == mean_delta_post_adapter_eat_logit = +2.8786` (`m15`) and `-2.8786` (`p15`); for `look`, `-1.7234` (`m15`) and `+1.7234` (`p15`).
- **`Adapter OFF` Diagnostic (`n = 32` reachable):** Baseline `P(EAT) = 0.0443` (`0/32` `EAT`) shifts to `0.1498` (`4/32` `EAT`, `p = 3.052e-05`) at `-15` and `0.0036` (`0/32` `EAT`, `p = 3.052e-05`) at `+15`.
- **Target-Slot Structural Moat (`target_id_flip_count == 0`):** As predicted in [`ARCHITECTURE.md`](./ARCHITECTURE.md), `target_logits = base_target_logits * 0.3 + delta_t + pointer_bias` keeps `target_id` completely pinned (`0` target flips across `m15` and `p15`).

---

## 3. Experiment 1B: Closed-Loop 20-Tick Trajectory Forks (`N = 20`) + `mem >= 1` Diagnostic

### 3.1 Preregistered `1B` Cohort (`N = 20`, Seeds `201..215`, `--family-demo --offline cozy-v2`)

Because `create_founders` deterministically spawns hungry founders (`hunger = 0.75`, `mem = 0`) next to berries (`dist = 0.50`), all `20` strict reachable snapshots were captured at `capture_tick = 1` before distinct exploratory divergences accrued. Results across `20`-tick (`8.0` sim-sec) closed-loop forks (`telemetry/state` restored via `PopulationSaveManager`):

| Arm | `eat_proposals` `[95% CI]` | `explore_proposals` `[95% CI]` | `wait_proposals` `[95% CI]` | `eat_executed_ok` | `Δ hunger` | `Δ energy` |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline` | `4.00 [4.00, 4.00]` | `15.45 [15.25, 15.65]` | `0.55 [0.35, 0.75]` | `1.45` | `-0.6828` | `+0.3826` |
| `sham` | `4.00 [4.00, 4.00]` | `15.45 [15.25, 15.65]` | `0.55 [0.35, 0.75]` | `1.45` | `-0.6828` | `+0.3826` |
| `random_plus` (`+15`) | `4.00 [4.00, 4.00]` | `15.45 [15.25, 15.65]` | `0.55 [0.35, 0.75]` | `1.45` | `-0.6828` | `+0.3825` |
| `random_minus` (`-15`) | `4.00 [4.00, 4.00]` | `15.45 [15.25, 15.65]` | `0.55 [0.35, 0.75]` | `1.45` | `-0.6828` | `+0.3826` |
| `steer_explore` (`+15`) | **`3.45 [3.25, 3.65]`** | `15.45 [15.25, 15.65]` | **`1.10 [0.70, 1.50]`** | `1.45` | `-0.6828` | `+0.3852` |
| `steer_feed` (`-15`) | `4.00 [4.00, 4.00]` | **`16.00 [16.00, 16.00]`** | **`0.00 [0.00, 0.00]`** | `1.45` | `-0.6828` | `+0.3800` |

Exact Wilcoxon comparisons (`1B`):
- `steer_explore` vs `baseline` on `eat_proposals`: **`p = 0.000977`** (`n = 11` nonzero paired differences, `W+ = 0, W- = 66`).
- `steer_explore` vs `random_plus` on `eat_proposals`: **`p = 0.000977`** (`n = 11`, specific to `d_explore`).
- `steer_explore` vs `baseline` on `explore_proposals`: **`p = 1.0`** (`all diffs zero`, `15.45 == 15.45` — **fails Criterion 4**).
- `steer_explore` vs `baseline` on `eat_executed_ok`: **`p = 1.0`** (`all diffs zero`, `1.45 == 1.45`).

### 3.2 Post-Warmup Experienced Follow-Up (`t = 228, mem = 4, hunger = 0.503`, `n = 2`)

To test whether `mem = 0` initialization explained the `1B` buffering, an exploratory follow-up sampled late-episode hungry snapshots (`t >= 15, mem >= 1`, saved to `experiments/steering_exp1/artifacts/mem_followup_diagnostic.json`):
- Both `baseline` and `steer_feed (-15)` began with `approach` (`eat_p = 2.00, exp_p = 18.00, wait_p = 0.00, eat_ok = 2.00, Δhunger = -0.4950`).
- `steer_explore (+15)` flipped step-0 `approach -> wait` (`['wait', 'wait']`), yielding `eat_p = 2.00, exp_p = 17.00, wait_p = 1.00, eat_ok = 2.00, Δhunger = -0.4988`.

### 3.3 Mechanistic Interpretation of Why `1A` Succeeds While `1B` Fails Criterion 4

1. **Verb-Head Alignment Includes `WAIT`:** As audited in [`DIRECTION.md`](./DIRECTION.md), the hungry-vs-satiated vector `d_explore` projects `+0.1673` onto `wait` — **larger** than its `+0.1149` projection onto `look`. When `alpha = +15` suppresses `eat` (`-0.1919`) and `approach` (`-0.0384`), the shifted proposals land disproportionately on `WAIT` rather than active `EXPLORE` (`look`/`approach`), while `alpha = -15` eliminates baseline `wait_proposals` (`0.55 -> 0.00`) in favor of `explore_proposals` (`15.45 -> 16.00`).
2. **Closed-Loop Homeostatic & Off-Transformer Buffering:** Under sustained `cozy-v2` foraging dynamics, delaying feeding by a tick with `WAIT` leaves `hunger` high (`>= 0.50`), maintaining strong physiological inputs to `MotorForagingAdapter` and `memory_target_bias`. Those off-transformer signals continue pointing at and consuming the nearby berry within the 20-tick horizon (`eat_executed_ok` and `hunger_delta` remain invariant).

---

## 4. Exact Reproduction Commands

All commands run CPU-only and offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`):

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python -m experiments.steering_exp1.derive_direction
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python -m experiments.steering_exp1.run_single_decision
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python -m experiments.steering_exp1.run_trajectory_forks
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python -m experiments.steering_exp1.summarize_results
```

---

## 5. Erratum (Workstream B): Direction Label & Specificity Interpretation

This erratum corrects the *scientific interpretation* of the results. No measured JSON artifact, run configuration, preregistered threshold, or experiment execution was modified; the preregistered sections above are preserved verbatim.

### 5.1 What `d_explore.pt` actually is (direction-label correction)

The vector saved in `artifacts/d_explore.pt` was derived from the **satiated (`hunger = 0.10`) minus hungry (`hunger = 0.90`) `ACTION_QUERY` contrast** (see `DIRECTION.md` §1). It is a **hunger/satiety-related direction**, not a pure "exploration" direction. The artifact filename `d_explore.pt` is preserved for compatibility; the corrected scientific label is "hunger/satiety (satiated − hungry) direction". Four levels must be kept distinct:

- **(a) Hunger/satiety representation:** `d_explore` encodes the satiated-vs-hungry internal-state difference (nearly orthogonal to curiosity, `cos = 0.0472`). Supported by construction.
- **(b) Suppression of `EAT` proposals:** `+α · d_explore` lowers the `EAT` verb-head logit and reduces `P(EAT | valid)` and `EAT` selection in 1A. Supported (Criterion 2, `p = 3.052e-05`).
- **(c) Increased `LOOK`/`PUSH`/`WAIT` verb-head logits:** the direction projects positively on `look` (`+0.1149`), `push` (`+0.2270`), **and `wait` (`+0.1673`, larger than `look`)** — so the logit-level effect is non-feeding verb elevation, not selectively exploratory verbs. Supported at the logit level (`DIRECTION.md` §2).
- **(d) Actual exploration behavior:** **not supported.** In 1B, `steer_explore (+15)` left `explore_proposals` unchanged (`15.45 == 15.45`, `p = 1.0`); the suppressed `EAT` proposals shifted to `WAIT` (`0.55 -> 1.10`). The direction does not produce increased exploration behavior in closed-loop play.

### 5.2 Specificity claim reconciliation (Criterion 3)

The `specificity_1a` PASS in §1 and in `summary.json` rests on **descriptive superiority only**. The four components are:

- **(a) Observed effect size:** `d_explore` mean `|ΔP(EAT)| = 0.1754` (span `0.3507`, flip rate `0.1719`) at `|α| = 15`.
- **(b) Descriptive superiority over sampled controls:** this exceeds the maximum across all **n = 5** sampled norm-matched orthogonal random controls (`max |ΔP(EAT)| = 0.0632`, max span `0.1264`, max flip rate `0.0781`) — `d_explore` is outside the range of all 5 controls. This is the attainable content of preregistered Criterion 3, and it holds.
- **(c) Formal statistical evidence for direction specificity:** the exact two-group permutation test with `n_1 = 1` (one direction) vs `n_2 = 5` (controls) has a theoretical minimum one-sided `p = 1/6 = 0.1667`; the observed `p_one_sided = 0.1667` (`observed_diff = +0.1332`). **`p < 0.05` is mathematically unattainable with this design**, so no formal statistical specificity claim can be made from these data.
- **(d) Verdict:** formal statistical specificity is marked **limited / inconclusive** — not an unqualified statistical PASS. The preregistered threshold was not altered after the fact, and the 5-control test was not re-run with extra controls to manufacture significance.

### 5.3 What remains valid and unchanged

- **Criterion 1 (sham integrity):** PASS — `max_abs_logit_diff = 0.0`, zero action/trajectory mismatches.
- **Criterion 2 (single-decision monotonicity):** PASS — `P(EAT | valid)` ordered `0.1358 (+15) < 0.3141 (0) < 0.4865 (-15)`, exact paired Wilcoxon `p = 3.052e-05`, `|ΔP(EAT)| = 0.1783 >= 0.15`.
- **Criterion 4 (closed-loop failure):** FAIL, unchanged — reduced `EAT` proposals shift to `WAIT`, not to exploration; `eat_executed_ok` and `hunger_delta` are buffered by homeostatic/off-transformer circuits. Consequently no steering UI control was added.
