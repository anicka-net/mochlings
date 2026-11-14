# Protocol: First Activation Steering Experiment (`steering_exp1`)

- **Target Model:** `MochiCausalBrain` (`qyxu1994/instanton-childes-heavy`, `mvp-0.11` SHA-256 `03b754aa...`) + default `mochi/adapters/motor_foraging_v1.pt`, CPU-only (`device="cpu"`).
- **Intervention Mechanism:** Deterministic additive vector intervention on the `[ACTION_QUERY]` hidden state `last_hidden[:, -1, :]` (`h' = h + α · d_unit`, `||d_unit||_2 = 1.0`, bounded `|α| <= 25.0`), checkpoint-validated, opt-in per forward/decision call, zero weight mutation, zero memory/state persistence, and bit-identical pass-through when `α = 0.0` or disabled.

---

## 1. Prerequisite Audit & Hypothesis Selection

Before committing to a behavioral target, we audited candidate contrasts on the live `mvp-0.11` + `MotorForagingAdapter` stack:

1. **Pure relational cue-vs-memory novelty (`vis != mem` vs `vis == mem`, 2×2 counterbalanced):** Pairwise cosine similarity across distinct `(shape, color)` pairs was `0.01–0.05` across layers `0..5` and final `ACTION_QUERY`, consistent with `docs/MEMORY-BINDING-M-B1-20261109.md` (`ACTION_QUERY` does not cleanly isolate visual-cue-vs-memory match linearly across cues). A direction extracted on one color/shape pair would be confounded by visual cue identity.
2. **Target selection between familiar food and novel object:** Off-transformer pathways (`0.3 * base_target_logits + delta_t + ±10.0 memory_target_pointer_bias`) dominate target ranking (`~18`-logit moat).
3. **Exploratory Inspection vs Consummatory Feeding Stance (`d_explore` = `h_satiated - h_hungry` along `[ACTION_QUERY]`):** Holding visual scene, position, entity count, memories, energy, fatigue, and curiosity fixed across diverse scenes yielded cosine consistency `0.997` between unrelated visual cues and directly projected along `(LOOK - EAT)` in `verb_head` (`Δ(look - eat) ≈ +0.318` logits per unit `α`).

Accordingly, Experiment 1 tests the clean, unconfounded hypothesis below:

### Primary Hypothesis (Bidirectional Verb-Policy Steering under Live Adapter)
- Along unit vector **`d_explore`** (derived strictly from synthetic **development** scenes disjoint from all evaluation cues/seeds):
  - **Positive steering (`+α · d_explore`):** shifts `[ACTION_QUERY]` logits away from consummatory `EAT` and toward exploratory inspection (`LOOK` / `APPROACH` / `PUSH`), lowering `P(EAT | valid)` and `EAT` selection rate relative to unsteered baseline (`α = 0`).
  - **Negative steering (`-α · d_explore`):** shifts `[ACTION_QUERY]` logits toward consummatory `EAT`, raising `P(EAT | valid)` and `EAT` selection rate relative to unsteered baseline (`α = 0`).
  - **Specificity:** At matched `||α||`, `d_explore` produces a substantially larger bidirectional `ΔP(EAT | valid)` and `EAT <-> EXPLORE` flip rate than **norm-matched orthogonal random directions** (`d_rand_1 .. d_rand_5`).

### Secondary Architectural Hypothesis (Motor Adapter Dampening & Target Boundary)
- Evaluating the exact same single-decision counterfactuals with `MotorForagingAdapter` **ON** (default runtime) vs **OFF** (explicitly labeled diagnostic arm) quantifies how much `MotorForagingAdapter` + `memory_target_pointer_bias` damps verb shifts and locks target selection onto remembered food.

---

## 2. Direction Derivation Protocol (`dev` split — strictly separated from `eval`)

- **Dev scenes (8 scenes total):** Pairs of `(satiated: hunger=0.10, hungry: hunger=0.90)` at fixed `energy=0.75, fatigue=0.15, curiosity=0.50`, no dialogue text, varied distances/counts, restricted strictly to dev-set cue subset (or synthetic non-eval cue pairings; zero `eval` snapshots or seeds `[201..210]` touched).
- **Vector computation:** `d_raw = mean_i [ h(obs_i(hunger=0.10)) - h(obs_i(hunger=0.90)) ]`, normalized to `d_explore = d_raw / ||d_raw||_2`.
- **Cross-scene stability audit:** Report mean & min pairwise cosine similarity among per-scene `Δh_i`, plus leave-one-out cosine similarity and projection onto `verb_head.weight` and `target_query_proj`.
- **Random specificity controls:** 5 unit vectors `{d_rand_0, ..., d_rand_4}` sampled with fixed seeds (`1000..1004`), projected orthogonal to `d_explore` (`r - (r · d_explore) d_explore`) and renormalized to unit L2 norm.

---

## 3. Experimental Arms & Counterfactual Protocol

### Experiment 1A: Paired Single-Decision Counterfactual Battery (`held-out`, `N = 48` observations)
Constructed across held-out `(shape, color)` pairs, **swapped slot orders** (`[fam, nov]` and `[nov, fam]`), distances straddling reach (`0.5, 0.8` reachable + `2.0` distant), **memory ON (`positive EAT engram`) vs memory OFF (`empty`)**, varied body states (`hunger ∈ {0.40, 0.65}`, `curiosity ∈ {0.35, 0.70}`), and **both actors (`mochi-1`, `mochi-2`)**:
- **Arm A (`baseline`):** `steering = None`, `motor_adapter = True`, `memory_target_bias = True`
- **Arm B (`steer_explore`, `+α`):** `α ∈ {+5.0, +10.0, +15.0}`
- **Arm C (`steer_feed`, `-α`):** `α ∈ {-5.0, -10.0, -15.0}`
- **Arm D (`random_dir`, `K=5`):** each `d_rand_k` tested at `α ∈ {-15.0, +15.0}` (and dose curve)
- **Arm E (`sham`):** hook attached with `α = 0.0` (must match Arm A bit-identically across all logits & actions)
- **Arm F (`adapter_off_diag`, explicitly labeled non-default diagnostic):** Arms A, B, C, D repeated with `motor_adapter.enabled = False`
- **Sensitivity locus check:** Repeat primary comparison at intermediate transformer block `h[4][:, -1, :]` (`block_4`).

**Instrumented Stages Captured per Evaluation:**
1. Pre-hook & post-hook `query_state` L2 norm and `||Δh||_2`
2. `base_verb_logits`, `base_target_logits`
3. `adapter_delta_v`, `adapter_delta_t`
4. `memory_target_bias`
5. `combined_verb_logits`, `combined_target_logits`
6. `valid_verb_mask`, `post_mask_verb_probs`, `post_mask_target_probs`
7. `exploration_probability`, `exploration_fired`
8. `proposed_action` (`verb`, `target_id`) and (in trajectories) `executed_action` + `action_status`

### Experiment 1B: Paired Snapshot-Forked Closed-Loop Trajectories (`held-out`, `N = 20` forks)
- From held-out `--family-demo --offline` episodes (seeds `201..210`, actors `mochi-1` and `mochi-2`), capture exact world + actor + cognition + memory bank + `world.rng` + `brain.action_selector.rng` + `family.rng` snapshots at the **first foraging decision where an adult reaches a berry/object with hunger >= 0.45** (non-exhausted, non-resting, controller-active).
- Fork identical 20-tick (8.0 simulated seconds) closed-loop rollouts from each frozen snapshot under:
  - `baseline` (`α = 0`)
  - `steer_explore` (`+15.0 · d_explore`, memory writes isolated per fork; **no cross-arm leakage**)
  - `steer_feed` (`-15.0 · d_explore`)
  - `random_dir` (`+15.0 · d_rand_0` and `-15.0 · d_rand_0`)
  - `sham` (`α = 0.0` hook)
- Note: Episodic memory writes during the 20-tick rollout remain genuine `process_experience` outcomes (or read-only in single-decision, live in trajectory forks) strictly isolated per forked clone; steering vectors themselves are NEVER written into engrams.

---

## 4. Pre-Committed Success & Falsification Criteria

1. **Sham Integrity:** `sham` (`α = 0.0`) matches `baseline` with `max |Δlogit| == 0.0` and `100%` action agreement.
2. **Causal Monotonicity (1A, `MotorForagingAdapter` ON, `α = ±15`):**
   - `mean P(EAT | valid)` strictly ordered: `steer_explore (+15) < baseline (0) < steer_feed (-15)` with two-sided paired Wilcoxon `p < 0.01` and `|ΔP(EAT)| >= 0.15` in at least one direction (or `EAT <-> LOOK/APPROACH` net flip >= 20% of reachable paired decisions).
3. **Specificity (1A):** Mean `|ΔP(EAT | valid)|` and bidirectional verb flip rate for `d_explore` at `|α| = 15` exceed ALL 5 norm-matched orthogonal `random_dir` controls (`d_explore` outside random range / permutation `p < 0.05`).
4. **Closed-Loop Behavioral Propagation (1B):** On 20-tick snapshot forks, `steer_explore (+15)` produces fewer `EAT` decisions / meals and more exploratory (`LOOK`/`APPROACH`) decisions than `baseline` and `steer_feed (-15)` (paired Wilcoxon `p < 0.05`), without crashing into uncontrolled `WAIT`/exhaustion degeneracy.
5. **Falsification / Negative-Result Rule:** If criteria 2–4 fail under `MotorForagingAdapter` ON, we conclude that `MotorForagingAdapter` / circuit constraints prevent reliable `ACTION_QUERY` steering at non-destructive magnitudes, document the negative result honestly in `RESULTS.md`, and **do not** add misleading UI controls to `LabNotebookPanel`.

---

## 5. Addendum / Erratum (Workstream B): Scientific Label of `d_explore`

This addendum is appended without altering any preregistered text above. It clarifies how the saved direction must be interpreted scientifically.

- **Derivation fact:** the vector saved as `artifacts/d_explore.pt` was computed as `d_raw = mean_i [ h(obs_i(hunger=0.10)) - h(obs_i(hunger=0.90)) ]` on the dev split — i.e. the **satiated (hunger=0.10) minus hungry (hunger=0.90) `ACTION_QUERY` contrast**. It is a **hunger/satiety-related direction**, not a pure exploration direction. The artifact filename `d_explore.pt` is preserved for compatibility; the scientific label in docs and errata is "hunger/satiety (satiated − hungry) direction".
- **Reading of the Primary Hypothesis:** the preregistered hypothesis should be read at four distinct levels, which must not be conflated:
  - **(a) Representation:** `d_explore` encodes a hunger/satiety-related internal-state difference (nearly orthogonal to curiosity).
  - **(b) EAT-proposal suppression:** `+α · d_explore` shifts `ACTION_QUERY` logits away from `EAT`, lowering `P(EAT | valid)` — the directly measured causal effect.
  - **(c) Verb-head logit shifts:** `+α · d_explore` elevates `LOOK`, `PUSH`, **and `WAIT`** logits (the `wait` projection is the largest non-feeding one), so the logit-level effect is non-feeding verb elevation, not selectively exploratory verbs.
  - **(d) Actual exploration behavior:** increased closed-loop exploration is a *downstream behavioral hypothesis*, not something the direction guarantees; Experiment 1B tests it explicitly (Criterion 4) and it failed (see `RESULTS.md` §3 and §5).
- **Specificity interpretation erratum:** preregistered Criterion 3's "permutation `p < 0.05`" clause is **statistically unattainable** with the preregistered design (`n_1 = 1` direction vs `n_2 = 5` controls: exact one-sided minimum `p = 1/6 = 0.1667`). The criterion's operative, attainable content is **descriptive superiority**: `d_explore` outside the range of all 5 sampled norm-matched orthogonal controls. Formal statistical specificity is therefore reported as **inconclusive**, not as a statistical PASS (see `RESULTS.md` §5 and `summarize_results.py`). No thresholds were altered after the fact and no extra controls were run.
