# AFFECT-1 Experimental Protocol (Pre-Committed)

## 1. Scientific Questions & Falsifiable Hypotheses

- **H1 (Baseline Emergent Affect Hypothesis — Test First):**
  Does the unmodified `origin/main` organism (`mvp-0.11` + `motor_foraging_v1.pt` + `EngramMemoryBank`) exhibit a **generalizable, non-homeostatic affective valence representation** under *realistic runtime conditions* (real `EngramMemoryBank` retrieval without `explicit_memories` bypass, matched `BodyState`, novel cue `B != A`, overwritten `WorkingInteractionState`, and real terrarium outcomes including `reward = 0.0` rejections), AND does steering along a matched-verb valence direction cause predictable behavioral shifts orthogonal to `v_hunger` and `d_explore`?
  - *Expected verdict from Phase A audit (to be tested directly in Phase B/C):* **Refuted in natural runtime** (`bank.retrieve` blocks `A != B` at `min_similarity = 0.60`; real rejections have `reward = 0.0`, invisible in `EngramContent.to_vector()`). Under forced `explicit_memories` + explicit reward contrast, `mvp-0.11` *does* decode `outcome_delta`, yielding a real but non-persistent, un-integrated neural valence signal.

- **H2 (Bounded Learned Appraisal / Slow Affective State Hypothesis — Phase D if H1 Fails in Runtime):**
  Introducing a compact, bounded, **learned / experience-driven slow affective appraisal state** (`valence_state` / `affect` in `[-1, 1]` updated strictly from unprivileged interaction outcomes & drive relief/frustration deltas, decoupled from `BodyState`, per-actor, deterministic, reset/save-load/newborn safe, zero scripted `if affect > c: explore()` rules) creates a persistent, cue-general internal signal that:
  1. Tracks Positive vs Disappointing/Negative interaction histories across `A -> B` (`A != B`) even after `WorkingInteractionState` overwrites and under real `EngramMemoryBank` retrieval,
  2. Remains linearly separable across **`hungry` <-> `satiated`** (`BodyState` orthogonal / cross-physiology generalization > `0.75` AUC),
  3. Causes a statistically significant, **pre-registered behavioral shift** on novel entity `B` compared to matched-body neutral controls (increasing proactive investigation/approach willingness on novel cue `B` after positive episodes vs increasing caution/look-or-retreat/inaction after repeated unrewarded rejections, **without impairing urgent survival eating when starving**),
  4. Passes **all negative controls** (zero effect under outcome ablation, permuted outcome labels, matched interaction frequency with zero valence, sham intervention).

---

## 2. Disjoint Splits (Preventing Shortcut / Cue Leakage)

All 16 `(ShapeType, ColorType)` pairs are strictly partitioned into disjoint sets (`4 shapes x 4 colors = 16`):

- **`DEV` cues (8 pairs, used ONLY for prototype fitting / probe fitting / adapter training):**
  - Shapes `(CIRCLE, SQUARE)` x Colors `(RED, BLUE, GREEN, YELLOW)`? Better: checkerboard / Latin-balanced across shapes and colors so neither shape nor color alone identifies split!
  - Exact `DEV_CUES` (8 pairs, 2 per shape, 2 per color):
    `(CIRCLE, RED), (CIRCLE, BLUE), (SQUARE, GREEN), (SQUARE, YELLOW), (TRIANGLE, RED), (TRIANGLE, GREEN), (STAR, BLUE), (STAR, YELLOW)`
  - Exact **`HELD_OUT_EVAL_CUES`** (8 disjoint pairs, 2 per shape, 2 per color):
    `(CIRCLE, GREEN), (CIRCLE, YELLOW), (SQUARE, RED), (SQUARE, BLUE), (TRIANGLE, BLUE), (TRIANGLE, YELLOW), (STAR, RED), (STAR, GREEN)`
- **Disjoint trajectory seeds:**
  - `DEV_SEEDS = [301..316]` (16 independent worlds/episodes)
  - `EVAL_SEEDS = [401..424]` (24 independent worlds/episodes)
- **Independence unit:** One unit of observation for statistical tests is one `(seed, paired counterfactual trajectory)` or one distinct `(cue_B)` configuration — **never** correlated sequential ticks from the same run treated as i.i.d.

---

## 3. Matched Counterfactual Arms (Exact Same End-Tick `BodyState` & Scene `B`)

For each seed / cue configuration, create matched trajectories or forked histories ending in **identical** final `(BodyState, perceived_entities=[B], working_state)` on novel cue `B` (`B != A`, drawn from disjoint cues):

1. **`POS` (Positive recent experience):** 2–3 prior successful, rewarding/need-relieving interactions on `A` (`eat` with `reward > 0.5, dH < -0.2` and/or `push` toy `reward = +0.15`), followed by neutral `WAIT`/`LOOK(B)` ticks so `WorkingInteractionState` no longer holds `A`, and `BodyState` is matched cleanly at the probe tick `t*` (via controlled metabolic equalization / matched fork snapshot).
2. **`NEG_REAL` (Disappointing / unrewarded rejection — realistic runtime):** 2–3 prior failed interactions on `A` (`rejected_not_edible` / `rejected_not_movable`, `reward = 0.0`, slight energy drain `dE = -0.02`, zero hunger relief), overwritten by `WAIT`/`LOOK(B)`, matched exact `BodyState` at `t*`.
3. **`NEG_PENALTY` (Explicit negative outcome, research control):** Identical to `NEG_REAL` except `reward = -0.5` (to test whether explicit negative reward changes base `mvp-0.11` behavior even when `reward = 0.0` does not).
4. **`NEU_FREQ` (Matched interaction frequency, zero outcome valence):** Same number of `WAIT` / neutral `LOOK(A)` actions (`action_verb` matched in variant `NEU_VERB_EAT`: `verb = "eat"`, `reward = 0.0, dE = 0.0, dH = 0.0, status = "success"`), proving effects depend on **outcome valence**, not interaction count or verb frequency.

Crossed factors at probe tick `t*` on novel `B`:
- **Physiology:** `hungry` (`e=0.45, h=0.75, f=0.20, c=0.50`) x `satiated` (`e=0.85, h=0.15, f=0.20, c=0.50`) x `fatigued_low_need` (`e=0.60, h=0.25, f=0.65, c=0.40`).
- **Distance to `B`:** `far` (`d=4.0`) and `reach` (`d=0.8`).
- **Recency / Memory condition:**
  - `REAL_BANK`: natural `EngramMemoryBank.retrieve(min_similarity=0.60)` only (`explicit_memories=None`).
  - `FORCED_MEM`: `explicit_memories` diagnostic upper bound.
  - `CLOSED_LOOP`: multi-tick Terrarium / `PopulationSession` episode fork (`t = 0..25`) comparing downstream `LOOK / APPROACH / PUSH / EAT / RETREAT / WAIT` rates over 15 post-intervention ticks in `TerrariumHabitat` without modifying `BodyState`.

---

## 4. Seven Mandatory Negative & Specificity Controls

1. **Same `BodyState`, different prior history (`POS` vs `NEG_REAL` vs `NEU_FREQ` at identical `BodyState`):** isolates non-homeostatic affect from hunger/energy/fatigue/curiosity.
2. **Different `BodyState`, same prior history (`hungry` vs `satiated` with same history):** cross-physiology probe transfer (`train hungry -> test satiated` and reverse) + steering orthogonality against `v_hunger`.
3. **Permuted history labels:** randomly permute `(POS, NEG)` labels across trajectories in probe/behavioral checks; accuracy and delta must collapse to chance (~0.50 AUC, delta ~0).
4. **Matched interaction frequency without differential outcome (`NEU_FREQ` / `eat_zero` vs `eat_pos` & `eat_rej`):** controls for activity/salience/verb counts.
5. **Memory ablation (`memory_mode="none"` / zero memories):** verifies whether signal survives without episodic tokens (true for a separate persistent mood/appraisal state; collapses to 0 if purely memory-token driven).
6. **Outcome ablation (`outcome_delta = 0`, status neutral):** removes reward/hunger-relief/rejection payload while keeping entity cues and verbs intact; any affect shift must disappear.
7. **Steering Sham (`alpha = 0`) + Orthogonal Random Directions (`d_rand_1..3` matched norm, orthogonalized against `v_affect`, `v_hunger`, `d_explore`):** establishes neural causal specificity.

---

## 5. Pre-Committed Success & Stopping Criteria

1. **Phase B/C (Baseline `origin/main` Audit & Steering):**
   - Measure real-bank (`REAL_BANK`) vs `FORCED_MEM` linear decodability, cross-physiology transfer, and steering causality (`alpha in {-3, -1, 0, +1, +3}` along `v_affect` extracted on `DEV_CUES` after projecting out `v_hunger` and `d_explore`, evaluated on `HELD_OUT_EVAL_CUES`).
   - *Falsification threshold for baseline functional affect:* If `REAL_BANK` cross-object (`A != B`) behavioral delta `mean|dP| < 0.02` AND `mean_flips == 0` under realistic `NEG_REAL` (`reward=0.0`), OR if steering `v_affect` on `HELD_OUT_EVAL_CUES` fails to outperform matched-norm orthogonal random controls, conclude **baseline lacks an autonomous behavioral affective state**.
2. **Phase D (Bounded AFFECT-1 Mechanism Comparison — Only if Baseline Fails Above):**
   - Compare >= 2 candidate architectures on `DEV` vs `EVAL`:
     - **Candidate 1 (EMA Appraisal Bias / Fast Prototype):** Lightweight deterministic per-actor EMA appraisal state `affect in [-1, 1]` updated from unprivileged outcome/relief/rejection signals (no `BodyState` mutation), projected into a small learned affect-conditioning module on `MochiCausalBrain`.
     - **Candidate 2 (Compact Learned Recurrent / Gated Affect State):** Small learned gated neural state `h_affect` (`GRUCell` / gated residual updater over unprivileged `(outcome_delta, status_flags, drive_delta)` with smooth decay), trained strictly on `DEV_SEEDS / DEV_CUES` with outcome-predictive / behaviorally grounded objective (never raw `if affect > 0.5: ...` scripts).
   - **Pre-committed Acceptance Threshold on Held-Out `EVAL`:**
     - Disjoint `HELD_OUT_EVAL_CUES` behavioral shift: `|Delta P(active engagement: approach/push/look)| >= 0.08` between `POS` and `NEG_REAL` at **matched `BodyState`** in non-starving states (`p < 0.01` paired permutation/Wilcoxon across `N >= 24` seeds), while preserving starvation foraging (`hungry` eating food remains >= 95% of baseline) and passing all 7 negative controls.
     - Closed-loop episode reproduction: zero degradation in default `cozy-v3` survival/playability metrics.
3. **Phase E (Language Grounding Stopping Rule):**
   - **STOP before training any affective speech** if Phase D fails behavioral causality or only produces a probe-only/reward-bias artifact.
   - **PROCEED ONLY if** Arrows 1–3 hold robustly across `DEV -> HELD_OUT_EVAL` and closed-loop trajectories. Any speech evaluation must preserve `speech_grounded_v2.pt` homeostatic accuracy AND avoid template collapse on non-affective/out-of-scope questions.
