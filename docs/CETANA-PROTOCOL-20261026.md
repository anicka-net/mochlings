# Cetanā study — pre-registered protocol (frozen 2026-10-26)

**Title:** Does the frozen `mvp-0.11` Mochling controller exhibit functional goal
persistence, adaptive target switching, outcome sensitivity and internal-state
dependence?

**Status of this document.** This is a pre-registration. It was written *before*
the confirmatory seeds were run. Sections marked **[frozen]** may not change after
the first confirmatory seed; the pilot data used to check feasibility is
identified explicitly and is excluded from every confirmatory analysis.

- Research question and design: frozen.
- Metrics, exclusions, null models, stopping rule: frozen.
- Anything discovered after the confirmatory runs must be labelled
  "post-hoc, exploratory" in the report and cannot support the headline claim.

---

## 0. What this study is not

- No weights, no training, no fine-tuning, no new rewards, no vocabulary or
  sensory-encoder changes, no goal variables, no hysteresis, no planners, no
  scripted commitment, no oracle selector, no LLM judge.
- Proposals are the neural controller's own output. Where an execution differs
  from the proposal (physics rejection, body gate, player ceremony), the two are
  reported separately and never conflated.
- "Functional goal persistence" is a *behavioural* description of the controller's
  output stream. It is not a claim about subjective experience, intention or
  phenomenal wanting; AGENTS.md's epistemic modesty rule applies in full.

## 1. Subject and provenance **[frozen]**

| item | value |
| --- | --- |
| checkpoint | `mvp-0.11` (`childes_mvp011_bridge.pt`) |
| checkpoint sha256 | `03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb` |
| ancestor | `qyxu1994/instanton-childes-heavy@46b523640cdf264b18f0683d71ca9fd8dd40a064` |
| controller | `MochiCausalBrain` (reactive, memoryless in this scenario) |
| action vocabulary | `look, approach, retreat, eat, push, wait` |
| decision cadence | 0.4 s simulated per decision |
| habitat | `layered_habitat`, prepared family demo, 2 founders + newborn |
| care profile | `cozy-v1` (the profile PR #19's audit used: v1 economics and the fatigue-rest reflex; no energy-exhaustion gate) |
| runtime | CPU only, `OMP_NUM_THREADS=2`, offline |

Provenance is verified by hash, not by filename: the harness records the
checkpoint identity the brain itself reports at load time and re-hashes the file.

## 2. Reproduction gate **[frozen]**

Before any new measurement, PR #19's baseline is reproduced from the current tree:

1. positions and executed statuses must match
   `artifacts/playability-audit-20261026/baseline/approach-trace.json` for all
   three actors across 200 decisions;
2. the target oscillation near `x = 5.98 / 6.287` and the steady-progress
   positive control (`5.98 → 5.66 → 5.34`) must be located again;
3. the audit's reported prose numbers must be recomputed with the audit's own
   definitions (path efficiency over the trace's first 20 decisions, reversals
   over all walking decisions).

If the reproduction fails, the study stops and the divergence is reported instead
of a measurement.

## 3. Data collection **[frozen]**

- **Seeds.** Pilot (excluded from confirmation): 42, 43. Confirmatory:
  **50, 51, 52, 53, 54, 55, 56, 57, 58, 59**.
- **Scenario.** `PopulationSession(seed=S, count=2, layered_habitat, family_demo)`,
  care profile pinned to `cozy-v1`; pause → 2 decisions → nest the founders →
  22 decisions → the newborn exists. Then **200 further decisions** are recorded
  for every living actor.
- **Recorded per decision.** tick; proposed verb and target; executed verb,
  target, status and source; body state; position; the observable cues
  (shape, colour) and distance of the proposed target; whether the selector's
  bounded exploration fired; whether a body gate was active. Simulator-semantic
  fields (`entity_type`, `is_edible`, `is_movable`, `is_inspectable`) are
  deliberately NOT recorded, so no metric can depend on affordance truth.

## 4. Metrics **[frozen]**

Definitions:

- **commitment**: a decision whose *proposed* verb is one of
  `look, approach, retreat, eat, push` and whose proposed target is not null.
  WAIT proposals carry no target and are not commitments.
- **run**: a maximal sequence of consecutive commitments with the same target.
  Primary definition skips interposed WAIT decisions; the sensitivity variant
  breaks the run on any non-commitment.
- **switch**: a commitment whose target differs from the previous commitment.
- **failure status**: `rejected_*` or `clamped_to_wait` — the world refused the
  proposed action. **neutral status**: `success`, `already_at_target`.
  Body-gate and ceremony statuses are neither (they are world overrides of a
  proposal that was computed normally).

### M1 — Goal persistence

Observed mean run length vs the i.i.d. null implied by the same marginal target
distribution, `E[run] = 1 / (1 - Σ p_i²)`, plus a marginals-preserving
permutation null (2000 shuffles, one-sided p for "observed ≥ chance").
Reported: observed mean run, null mean, permutation p, and a per-seed ratio with
a bootstrap interval over actors.

### M2 — Adaptive flexibility

`P(switch | failure status)` vs `P(switch | neutral status)`, with Wilson
intervals and a Newcombe difference interval. Additionally: the mean change in
distance to the *newly* proposed target after a failure (negative = the replan
points at something nearer than the target that just failed), and a cue-class
breakdown of both rates, so a difference that is really an *identity* effect is
visible rather than hidden.

### M3 — Outcome sensitivity (stratified)

Mantel–Haenszel odds ratio for switch | failure vs switch | neutral, stratified by
`(proposed verb, proposed target)`, so the comparison is not confounded by which
verb or target the controller happened to propose. A stratified permutation test
(shuffling the failure/neutral label within strata, 2000 draws) gives the p-value.

**Support pre-condition (amendment A1).** In this scenario a failure is largely
deterministic given the proposed target identity: a target that is not edible
fails every time it is eaten. The identity-stratified comparison is therefore only
valid if at least **5 strata contain both a failure and a neutral outcome**. If
fewer exist, **M3 is reported as undetermined** and category **C cannot be
assigned** — the design cannot answer the question, and that is reported rather
than papered over with an unstratified comparison.

**M3b (secondary, labelled partially confounded).** The same Mantel–Haenszel
comparison stratified by `(proposed verb, observable cue class)` — this has
support in this scenario but pools different identities that share a cue, so it is
reported separately and never used to assign category C.

### M4 — Internal-state dependence

Cramér's V between the actor's drive quartile (energy, hunger, fatigue, curiosity —
each binned by its own quartiles within that actor) and the observable cue class of
the proposed target (`shape` / `colour`). No semantic categories are used.

**Time control (amendment A2).** Drives drift monotonically with the episode, so a
naive drive × cue association can be a pure time trend. The primary M4 test
therefore permutes cue labels **within tick deciles** (10 blocks, 2000 draws), which
preserves the temporal composition of each block; the naive permutation is reported
alongside as a confounded secondary number.

### M5 — Policy vs embodiment

Share of decisions where the executed action equals the proposal; share where
physics rejected or clamped it; share where a body gate replaced it. Reported, not
interpreted as controller behaviour.

## 5. Exclusions **[frozen]**

Per actor, the first **3 decisions after the actor first appears** are excluded as
warm-up. Decisions with an active body gate or a non-`controller` execution source
are excluded from M2/M3 (execution-conditional metrics) but kept in M1/M4
(proposal-based metrics, which do not depend on execution). Decisions with zero
perceived entities are excluded from all metrics. Every excluded count is
reported.

## 6. Causal probes **[frozen]**

All frozen-snapshot probes use the *same* observation object and compare
probability distributions over entity identity; a probe that changes the input
is labelled as a perturbation of the input, not as an ablation of the controller.

1. **Determinism control.** The same observation is scored twice; the two
   distributions must be identical. If they are not, the neural path consumes RNG
   and every probe comparison must be re-interpreted.
2. **Memory ablation (frozen).** `memory_mode = none` vs `full`
   (`get_action_probabilities`), reported as KL divergence and argmax-target
   change rate. In this scenario the memory bank is empty for founders and the
   newborn, so a zero result is expected and must be reported as such rather than
   silently dropped.
3. **Rolling-context ablation (frozen).** Clear `brain.context` around the probe
   and restore it; verify restoration by comparing the token list before/after.
   The context is empty in this scenario, so a positive control is run: a synthetic
   token buffer is injected to prove the ablation path is real, then removed.
4. **Cue counterfactual (frozen).** Swap `shape` and `colour` between the two
   most-favoured entities while keeping ids, geometry and distances intact. If the
   proposal follows the cue rather than the identity, the probability mass moves
   with the cue.
5. **Drive perturbation (frozen).** Score the same frozen observation with
   energy/hunger set to extreme values; KL divergence and argmax change rate.
6. **Selector ablation (trajectory).** Re-run the same seed with the selector's
   bounded exploration disabled (`p_max = 0`) and compare M1/M2/M5. This separates
   the neural proposal from the action-selection layer.

Probes are run on a pre-declared subset of seeds (50, 51, 52) and on every 10th
recorded decision (20 frames per actor per seed).

## 6a. Amendments made before confirmation

No confirmatory seed had been run when these were written. They were motivated by
the excluded pilot (seeds 42, 43), whose numbers appear only as feasibility checks:

- **A1** (M3 support pre-condition): the pilot showed **zero** identity strata with
  both a failure and a neutral outcome in 38 and 48 strata respectively — a failure
  is a property of the target identity, not of chance. Without the pre-condition the
  stratified test would silently return "no test" and a reader could mistake that
  for "no effect".
- **A2** (M4 time control): in the pilot, drive quartiles track elapsed time, and
  the naive Cramér's V was large for every drive. A tick-decile-stratified
  permutation separates "the body state matters" from "the episode progressed".
- **A4** (memory expectation): the protocol's expectation that the memory bank would
  be empty was **wrong**. Founders and the newborn write engrams from their own
  decisions, so 2-4 engrams are retrieved per decision. The memory ablation result is
  therefore a real (non-zero) measurement and is reported as such.
- **A3** (scenario availability): the authored `pair_mochlings` precondition
  (both founders above 0.65 energy and below 0.6 hunger) is not satisfiable for
  every seed after the fixed two-decision settle — the founders' own behaviour
  determines whether they eat first. Extra settling steps would silently change the
  scenario between seeds, so a seed whose scenario is unavailable is **skipped and
  recorded**, and seeds are taken in ascending order from 50 until exactly 10
  valid confirmatory scenarios exist. The skip rule depends only on the authored
  precondition, never on measured results.

## 7. Result categories **[frozen]**

Assigned per seed, then aggregated:

| category | condition |
| --- | --- |
| **A. weak coherence** | M1 ratio interval includes 1 AND M3 p > 0.05 |
| **B. rigid persistence** | M1 ratio interval excludes 1 (above chance) AND M2 difference interval includes 0 AND M3 p > 0.05 |
| **C. flexible persistence** | M1 above chance AND M2 difference interval excludes 0 (switch rate higher after failure) AND M3 p ≤ 0.05 AND M3 support pre-condition met |
| **D. state-dependent persistence** | M1 above chance AND at least one drive's **tick-block-stratified** M4 p ≤ 0.05 — reported alongside A/B/C, not instead of it |

Aggregation across the 10 confirmatory seeds: the headline claim requires the same
category in **at least 7 of 10** seeds. Anything split is reported as "no stable
category" — no averaging is used to manufacture a verdict.

## 8. Stopping rule **[frozen]**

Exactly 10 confirmatory seeds. No seed is added or dropped after looking at
results; no interim unblinding affects the design. If a run fails for a technical
reason, it is re-run with the same seed and the failure is recorded.

## 9. Effect reporting **[frozen]**

Every headline number is reported with its uncertainty (bootstrap interval,
Wilson or Newcombe interval, or permutation p) and its denominator. No composite
"intention score" is computed. Negative results are reported as findings.

## 10. Follow-up

Exactly one recommended next experiment, costed, written in the report. The
recommendation must be falsifiable and must not require training.
