# The Hungry Mochling — frozen research protocol (2026-10-27)

**Status:** frozen before any study run. Phase 1 deliverable.
**Subject:** frozen `mvp-0.11` controller, checkpoint
`checkpoints/grounding/childes_mvp011_bridge.pt`, sha256
`03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`.
**Scenario:** layered family habitat, `cozy-v2` care profile, two founders plus the
newborn they produce, **no caretaker commands after preparation** (no hand-feed, no
`move_object`, no pointing).
**Branch:** `research/hungry-mochling` (separate from PR #21, which stays open).

## 0. Question, in falsifiable form

> Why does the frozen controller sometimes eat successfully but fail to hold energy
> above zero without caretaker assistance?

Two candidate answers, both falsifiable by the funnel below:

- **H-food**: the controller reaches food rarely — perception, selection or motor
  execution is the constraint, so meals are too infrequent to cover metabolism.
- **H-economics**: the controller reaches food often enough, but a meal does not pay
  for the walking it costs to get there — the constraint is the nutrition/expense
  balance, not the behaviour.

The protocol must be able to separate these. A third possibility — that food is
absent — is an environmental control, not a diagnosis, and is measured as S0.

## 1. What is measured, and what is deliberately not

The pathway is instrumented in six stages. Each stage is a *conditional* rate given
the previous one, so a failure can be localised rather than inferred.

| stage | question | source |
| --- | --- | --- |
| **S0** opportunity | does an edible entity exist, and how far is the nearest one? | simulator truth (analysis only) |
| **S1** perception | is the nearest edible inside `view_distance` = 12.0 and does it appear in the observation? | observation record |
| **S2** selection | is an edible entity the selected target, and with which verb (`look`/`approach`/`eat`/`push`)? | `selection_telemetry` + audit |
| **S3** eat proposable | at a food the creature selected, is `eat` physically valid (`distance ≤ 1.0` mask, `≤ 1.4` validator) and is it mask-valid? | telemetry `valid_verb_mask` + distances |
| **S4** execution | did a proposed `eat` reach `success`, and if not, which status? | audit `executed_action.status` |
| **S5** balance | nutrition gained versus energy spent, per decision and per trip | `outcome.nutrition_gained`, `body_state` deltas |
| **S6** body trajectory | hunger, energy, exhaustion episodes, recovery, repeat cycles | audit `body_state`, `body_gates` |

### 1.1 Three different things that must never be conflated

1. **food-related action proposals** — a decision whose proposed verb targets an
   edible entity (`look`, `approach`, `eat`, `push` on food);
2. **successful neural meals** — an `eat` proposal that the simulator executed with
   `status = success` and `nutrition > 0`;
3. **actual positive energy balance** — `Σ nutrition − Σ expense > 0` over a window.

(4.) **caretaker feeding** does not exist in this study: no `hand_feed` is issued.
Any meal in the run is therefore neural. This is asserted, not assumed (§7 N5).

### 1.2 Known constant asymmetry to be measured explicitly, not assumed

The action-validity mask in `mochi/brain/selection.py` gates `eat` with
`has_reach_candidate = any(distance <= reach_distance)` where `reach_distance = 1.0`,
while `mochi/actions/validator.py` accepts `eat` when
`distance <= reach_distance + target.radius` (1.4 m for every edible kind, radius
0.4). The two boundaries therefore differ by exactly the entity radius: **0.42 m of
physically legal eating that the selector cannot choose.** The protocol does not
treat this as a cause; it measures how often it binds (§2 `mask_gap`) and whether the
*unmasked* policy would have wanted to eat there (§2 `policy_preferred_eat`). If it
never binds, it is not the bottleneck and will be reported as such.

## 2. Funnel definitions (exact)

Per **decision** (one actor, one cognitive tick):

- `food_world` — at least one edible entity exists in the world.
- `d_food` — Euclidean distance to the nearest edible entity (simulator truth,
  analysis only; never a neural input).
- `food_perceived` — that nearest edible appears in `observation.perceived_entities`.
- `food_selected` — the decision's selected (`proposed`) target is an edible entity.
- `verb_on_food` — that decision's proposed verb.
- `eat_mask_valid` — `selection_telemetry.valid_verb_mask["eat"]` is true.
- `in_mask_reach` — `d_food ≤ 1.0`.
- `in_physical_reach` — `d_food ≤ 1.4`.
- `mask_gap` — `1.0 < d_food ≤ 1.4`: physically valid, mask-invalid.
- `policy_preferred_eat` — among the verbs the mask **allows**, `eat` has the highest
  `raw_verb_probs` (ties excluded). This reads the neural preference independently of
  the mask, so mask-blocking and policy-indifference can be told apart.
- `meal` — executed verb `eat`, `status = success`, `nutrition > 0`.
- `missed_meal` — `in_physical_reach` and not `meal`, attributed to exactly one bucket
  by this fixed precedence:
  1. `body_gate` — `body_gates.exhaustion.active` or `fatigue_rest.active` or
     `family_ceremony` active (world rule, precedes the controller);
  2. `mask_gap` — `mask_gap` holds and `eat` is not mask-valid;
  3. `not_selected_food` — the selected target is not edible;
  4. `selected_food_other_verb` — selected target is edible, verb ≠ `eat`;
  5. `eat_proposed_rejected` — verb `eat`, status ≠ `success`;
  6. `unattributed` — anything else (expected empty; counted and reported).

Per **approach trip** — a maximal run of consecutive decisions in which the same actor
proposes `approach` on the same edible entity:

- `trip_length`, `start_distance`, `min_distance`, `end_distance`;
- `progress` — `start_distance − min_distance`;
- `reversals` — count of decisions where the distance increased by more than 0.05
  relative to the same trip's running minimum (audit Finding 2's phenomenon);
- `end_reason` ∈ {`meal`, `target_switch`, `entity_gone`, `body_gate`, `run_end`,
  `stalled`} where `stalled` = the trip ended without progress and without a switch;
- `reached_contact` — `min_distance ≤ 0.25`.

Per **seed** (the experimental unit; actors inside a seed are *not* independent
replicates):

- `meals`, `missed_meals`, nutrition total, expense total, net balance;
- `exhaustion_episodes` (count, lengths, entry ticks), `recovered` (bool), recovery
  duration, repeat-cycle count;
- `energy_min`, `energy_final`, `hunger_final`;
- funnel counts with the denominators that produced them.

Aggregation across seeds is by median and range, with counts summed; no actor-level
significance test is used, and no seed-level p-value is reported for a metric whose
per-seed values are all identical by construction.

## 3. Exclusions (pre-declared, applied mechanically)

- **X1 warm-up**: the first 3 decisions of each actor after birth or reset are
  excluded from selection-based rates (the working state is still being populated).
  They remain in body/energy accounting, because their expenses are real.
- **X2 body-gate decisions** are excluded from *policy* attribution (S2/S3 rates) —
  a gated decision is not the controller's choice — but retained in S6.
- **X3 no actor-as-replicate**: actor decisions inside one seed are correlated
  (shared world, shared food supply, siblings competing for the same berry). Only
  seed-level aggregates are treated as units.
- **X4** decisions where the run ended mid-trip are marked `run_end`, never `stalled`.
- **X5** any decision whose audit lacks `selection_telemetry` (should be none) is
  counted in `uninstrumented` and excluded from stage rates, not silently dropped.

## 4. Fixed seed set

**Ten fresh seeds: 81, 82, 83, 84, 85, 86, 87, 88, 89, 90.**

Disjoint from every prior set: PR #19 audit and cetanā pilot used 42/43, cetanā
confirmatory used 50, 52–60 (51 unavailable), the feasibility pilot used 74–77.
Seeds 81–90 have never been run.

## 5. Run length (pre-declared, with its arithmetic)

**500 decisions per seed.** Rationale from the frozen constants:

- `cozy-v2` expense scale 0.25; walking costs `(0.005 + 0.02) × 0.25 = 0.00625` energy
  per decision; starting energy 0.55 ⇒ **88 continuous walking decisions** exhaust it.
- A `cozy-v2` exhaustion episode needs `energy ≥ 0.25` and `≥ 25` gated decisions;
  net recovery is +0.00125/decision outside the nest ⇒ **≈ 200 gated decisions**
  from zero.
- 500 decisions therefore covers: a first exhaustion episode, its full recovery, and
  the decisions that follow — the minimum needed to see whether a cycle repeats.

## 6. What would falsify each hypothesis

- **H-food** is supported if the meal rate is low *and* the low rate is localised to
  one stage with a large bucket (e.g. most missed meals are `mask_gap`, or most trips
  stall without reaching contact).
- **H-economics** is supported if trips mostly complete (`reached_contact` high, meals
  frequent) yet `net balance ≤ 0`, i.e. `Σ nutrition < Σ expense` at the observed
  trip lengths.
- Neither is supported if the dominant missed-meal bucket is `body_gate`: then the
  constraint is the authored rest/exhaustion economy rather than foraging behaviour,
  and the diagnosis is the interaction of the two.

A result that is ambiguous across buckets is reported as ambiguous, with the one
cheapest decisive follow-up named rather than invented results.

## 7. Negative controls (must be demonstrated, not asserted)

- **N1 checkpoint identity**: every seed's audit carries
  `checkpoint_identity = {mvp-0.11, 03b754aa…}`; the harness asserts it before the
  first decision and again at the end.
- **N2 no caretaker assistance**: the command log is recorded; only the fixed
  preparation sequence (`pause`, 2 × `step`, `pair_mochlings`, 22 × `step`,
  `resume`) is issued. Zero `hand_feed`, `move_object`, `say`, or pointing commands
  after preparation — asserted by scanning the log.
- **N3 no organism change**: `git diff --stat` against the branch point contains no
  `mochi/` or `terrarium/` file. The harness drives the existing runtime through the
  same public command/session API a player uses.
- **N4 sim-truth separation**: `entity_type`, `is_edible`, `is_movable`, nutrition and
  radii are used only in analysis, never written into any record that feeds the
  controller, and the observation the brain consumed is stored verbatim alongside so
  the separation can be audited. A unit test asserts the analysis module's
  privileged-truth access is confined to the named function.
- **N5 zero caretaker nutrition**: `Σ nutrition` from `hand_feed` is 0 across the run;
  the only nutrition source is the `eat` path.
- **N6 determinism**: re-running one seed reproduces its decision records byte for
  byte (float formatting excluded where documented).

## 8. Deliverables

1. this protocol;
2. `artifacts/hungry-mochling-20261027/` — harness, raw traces (10 seeds), compact
   per-actor funnel JSON, `results.json`, `NOTES.md`;
3. `docs/HUNGRY-MOCHLING-20261027.md` — report: measured, uncertain, one next test;
4. `docs/HUMAN-PLAYTEST-20261027.md` — launch and observation guide;
5. tests and CI evidence.

## 9. What this protocol refuses to do

- no training, tuning, reward change, goal variable, scripted eating or motor
  hysteresis;
- no automatic feeding and no hidden player assistance;
- no privileged food labels in any neural input;
- no merge of PR #21;
- no fix implemented, even if the diagnosis is sharp — the fix is a separate decision.

## 10. Amendments

### A1 — 2026-10-27, after the run, analysis-only: foraging-episode definition

The pre-registered trip definition (§2, "per approach trip") splits on any verb change.
The frozen selector alternates `approach` and `retreat` on the same target, so that
definition produced a **median trip length of 1** and reported a total of 22 reversals
across the whole study — it could not see the sawtooth it was designed to measure. The
report therefore also uses `extract_foraging_episodes`, which holds one edible target
across both locomotion verbs (`approach`, `retreat`), and reports the audit's
path-efficiency metric. This is analysis-only: no new simulation, no seed change, no
change to any other definition. The pre-registered trip numbers are reported alongside
the amended ones so the difference is visible.

### A2 — 2026-10-28, corrections of the implementation against the frozen text

An independent review of PR #22 found five defects in the collection and analysis scripts.
None of them is a change of intent: each brings the implementation back to what §2 and §3
already said. The traces were regenerated from the same frozen checkpoint
(`03b754aa…`) and the same pre-declared seeds; the simulation itself is unchanged.

1. **"First decision" was not the first decision.** Collection began 22 steps after the
   pair command and labelled the end of that window "birth". The child actually first acts
   at tick 23 (seed 81), and its decisions at ticks 23–24 were discarded. Preparation
   audits are now retained from the child's real first decision, and §2's "first decision"
   claims are answered from the full stream.
2. **Food contact was taken from the nearest entity.** A peer at 0.10 m hid a berry at
   0.20 m, so `contact_is_food` was false at genuine food contact. It is now derived from
   the food distance (`d_food ≤ 0.25`); `contact_id`/`contact_dist` remain as the
   nearest-entity diagnostic.
3. **Trip progress ignored the closing boundary.** The final `approach` of a trip moves
   the actor, and that movement appears only in the next decision's observation. An
   approach recorded at 0.30 m followed by a retreat was scored as abandonment before
   contact even when the closing observation showed 0.18 m. Progress, `min_distance` and
   `reached_contact` now include the closing boundary; a boundary where the target is
   absent contributes nothing rather than a zero.
4. **X1 was applied to the wrong decisions.** The first three *collected* rows were dropped,
   which removed three decisions the founders had already served warm-up for, and three
   child decisions that were not warm-up either. X1 is now applied to each actor's own
   stream from its real birth tick.
5. **Registered trip outcomes were replaced.** §2 fixes `end_reason` at `{meal,
   target_switch, entity_gone, body_gate, run_end, stalled}`; the script substituted
   `abandoned_after_contact`/`abandoned_before_contact`. The registered label is restored
   and decided on the closing boundary; the abandonment buckets are retained as
   `end_reason_exploratory` and reported alongside, never instead.
