# Negative outcome for a rejected EAT — preregistered protocol (2026-10-29)

**Status: declared before any arm was run.** Base commit `471f1b2` (the merge of the activity audit,
the Science-panel label fix and opt-in `cozy-v3`). Seeds, arms, value, length, analysis definitions and
interpretation rules below are frozen. Any change needs a dated amendment section appended to this
file *before* the affected run, and re-declared seeds.

This study exists because the activity audit found a specific asymmetry: a newborn's episodic memory
never carries a positively-rewarded food experience, while its rejected `eat` attempts *are* recorded
(verified in `docs/FAILED-ACTION-MEMORY-20261029.md`). The question is whether the recorded outcome —
not the recorded status, which is already known to be inert — can carry enough information to change
what the creature does next.

---

## 1. Research question

> If a genuine unsuccessful attempt to eat a non-food object produces a meaningful negative outcome in
> episodic memory, does the creature subsequently avoid repeating that mistake?

and, separately:

> Does it learn something about *that target*, or does it merely become less likely to choose EAT
> anywhere?

These are different results and are measured separately (§6, §8).

## 2. The four levels, kept apart throughout

| level | claim | instrument |
| --- | --- | --- |
| **1. representation** | the creature records a genuine failed interaction, with target, cue, verb, status and outcome, and later retrieves it | engram audit + retrieval log |
| **2. causal sensitivity** | changing only that recorded outcome changes the frozen model's output under a faithful read-only replay | input-captured counterfactual |
| **3. behavioural change** | in the live world the creature repeats the unsuccessful action less often under comparable opportunities | matched-seed live comparison |
| **4. target-specific discrimination** | the creature reduces inappropriate EAT attempts on inedible targets while keeping or improving its EAT on real food | live comparison, split by target kind, with food opportunities counted separately |

A result at level 3 is **not** promoted to level 4. A drop in the EAT verb probability is not evidence
of discrimination; a drop confined to the rejected cue kind with unchanged food eating is.

## 3. Prior evidence that constrains the design

From `docs/MEMORY-MECHANISM-20261027.md` (read-only, 160 rows, two seeds):

- flipping **only `status`** (`success` ↔ `rejected_not_edible`) moves the eat probability by exactly
  **0.000000** in every row — the model does not read the status string, so re-labelling a rejection is
  not a mechanism;
- flipping **only `reward`** (0 ↔ 1.7) moves eat from `3 × 10⁻⁵` to `0.035` (and back, 0.0423 →
  0.0027); the numeric reward field is the load-bearing part of memory content;
- verb choice in `OrganismActionSelector` is **greedy argmax** over post-mask probabilities, with
  bounded exploration. A probability shift changes visible behaviour only when it crosses a decision
  boundary.

Therefore the intervention has to be a **numeric outcome**, not a label, and a null behavioural result
is a live possibility that the design must be able to report.

## 4. Conditions

Both arms run the same frozen controller, the same checkpoint, the same world, the same seeds, the
same length. One variable differs.

| | arm A (control) | arm B (treatment) |
| --- | --- | --- |
| world outcome reward of a rejected `eat` | `0.0` (unchanged) | `0.0` (unchanged) |
| status | `rejected_not_edible` | `rejected_not_edible` |
| salience / write decision | unchanged | unchanged |
| **engram `outcome_delta.reward` for `eat → rejected_not_edible`** | **`0.0`** | **`-0.50`** |

**Why the intervention sits in the engram and not in the world.** Salience is computed from the world
outcome (`abs(reward)`, plus a fixed `rejection_penalty` of 0.9 for any rejected status), so paying a
negative *world* reward would also change `outcome_score`, and therefore the write decision — i.e. it
would change the memory-selection rule at the same time as the memory content. That is exactly the
confound the mission forbids. In arm B the world outcome stays honest (`reward 0.0`, no nutrition, no
displacement, no bodily change, no new punishment); only the number the *memory* stores about that
interaction changes. Salience and every write decision are therefore identical by construction, and the
run verifies this: the two arms must produce the same rejected-action engrams (same tick, same verb,
same target, same status, same salience) differing in exactly one number.

The value **`-0.50`** is fixed here, before any run, from the existing reward scale and nothing else:
a successful `eat` pays `1.0 + 2·nutrition` ≈ 1.7–1.9; `look` pays 0.05; `push` pays 0.15. `-0.50` is
~27 % of one meal, 3.3× a push and 10× a look, and it is the same order as the reward swing the
memory-mechanism study used to move the eat head. It represents *an unsuccessful interaction*, not an
assertion about unpleasantness, and no other field is invented to accompany it.

**What the intervention adds to the model's input:** `EngramContent.to_vector()` has 24 dimensions,
of which one is the outcome reward. The status string is not among them. So arm B changes exactly one
of 24 numbers in the retrieved memory embedding — for the engrams whose status is
`rejected_not_edible` and whose verb is `eat`.

## 5. Seeds, length, profile, and stopping rule

- **Seeds `161, 162, 163, 164, 165, 166, 167, 168`** — eight seeds, frozen here. They are disjoint from
  every earlier set in this repository (81–90, 111–118, 131–138, 141–148, 151–155). No seed has been
  run for this study before this declaration.
- **1,200 decisions per actor per arm.** Fixed before collection.
- `layered_habitat`, the authored family preparation (pause → 2 steps → `pair_mochlings` → 22 steps →
  resume), **no caretaker command after that at any point**.
- Care profile **`cozy-v3`** in both arms: the audit showed `cozy-v2` leaves too little free time for a
  behavioural comparison (newborns gated 60–74 % of decisions). `cozy-v3` is opt-in and is used here as
  an experimental world profile, not as a new default.
- Frozen checkpoint `03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`, asserted at the
  start and the end of every run.
- **One run per seed per arm. No re-runs, no seed replacement, no length changes.**
- **Feasibility floor, declared now:** if across the eight seeds an arm contains fewer than **40**
  genuine `rejected_not_edible` EATs, the behavioural comparison is reported as
  *insufficient naturally occurring opportunities*, not padded with new seeds and not manufactured by
  forcing creatures to eat a peer. The mechanism (levels 1–2) is still reportable in that case.

## 6. Measurements recorded per decision

Per actor per decision: proposed verb and target, executed verb and target, status and status reason,
execution source, body gates (`exhaustion` / `fatigue_rest`), reward / nutrition / displacement, body
state, world position and motor, perceived entities with distance and reach, raw and post-mask verb
probabilities, target probabilities and the chosen target, exploration flag, retrieved engram ids with
verb/target/cue/reward/status, the engram written this decision (if any), and the checkpoint identity.
Simulator truth (edibility, nutrition) is recorded **only** in dedicated truth fields and is never fed
to the model.

Opportunity definitions, fixed now:

- **inedible-in-reach opportunity** — no body gate is active, and at least one perceived entity that is
  not edible (peer or other inedible object) is within `reach_distance + radius` of the creature;
- **food-in-reach opportunity** — no body gate is active, and at least one edible entity is within
  `reach_distance + radius`;
- **rejected-eat event** — an executed status of `rejected_not_edible` whose proposed verb was `eat`.

## 7. Analysis plan (all definitions fixed before data)

1. **Arm symmetry check.** For each seed, the rejected-EAT engram sets must match between arms in tick,
   verb, target and salience, and differ only in `outcome_delta.reward` (0.0 vs −0.50). Any other
   difference invalidates the pair and is reported as a defect, not analysed.
2. **Divergence point.** The first decision at which the two arms differ (verb, target or status) is
   recorded per seed. All later comparisons are conditioned on it: the pre-divergence window is
   identical by construction and is reported as a control.
3. **R1 — repeat rate.** `rejected-eat events per inedible-in-reach opportunity`, per arm, pooled over
   seeds and per seed.
4. **R2 — verb-level effect.** `eat proposals per inedible-in-reach opportunity`, and separately the
   median raw `eat` probability at those opportunities, per arm.
5. **R3 — target-specificity.** Among eat proposals at inedible-in-reach opportunities, the split by
   target kind: peer, other inedible, and food. A global aversion shows up as a fall in *all* three plus
   a fall at food-in-reach opportunities; discrimination shows up as a fall on the rejected kind with
   food eating preserved.
6. **R4 — food side.** Meals per food-in-reach opportunity, and the count of genuinely executed
   successful eats, per arm.
7. **R5 — persistence.** R1–R4 restricted to decisions at least 100 decisions after that actor's first
   rejected-eat event, i.e. after the immediate encounter.
8. **R6 — retrieval.** Share of decisions retrieving at least one `eat → rejected_not_edible` engram,
   and the retrieved reward value distribution per arm (must be 0.0 vs −0.50 respectively).
9. **Counterfactual (level 2).** Model inputs are captured at rows where arm B retrieved at least one
   −0.50 failure engram. Each capture is replayed read-only: (a) faithfully, which must reproduce the
   recorded probabilities (max abs error tolerance 1 × 10⁻⁴; otherwise the replay is declared invalid);
   (b) with only those engrams' `reward` set back to `0.0`; (c) with only those engrams' `reward` set to
   `-1.00` as a dose check, reported separately and never pooled. Verb probabilities and **target
   probabilities** are reported separately, together with the argmax verb and target under each arm of
   the replay.
   A read-only replay is not evidence of live behaviour change; it is evidence of causal sensitivity of
   the frozen model to that one number.

## 8. Interpretation rules (decided now)

| outcome pattern | verdict |
| --- | --- |
| arm-B engrams differ from arm-A by more than the reward field | **invalid run**, defect reported, no behavioural claim |
| no `rejected_not_edible` EATs in either arm, or fewer than the feasibility floor | **insufficient opportunities**; levels 1–2 only |
| replay `own` arm does not reproduce recorded probabilities | **replay invalid**; no level-2 claim |
| replay reward→0 changes verb probabilities but not target probabilities | **verb-level sensitivity only**; no target-specific claim |
| live R1 falls, R2 falls, R3 falls **on all kinds**, R4 falls | **global EAT suppression** — explicitly *not* discrimination |
| live R1 falls, R3 falls **only on the rejected kind**, R4 unchanged or higher | **level 4 candidate**: target-specific avoidance |
| live rates unchanged while replay shows sensitivity | **level 2 without level 3** — the frozen policy's greedy verb choice absorbs the change |
| everything unchanged | **null result**: the existing architecture does not use a negative memory outcome to change behaviour at this operating point |

No result may be described as *skill*, *understanding*, *learning what is edible*, or *teaching* unless
the level-4 pattern above holds **and** the effect persists at least 100 decisions. Null and
global-suppression results are reportable outcomes of the study, not failures of it.

## 9. Isolation from gameplay (binding)

- The arm-B rule is a **research-only option**, default `None`/off. With it unset, every code path is
  numerically identical to the merged `main` — asserted by a regression test.
- It cannot be enabled from the CLI, from a care profile, or by any default. It is passed explicitly by
  the experiment harness only.
- Untouched: the controller, the checkpoint, the action-selection masks, the world, physiology, the
  reward of every other action, memory persistence formats, language, caretaker dialogue and
  parent-child interactions.
- Every run records the option's value in the session configuration log, so a trace cannot be mistaken
  for a default run.

## 10. Deliverables

1. `docs/FAILED-ACTION-MEMORY-20261029.md` — mechanism report: where the rejected action's information
   survives and where it dies (levels 1, with a verified example trace).
2. This protocol, committed before collection.
3. `docs/NEGATIVE-OUTCOME-EXPERIMENT-20261029.md` — results, counterfactual, live comparison, limits.
4. Artifacts under `artifacts/negative-outcome-20261029/` (packed traces, captures, analysis JSON,
   harnesses).
5. The experimental code in its **own unmerged reviewable PR**, separate from the docs/artifacts PR.

---

## Amendment A1 (2026-10-29, before any study seed was run)

Written after the protocol above but **before** seeds 161–168 were run. Seeds 161–168 had not been
executed when this was written; nothing below was chosen from study outcomes.

**1. Instrumentation pilot on a non-study seed.** The harness was exercised on **seed 160** — a seed that
belongs to no declared study set and is excluded from every analysis here — to verify that the research
option reaches the runtime, that the engram really stores the treatment value, and to measure payload
size. Two pilot runs: arm A 300 decisions, arm B 200 decisions. They are instrumentation checks. They
are not re-run, not analysed, and not pooled, and no comparison between them appears anywhere. Seed 160
is now spent for this purpose and is not added to the sample.

**2. Capture sampling rule.** Capturing every qualifying row (one per decision that retrieved a rejected-
eat engram) produced ~7.5 MB of plain JSON per 200 decisions, which is too large to keep honestly in a
repository. Captures are therefore limited to **one row per actor per 20-decision block**, chosen by
`floor(tick / 20)` — a rule that depends only on the tick and the actor, never on the outcome, the verb,
the reward or anything else the study measures. A block with no qualifying row captures nothing; a block
with one or more captures its first. This is applied identically in both arms. Traces keep every row.

**3. Packaging.** Traces and captures are stored packed (`traces/*.json.gz`, `captures/*.json.gz`), and
per-decision rows carry only fields an analysis step reads (`in_reach` entity facts, retrieved engram
verb/target/reward/status) rather than the full perception dump. Nothing is dropped that the analysis
below consumes; the full runtime audit remains reproducible from the harness.

**4. Analysis is unchanged.** Every definition in §6–§8 stands exactly as written. Amendment A1 touches
only instrumentation cost and file layout.
