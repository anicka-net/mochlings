# Negative outcome for a rejected EAT — results (2026-10-29)

**Status:** preregistered study executed as declared. Protocol `docs/NEGATIVE-OUTCOME-PROTOCOL-20261029.md`
(written before any study seed ran), amendment A1 (instrumentation cost and packaging only).
Base commit `471f1b2`. Frozen checkpoint `03b754aa…`, opt-in `cozy-v3`, layered habitat, the authored
family preparation, **no caretaker command at any point**.

**Data:** `artifacts/negative-outcome-20261029/` — `traces/seed-{161…168}-{A,B}.json.gz` (every decision),
`captures/seed-*-B.json.gz` (sampled model inputs), `arms.json`, `pooled.json`, `counterfactual.json`,
`pilot/seed-160-A.json.gz` (declared instrumentation pilot, excluded from analysis). Harnesses:
`collect_arms.py`, `analyze_arms.py`, `pool_arms.py`, `counterfactual_negative.py`.

**The short version.**

- **Level 1 — representation: holds.** A genuine rejected EAT is recorded with verb, target, cue, status
  and outcome; it is retrieved constantly. (Mechanism report: `docs/FAILED-ACTION-MEMORY-20261029.md`.)
- **Level 2 — causal sensitivity: holds at both heads.** Replaying an arm-B input read-only and changing
  *only* the stored reward of the failure engrams from −0.50 to 0.0 moves the **verb** distribution (median
  |Δeat| 1.3 × 10⁻⁴, max 0.764, argmax flips in 4.6 % of rows) and, more strongly, the **target**
  distribution (median per-row max |Δ| 0.089, target argmax flips in **16.0 %** of rows). The replay
  reproduces the recorded probabilities to 5 × 10⁻⁵, which is the recording precision.
- **Level 3 — behavioural change: inconsistent.** Newborn repeat-rejections fall in 7 of 8 seeds
  (pooled 0.0924 → 0.0082 per inedible-in-reach opportunity), but founders are split 4 lower / 3 higher /
  1 flat, and one seed moves 6.5× in the *opposite* direction.
- **Level 4 — target-specific discrimination: not supported.** The newborn's `eat` proposals fall on
  **both** target kinds — peers 315 → 19 and food 431 → 47 — and its **meals fall with them**, 134 → 41.
  That is the preregistered *global suppression* pattern, not discrimination. The counterfactual agrees:
  the target-head perturbation is **largest on food slots** (median |Δ| 0.0170), tiny on the rejected
  entity's own slot (0.0006), and has **no consistent direction** (median signed Δ ≈ 0 for every kind).

So: a negative number in episodic memory is *read* by the frozen model — measurably, causally — but the
architecture does not turn "that attempt failed" into "that thing is not food". What it does instead, in
the newborn, is make `eat` rarer overall, including toward real food.

---

## 1. What was run

| | arm A (control) | arm B (treatment) |
| --- | --- | --- |
| world outcome reward of a rejected `eat` | 0.0 | 0.0 |
| **engram `outcome_delta.reward`** | **0.0** | **−0.50** |
| salience / write decision | unchanged | unchanged (identical by construction) |

Eight seeds (`161–168`, never used for this study before the declaration), 1,200 decisions per actor per
arm, 24 actor-runs per arm, three actors each (two founders, one newborn). One run per seed per arm; no
re-runs; no caretaker commands; checkpoint asserted at the start and end of every run.

## 2. The single-variable claim was verified, not assumed

Protocol §7.1 requires the two arms' rejected-EAT engrams to match except for the reward, up to the first
divergent decision. Measured per seed:

| seed | shared rejected-eat engrams (pre-divergence) | mismatched fields | arm A rewards | arm B rewards | arm-only engrams |
| --- | --- | --- | --- | --- | --- |
| 161 | 3 | **0** | {0.0} | {−0.5} | 0 / 0 |
| 162 | 3 | **0** | {0.0} | {−0.5} | 0 / 0 |
| 163 | 3 | **0** | {0.0} | {−0.5} | 0 / 0 |
| 164 | 2 | **0** | {0.0} | {−0.5} | 0 / 0 |
| 165 | 3 | **0** | {0.0} | {−0.5} | 0 / 0 |
| 166 | 3 | **0** | {0.0} | {−0.5} | 0 / 0 |
| 167 | 3 | **0** | {0.0} | {−0.5} | 0 / 0 |
| 168 | 2 | **0** | {0.0} | {−0.5} | 0 / 0 |

Successes keep 1.7–1.9 in both arms; other rejection kinds (`rejected_not_movable`,
`rejected_unknown_target`) keep 0.0 in both arms. In arm B, **every** `eat → rejected_not_edible` engram
stores −0.50; in arm A every one stores 0.0 (986 arm-A rejections, 341 arm-B rejections, both above the
pre-declared feasibility floor of 40).

## 3. Divergence starts at tick 26–35

The first decision that differs between arms, per seed: **26, 30, 31, 26, 30, 30, 31, 28**. That is
immediately after the first rejected-EAT engram exists and is retrieved. From there the two arms are
different trajectories; this is why §5 and §6 must be read per seed and not as a single pooled effect.

## 4. Level 1 (repeated here for completeness)

Every rejection is written, with the *proposed* verb preserved despite the clamp to WAIT, the target
preserved, the target's own shape and colour as cue, status `rejected_not_edible`, and reward 0.0 in arm
A. Salience 0.271–0.429, driven by the fixed `rejection_penalty` of 0.9 in the salience formula. These
engrams are retrieved thousands of times per run. Details and the verified example trace are in the
mechanism report.

## 5. Level 2 — counterfactual replay (read-only)

1,229 captured arm-B rows (protocol amendment A1: one row per actor per 20-decision block, tick-based and
outcome-blind). Each row was replayed with the recorded memory set unchanged (`own`), with the failure
engrams' reward set to 0.0 (`reward0`, the control value), and to −1.0 (`reward1`, a dose check reported
separately and never pooled).

**Replay fidelity:** `own` reproduces the recorded verb probabilities to **max 5.0 × 10⁻⁵** and the
recorded target probabilities to **max 5.0 × 10⁻⁵** — exactly the recorder's rounding. The replay is
faithful, so the counterfactuals start from the real model state.

| metric | `reward0` (−0.50 → 0.0) | `reward1` (−0.50 → −1.0) |
| --- | --- | --- |
| verb: median \|Δeat\| | 0.000131 | 0.000012 |
| verb: max \|Δeat\| | **0.764** | — |
| verb argmax flips | 4.6 % of rows | 1.6 % |
| target (masked, what the selector uses): median per-row max \|Δ\| | **0.0890** | 0.0701 |
| target argmax flips | **16.0 %** | 13.9 % |
| raw target: median per-row max \|Δ\| | 0.0930 | 0.0746 |
| raw target argmax flips | 17.3 % | 14.8 % |

Per-slot perturbation, by what the slot holds (masked distribution, median |Δ|):

| slot kind | median \|Δ\| | median signed Δ |
| --- | --- | --- |
| **food** | **0.0170** | +0.0003 |
| peer | 0.0051 | 0.0000 |
| other inedible | 0.0026 | −0.0002 |
| **the rejected entity itself** | **0.0006** | +0.0001 |
| padding | 0.0 | 0.0 |

Two things follow, and they are the important part of this section:

1. the reward number is genuinely load-bearing at the **target** head as well as the verb head, contrary
   to what the earlier `status_flip` result might suggest (that result was about the status *string*);
2. the perturbation is **not directional and not aimed at the rejected entity**. The largest change lands
   on *food* slots, the rejected entity's own slot barely moves, and every kind's signed median is ~0. The
   model responds to the number as a general perturbation of the target distribution, not as "avoid this".

The dose arm is weaker than the control-direction arm (verb flips 1.6 % vs 4.6 %). It is reported as a
check, not as a monotonicity claim: it moves the reward *further* from the control value, and a smaller
effect at the same fidelity means the mapping is not monotone in the obvious way. Nothing here depends on
that arm.

## 6. Level 3 — live comparison

Rates use the pre-declared opportunity denominators: a decision counts as an *inedible-in-reach
opportunity* when no body gate is active and at least one non-edible entity is within reach; *food-in-reach
opportunity* equivalently for edible entities.

**Pooled over 8 seeds × 3 actors (24 actor-runs per arm):**

| | arm A | arm B |
| --- | --- | --- |
| rejected-EAT repeats per inedible opportunity | 0.0644 (986 / 15,312) | **0.0310** (341 / 10,992) |
| eat proposals per inedible opportunity | 0.0942 | 0.0711 |
| eat proposals at food opportunities | 0.1490 | 0.1255 |
| meals per food opportunity | 0.0635 | **0.0887** |
| peer share of eat proposals | 0.567 | 0.407 |

**Split by role:**

| role | repeats/opp A → B | eat@inedible A → B | meals/food-opp A → B | peer-eat proposals A → B | food-eat proposals A → B |
| --- | --- | --- | --- | --- | --- |
| **founder** | 0.0537 → 0.0384 | 0.0862 → 0.0897 | 0.0674 → **0.1106** | 503 → 299 | 850 → 811 |
| **newborn** | **0.0924 → 0.0082** | 0.115 → 0.0137 | 0.0539 → **0.0237** | 315 → 19 | 431 → 47 |

**Per seed, newborn repeat rate (repeats per inedible opportunity):**

| seed | arm A | arm B |
| --- | --- | --- |
| 161 | 0.0229 | 0.0024 |
| 162 | 0.0125 | 0.0057 |
| 163 | 0.0336 | 0.0048 |
| 164 | 0.0138 | **0.0191** (higher) |
| 165 | 0.0525 | 0.0130 |
| 166 | 0.0658 | 0.0040 |
| 167 | 0.0377 | 0.0075 |
| 168 | 0.2938 | 0.0125 |

**Per seed, newborn meals:** A 22, 0, 0, 28, 11, 10, 50, 13 → B **0, 0, 0, 24, 0, 0, 0, 17**.

**Pooled founders:** repeats lower in 4 of 8 seeds, higher in 3, flat in 1 — seed 165 moves from 0.0248 to
0.1616 (6.5× *up*), and excluding seed 168 founder peer-eat proposals rise (197 → 268). Their food side is
higher in 7 of 8 seeds, but per-seed medians for the whole set are nearly unchanged
(repeats 0.0258 → 0.0146, eat@inedible 0.0645 → 0.0569, meals/food-opp 0.0693 → 0.0801).

**So level 3 is not a stable effect.** It is a real, large reduction for the newborn in 7 of 8 seeds, and
it is not present for founders, where the sign depends on the seed and once reverses.

## 7. Level 4 — target-specific discrimination: **not supported**

The mission's own criterion: "A creature that stops trying to eat everything has not learned to
distinguish food from its sibling." Applying it to the measured newborn numbers:

- inappropriate `eat` proposals on **peers** fall 16× (315 → 19);
- genuine `eat` proposals on **food** fall 9× (431 → 47) — proportionally the same collapse;
- **meals fall 3.3×** (134 → 41; five of eight seeds go to zero meals in arm B).

That is the preregistered global-suppression pattern, verbatim from the protocol's decision table. The
counterfactual explains the mechanism: the target distribution moves away from *food* slots more than from
the rejected entity's slot, and with no consistent sign. Nothing in the measurement distinguishes "this
target is inedible" from "eat is discouraged".

The founder numbers look superficially better (peers down, meals up), but they are not consistent across
seeds and are not a level-4 result either: the same measurement that shows fewer peer attempts shows more
of them in seed 165 and in the pooled founders once seed 168 is removed.

## 8. Analysis defects found and fixed during this study (kept in the record)

Both were caught by internal contradictions, not by luck, and both would have produced a wrong claim:

1. **Engram ids are per bank.** The first mechanism trace joined retrieved memories to written engrams on
   the id alone, which silently merged different actors' banks (`eng_00000000` restarts per creature) and
   produced an impossible "retrieved two ticks before it was written". Fixed to key on `(actor, id)`; the
   published example trace is the corrected one.
2. **The captured slot map is batched.** `model_inputs.encoded_sensory_batch.slot_to_entity_id` is
   `[[…]]` (one list per row). Passing it whole into the replay produced a one-element slot map, which
   masked every target slot and made the target-head delta *exactly* 0.0 in every row — a value too clean
   to be true. Fixed by taking row 0; the target head then shows the 16 % argmax-flip sensitivity reported
   in §5. A related epsilon clamp (`clamp(min=1e-12)`) that flattened tiny probabilities was removed in the
   same pass.

Neither defect changes the direction of the conclusions; the second changes the target-head numbers from
"no effect" to "large, undirected effect", which is stronger for level 2 and no better for level 4.

## 9. Verdict against the preregistered decision table

| preregistered pattern | applies here? |
| --- | --- |
| arm-B engrams differ by more than the reward field | **no** — verified identical (§2) |
| insufficient opportunities | no — 986 / 341 rejections, floor was 40 |
| replay `own` does not reproduce recorded probabilities | no — 5 × 10⁻⁵ |
| replay changes verb probabilities but not target probabilities | **no** — it changes both (§5) |
| live repeats fall, eat falls on all kinds, meals fall | **yes, for the newborn** — §7 |
| live repeats fall only on the rejected kind with meals preserved | **no** |
| live rates unchanged while replay shows sensitivity | no — there is a live effect, but it is not target-specific |
| everything unchanged | no |

**Level 1: holds. Level 2: holds. Level 3: inconsistent (newborn yes/7 of 8 seeds, founders no).
Level 4: fails — global suppression.** Nothing here is called skill, understanding or learning what is
edible.

## 10. Limits, stated plainly

- **Seeds are not replicates.** Eight seeds are eight runs of the same frozen weights in different worlds.
  The sign test in §6 is descriptive, not inferential, and the study was not powered for one.
- **The denominators move.** Divergence at tick ~30 means the two arms see different numbers of
  opportunities (e.g. 15,312 vs 10,992 inedible opportunities pooled). Rates per opportunity are the
  pre-declared normalisation and the best available, but they cannot make the arms "the same situations".
- **Chaotic amplification.** A single reward number changes the memory vector, which changes a probability,
  which changes the argmax at some decision, after which the trajectories share nothing but the seed. The
  per-seed spread (0.0024 to 0.29 in arm A) is this amplification, not a treatment effect gradient.
- **One checkpoint, one world profile, one reward value.** `cozy-v3` was used as declared; the default
  `cozy-v2` world would have far fewer free decisions. −0.50 is one pre-declared value, and the dose arm
  suggests the mapping is not monotone, so "more negative" is not automatically "more learning".
- **Read-only replay is not live behaviour.** §5 is causal sensitivity of the frozen model to one number;
  §6 is behaviour. They are kept apart deliberately.
- **No claim about experience.** "Negative outcome" is an arithmetic field, not an assertion about how the
  creature feels; nothing in this study bears on that.
- **The intervention is research-only and off by default.** It is not reachable from the CLI, from a care
  profile, or from any gameplay path; with the option unset every code path is numerically identical to
  `main` (regression tests in `tests/terrarium/test_rejection_engram_reward.py`).

## 11. What this implies, without proposing a change

Three facts now line up and should shape the next discussion (see
`docs/ENVIRONMENT-AFFORDANCES-DISCUSSION-20261029.md`):

1. the frozen model **does** read outcome numbers from memory, at both heads;
2. it does **not** read the status string at all, and the only consumer of that string is a contact gate
   that governs locomotion, not ingestion;
3. the memory content is **cue-based** (shape and colour) rather than identity-based, so a negative outcome
   attached to a peer's cue cannot straightforwardly become "this berry is food".

The honest next question is therefore not "how negative should the reward be", but whether target-specific
learning is reachable at all with cue-only memory content and a target head that responds to outcome
numbers without direction. That is a design question for Anna, not something I should decide by patching a
constant.
