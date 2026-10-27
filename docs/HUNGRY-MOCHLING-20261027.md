# The Hungry Mochling — why autonomous feeding fails (2026-10-27)

**Status:** bounded, unattended research. Frozen `mvp-0.11` controller, `cozy-v2` care
pacing, family scenario, no caretaker assistance, no training, no gameplay change.
**Protocol (frozen before the run):** [`HUNGRY-MOCHLING-PROTOCOL-20261027.md`](HUNGRY-MOCHLING-PROTOCOL-20261027.md)
**Artefacts:** `artifacts/hungry-mochling-20261027/`
**Branch:** `research/hungry-mochling`. PR #21 stays open and unmerged.

## 0. Answer, in one paragraph

The failure is not perception, not arrival, and not goal persistence. **It is the eat
decision, and that decision is conditioned on retrieved episodic memory.** An organism
whose retrieved memories do not report successful eating assigns a probability of about
**1e-5** to `eat` (newborn rows: median 0.000016, maximum 0.00007) — standing on a berry
(d = 0.02 m) at hunger 0.95, with energy 0.036 (`artifacts/.../examples.json`, seed 81
`mochi-3` tick 129), the recorded `eat` probability is 0.0. It
walks, inspects, retreats, and finally stops. The founders of the prepared family do not
have that problem because the authored scenario **places a berry next to each of them
during the preparation phase**, so they enter play already holding two successful-eat
engrams (reward 1.9 / 1.8, ticks 23–24 of preparation). The newborn is born with an empty bank. Its **first recorded decision** (now collected
from the tick it actually first acts, 23) is `push` on the **nest** with an empty memory
bank, in all ten seeds. The first `eat` proposal comes later, when the contact rule has
masked `approach` because it is standing on the nest; the pointer head then picks a
non-food slot (a **sibling** or the nest) and the attempt is rejected as
`rejected_not_edible`. Nine of the ten newborns make such a proposal; all nine fail. No
successful meal happens early enough to change the loop: two newborns eat exactly once late
in the run (ticks 365 and 412), and neither recovers inside the window. Across ten seeds: **every
actor that ate had positive eat memories; none of the eight actors that never ate had
any.**

Measured: at genuine eat opportunities (food within the selector's reach, `eat`
mask-valid, no body gate), founders convert **17.0 %** of opportunities into meals,
newborns **0.47 %**.

## 1. Method in brief

Ten fresh seeds **81–90** (disjoint from 42/43, 50–60 and 74–77), 500 decisions each, the
prepared two-founder family plus the child it produces, `cozy-v2`, no caretaker commands
after preparation. 15,000 decision rows. Simulator truth (edibility, radii, nutrition,
positions) is used only in analysis; the neural input is untouched. Determinism was
checked by re-running seed 81 after the regeneration: the 500-decision streams, the
preparation streams and the birth tick are **byte-identical**. Checkpoint identity is
asserted on every audited decision.

## 2. The feeding funnel, measured

Stages are conditional on the previous stage; "eat opportunity" is the decisive
denominator: **food within 1.0 m, `eat` mask-valid, no body gate active**.

| stage | founders (20 actors) | newborns (10 actors) |
| --- | --- | --- |
| decisions after warm-up (X1, each actor's own birth tick) | 9,980 | 4,990 |
| food in the world and perceived (distance ≤ 12) | 99.84 % | 99.84 % |
| an edible entity selected as the target (of the *non-gated* decisions, 7,320 / 1,300) | 56.5 % | **61.3 %** |
| …with a reach-requiring or inspecting verb (`look`/`approach`/`eat`/`push`) | 56.4 % | 46.2 % |
| **eat opportunities** | **1,932** | **423** |
| **meals from those opportunities** | **329** | **2** |
| **conversion** | **17.0 %** | **0.47 %** |
| opportunities at genuine food contact (≤ 0.25 m) | **603** | **154** |
| opportunities with a positive eat engram retrieved | 1,664 (86.1 %) | 1 (0.24 %) |
| exhaustion ticks | 126 (1.3 %) | 3,124 (62.6 % of newborn decisions) |
| net energy balance per seed | positive in 10/10 (median +7.75) | −1.25 … −1.39 each |
| mask-gap decisions (1.0 < d ≤ 1.4, non-gated) | 916 | 117 |
| of those, the network preferred `eat` | 217 | 0 |

Read the table as a funnel, not as five separate claims. Perception is effectively
perfect. Selection is not the failure. Arrival is not the failure — the newborn has food
within eat range **423 times** and eats **twice** across ten seeds. The failure sits at
the last step: the eat decision.

## 3. What the eat decision depends on

### 3.1 Dose–response (observational, confounded by design)

At eat opportunities, `eat` probability rises monotonically with the number of positive
eat engrams in the retrieved memory set:

| positive eat engrams retrieved | opportunities | mean `eat` prob | median | share > 0.1 |
| --- | --- | --- | --- | --- |
| 0 | 690 | 0.0051 | 0.0000 | 1.2 % |
| 1 | 560 | 0.0432 | 0.0052 | 16.8 % |
| 2 | 578 | 0.1230 | 0.0338 | 35.3 % |
| 3 | 233 | 0.2947 | 0.1778 | 63.5 % |
| 4 | 294 | 0.5253 | 0.5159 | 89.5 % |

This is a dose–response, not an intervention: having eaten is what creates the engrams,
so the curve cannot by itself separate cause from consequence. §3.2 does.

### 3.2 Read-only memory-swap probe (causal within the forward pass)

A fresh brain instance is loaded from the same checkpoint and the *recorded* decision
inputs are replayed through it, so nothing about the run is changed. Then exactly one
input channel — the retrieved memory set — is replaced.

**Result over three captures (seeds 81, 82, 85), `artifacts/.../probe-crossover.json`:**

| rows | own memories | a founder's successful-eat set | no memories |
| --- | --- | --- | --- |
| **50 newborn decisions** at food contact or eating (seeds 81/82/85) | median **0.000016**, max replay error 5e-5, **0 of 50 above 0.001** | median **0.9984** | median **0.106** |
| **96 founder decisions** at food contact or eating (the harness's own criterion) | median **0.231** | median **0.268** | median **0.00038**, 27 of 96 below 0.01 |
| …restricted to the **45** founder rows whose own `eat` probability exceeds 0.3 | median **0.645** | median **0.185** | median **0.0001**, **42 of 45 below 0.01** |

The three tables differ only in which rows they summarise: the 96-row set is every founder
food-contact row, and the 45-row set is the same data restricted to rows where the founder's
own probability is high. The report previously printed the 45-row medians and then attached
a single row's no-memory value to them; the per-row table below is the honest form.

Two rows in full, each labelled by cohort and by what is being swapped:

| row | memory set | `eat` probability |
| --- | --- | --- |
| **newborn** (seed 81, `mochi-3`, tick 34, d = 0.02, 3 own engrams) | its own 3 engrams | **0.00007** |
| same newborn row | a founder's successful-eat set | **0.9982** |
| same newborn row | none | 0.2287 |
| **founder** (seed 81, `mochi-1`, tick 236, d = 0.736, 1 own engram) | its own memory | **0.5956** |
| same founder row | a newborn-style single-engram set (the donor) | 0.5721 |
| same founder row | none | **0.00061** |

Note what the founder row actually shows: **the donor substitution barely moves it**
(0.5956 → 0.5721), because this founder already holds a successful-eat engram and the donor
is also a successful-eat engram. The large effect on that row is the *none* arm, and the
large effect on the newborn row is the *donor* arm. The earlier version of this table put
0.6546 / 0.184 / 0.0006 in one row, which mixed the 45-row cohort medians with that row's
no-memory value — the row itself never produced 0.184.

Same observation, same body, same hunger. **The memory set alone takes `eat` from
0.00007 to 0.9982 in the newborn case and from 0.5956 to 0.00061 in the founder case.**
For the founders, strip the memories and eating stops, in 42 of 45 rows.

**Composition sweep** (newborn rows; replace *n* of its retrieved engrams with
successful-eat engrams, forward pass only):

| positive engrams in the set | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| seed 81, tick 34 (3 slots) | 0.00007 | 0.0208 | **0.9914** | 0.9999 | — |
| seed 81, tick 55 (4 slots) | 0.00004 | 0.00165 | 0.0175 | **0.484** | 0.997 |
| seed 82, tick 309 (4 slots) | 0.00001 | 0.00004 | 0.00032 | 0.00172 | **0.99995** |

A *single* positive engram among failed/non-eating memories is never enough: it moves `eat`
by at most two orders of magnitude below the level at which it wins the argmax. The flip
happens somewhere between the second and the fourth positive engram, and it is
row-dependent (seed 81 flips at 2, seed 82 only at 4). The head behaves as if it reads the
composition of the retrieved set rather than the presence of a single success.

**Replay fidelity — now exact, and it was not before.** An earlier version of this
report disclosed replay errors up to **0.44** on founder rows and called individual founder
numbers approximate. That error was a real defect, not noise: the audit stored retrieved
engrams in memory-bank **insertion order** while the brain consumed them in
**similarity-ranked order**, and the causal transformer is order-sensitive. Fixing the audit
to follow retrieval rank (plus a regression test that only passes if some row's two orders
actually differ) brings the replay to **maximum absolute error 0.00005 over all 146 crossover
rows and 0 rows above 1e-3 over the 33 ablation rows** — the previous 0.44 error is gone.
Every number in this section is from the corrected replay, and a separate replay check
(`probe-replay.json`) reproduces recorded probabilities exactly.

### 3.3 Why the newborn never gets there

1. **Founders are pre-fed by the authored scenario.** Preparation (`pair_mochlings`,
   22 steps) records real meals at ticks 23 and 24: `red_berry_3` (nutrition 0.40) and
   `red_berry_4` (0.45), worth reward 1.8 and 1.9 engrams. They enter the recorded play
   window already holding two positive eat engrams.
2. **The newborn starts empty.** At tick 23 its bank holds **0** engrams; the failed
   `push` decisions of ticks 23–24 (`rejected_not_movable`) fill it to 2 by tick 25, still
   with **0** positive eat engrams.
3. **Its first decision is a `push` on the nest, and its first eat attempt is on a
   sibling.** Collection now starts at the child's *actual* first decision (tick 23), and
   that decision is `push` on the nest with an empty memory bank in **all ten seeds** — the
   earlier version of this report began collecting two ticks later and therefore reported
   the first *recorded* eat proposal as the first decision. The first `eat` proposal comes
   at tick 25 (or not at all: seed 83 never proposes `eat` in its 500 decisions). The
   newborn is standing on the **nest** (contact 0.0 m) and any entity at contact distance
   masks `approach`, so the residual argmax falls to `eat` on the pointer's nearest slot —
   `mochi-1`, a peer 0.99 m away. Status: `rejected_not_edible`, reward 0 (seed 81, tick
   25: approach 0.9907 but masked; `eat` 0.0073; food 6.51 m away). **Nine of the ten
   newborns make a first `eat` proposal; all nine target a non-food entity and all nine
   fail**, while all twenty founders' first `eat` proposals target food and succeed.
4. **Nothing repairs it.** Without a successful meal the memory set contains no success,
   and without a success the eat head stays at ~1e-4. The loop only opens by luck: two of
   the ten newborns got exactly one meal late in the run (ticks 365 and 412) and their
   median `eat` probability on decisions where a successful-eat engram was
   retrieved rose to **0.892** (seed 86, 20 such decisions) and **0.965** (seed 88,
   **1** such decision) — but neither ate again inside the 500-decision window, so
   recovery is not established: one seed gives a median over a single decision.

## 4. What does *not* explain the failure

- **Perception.** Food was perceived in 99.84 % of decisions for both groups; the
  observation carried continuous distances and observable shape/colour only.
- **Selection.** Newborns selected food as a target in **61.3 %** of non-gated decisions —
  *more often* than founders (56.5 %).
- **Arrival.** 423 eat opportunities, **154** of them at genuine food contact (food within
  0.25 m, derived from the food distance — an earlier version asked whether the *nearest*
  entity was food, so a nearer sibling hid a berry at 0.20 m). The animal is standing on
  the food.
- **Physiology.** Hunger reached 0.96–1.0; the body's signal is present and unused. The
  energy economy is positive when meals happen (founders: 329 meals, all ten seeds net
  positive) — a meal pays for the walking when it happens.
- **The mask/validator reach gap (0.42 m).** Real but secondary: 916 founder decisions in
  the band, of which 217 had `eat` as the network's preferred verb, so the mask cost some
  meals. For newborns it is **irrelevant** — there were 117 such decisions and **zero**
  where the network preferred eat. Removing the gap would not have fed a single newborn.

A **secondary, measured** pathology: whenever *any* entity is within 0.25 m, the contact
rule masks `approach`, so a creature standing next to a peer or the nest cannot walk
toward food 5 m away. It retreats instead, and the selector alternates
approach/retreat/target every decision: median foraging-episode length **1**, path
efficiency **0.0006–0.15** per actor (median 0.049; net displacement ÷ distance walked). Of 2,299
pre-registered approach trips, **1,623** ended before contact and **62** after contact;
the registered §2 outcomes are 1,685 `target_switch`, 441 `body_gate`, 92 `meal`, 63
`entity_gone` and 18 `run_end`. (The closing boundary of a trip — the next decision's
observation, which is where the last `approach` step shows up — is now included in
progress and `reached_contact`; that moved 62 trips from "before" to "after" contact.) This
makes foraging *inefficient* — meals mostly happen at food that regrows next to the animal
— but it is not what stops a newborn eating food it is already touching.

## 5. What remains uncertain

- **Mechanism inside the network.** The probe shows the memory block dominates the eat
  head, both directions. It cannot say whether that dependence is a learned association
  (the checkpoint was trained on sequences where eating followed remembered eating) or an
  artefact of how the memory prefix is attended to. Two competing explanations, and the
  cheap test that separates them is named in §6.
- **Single scenario, single checkpoint, one care profile.** Three actors per seed;
  actors inside a seed share a world and compete for the same berries, so the ten seeds,
  not the thirty actors, are the unit. Founder-vs-newborn differences are partly *role*
  differences (the founders were pre-fed), which the scenario deliberately creates.
- **The retrieval channel is cue-based and often empty.** Engrams are tagged with the
  target's shape and colour, and retrieval returned nothing on many decisions — including
  one founder meal (tick 139) at which `eat` still fired at 0.16. So "no memories" is
  *also* a low-eat state, and the sign of the memory effect depends on the set's valence,
  not merely on whether anything was retrieved.
- **Recovery is not demonstrated.** Two newborns each ate once; their eat probability
  rose with the resulting memory, but neither ate again inside the window. A single
  success may or may not be sufficient to bootstrap — see §6.
- **Why the founders' meals cluster where they do** (median **17** meals per founder actor, range 2–31, all
  seeds net positive) is partly the authored nest-side berries and 4-second regrowth at origin; the
  natural-regrowth food supply was not varied, so the study cannot separate "founders are
  good at foraging" from "founders were given food".

## 6. One evidence-based next intervention (not implemented here)

The probe already answers half the question: give a newborn a founder-style memory set
and `eat` becomes the greedy choice at contact with food (donor-arm median **0.9984** over the
50 newborn rows; the composition sweeps put three or four positive engrams above 0.99). What is still
unknown is whether that *changes the trajectory* — one greedy eat at a berry produces a
real engram, and the question is whether **two to three such engrams can accumulate before
energy runs out**, or whether the newborn needs to be handed them.

So the single next step is one bounded experiment, in this order:

1. **Counterfactual policy measurement (read-only, cheap).** Replay each newborn's recorded
   decisions under a memory-substitution rule that mimics "had eaten successfully twice
   already" and measure the change in the **policy output**: how often `eat` becomes the
   greedy choice at eat opportunities. That is all a forward pass on fixed recorded inputs
   can measure — the recorded gates, rewards and body states belong to the original run, so
   meals and exhaustion ticks are not available from it. The replay machinery already
   exists; minutes of CPU.
2. **Only if (1) shows the policy would eat:** a *forked simulation* rollout with the same
   substitution, in which the substituted memory actually changes actions and therefore
   food consumption, body state and later observations. That is a real experiment against the
   live runtime, not a replay, and it needs a scenario-level decision — it changes what the
   organism starts with.
3. **Independent check:** extend seeds 86 and 88 — the two where a newborn got exactly one
   meal by luck, at ticks 365 and 412 — to 1,500 decisions and count how often one success
   grows into sustained eating. Purely observational.

**Not** proposed, and explicitly out of scope: scripted eating, an automatic feeder, an
edibility label in the observation, movement hysteresis, a retrained checkpoint, or any
change to the frozen controller. Each would change the thing under study. If Anna wants a
*product* change instead of a diagnosis, the cheapest honest lever is upstream of the
controller — the authored scenario already pre-feeds each founder; it could give the
newborn the same authored starting memory. That is a scenario change, not a controller
change, and it needs her decision, not mine.

## 6a. Revision r2 — what the second review changed

An independent review of this branch found eight defects in the harness and in this
document. All eight are fixed; the study was **re-collected** from the same frozen
checkpoint and the same ten seeds, and every number below was recomputed from the new
traces. Protocol §A2 records the five collection/analysis corrections.

| # | defect | fix | what moved |
| --- | --- | --- | --- |
| 1 | "birth" was the *end* of preparation, so the child's first two decisions were never recorded, and "first decision" claims rested on the first *collected* decision | the child's real first decision tick is recorded and preparation audits are retained | the newborn's first decision is `push` on the nest at tick 23 with an **empty** bank (was reported as `eat` on a sibling at tick 25); first-`eat`-proposal claims become 9 of 10 newborns, all non-food, all failed |
| 2 | food contact was `nearest_entity is food`, so a closer sibling hid a berry | contact is derived from the food distance (`d_food ≤ 0.25`) | opportunities at genuine food contact **508 → 603** (founders), **140 → 154** (newborns) |
| 3 | trip progress ignored the closing boundary, i.e. the step made by the trip's last `approach` | the closing decision's distance to the target is included; a boundary where the target is absent contributes nothing | **62** of 2,299 trips move from "abandoned before contact" to "after contact"; path efficiency range 0.0006–0.15 (median 0.049) |
| 4 | §2's registered `end_reason` was replaced by a new abandonment taxonomy | the registered label is restored and decided on the closing boundary; the abandonment buckets are kept as `end_reason_exploratory` | trip outcome counts are unchanged in number but now carry the registered labels: 1,685 `target_switch`, 441 `body_gate`, 92 `meal`, 63 `entity_gone`, 18 `run_end` |
| 5 | X1 dropped the first three *collected* rows instead of the first three decisions after each actor's birth | X1 is applied to each actor's own stream from its birth tick | analysed decisions **9,940 → 9,980** (founders), **4,970 → 4,990** (newborns); selected-food shares 56.6/62.0 → **56.5/61.3 %**; exhaustion share 62.9 → **62.6 %** |
| 6 | a fresh `--capture` was overwritten by the checked-in `.json.gz`, so re-captures were silently ignored | a plain `.json` capture now wins over the gzipped original | probe inputs are the regenerated traces |
| 7 | `archive_mochling`/`restore_mochling` advanced the session's timeline epoch without synchronising the runtime's, so audits carried a stale epoch | the runtime epoch is synchronised, like reset and load | no study number changes; a `(epoch, tick)` telemetry key now agrees with itself |
| 8 | the per-row probe example mixed cohort medians with a single row's value | cohort medians and per-row values are separated, and the row is labelled | seed 81 tick 236 is own **0.5956** / donor **0.5721** / none **0.00061** (the doc previously printed 0.6546 / 0.184 / 0.0006 in that row) |

What did **not** move: eat opportunities (1,932 / 423), meals (329 / 2), conversion
(17.0 % / 0.47 %), perception (99.84 %), exhaustion ticks (126 / 3,124), the mask-gap
counts (916 / 117, preferred `eat` 217 / 0), the dose–response table, the composition
sweeps, the perfect separation between eaters and positive memory (22 of 22 eaters had a
positive eat engram; 0 of 8 non-eaters had any), and the qualitative conclusion.

## 7. Deliverables and where the numbers live

- protocol: `docs/HUNGRY-MOCHLING-PROTOCOL-20261027.md` (with amendment **A1**);
- harness: `artifacts/hungry-mochling-20261027/harness/{collect,funnel,analyze,snapshot_probe}.py`;
- raw traces: `artifacts/hungry-mochling-20261027/traces/seed-{81..90}.json.gz`;
- results: `results.json` (aggregate, per-seed, memory mechanism, dose–response),
  `funnel-per-acting.json`, `examples.json`;
- probes: `probe/captured-seed-{81,82,85}.json.gz`, `probe-replay.json`,
  `probe-crossover.json` (§3.2 — crossover, composition sweep and per-row replay error,
  recomputed from the capture with `--crossover`), `probe-ablation.json` (single-channel
  ablations and input sweeps);
- human playtest guide: `docs/HUMAN-PLAYTEST-20261027.md`.

Every number in this report is reproducible from those files with
`python analyze.py`; nothing in it comes from a run that is not on disk.
