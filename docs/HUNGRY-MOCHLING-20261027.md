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
**0.00006** to `eat` — while touching a berry, at hunger 0.97, with energy at 0.0035. It
walks, inspects, retreats, and finally stops. The founders of the prepared family do not
have that problem because the authored scenario **places a berry next to each of them
during the preparation phase**, so they enter play already holding two successful-eat
engrams (reward 1.9 / 1.8). The newborn is born with an empty bank, its first decision is
an `eat` proposal on a **sibling** (because the contact rule masks `approach` while the
network's preference is approach at 0.99), that attempt is rejected as
`rejected_not_edible`, and no successful meal ever happens. Across ten seeds: **every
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
checked by re-running seed 81: the per-actor summary is identical. Checkpoint identity is
asserted on every audited decision.

## 2. The feeding funnel, measured

Stages are conditional on the previous stage; "eat opportunity" is the decisive
denominator: **food within 1.0 m, `eat` mask-valid, no body gate active**.

| stage | founders (20 actors) | newborns (10 actors) |
| --- | --- | --- |
| decisions after warm-up | 9,940 | 4,970 |
| food in the world and perceived (distance ≤ 12) | 99.84 % | 99.84 % |
| an edible entity selected as the target (of the *non-gated* decisions, 7,280 / 1,280) | 56.6 % | **62.0 %** |
| …with a reach-requiring or inspecting verb (`look`/`approach`/`eat`/`push`) | 56.4 % | 46.7 % |
| **eat opportunities** | **1,932** | **423** |
| **meals from those opportunities** | **329** | **2** |
| **conversion** | **17.0 %** | **0.47 %** |
| opportunities at contact with food (≤ 0.25 m) | 508 | 140 |
| opportunities with a positive eat engram retrieved | 1,664 (86.1 %) | 1 (0.24 %) |
| exhaustion ticks | 126 (1.3 %) | 3,124 (62.9 % of newborn decisions) |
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
| **44 newborn decisions** at contact with food or eating (seeds 81/82/85) | median **0.000033**, **0 of 44 above 0.001** | median **0.9997** | median 0.155 |
| **40 founder decisions** where the founder's own `eat` prob > 0.3 | median **0.686** | median 0.299 | median **0.000052**, **39 of 40 below 0.01** |

Two rows in full:

| observation | memory set | `eat` probability |
| --- | --- | --- |
| newborn at a berry (d = 0.02, seed 81, tick 34) | its own 3 engrams | **0.000061** |
| newborn at a berry (d = 0.02) | a founder's successful-eat engrams | **0.9997** |
| newborn at a berry (d = 0.02) | none | 0.2287 |
| founder eating (d = 0.736, seed 81, tick 236) | its own memories | **0.5956** |
| founder eating (d = 0.736) | a newborn-style set | 0.7953 |
| founder eating (d = 0.736) | none | **0.00061** |

Same observation, same body, same hunger. **The memory set alone takes `eat` from
0.00006 to 0.9997 in one case and from 0.60 to 0.0006 in the other.** For the founders the
direction is unambiguous: strip the memories and eating stops, in 39 of 40 rows.

**Composition sweep** (newborn rows; replace *n* of its retrieved engrams with
successful-eat engrams, forward pass only):

| positive engrams in the set | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| tick 34 (3 slots) | 0.00006 | 0.0033 | 0.0615 | **0.99999** | — |
| tick 55 (4 slots) | 0.00005 | 0.0022 | 0.0456 | **0.743** | 0.999 |
| tick 309 (seed 82) | 0.00001 | 0.0032 | 0.128 | **0.916** | 0.99999 |

A *single* positive engram among failed/non-eating memories is not enough (§4): the head
behaves as if it reads the composition of the retrieved set, and needs two to three
successes out of four before `eat` becomes the greedy choice.

**Replay fidelity — disclosed, not smoothed over.** A separate replay check on 46 further
rows (`probe-replay.json`) reproduced the recorded probabilities with **0** mismatches. On
the crossover rows the largest absolute replay error is **0.0009** for the newborn rows
quoted above, but reaches **0.127** on one founder row and **0.44** on some founder meal
rows in `probe-ablation.json`, where the reconstructed memory tensors were approximate.
The founder-side numbers in this section should therefore be read as approximate
(39-of-40 and the medians are robust to that error; individual rows are not). The
newborn-side numbers are exact to 1e-3.

### 3.3 Why the newborn never gets there

1. **Founders are pre-fed by the authored scenario.** Preparation (`pair_mochlings`,
   22 steps) records real meals at ticks 23 and 24: `red_berry_3` (nutrition 0.40) and
   `red_berry_4` (0.45), worth reward 1.8 and 1.9 engrams. They enter the recorded play
   window already holding two positive eat engrams.
2. **The newborn starts empty.** Its bank holds one failed `push` on the nest.
3. **Its first decision is an eat attempt on a sibling.** At tick 25 the newborn is
   within 0.25 m of a peer; the contact rule masks `approach`; the network's preference is
   approach at 0.9907 but it is unavailable; the residual argmax is `eat` at 0.0073, and
   the pointer head picks the nearest slot — `mochi-1`. Status: `rejected_not_edible`,
   reward 0. Every one of the ten newborns does this; 28 of 30 first eat proposals across
   all actors target a **non-food** entity, and 29 of 30 fail.
4. **Nothing repairs it.** Without a successful meal the memory set contains no success,
   and without a success the eat head stays at ~1e-4. The loop only opens by luck: two of
   the ten newborns got exactly one meal late in the run (ticks 365 and 412) and their
   median `eat` probability on decisions where a successful-eat engram was
   retrieved rose to 0.892 and 0.965 (over very few decisions) — but the run ended
   before the recovery could be measured.

## 4. What does *not* explain the failure

- **Perception.** Food was perceived in 99.84 % of decisions for both groups; the
  observation carried continuous distances and observable shape/colour only.
- **Selection.** Newborns selected food as a target in **62.0 %** of non-gated decisions —
  *more often* than founders (56.6 %).
- **Arrival.** 423 eat opportunities, 140 of them at contact distance. The animal is
  standing on the food.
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
efficiency median **0.004–0.09** (net displacement ÷ distance walked), 1,685 of 2,299
pre-registered approach trips abandoned before contact. This makes foraging *inefficient*
— meals mostly happen at food that regrows next to the animal — but it is not what stops
a newborn eating food it is already touching.

## 5. What remains uncertain

- **Replay fidelity in places.** The probe rebuilds recorded tensors from the audit; 14 of
  33 ablated founder rows reproduce the recorded probabilities only to 0.003–0.44. The
  direction and size of the memory effect survive that, but individual founder rows in
  §3.2 are approximate.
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
- **Why the founders' meals cluster where they do** (median 16 per founder, all seeds net
  positive) is partly the authored nest-side berries and 4-second regrowth at origin; the
  natural-regrowth food supply was not varied, so the study cannot separate "founders are
  good at foraging" from "founders were given food".

## 6. One evidence-based next intervention (not implemented here)

The probe already answers half the question: give a newborn a founder-style memory set
and `eat` becomes the greedy choice at contact with food (median 0.9997). What is still
unknown is whether that *changes the trajectory* — one greedy eat at a berry produces a
real engram, and the question is whether **two to three such engrams can accumulate before
energy runs out**, or whether the newborn needs to be handed them.

So the single next step is one bounded experiment, in this order:

1. **Counterfactual rollout (read-only, cheap).** Replay each newborn's recorded 500
   decisions under a memory-substitution rule that mimics "had eaten successfully twice
   already", and measure the change in meals per seed and in exhaustion ticks. The replay
   machinery already exists; this is a forward-pass experiment on recorded inputs, no new
   simulation needed, minutes of CPU.
2. **Only if (1) shows recovery:** extend seeds 86 and 88 — the two where a newborn got
   exactly one meal by luck, at ticks 365 and 412 — to 1,500 decisions and count how often
   one success grows into sustained eating. Observational; no intervention.

**Not** proposed, and explicitly out of scope: scripted eating, an automatic feeder, an
edibility label in the observation, movement hysteresis, a retrained checkpoint, or any
change to the frozen controller. Each would change the thing under study. If Anna wants a
*product* change instead of a diagnosis, the cheapest honest lever is upstream of the
controller — the authored scenario already pre-feeds each founder; it could give the
newborn the same authored starting memory. That is a scenario change, not a controller
change, and it needs her decision, not mine.

## 7. Deliverables and where the numbers live

- protocol: `docs/HUNGRY-MOCHLING-PROTOCOL-20261027.md` (with amendment **A1**);
- harness: `artifacts/hungry-mochling-20261027/harness/{collect,funnel,analyze,snapshot_probe}.py`;
- raw traces: `artifacts/hungry-mochling-20261027/traces/seed-{81..90}.json.gz`;
- results: `results.json` (aggregate, per-seed, memory mechanism, dose–response),
  `funnel-per-acting.json`, `examples.json`;
- probes: `probe/captured-seed-{81,82,85}.json.gz`, `probe-replay.json`,
  `probe-crossover.json` (§3.2, recomputed from the capture with `--crossover`),
  `probe-ablation.json`, `probe-priming.json`, `probe-composition.json`;
- human playtest guide: `docs/HUMAN-PLAYTEST-20261027.md`.

Every number in this report is reproducible from those files with
`python analyze.py`; nothing in it comes from a run that is not on disk.
