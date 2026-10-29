# First genuine meal: capability map and feasibility pilot (2026-10-27)

**Status:** exploratory feasibility pilot. Not a confirmatory learning study.
**Protocol:** `docs/FIRST-MEAL-PILOT-PROTOCOL-20261027.md` (predeclared and committed before
any pilot run; seeds 111–118).
**Question:** can a newborn acquire its **very first successful-eating engram through an actual
physical interaction**, using only existing game mechanics — no fabricated memory, no altered
brain, no scripted outcome?

---

## 1. Capability map (what exists today, and what it means for the design)

### 1.1 Newborn spawning and early body state

The child is constructed at a cognition boundary by `population.py::_deliver_birth`. It gets
the **exact trained checkpoint** (no untrained or random fallback), its own brain, context,
RNG, physiology and an **empty** `EngramMemoryBank(capacity=50)`; the docstring says plainly
"no copied parental memories". It is placed at the nest position, at juvenile body scale, with
its genome applied to physiology via `apply_expression`.

Measured at its first decision (tick 23, all ten study seeds): energy **0.55**, hunger
**0.75**, fatigue 0.15, curiosity 0.60. The founders at the same boundary are at energy
**0.96**, hunger 0.12. So the newborn starts hungry and light — it has real motivation to eat;
what it lacks is history.

### 1.2 Food spawning, placement, regrowth

- Nest-side authored food: two berries of nutrition 0.45 / 0.40 next to the founders, plus
  `green_herb` at 0.35 elsewhere.
- `habitat.spawn_entity(kind="food", …)` can create real food (default nutrition 0.40) — a
  debug/caretaker protocol command; the Godot client never sends it.
- Eating consumes the entity and queues replenishment: delay **4 s** and, in the multi-actor
  layered habitat, `at_origin=True` — i.e. **the food regrows exactly where it was eaten**.
  That is why founders can keep eating at the nest: their berry comes back under them.
- Regrowth is capped by the queue: a heavily foraged world runs out of food between
  replenishments (observed in the plumbing run: at some boundaries no food entity existed at
  all).

### 1.3 Caretaker commands that exist

| command | what it does | player-reachable? |
| --- | --- | --- |
| `hand_feed` | consumes a real reachable resource for the creature, raising energy directly | yes (feed button) |
| `begin_grab` / `move_grabbed` / `end_grab` | carry an object with the hand and release it | yes (drag) |
| `move_object` | reposition any entity directly | protocol only |
| `spawn_object` | create a food/toy/obstacle | protocol only |
| `point_at` | point the caretaker gesture at an entity | yes |
| `touch_mochling` | soothe/contact | yes |
| `archive_mochling` / `restore_mochling` | remove an actor from / return it to the world | yes (collection UI) |
| `pause` / `step` / `resume` | manual stepping | yes |

`hand_feed` is explicitly **not** a neural action: it validates the `eat` reach, sets the body
state directly, writes **no** context, **no** memory, **no** reward and no metabolic step, and
records the event with `source='caretaker'` in `habitat.care_events`. That is the honest
answer to "why doesn't hand-feeding teach my Mochling to eat": because it did not eat.

### 1.4 Perception and target selection

Perceived entities are placed into slots ordered by distance; the pointer head picks a target
by **argmax over slot logits** (null slot masked out when an action verb is chosen). Verb
constraints mask slots: `EAT`/`PUSH` require the entity within reach (1.0 m), `APPROACH`
requires it beyond contact (0.25 m). The caretaker's pointing does **not** bias the pointer
head — it only changes the verb mask (see 1.5).

### 1.5 The `approach` validity mask at contact

`mochi/brain/selection.py::compute_valid_action_mask`: if **any** perceived entity is within
0.25 m, `APPROACH` is masked unless the contact is with a known harmful entity or the caretaker
is pointing at a *different*, distant entity. Everything else (`wait`, `look`, `retreat`,
`push`, `eat`) stays unmasked where physically valid.

This is the single most consequential mechanic for first-meal learning: standing next to
anything disables walking toward food, and renormalises the verb distribution over the
remaining verbs. Two of the study's meals happened precisely because `approach` had been
masked to 0 and `eat` led the rest — with raw `eat` probability of 0.019 in one row and
**0.0001** in the other. The meal was produced by the mask, not by learned preference.

`point_at` is therefore the only existing gesture that can *unblock* walking at contact.

### 1.6 Eat execution and outcome validation

`ActionValidator.validate_and_clamp`: `EAT` requires distance ≤ `reach_distance + target
radius` (1.0 + 0.4 = **1.4 m**) and an edible affordance. The *mask* only allows `eat` within
1.0 m, so there is a 0.42 m band where the verb is legal but masked — real for founders (916
decisions, 217 preferring eat), irrelevant for newborns (117 decisions, **0** preferring eat).

On success, `apply_cognitive_action` grants `nutrition_gained` (0.35–0.45), `reward = 1.0 +
2 × nutrition`, deletes the entity and queues regrowth. All of it is a real simulated outcome.

### 1.7 Engram formation

`mochi/memory/experience.py::process_experience` writes an engram only when a salience
calculator says so, and binds it to **what the creature perceived**: verb from the executed
action (or the proposed one if the action was clamped), target resolved from
`observation_before.perceived_entities`, and the outcome delta recorded. Nothing in the live
path can write an engram for an action the creature did not take.

## 2. Why a naive intervention is expected to fail

Measured on the completed study (154 newborn food-contact opportunities, ungated):

| after the mask, at genuine food contact | rows |
| --- | --- |
| `eat` is the top unmasked verb | **4** (2.6 %) |
| `eat` is rank 2 / 3 / 4 / 5 | 17 / 34 / 38 / 61 |
| winning verb: `retreat` | **124** (80.5 %) |

and in two rows where food was at **0.0–0.07 m** and `eat` *did* win the verb, the pointer
selected a **peer** (`mochi-1`, `mochi-2`), so the action was rejected `rejected_not_edible`.

So two independent gates stand between the newborn and a meal — the **verb** and the
**pointer** — and placing a berry at its feet addresses neither by construction. The pilot
measures both explicitly instead of assuming.

## 3. Pilot results

Eight seeds (111–118) × two arms × 600 decisions = 16 runs, all completed, no exclusions, no
outcome-based stopping. Data: `artifacts/newborn-first-meal-20261027/{food_at_child,food_elsewhere}/`,
analysis `artifacts/newborn-first-meal-20261027/pilot-results.json`.

### 3.1 Primary outcome

| arm | seeds with ≥ 1 genuine meal | total meals | non-controller meals |
| --- | --- | --- | --- |
| **A — food carried to the child's feet** | **111, 112, 113, 114, 115, 116, 117, 118 (8 of 8)** | **197** | **0** |
| B — same caretaker activity, food released far away | none (0 of 8) | 0 | 0 |

Both arms moved the same entity by the same player-reachable grab path at the same cadence; the
only difference was the release point. Every counted meal satisfies all four conditions: the
**controller** proposed `eat` (`source = controller`), the target was **edible**, the validator
accepted it, and nutrition was actually gained (0.35 per meal). No meal in either arm came from a
caretaker path.

### 3.2 The first meal happens on the first collected decision — without prior positive memory

In all eight seeds the newborn's first collected decision (tick 25 — the child's *third* decision,
since preparation decisions at ticks 23–24 are retained separately) is `eat` on the carried
`green_herb`, `d_food = 0.0`, with **no engram retrieved** (`mem_count = 0`, `mem_eat_pos = 0`),
post-mask `eat` probability **0.9849**, and `explore = False` in five of the eight seeds. The bank is
not empty by then — the child wrote a failed-`push` engram at tick 23 (see
`docs/NEWBORN-MEMORY-PROVENANCE-20261027.md` §3); what is measured here is that no prior positive
eat memory is needed.

> **Amendment (2026-10-28, after E1).** The sentence that used to follow — "it is produced by the
> mask" — was too strong and is withdrawn. The raw verb distribution at that meal row already
> gives `eat` **0.969** with `approach` at only **0.016**; masking `approach` merely renormalises
> 0.969 → 0.9849. The model itself preferred `eat` at that decision. The contact rule matters on
> *other* contact rows, where raw `approach` is near 1.0 and masking it forces an essentially
> arbitrary choice among near-zero verbs (see `docs/NEWBORN-STARTER-FOOD-20261028.md` §2). The
> meal in arm A is real, controller-sourced and memory-free; what it is *not* is evidence that the
> contact rule created the eat preference.

The chain is explicit and can be read row by row:

1. the caretaker releases a real food entity exactly at the child's position;
2. the child perceives it at `d_food = 0.0`, so the contact rule masks `approach` to **0**;
3. `eat` is unmasked (food within reach) and, with the model already preferring it, holds **98 %**
   of the post-mask distribution — the mask renormalises rather than creates the preference;
4. the pointer head selects the food slot;
5. `apply_cognitive_action` consumes it: nutrition 0.35, reward 1.7, regrowth queued at origin;
6. `process_experience` writes the first engram for that actor, bound to what it perceived.

An unplanned condition is now visible that this pilot could not see: the food arrived at the
child's feet as the **nearest perceived entity**. In all eight seeds the nearest entity at the meal
row is the carried food at 0.0 m, and the raw distribution is identical (0.969 eat). E1 shows that
condition matters: there the nest occupies the 0.0 m slot in every seed, the berry is never nearest,
raw `eat` is 0.0, and the child pushes the berry away. Exploration is *not* the deciding factor —
three of these eight pilot seeds ate at raw 0.969 with exploration firing, and raw `eat` was 0.0 in
E1 whether exploration fired or not.

### 3.3 Why it works: opportunity supply, not a probability jump

| condition | food-contact opportunities | `eat` top unmasked verb | meals | meals per opportunity |
| --- | --- | --- | --- | --- |
| natural history (10 seeds × 500) | 154 | 4 (2.6 %) | 2 | 1.3 % |
| arm B (food far away) | 7 | 0 | 0 | — |
| **arm A (food at feet)** | **3,258** | **1,778 (54.6 %)** | **197** | **6.0 %** |

Arm A multiplies the number of contact opportunities by ~26× per seed (≈407 vs ≈15.4 in natural
history; the seed-count comparison, 3,258 over 8 seeds against 154 over 10 seeds, is 21× and is the
wrong ratio to quote) **and** raises the per-opportunity probability of `eat` being the top verb. Once the first
meal has happened, the probability jumps again: within arm A, `eat` is top at **86.5 %** of contact
decisions when a positive eat engram was retrieved and **38.2 %** when none was.

**Where the eaten food came from.** Of arm A's 197 meals, **119 were on the entity the caretaker had
just carried and 78 were on food that regrew at the origin where a previous meal was eaten** (the
runtime's 4-second regrowth-at-origin rule). The loop is therefore caretaker-seeded and
world-sustained: the caretaker only has to create the first one or two opportunities before the
regrowth rule keeps putting food back under the animal.

### 3.4 Two controls that were run after the primary block (declared as diagnostics)

Both used seeds 97–99, **outside** the pilot set, 300 decisions, and are reported separately:

- **`move_object` at the feet** — the entity is moved to the child without the caretaker's hand
  ever being at the creature (`caretaker_pos` stays at the world centre): **22 meals in 3 seeds**,
  `eat` top at 61.6 % of 651 contact rows. So the effect is **food at the feet**, not the
  caretaker's proximity.
- **grab path, released 0.2 m away** (still inside the 0.25 m contact band): **34 meals in 3
  seeds**, `eat` top at 36.9 % of 483 contact rows. So exact coincidence is not required; contact
  suffices.

### 3.5 An unexplained gap, stated rather than smoothed over

Arm A's per-opportunity `eat` rate (54.6 %, and 38.2 % even with no positive memory retrieved) is
far above natural history's 2.6 %. The pilot does **not** explain that difference. What it can say:

- The dominant condition in arm A is `d_food = 0.0` (3,167 of 3,258 contact rows). Natural contact
  rows sit at 0.02–0.25 m; the study has only **three** rows at exactly 0.0.
- Caretaker proximity is ruled out by §3.4 — a **post-hoc** diagnostic arm on disjoint seeds 97–99
  (declared only after the primary block), so it bounds a candidate rather than confirming a
  predeclared prediction. Distance alone is not sufficient as an explanation either,
  because arm A at 0.05–0.25 m still shows ~8–9 % rather than 2.6 %.
- Remaining candidates that this pilot does **not** separate: the encoder's treatment of an exactly
  coincident position, the reduced entity competition in a food-depleted world (the herding causes
  food scarcity: only 322–554 of 600 boundaries had any food entity to carry), and the child's
  lower hunger after being fed.

Naming this gap matters because the design recommendation in
`docs/FIRST-MEAL-DESIGN-20261027.md` depends on which candidate is real.

## 4. What the pilot establishes, and what it does not

**Established (measured):**
- Existing, player-reachable mechanics can create a situation in which a newborn **selects and
  executes** `eat` on real food and receives a real outcome — in every one of eight seeds.
- The meal is the controller's action, not the caretaker's: 0 of 197 meals had a non-controller
  source.
- The first successful meal does not require a prior positive memory, exploration, or training.
- The binding constraint is the **contact precondition**: the same caretaker activity with food
  released far away produced **7** contact opportunities and **zero** meals in eight seeds, and all
  eight arm-B newborns were starving by the end (energy 0.01–0.23).
- At contact the contact rule masks `approach`, so the post-mask distribution is carried by the
  remaining verbs. On the pilot's meal rows this was a *renormalisation*, not the cause of the
  meal: raw `eat` was already 0.969 with raw `approach` at 0.016 (see the §3.2 amendment). The mask
  is causally important on the other contact rows, where raw `approach` is near 1.0 and masking it
  leaves only near-zero verbs, from which an essentially arbitrary one wins. Which of the two kinds
  of meal a design produces is a property of the slot layout and the model's preference, and E1
  produced the mask-selected kind (`docs/NEWBORN-STARTER-FOOD-20261028.md` §1).

**Exploratory / unsupported:**
- Whether this constitutes a *credible learning opportunity* in the deeper sense. The pilot shows
  one genuine meal is reachable; it does not show that the animal learns to feed itself afterwards
  under natural conditions (see `docs/NEWBORN-SELF-FEEDING-20261027.md`).
- The per-opportunity gap in §3.5 is unexplained, so the pilot cannot say that a **single** berry
  placed near a newborn would work as well as continuous herding.
- The herding is a maximal-scaffolding intervention no player could sustain; the meals per
  opportunity it produces must not be quoted as a natural feeding rate.

**Not authorised, therefore not done:** a third arm C (peers archived before the first decision).
The protocol declared it as a follow-up that may only run if arm A produced **zero** meals; arm A
produced meals in every seed, so the rule forbade it and it was not run.

**Not tested:**
- One-shot intervention (a berry placed once at birth and never moved) — the honest next
  experiment, recommended in `docs/FIRST-MEAL-DESIGN-20261027.md`.
- Whether the newborn would eat *a different food* afterwards.
- Human play with the drag mechanic (no human has done it; the grab path was driven through the
  same protocol commands the client sends).
