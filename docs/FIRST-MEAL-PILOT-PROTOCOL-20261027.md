# Protocol: first genuine meal feasibility pilot (predeclared)

**Date declared:** 2026-10-27, before any pilot run
**Status:** exploratory feasibility pilot. Not a confirmatory learning study.
**Subject:** frozen `mvp-0.11` controller, checkpoint sha256 `03b754aa…`, `cozy-v2` care
profile, `layered_habitat`, the authored family scenario, one shared world, three actors.
**Related:** `docs/HUNGRY-MOCHLING-20261027.md`, `docs/NEWBORN-MEMORY-PROVENANCE-20261027.md`

---

## 1. Question

Can a newborn Mochling acquire its **very first successful-eating engram through an actual
physical interaction**, using only existing game mechanics — no fabricated memory, no altered
brain, no scripted outcome?

The question is deliberately narrow. These are **six different results**, and this pilot can
only produce the third:

1. food made available near the animal;
2. a higher `eat` probability;
3. **one genuine meal** (controller-proposed, executed, real nutrition, real reward);
4. a positive engram written;
5. that engram retrieved later;
6. repeated autonomous self-feeding.

## 2. What the prior evidence already shows (read before designing)

Measured on the completed Hungry Mochling study, ten seeds × 500 decisions, newborns only:

- At **154 genuine food-contact opportunities** (`d_food ≤ 0.25`, ungated), the newborn
  proposed `eat` in **4** of them, and `eat` was the **top unmasked verb in only 4** (2.6 %).
  The winning verb was `retreat` in **124** (80.5 %), `approach` 12, `push` 10, `wait` 3,
  `look` 1. Median post-mask `eat` probability at food contact: **0.0228**.
- In the two rows where the meal did happen, `approach` had been masked to 0 by the contact
  rule and `eat` led the remaining verbs — with raw (pre-mask) `eat` probability of 0.019
  and **0.0001**. Neither row retrieved a positive eat engram.
- In at least two other rows with food at **0.0–0.07 m**, `eat` did win the verb, but the
  **pointer head picked a peer** (`mochi-1`, `mochi-2`) and the action was rejected
  `rejected_not_edible`.

So the pilot must not assume that placing a berry at the newborn's feet produces a meal.
Two independent gates stand in the way: the **verb** (retreat usually outranks eat) and the
**pointer** (the selected target is often a peer, not the nearby food).

## 3. Intervention

Both arms use the **player-reachable** grab path — `begin_grab` → `move_grabbed` →
`end_grab` — which is what the Godot client sends when a person drags an object with the
hand. No protocol-only command, no spawning of new food, no nutrition or reward change.

**Arm A — food at contact (herding).** At every decision boundary, before the creature
decides, the caretaker carries the **nearest existing food entity** to the child's current
position and releases it there. The creature then perceives, chooses its own verb and its own
target, and the simulation validates and executes whatever it chose.

**Arm B — matched caretaker activity, food elsewhere.** Identical three-command sequence at
every boundary, with the **same** entity-selection rule, but the release point is a fixed
point chosen at run start by a predeclared rule: the point on a 5 × 5 grid over the world
that maximises distance from the nest. The creature therefore sees the same caretaker
activity and the same world food supply, but no food at its feet.

The arms differ **only** in the release point. Disclosed asymmetry: in arm B a berry is
parked far away, which does change the world's food distribution relative to arm A (in A the
berry is at the creature's feet). Both arms change the founders' food supply identically in
kind (one berry is teleported away from where it was).

The herding is an artificial, maximal-scaffolding intervention and is **not** a claim about
natural foraging: it guarantees the contact precondition on every decision, which a real
player could not sustain. Its purpose is to answer whether the contact precondition is
*sufficient*, cheaply and honestly.

## 4. Sample and rules

- **Seeds:** 111, 112, 113, 114, 115, 116, 117, 118 — eight seeds, disjoint from every earlier
  set (cetana 42/50/52/53/55, feasibility 74–77, hungry 81–90). Both arms use the same seeds.
- **Length:** 600 decisions per run, counted from the first decision after preparation
  (tick ≥ birth+1). Fixed; no early stop, no seed replacement, no peeking and extending.
- **Runs:** 16 (8 seeds × 2 arms).
- **Actor:** the single newborn produced by the authored pairing (`mochi-3`). Founders act in
  the same world and are not analysed except as context.
- **No caretaker intervention other than the grab sequence**; no hand-feed, no pointing, no
  archiving, no pause-and-step manipulation beyond the standard one-decision step per command.
- **Exclusions:** a run is excluded only if the runtime fails to produce a child (it asserts a
  child exists, so this cannot happen silently). No outcome-based exclusions.

## 5. Outcomes

**Primary (predeclared):** the number of runs in which the newborn executes **at least one**
`eat` with `status = success`, `target edible`, `nutrition > 0`, `source = controller`.

**Secondary, per run:** contact-with-food opportunities; how often `eat` is the top unmasked
verb; how often the pointer selects food; engram writes attributed to eating; retrieval of a
positive eat engram afterwards; exhaustion episodes and gated decisions; energy range.

**Per-decision record:** verb, target, target edibility, pre-mask and post-mask verb
probabilities, mask, exploration flag, `d_food`, gate state, energy/hunger, and the caretaker
sequence number — i.e. the whole chain *opportunity → perception → verb → target → execution →
outcome → engram*.

## 6. Interpretation rule (fixed before the data)

- If arm A produces a first meal in **≥ 1 seed** while arm B produces none in eight, then
  "existing mechanics can create a credible first-meal opportunity" is **demonstrated for at
  least one seed**, reported as an existence proof and not as a success rate.
- If arm A produces first meals in **≥ 2 seeds**, the same claim is demonstrated with
  replication inside this pilot, still exploratory.
- If arm A produces **no** first meal in eight seeds, the pilot reports that the contact
  precondition is necessary but not sufficient with the frozen controller, and the structural
  limitation is named rather than worked around.
- **Declared follow-up (only if arm A yields zero meals):** a third arm C — the same food
  herding, with the two founders archived before the first decision via the existing
  `archive_mochling` command — will be run on the same eight seeds and reported as a separate
  exploratory block, because the pointer competition from peers is the most plausible
  remaining obstacle. Arm C is not authorised unless arm A fails outright.

No significance test is applied to a rate this small; counts are reported with the seeds they
came from. A pilot cannot establish that the intervention *causes* repeated eating; it can
only establish that a genuine first meal is reachable with existing mechanics.

## 7. What would make this invalid

- Any engram created without an executed action by that actor.
- Any eat whose target was not edible or whose nutrition was zero.
- Any arm where the caretaker, not the controller, chose the verb (`source = family/caretaker`).
- Selecting seeds or lengths after seeing outcomes.
- Reporting arm A's meals as a rate rather than as the count of seeds that produced one.
