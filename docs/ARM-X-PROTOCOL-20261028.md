# Arm X — a rooted inedible object at the birth spot: protocol (declared 2026-10-28, not run)

**Status: declared, not implemented, not run.** Nothing in the runtime changes until Anna
authorises it. This document is the predeclaration the mission asked for: what arm X controls,
what it does not control, whether a better minimal control exists, and what would count as a
falsification.

## 1. The claim arm X is designed to test

E1b measured that a newborn born beside one rooted berry eats it in 8 of 8 seeds at tick 25–38,
with a raw `eat` probability between 0.0009 and 0.176 — far below the 0.98 that the *post-mask*
distribution carried. On those rows the selector had masked `approach` to zero because the berry
was already within eat reach, and the remaining probability mass renormalised onto `eat`.

The safe claim in `FIRST-MEAL-CONTRAST-20261028.md` is therefore: *the first meal is produced by
contact-mask elimination, not by a preference for food.* That sentence has one unmeasured clause:
whether the mask-and-transfer is specific to **edible** objects or is a generic property of
having *any* object within reach. If it is generic, then "contact-mask elimination" is a
statement about the world's geometry and the selector's masking rule, and says nothing at all
about food. If it is specific to edible targets, the first meal is at least food-selective at
the moment of contact.

**Arm X's single question:** with a rooted, **inedible** object at the newborn's birth spot, does
`approach` still get masked to zero and does `eat` still inherit the mass (and then fail
validation), or does the selector behave differently?

## 2. Design (predeclared before any run)

Same birth geometry as E1b (`BIRTH_OFFSET = (3.5, 0.0)`, nest at (3.5, 12.2)), same frozen
checkpoint `mvp-0.11`, same controller, same `cozy-v2` care profile, no caretaker commands, no
memory or reward of any kind.

| arm | object at the birth spot | edible | rooted | regrows |
| --- | --- | --- | --- | --- |
| **X** | one `birth_object_1` (BLUE STAR, obstacle geometry) | no | yes | no |

The object is an ordinary **obstacle** entity created by the same `spawn_entity` factory as world
obstacles, at the child's birth position, with `movable=False` and `regrows=False`. It is not a
toy (toys are pushable and would let the child displace it, reintroducing E1's failure mode) and
it carries no affordance of food.

**Seeds:** 131–138 (eight seeds, disjoint from every earlier set: 81–90 continuation, 82–89
contrast, 97–99 diagnostics, 111–118 pilot). **Length:** 600 decisions per seed, which is 16×
the observed time-to-first-meal (tick 25–38) and covers the whole first-meal window in every
seed of every earlier arm. **Runs:** 8, one per seed, no re-runs for a better outcome.

## 3. Code change arm X would need (not implemented)

`BirthScenario` currently describes *food* only (`food` ∈ `none`/`once`/`patch`). Arm X needs one
more declared field, e.g. `object="none" | "obstacle"`, resolved by the same `_deliver_birth`
path and spawned with `authored=True, regrows=False, movable=False`. This is a scenario option,
off by default, and it must not alter any default birth.

The predeclaration fixes it now so that the implementation cannot quietly pick a shape, a size or
a colour after seeing results. Those choices matter mechanically: geometry decides whether the
object is within eat reach at birth, and `is_movable` decides whether the child can clear it.

## 4. Eligibility, exclusions, stopping rule

- **Eligible:** a seed is analysed if a birth is delivered and the child takes at least one
  decision after birth. Every earlier arm met this in 8/8 seeds.
- **Excluded and reported, never silently dropped:** a seed where the object is missing from the
  child's observation slots at its first decision (e.g. pushed out by a founder before tick 24,
  or occluded by the layered topology).
- **Stopping rule:** run exactly the eight declared seeds once. No seed is added or replaced for a
  more interesting outcome. If fewer than six seeds show the object at contact on the child's
  first decision, report that as a design failure of the geometry rather than re-running.
- **No new sweep** beyond these eight seeds, and no combination with other arms in this pass.

## 5. Measured quantities (fixed now)

Per seed, from the child's own decision stream:

1. distance from the child to the authored object at its first collected decision (tick 24);
2. `exploration_fired` at tick 24;
3. raw and post-mask verb probabilities at tick 24, and whether `approach` was masked to exactly
   zero;
4. the probability mass that moved onto `eat`, and the executed action with its status — an
   inedible object must produce a **rejected** `eat`, which is the observable signature of
   mass transfer without a meal;
5. number of `eat` proposals on the object across the run, and their statuses;
6. whether the child ever ate anything else during the run (a genuine meal elsewhere is
   informative: it shows the contact rule did not consume the whole policy).

Aggregates are reported per seed first and pooled only as counts, never as independent
replicates.

## 6. Predeclared interpretation rule

| outcome at tick 24 in ≥6 of 8 seeds | reading |
| --- | --- |
| `approach` masked to 0, mass moved onto `eat`, `eat` rejected as inedible | the contact rule is **generic**: it is about any object within reach, not about food. E1b's "contact-mask elimination" reading stands, and the food-specific language stays out. |
| `approach` masked to 0, mass does **not** move onto `eat` | the transfer is **edibility-specific** at the selector level: the first meal is food-selective at contact, and E1b's sentence can be strengthened to name food. |
| `approach` **not** masked at all | the mask is **edibility-specific at the world level** (only edible targets get the contact treatment), which changes the mechanism story in E1b and requires a correction there. |
| mixed, no clear majority | **no claim.** Report the split; do not pick the majority reading. |

## 7. What arm X controls, and what it does not

**Controls:**
- whether the observed contact-mask transfer depends on the object being edible;
- whether a rejected `eat` (no nutrition, no engram) is produced by the same mass transfer —
  which separates "the policy chose food" from "the mask chose an action".

**Does not control, and must not be read as showing:**
- that the child *prefers* food (no choice between two foods is offered);
- that the child learned anything (no reward, no engram, nothing to retrieve);
- that contact is *necessary* for the first meal — the object is at contact here by construction,
  so this arm is silent on what happens beyond reach;
- anything about the mask's implementation (selector-side vs world-side) beyond the observed
  probabilities;
- anything about later behaviour, because no meal exists to change it.

## 8. Is there a better minimal control?

Yes, for a different question, and it is cheaper: **arm X′ — the same rooted edible berry placed
1.6 m from the birth spot**, just beyond the 1.4 m eat reach. It costs the same eight seeds and
tests the clause arm X leaves open: whether the child approaches food and eats it without the
contact mask doing the work. On the earlier 0.2 m diagnostic the food was still within reach
(36.9 % eat-top), so no existing run answers it.

Which to run first depends on what is being defended:

- to defend E1b's *mechanism sentence* exactly as written, **X** is the direct test, because the
  sentence names a mask, not a preference;
- to defend the larger claim that a newborn *goes to* food when it can, **X′** is the better
  control, and it is the one that would make "a meal it finds itself" meaningful.

Neither is authorised. The recommendation in `FIRST-MEAL-CONTRAST-20261028.md` §8 remains arm X,
with X′ as the immediately following step if X shows the mask is generic.

## 9. What would falsify the E1b conclusion

Nothing in this arm can falsify the measured E1b facts (8 meals in 8 seeds, positive engrams,
reward-dependent `eat` probabilities, more meals by count in 8/8, opportunity-adjusted
improvement in 4/8, no isolated skill). At most it changes the *explanation* of the first meal,
and if it does, the correction belongs in `FIRST-MEAL-CONTRAST-20261028.md` §7 as a named
revision, not as a silent edit.
