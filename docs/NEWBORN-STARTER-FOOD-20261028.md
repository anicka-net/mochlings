# E1 — newborn starter food: results (2026-10-28)

Protocol: `docs/NEWBORN-STARTER-FOOD-PROTOCOL-20261028.md`, committed **before** any E1 run
(`438fe3f`). Ten seeds (81–90), 1,500 decisions each, starter food ON, no caretaker commands, frozen
checkpoint `03b754aa…`, `cozy-v2` care profile (the earlier drafts of this protocol and
report said `cozy-v1`; the traces record `care_profile: cozy-v2` in all ten seeds, and the
harness pins `CARE_PROFILE_COZY_V2`, so the run was `cozy-v2` and the text is corrected). Control: the already-collected no-starter
continuation traces for the same seeds (`8ae347f`). Analysis: `starter.json`
(`artifacts/newborn-starter-food-20261028/`).

**Bottom line.** E1 as authored does **not** show that one authored meal bootstraps feeding. It
shows something narrower and more useful: the authored berry survives the newborn's birth only if
the newborn's *second* decision happens to target something else. In 7 of 10 seeds the newborn
pushes its own berry away during an exploration-firing decision, a founder eats it one decision
later, and the berry then regrows at the birth spot as a **standing food patch** that keeps the
newborn in place for the rest of the run. The large apparent increase in feeding is that patch, not
learning. The two seeds where the newborn really did eat the authored berry show **no** improvement
over their matched controls.

---

## 1. What happened, mechanically, in every seed

The intervention placed one `starter_berry_1` (RED CIRCLE, nutrition 0.40) at the child's spawn
position (3.5, 12.2 — the nest) at birth, tick 23.

| observation | value | note |
| --- | --- | --- |
| `eat` in the child's first decision (tick 23) | raw **0.0** in **10/10** seeds | the berry is not even in the perceived slot list yet; the nest occupies the 0.0 m slot |
| the child's first decision | `push -> nest`, rejected (`not_movable`) in **10/10** | same prior as the natural-history run |
| child's second decision (tick 24) | raw `eat` **0.0**, `approach` ≈ 1.0 in **10/10**; exploration fired in **5/10** | the berry *is* perceived here, at 0.0 m, but in a **non-nearest slot** (the nest is nearest) |
| child pushes the starter within its first 5 decisions | **7/10** seeds (81, 83, 85, 86, 87, 89, 90) | push displaces the berry ~1.2 m, landing beside `mochi-2` at 1.28 m |
| a founder eats the starter | **8/10** seeds, tick 25 (one at tick 34) | after the push, or by walking to it |
| the child itself eats the starter | **2/10** seeds (82, 88) | tick 25, child's third decision, no positive eat engram retrieved |

So the authored berry is a real, edible, reachable food entity that the newborn *can* eat — but at
birth its `eat` probability is exactly zero, and the exploration-driven push decides whether it
survives. That is a mechanical statement about slot order and exploration, not about learning.

Why `eat` is 0.0 at 0.0 m here but 0.969 in the pilot: in the pilot the food arrived as the
**nearest** perceived entity at a decision with **exploration off**. Here the nest takes the 0.0 m
slot in every seed, so the berry is never the nearest entity. The model reads the slot layout, not
merely the distance. Exploration is *not* the deciding factor — raw `eat` is 0.0 in all ten seeds
regardless of whether exploration fired (it fired at tick 24 in five seeds and not in the other
five), and three pilot seeds ate at 0.969 with exploration firing.

**The two E1 meals are a different kind of meal from the pilot's.** Both were produced by the mask,
not by a model preference: at the meal row (seed 82 and 88, tick 25) the raw distribution is
`approach` 0.9992 and `eat` **0.0003**. Masking the impossible `approach` leaves five near-zero
residuals, of which `eat` happens to be largest — post-mask `eat` **0.3539** versus `push` 0.2625,
`look` 0.2339, `retreat` 0.1492. The meal is still genuine in the sense that matters for the
protocol (controller-sourced, executed, nutritionally real, no caretaker path), but the child did
not *prefer* to eat; it was left with no way to walk toward the thing it wanted and ate by
elimination. The pilot meals, by contrast, were preference-driven (raw `eat` 0.969). Any future
first-meal design has to decide which of these two it is producing, because they are not the same
evidence.

## 2. Outcome table (predeclared categories, nothing dropped)

| seed | child meals | on starter | unassisted (from birth) | first meal | starter fate | control meals | control first meal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 81 | 0 | 0 | 0 | — | mochi-2, t25 | 0 | — |
| 82 | 2 | **1** | 1 | t25 `starter_berry_1` | mochi-3, t25 | 0 | — |
| 83 | 21 | 0 | 21 | t1045 `green_herb_112` | mochi-2, t25 | 8 | t1064 |
| 84 | 0 | 0 | 0 | — | mochi-1, t34 | 0 | — |
| 85 | 28 | 0 | 28 | t553 `red_berry_73` | mochi-2, t25 | 2 | t1415 |
| 86 | 1 | 0 | 1 | t600 `green_herb` | mochi-2, t25 | 17 | t365 |
| 87 | 0 | 0 | 0 | — | mochi-2, t25 | 0 | — |
| 88 | 17 | **1** | 16 | t25 `starter_berry_1` | mochi-3, t25 | 7 | t412 |
| 89 | 11 | 0 | 11 | t848 `green_herb` | mochi-2, t25 | 0 | — |
| 90 | 87 | 0 | 87 | t323 `red_berry_25` | mochi-2, t25 | 2 | t1439 |

Totals: E1 **167** meals (2 on the starter, 165 elsewhere); control **36**. Seeds with any meal:
E1 7/10, control 5/10. No seed was excluded; no seed was re-run.

## 3. The predeclared rule, applied mechanically

The rule said "bootstraps feeding" is supported if a seed shows (a) a genuine self-selected first
meal on the starter **and** (b) at least one later non-starter meal, and its unassisted count exceeds
its matched control. Applied literally:

- (a) holds for seeds **82** and **88** only;
- (b) holds for both (1 and 16 unassisted meals);
- matched control: 82 → 0 meals, 88 → 7 meals. 1 > 0 ✓, 16 > 7 ✓.
- **Verdict as written: "bootstraps feeding" = supported, for seeds 82 and 88.**

**I am overriding that verdict, and saying why.** The rule is too weakly specified for the
intervention that was actually implemented, and applying it would have produced a wrong conclusion.
Two facts kill it:

1. **The improvement is not where the meals are.** The largest increases are in seeds the newborn
   never got the starter berry: 90 (2 → 87 meals), 85 (2 → 28), 83 (8 → 21), 89 (0 → 11). In the two
   seeds that did eat the authored berry, opportunity-adjusted conversion is *not* better than
   control: seed 82 4.7 % vs 0 % but on only 43 opportunities, seed 88 **11.8 % vs 13.2 %** — i.e.
   the seed that ate the meal converted *worse* than its matched control.
2. **The intervention changed the environment far beyond one meal.** The berry regrows 4 s after
   consumption **at the birth spot**, which is where two founders stand. Founders ate 49–244 meals
   each run and kept the patch stocked. One qualification, found later in the independent code
   review: the habitat only replenishes while it holds fewer than 8 entities, so with the authored
   berry as the 9th the patch regrew only when at least two baseline foods were also missing when
   the timer expired. Regrowth demonstrably happened (the same authored coordinate was eaten many
   times), and the runs reported here predate the fix that gives authored food its own slot —
   `docs/PR24-25-RUNTIME-REVIEW-20261028.md`. The newborn stopped wandering: median distance from the nest
   fell from 1.4–4.7 m (control) to 0.3–3.5 m (E1), and **145 of 167** E1 meals happen within 2 m
   of the nest, versus **8 of 36** in control. Contact opportunities rose 2.7× overall (1,005 vs
   368), which is a supply effect.

Opportunity-adjusted numbers, the honest comparison:

| | contact opportunities | eat-proposals at contact | meals | meals per opportunity |
| --- | --- | --- | --- | --- |
| control (no starter) | 368 | 20 (5.4 %) | 36 | **9.8 %** |
| E1 (starter food) | 1,005 | 105 (10.4 %) | 167 | **16.6 %** |

E1's conversion rate is higher, so *something* real changed. But it is not attributable to the
newborn's own authored meal, because the effect is largest in the seeds where a founder ate it. The
most economical explanation consistent with the evidence is occupancy: a stocked patch beside the
birth spot holds the newborn in place, so it meets more food without searching.

## 4. What is established, exploratory, unsupported, not tested

**Established (measured, reproducible, trace-level):**

- The authored berry is edible and genuinely reachable; the newborn's first decision has raw `eat`
  **0.0** in 10/10 seeds even with the berry at 0.0 m, because the berry is not the nearest entity
  and is absent from the perceived list at tick 23.
- At the child's second decision the berry is perceived at 0.0 m in a non-nearest slot; raw `eat` is
  0.0 and exploration fires in 10/10 seeds.
- The child pushes the starter in 7/10 seeds; a founder eats it in 8/10 (tick 25, once t34); the
  child itself eats it in 2/10 (tick 25).
- **Contest wording.** The protocol predeclared "starter contested" as a founder consuming it
  **before the child's first decision**. Measured against that definition the count is **0/10**: the
  child's first decision is tick 23 and the founders ate at tick 25 or later. The 8/10 figure is the
  broader "a founder consumed it at any point" definition. Both are reported; the predeclared one
  simply never fired, which is itself part of the finding — the child acts before the founders can
  take the berry, and loses it only because its own push hands it over.
- E1 meals cluster at the nest (145/167 within 2 m) and the newborn's median distance from the nest
  is far lower than control; founder meals in E1 are 49–244 per seed.
- Opportunity-adjusted conversion: 16.6 % (E1) vs 9.8 % (control).

**Exploratory (single experiment, mechanism plausible but not isolated):**

- That the conversion increase is caused by the newborn staying in the stocked patch. The
  correlation (occupancy, supply, conversion all move together) is strong; a direct test would need
  a patch that regrows *elsewhere*, outside founder reach, so supply changes without changing the
  birth neighbourhood.
- That slot rank — not distance alone — gates `eat`. 10/10 seeds show raw `eat` 0.0 at 0.0 m in a
  non-nearest slot, and the pilot shows 0.969 when the food is the nearest entity; two conditions
  also differ (exploration), so this is a strong suggestion, not a controlled result.

**Unsupported:** "one genuine authored meal bootstraps feeding." The design did not isolate one meal
— it created a renewable food source at the birth spot. In the two seeds where the meal really
happened, subsequent feeding did not beat the matched control.

**Not tested:** whether a single meal, delivered without creating a renewable supply and without
founder access, changes later feeding. That is E1b, and it needs its own predeclaration.

## 5. Design error, stated plainly

My E1 design said "one ordinary food entity at the child's spawn position, regrowing like world
food". I did not think through two consequences: (a) the spawn position is the **nest**, where two
hungry founders stand within push and eat reach, so "the newborn's berry" is also the household's
berry; (b) regrowth at origin turns one authored berry into a permanent patch. The predeclaration
recorded regrowth as part of the intervention, so this is not a protocol violation — it is a design
decision that was wrong, and the experiment was still worth running because it produced a sharp,
falsifiable mechanism.

Second, the interpretation rule I fixed was too weak: it compared raw meal counts across arms whose
opportunity supply differed by 2.7×, and it did not require that the effect be located in the seeds
that actually ate the meal. That is the rule's defect and it is on me; the mechanical verdict is
recorded above rather than quietly dropped.

## 6. Cheapest decisive follow-up (E1b, not run, not authorised)

A predeclared E1b would isolate the meal:

1. starter berry **rooted** (`is_movable = False`) so the newborn's exploration push cannot displace
   it and cannot hand it to a founder;
2. berry placed at **0.25–0.3 m** from the child, so it is the nearest perceived entity without the
   nest taking the 0.0 m slot;
3. **no regrowth at the birth spot** — regrow it at a neutral origin, or not at all — so the
   intervention is one meal, not a patch;
4. founders displaced from the nest at birth, or the birth spot moved, so the berry is outside
   founder eat reach (1.4 m);
5. primary metric **meals per contact opportunity**, matched seed-by-seed, with the raw meal count
   secondary.

That combination keeps the intervention environmental (no caretaker command, no memory, no reward
change) and makes "one meal" mean one meal. It requires Anna's authorisation, like E1 did.

## 7. Artefacts and reproduction

- Traces: `artifacts/newborn-starter-food-20261028/traces/seed-{81..90}.json.gz` (packed; the
  payload header records `starter_food: true`);
- Analysis: `artifacts/newborn-starter-food-20261028/starter.json`
  (`harness/analyze_starter.py`, which also reads the continuation control);
- Protocol: `docs/NEWBORN-STARTER-FOOD-PROTOCOL-20261028.md`;
- Code: `FamilyState.starter_food` + `_place_starter_food` (`438fe3f`), pinned by
  `tests/terrarium/test_starter_food_scenario.py`;
- Correction of the pilot's mask claim: `docs/FIRST-MEAL-FEASIBILITY-20261027.md` §3.2 amendment.
