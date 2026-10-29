# Does one lucky meal become self-feeding? — 1,500-decision continuation (2026-10-27)

**Status:** exploratory, post-hoc. Not a confirmatory learning study.
**Protocol:** extension of the Hungry Mochling study (`docs/HUNGRY-MOCHLING-PROTOCOL-20261027.md`);
no new protocol amendment, no new seeds, no caretaker commands.
**Data:** `artifacts/newborn-first-meal-20261027/traces/seed-*.json` (10 seeds × 1,500 decisions),
analysis `artifacts/newborn-first-meal-20261027/continuation.json`.

---

## 1. What was run, and why all ten seeds

The original study recorded 500 decisions per seed and observed two newborns that each ate once
(seed 86 at tick 365, seed 88 at tick 412). Those seeds were selected **because** a lucky meal had
already happened, so an extension of only those two could not say whether "one meal bootstraps
feeding" or whether those seeds were simply the lucky ones.

So the continuation extended **all ten** confirmatory seeds to 1,500 decisions. Nothing was
selected on outcome: the seed set is the one predeclared in the original protocol, run longer.
Same frozen checkpoint (`03b754aa…`), same `cozy-v2` profile, same real shared world, **no
caretaker commands at all** (the preparation sequence only), no memory injection, no training.

**Reproduction check (before analysing anything):** for every one of the ten seeds, the first 500
decisions of the continuation are **byte-identical** to the stored 500-decision traces — every
actor, every row — and the preparation streams and birth tick are identical. The extension is
therefore the same trajectory, not a new one.

## 2. Result

| seed | newborn meals | first meal (tick) | contact opps | rows with a positive eat engram retrieved | energy 1,500 ticks later | exhaustion-gated decisions |
| --- | --- | --- | --- | --- | --- | --- |
| 81 | 0 | — | 33 | 0 / 1500 | 0.547 → 0.141 | 1,112 |
| 82 | 0 | — | 12 | 0 / 1500 | 0.541 → 0.213 | 1,106 |
| 83 | **8** | **1,064** | 139 | 277 / 461 | 0.542 → 0.179 | 754 |
| 84 | 0 | — | 2 | 0 / 1500 | 0.547 → 0.073 | 1,112 |
| 85 | **2** | **1,415** | 27 | 0 / 110 | 0.547 → 0.465 | 1,030 |
| 86 | **17** | 365 | 67 | 577 / 1,160 | 0.547 → **0.832** | 412 |
| 87 | 0 | — | 13 | 0 / 1500 | 0.547 → 0.071 | 1,089 |
| 88 | **7** | 412 | 53 | 523 / 1,113 | 0.547 → 0.101 | 618 |
| 89 | 0 | — | 15 | 0 / 1500 | 0.547 → 0.088 | 1,103 |
| 90 | **2** | **1,439** | 7 | 22 / 86 | 0.547 → 0.387 | 1,030 |

**Five of ten newborns ate at least once inside 1,500 decisions; five never did.** Total newborn
meals: **36**. The same seeds' founders ate 400+ times.

The most interesting row is **seed 83**: it never ate inside the original 500-decision window, and
then ate **8 times**, the first at tick 1,064 — nearly 700 decisions into the extension. The other
two new eaters (85, 90) also first ate very late (1,415 and 1,439). So the original study's "two
lucky seeds" was partly a **window artefact**: the event is rare enough that a 500-decision window
captures it in 2 of 10 seeds and a 1,500-decision window in 5 of 10.

## 3. The six predeclared questions

**1. Further autonomous meals after the first?** Yes, in every seed that ate. Seed 86: 16 further
meals; seed 88: 6; seed 83: 7; seeds 85 and 90: 1 each. *(measured)*

**2. Do positive eating engrams form and get retrieved?** Yes, and retrieval becomes common
(277–577 rows of 1,100–1,460 in the eating seeds). *(measured)*

**3. Does elevated `eat` probability persist, collapse, or depend on retrieval?** It **depends on
retrieval**. `eat` is the top unmasked verb at **86.5 %** of food-contact decisions when a positive
eat engram was retrieved, and **38.2 %** when none was — but those two figures are **pilot arm-A
data** (`docs/FIRST-MEAL-FEASIBILITY-20261027.md` §3.3), i.e. the herded condition, not the
naturalistic continuation; the continuation's own eating seeds show elevated `eat` too but this
document does not compute the same split for them. In the non-eating seeds `eat` is essentially
never top (0 of 154 contact rows in the original window). Two mechanisms must be kept apart:
*retrieval gating* (whether a positive eat engram is returned at all — the runtime keys retrieval
on the target's shape and colour) and *effect magnitude* (how much an already-retrieved engram
moves `eat` — Part 4's read-only `cue_swap` arm moves the median by only 0.008 once an engram is
retrieved). The first is measured by the 86.5/38.2 split; the second is measured by the
counterfactual study. Neither is a global switch the animal carries around, and neither
establishes that an eat success on one cue generalises to another. *(measured for the retrieval
dependence; generalisation limits exploratory)*

**4. Are repeated meals enough to offset energy expenditure?** **No, in 9 of 10 seeds.** Only
seed 86 ends with more energy than it started (0.547 → 0.832, 17 meals). Seed 83 ate 8 times and
still declined (0.542 → 0.179); seed 88 ate 7 times and declined (0.547 → 0.101). The five seeds
that never ate declined the least in *relative* terms only because they spent more time in passive
recovery (exhaustion-gated for 74 % of decisions). Realised `delta_energy` sums match the observed
first/last energy to 3 decimal places, so this is not an accounting artefact. *(measured)*

**5. Do exhaustion/recovery cycles continue?** Yes, in every seed: 8–13 nonlethal exhaustion
episodes per seed, and 27–74 % of decisions spent gated. The gate does what `cozy-v2` says it does
— the animal stops, survives, recovers slowly — but a newborn that eats rarely cycles through it
repeatedly. *(measured)*

**6. Do meals come from active foraging or from food that arrives nearby?** Mostly the latter.
Classifying each of the 36 meals by the preceding six decisions: **20** were preceded by an approach
toward *another* target, **7** had no approach at all (food was beside the animal when it happened to
look), and **9** were preceded by an approach on the eaten target itself. Only seed 86 shows real
approach-then-eat behaviour (6 of its 17 meals), and seed 83 (2 of 8). The rest are opportunistic
meals at food that regrew where the animal happened to be — which is exactly the regrowth-at-origin
rule the founders rely on. *(measured, with a coarse classification)*

## 4. The strongest safe claim

> With the frozen controller, a first autonomous meal is a **low-probability event that depends on
> contact opportunities**, and after it happens the animal's `eat` decision becomes much more
> likely **for the cue it experienced**. Under natural conditions this does **not** become
> self-sustaining feeding: half the newborns never eat at all, the ones that do eat
> opportunistically, and only the most prolific one stays ahead of its energy budget.

## 5. What is not established

- **Not established: that this is "learning" in any strong sense.** The engram changes the input
  distribution, and the counterfactual (Part 4) shows the model reads the outcome's reward field.
  That is an outcome-dependent input→output mapping. It is not evidence of a self-sustaining skill,
  planning, or generalisation to other food.
- **Not established: a rate.** Five of ten is a count, not a rate with a usable interval; the ten
  seeds are one scenario, one checkpoint, one care profile.
- **Not established: why the non-eaters never eat.** Their contact opportunities are also few
  (2–33 vs 67–139), so the two are entangled: no opportunity → no first meal → no positive memory
  → no elevated `eat`. Which of those links is causal for a given seed is not separated here.
- **Not tested: extrapolation.** Whether a 3,000- or 5,000-decision window would make more seeds
  eat. Nothing in the pilot justifies assuming so, and the seeds that ate late were still
  declining in energy.
- **Not tested: whether the animal would eat a *different* food cue** after learning one. That is
  the natural next read-only question (the cue-swap arm in Part 4 addresses it only in replay).
