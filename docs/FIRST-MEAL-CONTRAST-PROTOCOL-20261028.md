# E1b — first-meal contrast: preregistered protocol (2026-10-28)

**Status:** declared before the E1b runs. Seeds 82–89, arms N/O/R, 1,200 decisions each.

This follows the mission's Track B and the failure of E1. E1 showed that an authored berry at the
newborn's birth spot does not produce a newborn's meal, and that its regrowth turned one berry into a
standing patch near the nest. E1b separates *individual experience* from *persistent environmental
support*.

---

## 1. Question

> After a newborn genuinely experiences one successful meal, does its later feeding behaviour change
> when that original environmental advantage is no longer available?

## 2. Named research scenario and shared geometry

`BirthScenario(name="first-meal-contrast-20261028/<arm>")`, implemented in
`mochi/terrarium/population.py` and pinned by tests. It changes only the world, never the
controller, body, memory or reward rule.

- **Birth offset `(3.5, 0.0)` m from the nest, in every arm.** The child settles at (7.0, 12.5); the
  nearest founder (mochi-2 at 4.78, 12.2) is 2.24 m away, outside the 1.4 m eat and push reach.
- **No caretaker command at any point.**
- Frozen checkpoint `03b754aa…`, `cozy-v2` care profile, layered habitat.

Why the offset: E1's failure had a structural cause. With food at the nest, the nest owns the 0.0 m
perception slot in every seed, so the berry is never the nearest perceived entity and the newborn's
raw `eat` probability is 0.0 at its first two decisions (measured in all ten E1 seeds). Moving the
birth spot away from the nest removes that slot competition without touching perception.

## 3. The three arms (one variable between adjacent arms)

| arm | authored food at the child's birth spot | regrows | rooted |
| --- | --- | --- | --- |
| **N** (none) | nothing | — | — |
| **O** (once) | one `birth_food_1`: RED CIRCLE, nutrition 0.40 | **no** — consumption queues no replenishment | **yes** — `is_movable=False`, push rejected |
| **R** (patch) | the same entity | **yes** — replenishment at its origin (where it was eaten) | yes |

- **N vs O** differs in exactly one thing: one real meal opportunity. This is the individual-experience
  contrast.
- **O vs R** differs in exactly one thing: whether food returns after being eaten. This is the
  environmental-support contrast.
- The food is rooted in both food arms so the newborn's exploration-driven push cannot displace it and
  cannot hand it to a founder, which is what happened in 7 of 10 E1 seeds. Rooting changes no eat rule.
- Nutrition and cue are identical to ordinary world food (RED CIRCLE, 0.40), created by the same
  `spawn_entity` factory and consumed by the same `EAT` branch.

## 4. Seeds, length and stopping rule

- **Seeds 82–89** (eight seeds). Seed 81 was consumed by a 12-decision harness smoke test of arm O
  before this declaration; it is excluded so nothing in the analysis was chosen after seeing its
  outcome. Seeds 111–118 (pilot) and 97–99 (diagnostics) are not reused.
- **1,200 decisions per seed, one run per (seed, arm)** — 24 runs.
- **No re-runs for better outcomes.** A harness bug that changes decisions discards the affected runs,
  the fix is documented, and those runs are re-collected from scratch.

## 5. What is measured (per seed, per arm)

**The first meal.**
1. Was there a controller-sourced, executed, nutritionally positive meal on the authored food?
2. Its tick, and the kind of meal it was: **preference-driven** (raw `eat` ≥ 0.5 at that row) or
   **mask-selected** (raw `eat` < 0.5 while contact masking removed `approach`, so a near-zero verb
   won). Both are genuine controller meals; they are not the same evidence, and the analysis reports
   which occurred. The smoke test on seed 81 already showed this arm can produce a mask-selected meal
   at raw `eat` 0.0009, so this is expected, not discovered after the fact.
3. Whether a positive eat engram was written (`reward > 0`, `source = controller`).
4. When that engram was first retrieved afterwards.

**Later behaviour, with the support gone.**
5. Meals on food that is **not** the authored entity, counted from the tick the authored food was
   consumed (arm O: it is gone forever; arm R: each regrowth counts as environmental support and is
   excluded from the "unsupported" count).
6. Meals that happen away from the birth spot (≥ 2 m), which cannot be regrowth of the authored food.
7. Whether feeding is preceded by an active `approach` on the target, or is an opportunistic encounter
   (the continuation study's classification).
8. Cue transfer: meals on a *different* perceptual cue (e.g. green triangle herb) after the authored
   (red circle) meal.
9. Energy, exhaustion episodes, gated-decision share, and whether feeding offsets expenditure.
10. **Opportunity-adjusted conversion**: genuine meals per ungated food-contact opportunity, per seed,
    because supply and competence are different things.

**Read-only memory counterfactual** (arm O and R, per seed): capture every later eat decision that
retrieved at least one eat engram, replay it, and flip only the numeric `reward` field of the retrieved
eat engrams. If the decision moves only under that flip, the later decision depends on the individual
memory. This is an input→output measurement, not proof of learned dependence.

## 6. Interpretation rule (fixed now)

Applied mechanically; the document reports the outcome of the rule *and* an honest audit of it.

- **Environmental facilitation** — supported if arm R's raw meal count exceeds arm O's in a majority of
  seeds. This is the world doing the work.
- **Episodic influence** (the minimum learning claim) — supported for a seed only if **all** hold:
  (a) the newborn itself ate the authored food (controller-sourced, executed, nutrition > 0);
  (b) the positive engram exists and was retrieved before a later eat decision;
  (c) the later decision moves under the read-only reward flip;
  (d) the seed's unsupported meals-per-opportunity exceeds the same seed's arm-N rate.
- **Acquired skill** — requires episodic influence **plus**: the improvement survives removal of the
  support (O satisfies this by construction), is not explained by opportunity supply (rate, not
  count), transfers to a different cue in the same animal, and reproduces in at least half the seeds.
  Reported as separate components; the word "skill" is used only if all hold.
- **Negative result** — if arm O shows no improvement over arm N, that is reported as such: one meal
  is not enough, or the meal was too weakly selected to matter. No rescue attempts.

## 7. Known weaknesses, declared before the run

- Eight seeds and one shared world per seed: the unit is the **seed**, never the actor-decision.
- The child is born 3.5 m from the nest and its parents, so its early social exposure differs from the
  standard family scenario. All three arms share this, so contrasts are fair, but absolute numbers are
  not comparable with the earlier studies and are not reported as if they were.
- The authored food is rooted, which is not a property of ordinary world food. It is the smallest
  change that prevents the displacement failure E1 diagnosed; it changes no eat rule, and it applies
  to both food arms.
- A meal produced while `approach` is masked may be a near-arbitrary residual pick rather than a
  preference. The analysis reports the raw probabilities at each meal so this is visible, and separates
  preference-driven from mask-selected meals.
- Founders may still walk to the birth spot and eat the authored food. That is normal ecology and is
  recorded (`founder_ate_authored`) rather than prevented.

## 8. Artefacts

`artifacts/first-meal-contrast-20261028/`

- `traces/arm-{N,O,R}/seed-{82..89}.json.gz` — packed decision rows, same schema as the earlier studies,
  with `arm`, `scenario` and `birth_geometry` in the payload header;
- `contrast.json` — the analysis over all 24 runs, including per-seed opportunity-adjusted rates and the
  read-only counterfactual;
- `NOTES.md` — traps, deviations and provenance.

Result document: `docs/FIRST-MEAL-CONTRAST-20261028.md`.

## 9. Boundaries

- Frozen checkpoint and controller; no fabricated engrams; no forced `eat`; no memory or reward
  injection; no hidden feeding assistance; no change to action-selection probabilities; no privileged
  food information in model inputs; no new default gameplay behaviour.
- The scenario is off by default (`birth_scenario=None`), reachable only when a caller passes it, and
  the historical `starter_food=True` alias still reproduces E1 byte-identically (verified: seed 81,
  300 decisions identical to the stored E1 trace).
