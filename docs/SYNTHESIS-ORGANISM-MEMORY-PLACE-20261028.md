# Synthesis — organism, memory, place (2026-10-28)

What belongs to the creature, what belongs to its memory, and what belongs to the world it is in.
Every statement is tagged **measured**, **exploratory**, **unsupported** or **not tested**, with
the study it comes from and the confound that limits it. Nothing here is a claim about culture,
teaching, farming, intention or a learned place preference: a cluster of meals is a cluster of
meals, and a place that holds food is not a place a creature understands.

---

## 1. The organism — what it brings before any experience

**Measured.** The frozen controller (`mvp-0.11`, unchanged in every study) has a strong approach
disposition and a weak eat disposition:

- X′: at 1.60 m from an ordinary berry, raw `approach` 0.9909–0.995 in every decision of the
  approach sequence, never masked; the child closes 1.60 → 0.24 m in five decisions.
- X′: the same child's raw `eat` at 1.40 m is 0.0040–0.0060. Eating is not what the organism
  proposes when food is visible; approaching is.
- HUNGRY-MOCHLING: the `eat` head is conditioned on retrieved episodic memory — a founder with
  its memories stripped drops from 0.686 to 0.000052 `eat` probability.

**Measured.** The body rules are the world's, not the creature's: hunger, energy, fatigue,
exhaustion gating are deterministic physiology the brain observes but cannot change.

**Unsupported.** That the organism prefers food *as food* at contact. At contact the validator
masks `approach`, the probability mass lands on `eat` (X′: raw 0.0060 → post-mask 0.8053,
E1b: raw ≤ 0.18 → post-mask 0.98), and the eat is accepted. The bite is the mask's choice.

## 2. Memory — what its own experience changes

**Measured (input→output).** Retrieved engrams are causally load-bearing for the eat decision:

- MEMORY-MECHANISM: flipping only the numeric `reward` field of retrieved eat engrams moves `eat`
  as much as flipping every outcome field; flipping only the status label moves it by exactly
  0.000000 across 160 rows.
- X′: 232 captured child eat decisions that retrieved a positive eating engram; replay error
  ≤ 5 × 10⁻⁵; flipping only the reward lowers `eat` in 223/232 rows, median |Δ| 0.813.

**Measured (behavioural, one layer up).** E1b: after one genuine meal, later eat decisions on
other food are more frequent, by count in 8/8 seeds and opportunity-adjusted in 4/8.

**Exploratory.** That the memory *causes* the later behaviour rather than merely correlating: the
read-only replay shows dependence on the recorded input, not that the engram was the only cause.
The E1b improvement survives opportunity adjustment in 4/8 seeds; in the other 4 the conversion
rate is not better than control, so "memory raises the rate" is not uniform.

**Not tested.** That memory improves *navigation* — that a creature remembers where food was and
goes there. Nobody has measured a remembered place being revisited for its food.

## 3. Place — what the world contributes without changing the creature

**Measured.** Where food is placed changes what happens, with no controller change:

- E1 (berry at the newborn's feet, regrowing at the birth spot): 167 meals vs 36 in the matched
  control; contact opportunities 1,005 vs 368; the newborn stops wandering (median distance from
  the nest 0.3–3.5 m vs 1.4–4.7 m). The predeclared rule returned "bootstraps feeding" for 2 of
  10 seeds and was overridden, with the rule's defect documented.
- E1b (one rooted, non-regrowing berry at the birth spot): 8/8 newborns eat it at tick 25–38.
- X′ (one berry 1.6 m away): 8/8 newborns walk to it and eat it at tick 28; 153 meals vs 29 in the
  matched control over 600 decisions.

**Measured.** The recorder shows what a place held without any claim about meaning: 249 meals in
the ecology window, 21 consumption cells, 15 of them shared, 201 of 249 meals at cells that had no
initial food, occupancy 7/10 seeds closer to the nest with the authored berry.

**Exploratory.** That the meal-count difference after X′ is memory-mediated rather than an energy
or trajectory artefact. The one authored meal raises energy at tick 28, changes where the child
goes, and writes an engram that demonstrably raises `eat` at contact. Those three consequences
cannot be apportioned with the arms that exist; the missing control is the same nutrition delivered
without the child's own eat action (a caretaker feed — excluded by design here).

**Unsupported.** That a persistent place makes the creature *better at finding food*. X′ has
fewer contact opportunities than its control (1,418 vs 1,694) yet more meals (153 vs 29); that is
consistent with a higher conversion at contact, not with better search.

## 4. Generation to generation

**Not tested in the ordinary game.** No mechanism in the current build lets a parent leave food at
a birth spot, cache it, or hand it to a child. The berry in E1/E1b/X′ was authored by *us*, not by
a creature, and the newborn's memory bank is genuinely empty at birth (NEWBORN-MEMORY-PROVENANCE;
verified again in the smoke run: `mem=0.0` at birth).

**Measured, in the narrow sense.** A newborn born into a world that contains an authored
opportunity eats it without any memory of its own before that meal, and the resulting positive
engram is written and later retrieved (E1b: retrieved on the next decision in 8/8 seeds; X′: 232
retrievals). So an environment prepared by one party can give a naive newborn its first experience
— but that party is the researcher's scenario, not the parent creature.

**Unsupported.** That a generation *transmits* an autobiographical memory, or that a parent's
choices shape a child's food environment. Neither exists in this build.

---

## 5. What the three studies together do and do not establish

| claim | category | evidence | limit |
| --- | --- | --- | --- |
| a newborn perceives food beyond its eating reach | measured | X′, 8 worlds, slot rank 7 at 1.60 m | one geometry, fixed direction |
| it approaches food beyond reach by its own actions | measured | X′, raw approach 0.99, distance 1.60→0.24 m | one deterministic sequence across seeds |
| it eats what it reached | measured | X′, tick 28, nutrition 0.40 | the bite is mask-selected |
| the meal writes a positive engram it later retrieves | measured | E1b 8/8 next decision; X′ 232 retrievals | retrieval ≠ understanding |
| its later eat decisions depend on that engram's reward | measured (input→output) | replay, 223/232 rows, median 0.813 | replay, not a lesion |
| a better-supplied place yields more meals | measured | E1, E1b, X′ | supply and trajectory confounded |
| it becomes a better forager | **unsupported** | no trajectory-matched arm | — |
| it learns a place | **not tested** | — | — |
| a parent leaves food for its child | **not tested in the ordinary game** | the authored berry is ours | — |
| culture, teaching, farming, tradition | **unsupported** | no measure exists | — |

## 6. The one-sentence reading

The organism brings an approach disposition and a contact rule; its own meals write memories that
demonstrably steer its next eat decision; and a place that holds food changes what it eats without
changing what it is — but nothing measured so far shows it becoming better at finding food, and
nothing shows one generation handing anything to the next except through the world we authored
for it.
