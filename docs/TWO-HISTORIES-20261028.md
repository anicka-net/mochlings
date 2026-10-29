# Where the two histories meet: own experience, a place, and an inherited opportunity (2026-10-28)

**Status:** conceptual report. Every claim below is tagged `[measured]` or `[interpretation]`, and the
three cases are kept separate on purpose. Nothing in this document proposes a mechanic.

Evidence base, all with preregistered protocols and frozen controller `mvp-0.11`:
`docs/MEMORY-MECHANISM-20261027.md` (matched counterfactual), `docs/NEWBORN-STARTER-FOOD-20261028.md`
(E1), `docs/FIRST-MEAL-CONTRAST-20261028.md` (E1b), `docs/SPATIAL-HISTORY-20261028.md` (ecology run),
`docs/NEWBORN-MEMORY-PROVENANCE-20261027.md` (binding rule that an individual's bank contains only its
own experiences).

---

## 1. An individual benefiting from its own experience

What is measured: **the eat decision reads the numeric reward of the eat engrams it retrieves**.

- Matched counterfactual on 160 recorded rows: flipping only `reward` moves the eat probability about
  as much as flipping the whole outcome block (median |Δ| 0.111 positive cohort, 0.035 failure-only),
  while flipping only the `status` label does **exactly nothing** (max |Δ| 0.000000 in all 160 rows),
  cue identity moves it by 0.008 and retrieval order by 0.002. `[measured]`
- E1b: over 1,109 later eat decisions in arm O, flipping only the reward moved `eat` by more than 0.01
  in **1,106** rows (median |Δ| 0.948). `[measured]`

What is **not** measured: that this constitutes learning, skill, or an improvement in competence.

- E1: the newborn that ate the authored berry did not feed better afterwards than its matched control;
  the biggest apparent gains came from seeds where it never ate the berry. `[measured]`
- E1b: unsupported meal counts rise in 8/8 seeds over the no-food arm, and the opportunity-adjusted
  rate rises in 4/8, but the arms diverge at tick 23 — the meal is produced by contact-mask
  elimination, and the world change that produced it also changed the whole trajectory. `[measured]`
  The attribution of the rise to the meal's memory is `[interpretation]`, and §6 of the E1b document
  refuses the words "skill" and "learned".

So the honest position for case 1: **the organism's past is causally load-bearing for its next
decision, in a specific, local, measurable way (the reward field of a retrieved eat engram). Whether
that past makes it more competent is unresolved — E1b's cheapest decisive test (a trajectory-matched
inedible object arm) has not been run.**

## 2. An individual benefiting from a place

What is measured: **feeding concentrates at a small number of cells, and those cells are supply
points, not chosen places.**

- Six seeds × 600 decisions, no caretaker commands: 249 genuine meals in **21** cells; two cells
  (`[3,12]` and `[5,12]`) are in the top-5 of all six seeds; 15 of 21 meal cells were used by at least
  two distinct eaters; split-half top-5 agreement for meals has median Jaccard 1.00 (range 0.17–1.0).
  `[measured]`
- The mechanism is geometry: arrivals are **new entity ids at fixed coordinates** (`red_berry_3` at
  (5.0, 12.2), `red_berry_4` at (3.0, 12.2)) and no subject id ever appears in two different cells, so
  this is spawning, not food carried between places. Because the layered habitat regrows at the point
  of consumption, any eaten point becomes a permanent supply. Arrivals and meals coincide cell-for-cell
  (seed 81: 23/5/3 arrivals against 22/5/3 meals; seed 83: 27/20 against 28/21). `[measured]`
- 201 of 249 meals happened at cells that held no initial food; 0 meals happened anywhere that never
  had any supply. `[measured]`
- Changing the world moves occupancy without changing policy: the same ten seeds with and without the
  one authored E1 berry have a smaller median distance from the nest in 7 of 10 seeds (0.96 vs 2.79 in
  seed 81; 0.72 vs 4.69 in seed 88), with the controller frozen and identical in both arms. `[measured]`
  The reading that this is the patch holding the animal near the nest is `[interpretation]`.

What is **not** measured: preference for a place, memory of a place, or place-learning.

- The recorder holds no evidence that the animal returns *because* it ate there; meals and regrowth
  are the same event class in this world, so "meals explain regrowth" and "regrowth explains meals"
  cannot be separated. `[measured limitation]`
- A place's identity is set by world geometry, not by the organism: the same cells attract meals in
  every seed because the same coordinates spawn food in every seed. `[measured]`

## 3. Another individual inherits an opportunity, not a memory

What is measured: **an act by one individual can leave a standing opportunity for another, and the
second individual never receives any trace of the first one's experience.**

- E1: in 7 of 10 seeds the newborn's exploration-driven `push` displaced the authored berry ~1.2 m,
  landing it beside its sibling at 1.28 m, and a founder then ate it (8 of 10 seeds). The newborn's
  action handed a meal to another animal; the founder's behaviour was not modified by the newborn, and
  the newborn received nothing. `[measured]`
- The nest patch: because consumption regrows food at its own origin, meals eaten by the founders at
  the nest create a renewable supply there. In E1 the newborn took **145 of its 167** meals within 2 m
  of the nest (control: 8 of 36). The causal chain "founder meal → regrowth at that spot → later meal
  by the newborn" is `[interpretation]`, but it rests on a measured world rule and measured positions,
  and it transfers no engram: the newborn's bank contains only its own failed pushes and whatever it
  ate itself. `[measured]`
- E1b arm R: the child's own meal at tick 25 creates a patch that then feeds anyone who reaches it:
  1–17 further meals per seed at the authored coordinate (seed 84: 14, seed 89: 17, seed 88: 1).
  `[measured]`

What is **not** measured, and must not be claimed:

- **Teaching.** No actor adapts its behaviour to another's need or incompetence. The caretaker's
  `hand_feed` writes no memory and no reward to the child (`mochi/terrarium/care.py`), so it cannot
  teach neurally; founders never act toward the child. `[measured — code and traces]`
- **Cultural transmission / tradition.** One newborn per seed, no repeated generations, and no
  observation of another's action being copied. `[not tested]`
- **Farming / niche construction as intent.** The creature pushes food because the pointer and the
  mask leave `push` as the winner at contact; the world is what regrows the food. Calling that
  cultivation would be attributing intent to a regrowth rule. `[interpretation refused]`

The safe formulation is narrow and still interesting: **an opportunity can outlive the individual
that produced it, and can be used by an individual that inherits nothing else from it.** That is the
minimum requirement for niche construction to matter later; it is not evidence that it has happened.

## 4. What would move each case forward

| case | cheapest next test | what it would decide |
| --- | --- | --- |
| own experience | arm **X**: a rooted, inedible object at the birth spot, same geometry (E1b §8) | whether the meal's memory, rather than the diverged trajectory, explains the later rise |
| a place | a recorder-side query: for each meal, was the animal's previous decision an `approach` on that cell, and was the cell in its last 50 decisions? | whether any return is active rather than regrowth encounter |
| inherited opportunity | arm **Y**: the founders' access to the nest patch closed for the first 300 decisions of a run | whether the newborn's nest-cell meals actually depend on the founders' earlier meals |

None of these is implemented. Each needs its own preregistration, and arm X is the smallest.
