# E1b — first-meal contrast: does one genuine meal change later feeding? (2026-10-28)

**Status:** preregistered comparison, executed once. Protocol committed before any run:
`docs/FIRST-MEAL-CONTRAST-PROTOCOL-20261028.md`.
**Data:** `artifacts/first-meal-contrast-20261028/contrast.json`, packed traces
`artifacts/first-meal-contrast-20261028/traces/arm-{N,O,R}/seed-{82..89}.json.gz` (6.9 MB), harness
`harness/contrast.py` (collection) and `harness/analyze_contrast.py` (analysis).
**Frozen:** checkpoint `03b754aa…`, controller untouched, no caretaker command in any arm.

---

## 1. What the three arms are

One shared birth geometry: the child is born 3.5 m from the nest at (7.0, 12.5), which places the
nearest founder outside the 1.4 m eat and push reach. Only the world's food differs:

| arm | authored food at the birth spot | regrows |
| --- | --- | --- |
| **N** | nothing | — |
| **O** | one rooted `birth_food_1` (RED CIRCLE, 0.40) | no — consumption queues no replenishment |
| **R** | the same entity | yes, at its own origin — but only when the habitat was below its baseline population (see §6.8) |

The food is rooted, so the newborn's exploration-driven `push` cannot displace it or hand it to a
founder — the failure mode E1 diagnosed. Eight seeds (82–89), 1,200 decisions each, one run per
(seed, arm): 24 runs.

## 2. The first meal — measured, per arm

| seed | arm O: child ate the authored food | tick | raw `eat` at that row | first positive-engram retrieval |
| --- | --- | --- | --- | --- |
| 82 | yes | 28 | 0.0009 | 29 |
| 83 | yes | 25 | 0.1764 | 26 |
| 84 | yes | 25 | 0.1764 | 26 |
| 85 | yes | 29 | 0.0092 | 30 |
| 86 | yes | 36 | 0.0015 | 37 |
| 87 | yes | 29 | 0.0009 | 30 |
| 88 | yes | 26 | 0.0010 | 27 |
| 89 | yes | 38 | 0.0015 | 39 |

**8/8 seeds, and every one is a mask-selected meal** (raw `eat` ≤ 0.18, six of eight below 0.01).
The newborn was standing on the berry at birth, so the contact rule removed `approach` and the
remaining near-zero verbs decided the outcome. The meal is genuine — controller-sourced, executed,
nutritionally real — but it is **not** a preference expression, exactly as the protocol anticipated
and as E1 showed. In arm N there is no authored food at all, so no meal exists at birth (the child still
finds ambient food later — see §3). In arm R the same first meal happens at the same tick, then the
berry returns to the same spot.

The positive engram is retrieved on the very next decision in all eight seeds.

## 3. Later behaviour, with the support gone

Per seed, child's own genuine meals. "Unsupported" excludes the authored entity and its regrowth.

| seed | arm N meals | arm N opps | arm O unsupported meals | arm O opps after the meal | arm O rate | arm R unsupported meals | arm R opps | arm R rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 82 | 0 | 0 | 43 | 93 | 0.473 | 14 | 75 | 0.307 |
| 83 | 24 | 32 | 25 | 158 | 0.165 | 42 | 161 | 0.311 |
| 84 | 37 | 47 | 37 | 86 | 0.442 | 10 | 80 | 0.313 |
| 85 | 3 | 4 | 7 | 52 | 0.154 | 10 | 30 | 0.733 |
| 86 | 4 | 26 | 31 | 185 | 0.173 | 27 | 51 | 0.726 |
| 87 | 25 | 70 | 27 | 41 | 0.683 | 2 | 87 | 0.218 |
| 88 | 5 | 206 | 44 | 105 | 0.429 | 13 | 3 | 5.0 |
| 89 | 2 | 37 | 32 | 35 | 0.943 | 11 | 235 | 0.123 |

Rates are meals per ungated food-contact opportunity (`contact_is_food` at ≤ 0.25 m), computed over
the child's own rows from that arm's authored-meal tick onward (the same tick in O and R), so arms are
compared on the same ticks. In arm R the regrowth of the authored food returns with a `red_berry_*` id,
not the `birth_food_*` one, so "unsupported" is identified by the recorded geometry — a meal counts as
supported if its target sits within 5 mm of the authored coordinate as seen from the child — rather
than by id prefix. The
numerator counts every genuine meal in that window, including meals taken inside the validator's
1.4 m eat reach but outside the 0.25 m contact band, so a rate above 1 is possible and is not a
probability.

Other measured quantities, per seed and arm, are in `contrast.json`: meals ≥ 2 m from the birth spot
(O: 7–27), meals on a different perceptual cue (triangle herb; O: 4–44 in every seed), meals preceded
by an active `approach` (O: 0–15) versus opportunistic, energy start/end, exhaustion episodes and the
gated-decision share (O: 0.19–0.34; N: 0.19–0.75; R: 0.00–0.28). End-of-run energy in arm O is
0.05–0.97 and in arm N 0.02–0.97, so the survival difference is visible in five of eight seeds but not
in all of them.

## 4. The preregistered rule, applied mechanically

**Environmental facilitation** — supported only if arm R's raw meal count exceeds arm O's in a
majority of seeds. Measured: R > O in **3 of 8** seeds (83, 85, 86). **Not supported.** Renewable
support at the birth spot does not produce more meals than a single meal there.

**Episodic influence** — supported for a seed only if all four hold: (a) the newborn ate the authored
food; (b) the positive engram exists and is retrieved before a later eat decision; (c) the later
decision moves under the read-only reward flip; (d) the seed's unsupported meals-per-opportunity
exceeds the same seed's arm-N rate. Measured: (a) and (b) hold in 8/8; (c) holds in 8/8 (see §5);
(d) holds in **4 of 8** seeds — **86, 87, 88, 89**. Seeds 83, 84 and 85 have N's rate *above* O's
(0.75 vs 0.165, 0.787 vs 0.442, 0.75 vs 0.138), and seed 82 cannot be compared at all because arm N's
child recorded **zero** food-contact opportunities in 1,200 decisions. **Supported in 4/8 seeds.**

**Acquired skill** — requires episodic influence *plus*: improvement survives removal of the support
(O satisfies this by construction), is not explained by opportunity supply (rate not count), transfers
to a different cue in the same animal, and reproduces in at least half the seeds. On its face every
component is met: 4/8 seeds supported, 8/8 seeds convert at least one different-cue meal, 4/8 seeds
rate-supported, and unsupported meal counts rise over arm N in **8/8** seeds.

**The rule therefore returns "skill supported". This document does not adopt that label**, and §6
states why. Both the mechanical outcome and the refusal are recorded, as the earlier E1 override
required.

**Negative result** — arm O does improve over arm N in absolute terms (8/8), so the "one meal is not
enough" branch of the rule does not apply.

## 5. Read-only memory counterfactual

For every child decision in arm O where the proposed verb was `eat` and at least one eat-verb engram
was retrieved, the recorded model input was replayed with **only** the numeric `reward` field of
those engrams flipped (positive → 0, zero → 1.7). Everything else — batch, body state, caretaker
vector, memory count, order, cue, verb — stayed byte-identical.

- **1,109 rows** analysed.
- Replay fidelity: `own` reproduces the recorded live probabilities (checked per row against
  `selection_telemetry.raw_verb_probs`; e.g. 0.34179 vs 0.3418, 0.17255 vs 0.1726).
- **1,106 of 1,109 rows move by more than 0.01**; median |Δ| **0.948**, maximum **0.998**.
- Direction: the flip *lowers* `eat` in 802 rows (positive engrams were driving it up) and *raises* it
  in 307 rows (the only eat engram was a failure, flipped to a success).

So the later eat decisions demonstrably read the reward field of retrieved eat engrams. This is an
input→output dependence, not evidence of acquired competence — the same measurement the earlier
counterfactual made, on a larger and more saturated population.

## 6. Confound audit (why "skill" is refused)

This is the part that matters more than the verdict.

1. **The arms diverge from tick 23, not from the meal.** In arm O the berry is under the child at
   birth, so its *first* decision is a contact decision with `approach` masked; in arm N it is not.
   By the time the meal happens (tick 25–38) the two trajectories have already separated, and they
   keep separating. Every later number compares two different histories, not one history with and
   without a meal.
2. **The rate comparison has small, differently-composed denominators.** Arm N's opportunity
   populations are 0, 4, 26, 32, 37, 47, 70 and 206 rows. In the three seeds where N's rate exceeds
   O's, N converted 24/32, 37/47 and 3/4 — tiny samples whose contacts occurred in a food-poor world
   where the child rarely reached food at all. Rate-adjusted comparison does not fix that; it hides it.
3. **All eight first meals are mask-selected.** A meal produced as the largest of five near-zero
   residuals is weak evidence that the animal "chose" food. The protocol separated the two kinds of
   meal in advance; here 8/8 are the weak kind.
4. **The read-only counterfactual cannot separate memory use from learned skill.** It shows the
   decision *depends on* the retrieved reward value. Any policy that consults memory at all would
   show that, whether or not anything was learned beyond the engram's contents.
5. **Cue transfer is over-counted.** "Different cue" meals are meals on the ambient triangle herb,
   which every arm can reach from this birth spot. 8/8 seeds transfer, but arm N also eats that herb
   (24, 37, 25, 5, 2 meals and so on). Transfer here means "food of another cue exists and was eaten",
   not "the engram generalised".
6. **Seed 82 is vacuous for the rule's clause (d).** Arm N's child never came within 0.25 m of any
   food in 1,200 decisions. Comparing ratios against zero opportunities is not a comparison.
7. **Deviation from the protocol, disclosed (two of them).** First, §6(d) did not say *which* window to compare. This
   analysis uses a tick-matched window starting at the arm-O meal tick (implemented after the run, in
   the analysis only, no decisions re-collected). Using each seed's whole-run rate instead gives the
   same four supported seeds, so the choice does not drive the result, but it was decided post-hoc.
   Second, §5.5 required arm R's regrowth to be excluded from its "unsupported" count. The first
   implementation excluded only the `birth_food_*` id, and replenishment re-spawns with a
   `red_berry_*` id even at the authored origin, so R's "unsupported" numbers were too high. The
   analysis now identifies regrowth by recorded geometry (target within 5 mm of the authored
   coordinate as seen from the child). This changed R's numbers, not O's or N's, and therefore
   cannot have created the O-vs-N result; it is recorded here because it was a correction made after
   seeing the first numbers.

8. **Arm R's patch regrowth was gated by a habitat cap that has since been fixed.** The habitat
   replenishes a consumed food only while it holds fewer than 8 entities, and an authored berry is
   the 9th, so the patch regrew only when at least two of the baseline foods were also missing when
   its 4 s timer expired. That is a property of the world as it existed during the run, identical
   for every arm, and it does not touch the O-vs-N comparison — but it means arm R's "patch" was
   weaker than its name suggests. Regrowth demonstrably did happen: seven of the eight seeds record
   more than one meal at the authored coordinate (8, 7, 14, 11, 9, 16, 1, 17 meals for seeds
   82–89), and one entity can be eaten only once. The traces record decisions, not entity counts, so
   *how often* the cap delayed a regrowth cannot be measured from them. The runtime defect was found
   in the independent code review and fixed afterwards (`docs/PR24-25-RUNTIME-REVIEW-20261028.md`):
   authored food now carries its own slot. **The runs reported here predate that fix**; a repetition
   of arm R would be a better patch than the one that was measured, and any future R-vs-O claim
   should say so.

## 7. Verdict

**Established (measured).**
- In 8/8 seeds a newborn born beside one rooted berry eats it, controller-sourced and nutritionally
  real, at tick 25–38, with raw `eat` ≤ 0.18 — i.e. by contact-mask elimination, not preference.
- The resulting positive engram is retrieved on the next decision in 8/8 seeds.
- Later eat decisions depend on the retrieved reward value: flipping only that number moves the eat
  probability by more than 0.01 in 1,106 of 1,109 rows.
- Unsupported meal counts rise over the no-food arm in 8/8 seeds; the opportunity-adjusted rate rises
  in 4/8.
- Regrowth at the birth spot does **not** increase meals over a single meal (3/8).

**Exploratory.**
- Episodic influence: supported by the fixed rule in 4/8 seeds, and consistent with the
  counterfactual; not isolated from trajectory divergence.
- That the rate inversions in seeds 83–85 reflect food-poor contact populations rather than a real
  reversal is an interpretation, not a measurement.

**Unsupported / refused.**
- "Acquired skill". The rule returns it; §6 refuses it. A first meal produced by mask elimination, in
  a world the experiment itself changed at tick 23, does not licence that word.
- Any claim that the improvement is *caused* by the meal's memory. The design cannot separate the
  meal from the world change that made the meal possible.

**Not tested.**
- Whether a *preference-driven* first meal (raw `eat` ≥ 0.5, as in the pilot's herded condition) has a
  different later effect. Every meal here was mask-selected.
- Trajectory-matched control: an arm that gives the child the same early contact without nutrition
  (a zero-nutrition, edible-flagged or inedible object at the birth spot) would hold the trajectory
  fixed and isolate the meal. That is the cheapest decisive test and it was not run.
- Any cue generalisation in the sense that matters: an eat engram on one cue changing behaviour toward
  a different cue *at matched opportunity*.

## 8. Smallest evidence-based next step

Add one arm **X** to the same geometry: a rooted, **inedible** object at the birth spot with the same
radius and the same slot position, so the newborn's first decisions are contact-masked identically
but no meal and no positive engram can occur. If arm O's later rate still exceeds arm X's, the effect
is in the meal's memory; if it collapses to X's level, the effect was the trajectory, and the E1b
"episodic influence" reading is withdrawn. Seeds 82–89, 1,200 decisions, same rule, and the arm
declared before the run.
