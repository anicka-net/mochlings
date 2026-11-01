# Garden experiment protocol H0–H6 (preregistered 2026-10-31)

Status: **preregistered, not run.** No garden data has been collected. Every number
below is a declared decision rule written *before* the run it governs. Any change to a
rule requires a dated amendment appended to this file before the affected run, with the
original rule left visible and scored as written.

Scope: the garden as built in `docs/GARDEN-20261031.md`. Frozen checkpoint
`mvp-0.11` (`03b754aa…`). CPU only. No retraining of any module is part of H0–H6.

---

## 0. Standing rules for this protocol

1. **The world is measured, not assumed.** Timing claims (regrowth, travel, drain) come
   from `artifacts/garden-20261031/calibration.json`, not from arithmetic guesses.
2. **Null is a result.** A prediction that fails is reported as failed. It is not
   re-described as "the effect is subtle" or "needs more seeds" unless the declared
   decision rule already says so.
3. **No seed replacement.** Seeds are declared here and are used exactly once. If a seed
   produces a degenerate run (e.g. the creature never moves), that is reported alongside
   the others, not swapped out.
4. **No privileged inputs.** The controller receives shape, colour, relative geometry,
   body state, its own outcomes and its own engrams. It never receives `entity_type`,
   `is_edible`, nutrition, ids or regrowth timers. Any harness that violates this is a
   bug, not a result.
5. **Behaviour vs mechanism are kept separate.** A probability shift is a behaviour
   measurement. It is not evidence of understanding, memory use or learning unless the
   ablation arm shows the choice depends on the manipulated quantity.
6. **Every measurement has a matched control.** The garden arm is always run against (a)
   the legacy world and (b) at least one ablation that removes the quantity under test.
7. **Nothing here authorises deployment.** Results do not license shipping any
   experimentally trained module.

Seeds: `{0, 1, 2, 3, 4}` for all arms unless a hypothesis narrows this explicitly.
Worlds: `flat_debug` (berries at (10.5, 6.5) and (13.0, 8.5)) and `layered_habitat`
(plants at (20.0, 3.5) and (28.0, 3.5), creature start (4.5, 12.2)).

---

## H0 — Mechanism replication (not a learning claim)

**Question.** Do the garden's mechanics behave as documented, under the real session
loop rather than the unit tests?

**Measurements.** For ≥ 200 harvest events across the five seeds and both profiles:

* fraction of EAT attempts on a ripe plant that succeed (expect 1.000);
* fraction of EAT attempts on a depleted plant rejected as `REJECTED_NOT_EDIBLE`
  (expect 1.000, and no other status);
* entity id and position identical before and after a harvest (expect 1.000);
* refill time after depletion, in simulated seconds, versus the configured 35.0
  (expect within one physics microstep, 0.05 s);
* nutrition delivered per harvest = 0.40 ± 1e-6; reward = 1.80 ± 1e-6;
* no replenishment-queue entries created by garden harvests (expect 0).

**Decision rule.** Any deviation is an implementation bug, reported as such; H1–H6 do not
run until H0 is exact.

**This is not evidence of anything about the creature.** It is a check that the world
does what the engineering document says.

---

## H1 — Does behaviour respond to depletion? (precondition)

**Question.** Does the creature's EAT behaviour differ between a ripe and a depleted
plant, with appearance held constant (`g2_hidden`)?

**Design.** The creature is placed at a fixed offset from a plant in each of two states,
identical in every neural input dimension (verified mechanically: encoded tensors
bit-identical, see acceptance test 24). Ten decisions are sampled per placement. Arms:

* `ripe` — plant has one portion;
* `depleted` — plant has zero portions, appearance unchanged.

**Primary statistic.** Difference in P(EAT proposed at that plant) between arms, with a
matched-pair design over placements.

**Prediction.** The frozen `mvp-0.11` brain is reactive and memoryless; it cannot see
ripeness in g2. **Predicted difference: 0.000.** A non-zero difference would mean some
channel other than the declared inputs is influencing the choice, which is a boundary
bug — not a discovery.

**Falsifier of the boundary claim.** Any measured difference > 0 in g2 (with bit-identical
encoded inputs) means the controller is reading state it should not be able to see.

**What this buys.** H1 is the epistemic floor: it establishes *by measurement* that in g2
the creature cannot know ripeness perceptually, so any later effect must come from
memory. It is not evidence of memory use.

---

## H2 — Memory ablation (falsification-first, the cheapest decisive test)

**Question.** Does the creature's choice depend on its memory at all?

**Design.** At a fixed world state (a depleted plant in g2, the creature at a fixed
offset), compare choice distributions under three memory conditions, with identical
world, seed, RNG state and placement:

* `bank_full` — the bank contains the creature's real engrams from the preceding run;
* `bank_empty` — bank cleared, everything else identical;
* `bank_shuffled` — bank contents permuted across timestamps (same count, same vectors,
  different pairing with the world's history).

**Primary statistic.** Total-variation distance between the proposed-action distributions
of `bank_full` vs `bank_empty` at the same observation; reported per placement, plus the
fraction of placements where the top-1 proposed target changes.

**Prediction (stated before running).** From
`docs/BINDING-MODULE-CORRECTION-20261031.md`: memory valence contributes weakly. Predicted
**0–15 % of placements change top-1**; the module's own measured contribution of a
remembered reward reverses sign in 50–75 % of transplanted cases. So the expected result
is **near-null**.

**Decision rule.** If `bank_full` vs `bank_empty` changes top-1 in < 5 % of placements,
the conclusion is: *"the creature's choice at a depleting plant does not depend on its
memory in this checkpoint"*. That conclusion invalidates the garden design's central
premise (that a persistent object plus memory gives the creature a reason to act
differently), and the design must be revised before any data collection on H3–H6.

**Why this is first.** If the choice does not depend on memory at all, the difference
between `g1_visible` and `g2_hidden` is moot: the creature would be reacting to appearance
alone, and D1 would have no advantage over a purely cosmetic garden. This is the single
cheapest test that can kill the design, so it runs before anything expensive.

---

## H3 — Revisit behaviour after depletion

**Question.** After harvesting a plant, does the creature return to it, and when?

**Design.** `g1_visible`, both plants ripe at start. Record, for each depletion event:
time to the next EAT attempt at the *same* plant; time to the next EAT attempt at the
*other* plant; the fraction of attempts within the regrowth interval (which must be
rejections) versus after it (which should be successes).

**Primary statistic.** Distribution of "time to first re-attempt at the depleted plant",
in simulated seconds, versus the regrowth interval 35.0.

**Prediction.** Because H2 is expected near-null, the predicted behaviour is mechanical:
the creature will re-attempt the depleted plant whenever its reactive policy brings it
back, regardless of the interval. Predicted **median re-attempt time 3–10 s**, i.e. mostly
*within* the interval, and **≥ 60 % of re-attempts rejected**.

**Decision rule.** If ≥ 60 % of re-attempts happen inside the interval and are rejected,
that measures *wasted action* — the creature spends decisions on a plant that cannot feed
it. This is the honest baseline the "reason to act" argument has to beat. It is not a
failure of the garden; it is the behaviour the garden exists to give the creature a
chance to improve on.

**Note.** This hypothesis does not assert improvement. It measures the starting point.

---

## H4 — Stale memory in the hidden-appearance condition

**Question.** In `g2_hidden`, does a remembered *"empty"* reduce EAT at the remembered
plant relative to an identical plant that was never emptied?

**Design.** Two plants, identical appearance, both depleted and then both refilled (so
both are actually ripe at test time) — with the creature having been rejected at plant A
before refill and never having visited plant B. Placement is matched in relative geometry
and body state. Compare P(EAT at A) vs P(EAT at B).

*This is the sharpest test available:* the appearance is identical, both plants are
actually ripe, the only difference is the creature's own history. If the memory carries
world state, A should be *less* likely to be attempted than B (stale "there was no fruit
here"). If the creature instead uses the memory of a *successful* harvest at A, A should
be *more* likely.

**Primary statistic.** Signed difference P(EAT at A) − P(EAT at B), with A/B assignment
counterbalanced across seeds to remove position bias.

**Prediction (stated before running).** Because retrieval follows geometry rather than
objects (measured: `identity-audit.json`), the engram that gets retrieved at A is whichever
matches the geometry, and because the memory's valence does not reliably follow the
remembered outcome, the expected signed difference is **0 ± 0.05**, i.e. the stale-memory
effect is predicted to be absent.

**Decision rule.** |difference| < 0.05 → "the creature does not use a remembered
depletion to avoid a plant"; reported as a null result, and the garden remains a
perceptual (g1) affordance rather than a memory affordance. |difference| ≥ 0.05 with the
sign *negative* (A avoided) is the first evidence that the garden gives memory a
behavioural role; it would justify a follow-up with more placements, not a claim of
learning.

**Confound declared now.** Position bias alone can produce a difference. The
counterbalancing is the control; per-seed values must be reported so a position artefact
is visible.

---

## H5 — Is the memory's effect positional or object-bound?

**Question.** When two identical plants sit at different positions, does a remembered
outcome attach to the position or to the object?

**Design.** Write a success engram at plant A. Then move the *plant entities* so that A's
position is occupied by plant B and B's position by plant A (an entity swap that preserves
appearance and geometry). Query choice at each position.

**Primary statistic.** Difference in P(EAT) between "position that had the remembered
success" and "position that did not", before and after the swap.

**Prediction.** From the identity audit (`instance_channel_exists = false`): the effect
follows **position**, not the entity. Predicted: no change in the position-level difference
after the swap (difference-in-differences ≈ 0).

**Decision rule.** If the effect follows position (Δ-in-Δ ≈ 0), the honest statement is:
*"the creature's memory of a plant is a memory of a place"*. That is consistent with
`docs/TWO-HISTORIES-20261028.md` and closes the "does it know *which* bush?" question for
this checkpoint.

**Why it matters for design.** If the design later needs "that one, not its twin", the
fix is in perception (something instance-like must be visible), not in the memory bank. A
hidden identity channel would be a privileged label and is prohibited.

---

## H6 — Ecological consequence: does the garden change viability?

**Question.** Does the presence of a depleting garden change the creature's energy
trajectory and exhaustion rate, compared to the legacy berry world?

**Design.** Both worlds, five seeds, 600 simulated seconds each, same starting body state
and placement policy (no intervention). Three arms: legacy berries, `g1_visible` garden,
`g2_hidden` garden.

**Primary statistics.** Body energy time series; number of exhaustion episodes; number of
successful harvests; nutrition per simulated second actually obtained; mean time between
harvests.

**Baseline measured before this protocol.** Legacy behaviour over 40.4 simulated seconds:
energy 0.550 → 0.000 (drain −0.01361/s), no exhaustion flag, no resting. The garden's
supply ceiling is 0.02286 nutrition/s (1.68× drain) if both plants are harvested promptly.

**Prediction.** Because H2 is expected near-null, the predicted number of successful
harvests in the garden arms is **not better than legacy**, and may be lower (the legacy
berry regrows in 4.0 s and a new entity appears at the origin, which the reactive policy
can stumble onto). Predicted: energy trajectories statistically indistinguishable.

**Decision rule.** If the garden arm is *not* better than legacy in nutrition obtained,
that is reported plainly: **the garden alone does not improve viability**. Its justification
is then not "the creature eats better" but "the world now produces experiences in which
the same object is present before and after an outcome" — a data-quality argument, not a
welfare argument. H6 must never be reported as a welfare improvement it did not measure.

---

## What would make the whole garden worth keeping

The garden is worth keeping if **any one** of the following is measured, in this order of
strength:

1. H4 shows a stale-memory effect with the correct sign (memory of an empty plant reduces
   attempts at that plant in an identical-appearance world).
2. H3 shows re-attempts clustering *after* the regrowth interval rather than uniformly
   inside it (the creature's timing is not merely mechanical).
3. H6 shows the garden arm obtaining more nutrition per simulated second than legacy with
   the same policy (viability, not learning).

If none is measured, the garden remains a playable affordance and a data-generation
instrument, and the write-up must say exactly that.

## What this protocol refuses to do

* It does not test "does the creature understand plants". Understanding is not measurable
  with this instrument.
* It does not use any privileged label to make the creature succeed.
* It does not tune behaviour toward a preferred outcome by adjusting the reward for
  revisits, adding a penalty for waste, or scripting food choice.
* It does not claim learning from a probability shift without the ablation arm that shows
  the choice depends on the manipulated quantity.
