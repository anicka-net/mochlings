# Design proposal: how a Mochling could acquire its first genuine skill (2026-10-27)

**Status:** proposal only. **Nothing here is implemented.** Each approach would need its own
authorisation, comparison against the frozen baseline and a versioned profile.
**Binding constraint:** `docs/NEWBORN-MEMORY-PROVENANCE-20261027.md` — no fabricated
autobiographical memory, ever.
**Evidence base:** `docs/HUNGRY-MOCHLING-20261027.md`, `docs/NEWBORN-SELF-FEEDING-20261027.md`,
`docs/FIRST-MEAL-FEASIBILITY-20261027.md`, `docs/MEMORY-MECHANISM-20261027.md`.

---

## 0. What the evidence says before comparing approaches

Three measured facts constrain the design space:

1. **The newborn can eat, but does not.** At 154 genuine food-contact opportunities the newborn's
   `eat` was the top unmasked verb in 4 (2.6 %); `retreat` won 124 times. Its eat probability is
   conditioned on retrieved memory, which is empty at birth.
2. **Contact is the binding precondition.** With food carried to its feet, every one of eight
   pilot seeds produced a genuine meal *on the first collected decision*, with no engram retrieved —
   the model itself preferred `eat` there (raw 0.969), and the contact rule's masking of `approach`
   only renormalised it to 0.9849. With the same caretaker activity and food released far away,
   seven contact opportunities and eight of eight seeds produced no meal at all, and all starved.
3. **A first meal does not bootstrap reliable feeding.** Over 1,500 decisions, 5 of 10 newborns ate
   at least once, 5 never did, and only the most prolific seed (17 meals) stayed ahead of its
   energy budget. Meals were mostly opportunistic, at food that regrew where the animal was.

So the practical question is not "how do we make it eat" — it is "what is the smallest honest
change that turns a reachable opportunity into something the *animal* owns".

## 1. Approach A — natural environmental scaffolding

**Idea.** Change the scenario/habitat, never the controller: give the newborn a real, discoverable
feeding opportunity at the moment it needs one. The cheapest concrete version is the one the pilot
already points at — an authored berry at the newborn's **birth position**, exactly like the berries
the scenario already places for the founders, plus (optionally) a nursery-side supply the founders
do not contest.

| criterion | assessment |
| --- | --- |
| **Scientific integrity** | High. No fabricated memory; every engram still corresponds to an executed action. Only world geometry changes. Risk: we are fitting the *environment* to the policy, so the finding becomes "this world lets this controller eat", which is true but narrow. |
| **Autonomy** | High — the creature still chooses the verb and the target. |
| **Scripted-behaviour risk** | Low for the action; medium for the outcome, because we decide where food is. Mitigated by a learning criterion that requires *later, unarranged* meals. |
| **Player comprehensibility** | High. A berry beside a newborn reads as nurture, not as machinery. |
| **Implementation complexity** | Low: scenario placement only, in the family preparation path. A versioned habitat/scenario profile (`family-v2`) keeps the old behaviour reproducible. |
| **Reproducibility / backward compatibility** | High — deterministic, and old saves keep their original profile. Must be a new profile name, not a silent change. |
| **Memories, saves, lineage** | None affected: no memory rule changes, no save-schema change beyond the profile tag; lineage untouched. |
| **How to show real learning** | (a) time-to-first-meal falls; (b) the engram is written by the animal's own action; (c) **the animal later eats food it was not given** (food the caretaker/scenario did not place); (d) the learned cue transfers, or at least the elevated `eat` survives when a different berry is within reach. Conditions (c) and (d) are what separate learning from reward delivery. |

## 2. Approach B — caretaker-assisted teaching

**Idea.** Let the player create a genuine opportunity: drag a berry to the newborn (the pilot's arm
A), or point at a distant berry so the contact mask releases `approach`. Caregiver help is recorded
as its own event and never merged into the creature's history.

| criterion | assessment |
| --- | --- |
| **Scientific integrity** | High *if* the caretaker contribution stays separately recorded — the eat is still controller-sourced and the engram is still earned. This is already true in the runtime (`caretaker_seq`, `care_events`, `source=controller`). |
| **Autonomy** | Medium — the caretaker decides where the opportunity is; the creature decides whether to take it. |
| **Scripted-behaviour risk** | **Medium-high.** A player can hold a berry under the animal indefinitely; that produces meals but demonstrates nothing about learning, and would look like teaching while being spatial hand-feeding. Needs an explicit "assisted" label in the UI and in the trace. |
| **Player comprehensibility** | High — dragging food to a baby is intuitive; the distinction to communicate is "you helped it find food, it still ate by itself". |
| **Implementation complexity** | Very low for the drag path (already exists); medium for a "teaching" affordance that shows the difference honestly (UI + telemetry). |
| **Reproducibility** | Low for human sessions (player-dependent); high for scripted harnesses (the pilot is exactly that). |
| **Memories, saves, lineage** | None; but the trace must keep assisted and unassisted meals separable forever. |
| **How to show real learning** | Same criteria as A, plus: meals **without** caretaker involvement must rise after teaching, and the ratio of assisted to unassisted meals must fall. If it does not fall, the player is feeding, not teaching. |

## 3. Approach C — innate feeding predisposition

**Idea.** A developmental or inherited **bias**, stored as a disposition (never as an engram): e.g.
a juvenile prior over verbs at food contact, or a maturational window in which `eat` is favoured.
This is an explicit controller change.

| criterion | assessment |
| --- | --- |
| **Scientific integrity** | Medium. It is honest only if the bias is generic, documented, versioned and compared against the frozen baseline — and if it is stored in its own field, distinguishable from episodic memory. The moment it is tuned until the animal eats, integrity is gone: we would have engineered the behaviour we claim to observe. |
| **Autonomy** | High — no caretaker needed. |
| **Scripted-behaviour risk** | **High.** An eat-specific bias is a scripted feeding policy with a developmental excuse. A *generic* juvenile prior (all verbs, or curiosity/hunger sensitivity) is defensible; "eat is 10× more likely" is not. |
| **Player comprehensibility** | Medium — invisible unless surfaced ("your Mochling is still learning to eat"). |
| **Implementation complexity** | Medium-high: controller change, new checkpoint-adjacent configuration, new baseline, plus a UI/inspection surface. |
| **Reproducibility / backward compatibility** | High technically, but the frozen baseline is **lost**: every previous finding would have to be re-established on the new baseline, and old saves would need the disposition field. |
| **Memories, saves, lineage** | New save field; lineage must carry the disposition explicitly; risk of confusion with memory unless the UI separates them. |
| **How to show real learning** | The bias must be shown to *enable* learning, not to replace it: time-to-first-meal falls, **but** the post-meal behaviour must still depend on the engram (the memory counterfactual of Part 4 is the control), and a bias-only animal with no positive engram must not outperform a biased animal that did eat. |

## 4. Recommendation: the smallest next experiment

**Do A, at the smallest possible scale, and only then consider B or C.**

The concrete next experiment (one variant, ten seeds, no controller change):

> **E1 — an authored berry at the newborn's birth position.**
> Same seed set (81–90 or a fresh disjoint set), same 500-decision length, same `cozy-v2` profile,
> with **no caretaker commands at all**. The only change: the family preparation places one real
> food entity at the child's spawn position at birth, as it already does for the founders.

Predeclared measurements: (1) first-meal rate and tick; (2) whether that meal is controller-sourced
and writes an engram; (3) **subsequent unassisted meals** — meals after the authored berry is
consumed, on food the scenario did not place there; (4) whether `eat` stays elevated for the learned
cue; (5) energy and exhaustion outcomes.

Why this one:

- It is the **cheapest** thing that could work, and the pilot says the precondition is exactly the
  missing piece. A berry at the birth position is the same intervention the pilot used, reduced to a
  single authored placement — no herding, no caretaker, no controller change.
- It tests the honest version of the question: can an *environment* alone turn a 2.6 % event into a
  first meal and, crucially, into something afterwards?
- Its failure mode is informative: if the newborn eats the authored berry and then never eats
  again, we have measured "one meal is not learning" cleanly, on ten seeds, without touching the
  controller or the memory rules.

**Not recommended first:** B (it demonstrates a mechanic we already know works, and its learning
claim depends on player behaviour we cannot control), and C (it discards the frozen baseline before
we know whether the environment alone suffices).

## 5. What would make any of these dishonest

- Placing food and calling the resulting meal "learning" without the unassisted-meal criterion.
- Giving the newborn a memory of eating so that the meal looks self-initiated.
- Changing the controller and reporting the change as a discovery about learning.
- Quoting the herded pilot's meals-per-opportunity as a natural feeding rate.
- Letting a caretaker's intervention be recorded as the creature's own action.
