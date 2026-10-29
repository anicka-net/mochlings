# Decision: newborn memory provenance

**Status:** decided, binding (product decision, Anička, 2026-10-27)
**Scope:** organism initialization, breeding, care actions, scenario authoring, research harnesses
**Implementation status:** no code change required — the runtime already behaves this way and a
regression test pins it (`tests/terrarium/test_family.py::test_delayed_birth_fires_once_with_truly_empty_child_history`)

---

## 1. Decision

A Mochling's episodic memory may contain **only experiences that this individual actually
underwent**, recorded by the runtime at the moment they happened.

A newborn Mochling begins life with an **empty episodic memory bank**. It never inherits,
copies, imitates or is seeded with another organism's engrams, and no engram may be created
for an action the organism did not itself execute against the simulated world.

This is a hard invariant, not a default that a scenario or a research harness may override
for convenience.

## 2. Why this is not negotiable

The episodic bank is the organism's *life history*. Its whole research value — and its value
as a creature — rests on the bank being a faithful record of what happened to it. Once an
engram can appear without a corresponding event, three things break at once:

1. **Measurement.** "This Mochling learned from experience" becomes unfalsifiable, because
   the experience may have been installed rather than lived.
2. **Lineage.** Generations differ by genome, body and environment. If they also differ by
   injected parental history, no behavioural difference can be attributed to inheritance.
3. **The organism itself.** A creature whose remembered childhood it never had is not an
   organism with a life; it is a character being narrated.

## 3. What the evidence actually shows

Measured on the frozen `mvp-0.11` controller, `cozy-v2` care profile, family scenario
(`docs/HUNGRY-MOCHLING-20261027.md`, traces in `artifacts/hungry-mochling-20261027/`):

- The newborn's bank holds **0 engrams at its first decision** (tick 23, ten seeds). Its
  first proposal is `push` on the nest, rejected (`rejected_not_movable`), and its **first
  engram is therefore a record of its own failure**, reward 0. This is provenance working.
- The founders' bank holds **2 successful-eat engrams before the observational period
  begins**. These are legitimate: at tick 23 the *controller itself* proposed `eat` on
  `red_berry_3`/`red_berry_4`, the simulation executed it, and the organism received real
  nutrition (0.40 / 0.45) and real reward (1.8 / 1.9), `executed_action.source = controller`
  — not `family`, i.e. not a ceremony. The authored scenario places berries next to the
  founders; it does not feed them.
- Consequently the difference between founders and newborns in the Hungry Mochling study is
  **a difference in lived history, not in installed data**. That is what makes the study's
  memory-dependence result interpretable at all.

## 4. Forbidden

- Injecting positive-eating engrams into a newborn at birth, as a permanent rule or as a
  research shortcut presented as a feature.
- Copying a parent's episodic memories into offspring and representing them as the child's
  own experience.
- Awarding a fabricated `eat` success, reward or nutrition (a scripted "eat" outcome with no
  executed `eat` action).
- Quietly altering the controller, selector, action vocabulary, reward function or the
  frozen checkpoint so that eating happens without being learned.
- Converting `hand_feed` into a neural `eat` action, or recording caretaker feeding as if
  the creature had eaten on its own.
- Any harness that writes engrams directly. Probes read; they do not write.

**Care is not eating.** `hand_feed` legitimately raises energy and is a player action with
its own recorded source. It teaches nothing, and the runtime must keep it distinguishable:
the audit records `executed_action.source`, and only `controller`-sourced actions may create
engrams. That separation is the honest answer to "why doesn't hand-feeding teach my
Mochling to eat?" — because it did not eat.

## 5. Permitted, with separate authorization

The following are legitimate design territory but are **not authorized by this decision** and
require their own proposal, comparison against the frozen baseline and Anna's approval:

- **Innate dispositions** — inherited or developmental biases (a prior over verbs, a
  proximity preference, a maturational schedule) that make a first successful meal more
  likely *without* asserting a past event. A predisposition is a property of the organism's
  present, not a fabricated memory of its past.
- **Teaching by a caretaker** — a player action that creates or demonstrates an opportunity
  so that the *creature* selects and executes the action itself. The learning must come from
  the creature's own executed action and real outcome; the caretaker's contribution is
  recorded as a distinct event, never merged into the creature's history.
- **Environmental scaffolding** — scenario and habitat design that makes a first genuine meal
  discoverable (accessible food, no peer occlusion, room to walk). No memory, no forced verb.

If any of these is built, it must satisfy §1: every engram in the bank still corresponds to
an executed action by that individual, and any inherited predisposition must be stored and
displayed as a disposition, in its own field, never as an engram.

## 6. How provenance is checked

The runtime already records enough to audit this, and the audit is the enforcement point:

- `outcome.memory_written` names the engram created at that boundary;
- `executed_action.source` distinguishes `controller` from `family`;
- the engram content carries the verb, target, outcome delta and the actor that acted.

An engram whose content cannot be traced to an executed action by the same actor is a
violation. Research harnesses inherit the same rule: they may *read* a bank, replay a
recorded input, or substitute memory **in a read-only counterfactual that is labelled as
such** — they may never write to a live organism.

## 7. Consequences

- **PR #22 (Hungry Mochling) is not blocked by this decision.** It merges on its technical
  review; the study itself obeys §1, including the counterfactual probe, which replays
  recorded inputs rather than injecting memories into a live creature.
- The product question raised by the study — "should a newborn start with the memory the
  founders get?" — is **answered no**. The honest alternatives are the three in §5, and the
  cheapest is discussed in `docs/FIRST-MEAL-DESIGN-20261027.md`.
- Any future save format, lineage record or breeding mechanic must preserve the distinction
  between *this organism's engrams* and *inherited dispositions*, or it violates this
  decision regardless of how it is labelled in the UI.
