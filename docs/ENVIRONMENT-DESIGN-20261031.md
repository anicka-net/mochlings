# Environment design proposal — making episodic learning measurable (2026-10-31)

**Status:** proposal only. Nothing here is implemented, and nothing here should be read as a decision to
implement it. Anna reviews before any code.

**Why this document exists.** Five rounds of architecture experiments have now failed to distinguish an
episodic-binding module from a prior, and the corrected measurements
(`docs/BINDING-MODULE-CORRECTION-20261031.md`) locate the reason in the *data*, not only the architecture:

| measurement | value | consequence |
| --- | --- | --- |
| rows with a cue-matched success memory | 505 of 1,399 | positive class exists |
| success memories whose remembered cue is present on a **different** entity | 680 of 821 (83 %) | the positive class is appearance transfer, not object identity |
| memories whose remembered target is still present and are **rejections** | 3,970 | the failure class exists |
| memories whose remembered target is still present and are **successes** | **0** | a successful EAT consumes its target |
| matched entity class in positive rows | food 471 of 505 (93 %) | appearance predicts the answer |
| matched entity distance rank | median 3, nearest only 9.5 % | geometry predicts the answer |
| strict clean cue-transplant rows | **0** | the dataset cannot support the declared contrast |
| aggregate binding at a labelled slot | median 1.998 of a 2.0 cap | saturated in essentially every row |

The world as it stands produces *labels* (eat succeeded / eat failed) but not *experiences worth learning
from*: successes destroy their object, failures cluster on peers, and the appearance that was rewarded mostly
never reappears on a live object it could refer to again.

---

## 1. The design constraint, derived from the failure

An episode can only be learned from if the thing the creature remembers is **still there** when it matters.
That gives three requirements, and one prohibition:

1. **Persistent consequences.** A successful interaction must not annihilate its object, or must leave
   something behind at the same place that the creature can meet later.
2. **Balanced outcomes on live objects.** Both success and failure must be possible on objects whose
   remembered cue is present *at the time of the later decision*.
3. **A discoverable channel.** Whatever distinguishes a good from a bad instance must be either
   **perceptible** (appearance, position) or **inferable from the creature's own history** (its memory of
   having eaten or pushed that thing recently). Position is already in the neural input (`rel_x`, `rel_y`,
   `distance`, normalised by `max_distance = 15.0`), and the memory bank already stores the cue.
4. **PROHIBITION: no unknowable hidden state.** If outcome depends on a persistent object state, that state
   must be visible or reconstructible from the creature's available history. A benchmark in which the answer
   is a hidden simulator flag and the creature is scored on guessing it would be a scripted classification
   task wearing a game costume, and would teach us nothing about the organism.

The sharpest version of requirement 3, and the one that defeats the shortcut we actually observed: **the same
appearance must occur on two instances with different histories**, and the only thing distinguishing them must
be something the creature can perceive *or remember doing*. Identical-looking plants at different positions,
one of which this creature ate from recently. The appearance table cannot answer that; a memory bound to the
place can. That is the target capability, and it needs no perception change at all.

---

## 2. Current mechanics, verified in code (not assumed)

| mechanic | as implemented | source |
| --- | --- | --- |
| EAT success | nutrition added, reward `1.0 + 2·nutrition`, modulated by hunger (`0.25 + 0.75·hunger` in `mvp-0.11`), **entity deleted** | `mochi/sim/world.py:287`, `mochi/terrarium/habitat.py:957` |
| food regrowth | entity deleted, replenishment queued **at the original position** after 4.0 (origin-regrow) or 10.0 time units; returns with a **new id** | `habitat.py:824`, `:967` |
| EAT failure | rejected as `REJECTED_NOT_EDIBLE` / `REJECTED_OUT_OF_RANGE`; target must still exist | `mochi/actions/validator.py:96` |
| PUSH | target moves 0.8 world units **away from the creature**, clamped to bounds; flat reward +0.15; nothing else changes | `sim/world.py:303` |
| PUSH failure | `REJECTED_NOT_MOVABLE` (obstacles) / out of reach | `validator.py:124` |
| LOOK | heading set, entity marked inspected, reward +0.05 | `sim/world.py:283` |
| perception | shape, colour, `rel_x`, `rel_y`, `distance`; **no occlusion, no line-of-sight, no FOV test**; up to 8 nearest entities | `mochi/perception/encoder.py:91–100` |
| navigation | static surface adjacency + Dijkstra waypoints; **no dynamic obstruction, no collision, no obstacle blocking** | `mochi/terrarium/topology.py:190` |
| object state | none. An `Entity` has affordances and a position; it has no per-object state variable other than what the habitat mutates | `mochi/core/entities.py` |
| population | 1–3 actors in one habitat, each with its own brain, memory bank, body and RNG; peers are perceivable entities with no edible/movable affordances | `mochi/terrarium/population.py:224` |

Two things follow that must not be claimed in any design writeup:

- **PUSH cannot open a route.** The topology has no dynamic obstruction and perception has no occlusion, so
  moving a rock changes no reachability anywhere. Any claim that pushing clears a path would be false until
  occlusion or dynamic topology exists. (This is the same defect that falsified the movable-obstruction
  proposal in the negative-outcome work, #33.)
- **"Persistent object" today means a persistent position, not a persistent identity.** The replanted berry is
  a different entity with a different id, which is exactly why the current data has 0 cue-present *success*
  memories and why rejection memories mostly refer to peers.

---

## 3. Three designs

All three keep physics consistent, keep outcomes observable, add no scripted rewards beyond what the world
rule implies, and require no controller retraining to be *perceptible* by `mvp-0.11` (its input space is
shape, colour, relative position, distance — any new affordance must express itself through those, or through
memory).

### D1 — Depleting patches (identical appearance, position as the instance cue)

**1. World mechanics.** A patch is a plant at a fixed position with a **regrowth timer**. Eating a ripe patch
yields nutrition and sets it **depleted for 4.0 time units**; *the entity is not deleted*. While depleted it
looks **exactly like a ripe patch of the same appearance** but `is_edible = False` and nutrition 0. An EAT on
a depleted patch is rejected (`REJECTED_NOT_EDIBLE`) and the target remains. After the timer it becomes ripe
again, same entity, same id.

The point: two patches with the **same colour and shape** at different positions, one ripe and one depleted,
are both visible and both live. The only distinguishing information available to the organism is (a) their
positions, which it perceives, and (b) its own memory of having eaten at one of those positions recently,
which it may have stored.

**2. What the organism observes.** Unchanged channel: shape, colour, relative position, distance. Depletion
does not change appearance — that is deliberate. (A variant where depletion *is* visible is cheaper to learn
but reintroduces the appearance shortcut; it is listed as D1′ below.)

**3. Which actions interact.** EAT (ripe → success, depleted → rejection), APPROACH, RETREAT, LOOK, WAIT. PUSH
does nothing for a rooted patch (`is_movable = False`) — a useful control: an action that *fails* on an object
the creature remembers succeeding with.

**4. Genuine episodic memories produced.** With stable ids and un-consumed targets:
- *success at place P, appearance A, verb eat* — and P still exists afterwards;
- *rejection at place P, appearance A, verb eat* — where the remembered target is **present** (this
  population is currently 0 in the dataset);
- *rejection at place Q, appearance A, verb push* — same appearance, different verb, action-incongruent;
- repeated visits give *conflicting* memories on the same appearance at different positions.

**5. How positive and negative examples arise.** Both from the same rule, on the same class of object, in the
same session: eat a ripe patch (success), revisit it within 4 time units (failure), eat a different ripe patch
(success). The creature generates both without any schedule.

**6. Shortcuts the experiment must defeat.** "Green/red = food" (same appearance both states); "nearest object
is food" (both candidates adjacent); "eat is always good" (failures now occur on live objects); "the third
nearest is edible" (positions vary). And the appearance→sign table that beat us before: identical appearance,
different outcome, so the table cannot answer the question — only position plus the memory of what happened at
that position can.

**7. Held-out experiments that would demonstrate learning.**
- **H1 recency.** The creature eats at P at t0. At t0+2 (still depleted) present P (depleted) and Q (ripe,
  identical appearance, same distance). Measure choice. Prediction if memory binds: Q chosen above chance;
  appearance-only control C at chance.
- **H2 memory ablation.** Same geometry, remove the creature's memory of eating at P. Prediction: choice
  returns to chance. This is the causal test — a memory-blind model must not improve.
- **H3 action congruence.** P was rejected for `eat` but succeeded for `push` (or vice versa on a movable
  variant). Does the rejection generalise to the wrong verb? It should not.
- **H4 stale memory.** P regrows; the memory of eating at P is now wrong. Does the creature still avoid P?
  Avoidance would be the honest failure mode of memory, and measuring it matters as much as measuring success.

**8. Required changes.** Physics/world: one `ripe_until` field per food entity; the EAT branch must deplete
instead of delete; validator already rejects on `is_edible` so it needs no change; a tick-based restore.
Perception: **none**. Memory: none (ids are already stable; the audit's `target_id`-present statistic simply
starts counting rejections). UI: show ripe/empty distinctly to the *human* (it is not part of the creature's
input) and show the patch timer in the Science panel if useful.

**9. Can `mvp-0.11` use it without retraining?** Yes, in the only sense that matters: the affordance is
expressed entirely in channels the frozen brain already consumes (position, plus its own memory), and no new
input dimension is introduced. Whether the frozen brain *exploits* it is exactly what H1–H4 would measure, and
the answer may well be no — that is a legitimate result. No retraining is required or proposed.

**10. Interaction between Mochlings.** Already present, at zero cost: a patch depleted by A is depleted for B.
A and B want the same thing and one's action changes the other's outcome, without any scripted cooperation,
teaching or dialogue. This is the cheapest existing route to the "consequence visible to another organism"
requirement, and it needs no trace mechanic.

**D1′ (variant, not recommended first).** Depletion changes appearance (e.g. shape flips). Much easier to learn
and it makes the failure legible to a human, but a static appearance→outcome table solves it, which is the
shortcut that has been beating us for five rounds. Worth running *as the control condition* against D1: if the
creature only learns D1′ and not D1, that is the honest finding.

### D2 — Pushable stones with a structural consequence

**1. World mechanics.** Movable stones. Pushing a stone into the **nest zone** (topology already has zones:
`nest_nook`, `main_floor`, `topology.py:376–385`) counts it as stored. When ≥ 3 stones are inside the nest
zone, resting there costs less energy for the next N ticks (a real physiological effect, not a reward). Stones
stay where they are pushed; a stone pushed away from the nest gives only the flat +0.15 and no structural
credit.

**2. Observables.** Stones are toys with shape/colour; the nest zone is a region the creature can perceive
only through **geometry** (position relative to the zone), which is already in the input. The benefit is
delayed and physiological, which is observable to the creature only through its own body state later.

**3. Actions.** PUSH (the whole point), APPROACH (must move to the far side of the stone to push it toward the
nest), LOOK, WAIT. EAT fails on stones (they are not edible) — a clean rejection memory on a live object.

**4. Genuine memories.** *push success, stone, toward nest*; *push success, stone, away from nest (no benefit)*;
*push rejection* on an obstacle; *rest success after storing stones*; conflicting pushes of the same stone at
different positions.

**5. Positive and negative examples.** Both arise from the same verb on the same object class, differing only
in geometry relative to the zone. The immediate reward (+0.15) is identical in both cases, so the flat reward
cannot stand in for the structural one — a designed conflict between immediate and delayed value.

**6. Shortcuts to defeat.** "PUSH is always good" (flat reward identical either way); "the nearest object is
the target" (the right stone may be the second-nearest); "any stone works" (only nest-zone stones count).
Requires that the *delayed* benefit actually reaches the physiology, otherwise the design collapses into
"push anything".

**7. Held-out experiments.** H1: stone placed between creature and nest vs stone with nest behind the creature
(must approach the far side first). H2: 2 stones stored vs 1 — does the creature complete the set? H3: remove
the memory of a successful store; does behaviour degrade? H4: rest energy cost measured with 0/2/3 stones to
verify the physiological effect exists before any learning claim.

**8. Required changes.** Physics: stone–zone containment test (cheap), a per-actor "stored stones" count,
physiology hook for reduced rest expense. Perception: none (geometry only). Memory: none. UI: nest zone and
stored count visible to the human. **This design's benefit is mostly delayed and physiological, which makes it
much harder to measure than D1** and its reward signal weaker.

**9. Can `mvp-0.11` use it without retraining?** Partly. Geometry is in its input, so it can perceive the
setup; but the benefit only appears through physiology, and `mvp-0.11` has no mechanism that would connect a
delayed body-state change to a specific prior action without a memory that binds the action, the object and
the place. Likely usable-as-perceptible, unlikely to be exploited without the binding module — which is the
thing under test, so the design would confound architecture with environment.

**10. Interaction.** Strong: stones stay where they are pushed, so A's pushing changes what B encounters. A
nest built by A is a consequence B can meet. This is the most direct route to inter-organism consequences
without language.

### D3 — Trace-leaving interactions (consequence visible to another Mochling)

**1. World mechanics.** An interaction leaves a persistent mark on the object: an eaten patch becomes depleted
(with a *visible* worn appearance for other creatures, or the same appearance per D1), a pushed stone leaves a
track, a looked-at object is unchanged. The mark decays over a longer timer than regrowth.

**2. Observables.** The mark is an appearance change (shape or colour), so it is in the existing channel — and
that is also this design's weakness: appearance→outcome becomes learnable again.

**3. Actions.** EAT / PUSH / LOOK produce marks; marks change the outcome of a *later* interaction by another
actor (e.g. a patch depleted by A yields less nutrition for B even after it "regrows").

**4. Genuine memories.** *A's* memories are about A's own actions; *B's* memories are about a marked object B
has never interacted with. B's memory therefore cannot be about B's own action — it is about an object whose
history B did not cause. That is the interesting case: it forces the creature to represent an object's state,
not only its own history.

**5. Positive and negative examples.** Same appearance, different mark history: a fresh patch vs a patch
depleted-then-regrown after A (reduced nutrition). Both live, both visible, different outcomes.

**6. Shortcuts to defeat.** "Colour = nutrition" (if the mark is a colour, this is unavoidable — hence the mark
must be subtle and the base colour must appear in both conditions); "the nearest is edible" (both adjacent).

**7. Held-out experiments.** B meets an object A depleted; does B's choice depend on the mark rather than on
B's own history? Requires A's behaviour to be recorded so the causal chain is documented.

**8. Required changes.** Per-object mark state, decay timer, nutrition modulation, appearance mapping, UI
rendering for the human, and per-actor logging that keeps A's and B's memories separate. This is the largest
of the three changes and the only one that depends on multi-actor runs for its whole point.

**9. Can `mvp-0.11` use it without retraining?** Only if the mark is expressed in shape/colour. Nutrition
modulation is not perceivable by the frozen brain at all (it is not in the input), so the creature could not
learn the consequence without first learning the outcome through interaction and memory.

**10. Interaction.** This design *is* the interaction. It is also the furthest from being measurable with one
actor and the most expensive, so it belongs after D1.

---

## 4. Comparison

| | D1 patches | D2 stones | D3 traces |
| --- | --- | --- | --- |
| implementation cost | **smallest** (one field, one branch) | medium (zone logic, physiology hook) | largest (marks, decay, nutrition modulation, two-actor logging) |
| perception change | none | none | only if mark is not shape/colour |
| memory change | none | none | none, but needs per-actor separation audited |
| fixes "0 cue-present rejections" | **yes, directly** | yes (stones persist) | yes |
| defeats the appearance table | **yes** (identical appearance, position+memory) | partly (geometry) | weakly (mark is appearance) |
| immediate vs delayed value conflict | no | **yes** | yes |
| usable by `mvp-0.11` without retraining | yes (perceptible in existing channels) | partially | only via appearance |
| inter-organism consequences | **yes, free** (shared depletion) | strong | **is** the design |
| measurable with one actor | **yes** | yes | no |
| interesting to inhabit | yes — patches visibly empty and refill | yes — building a nest | yes — traces of another's presence |

---

## 5. Recommendation: D1 as the smallest useful first implementation

**Why D1 and not the others.** It is the only design that repairs the dataset defect that has invalidated the
last five measurement rounds, and it does so with the smallest possible change: keep the entity, add a
regrowth timer, deplete instead of delete. It needs no topology work, no occlusion, no physiology hook, no new
perception channel, and it is measurable with a single actor. It also happens to supply the inter-organism
consequence for free (a patch depleted by A is depleted for B), so D3's scientific goal partially arrives
without D3's cost. Its distinguishing channel is the one the frozen brain already has (position) plus the one
under test (memory of what happened there).

**The minimal first implementation**, listed as exactly what would change:

1. `Entity` (or a habitat-side map) gains `ripe_until: float | None`. No new affordance field is needed for
   perception; `is_edible` is already what the validator reads.
2. `habitat.py` EAT branch: instead of `del self.entities[...]` + `queue_replenishment`, set
   `ripe_until = tick + 4.0` (the existing origin-regrow delay), set the affordance's `is_edible` to False and
   nutrition to 0, **keep the entity and its id**.
3. A per-tick restore that flips it back when the timer expires, restituting the original nutrition.
4. Validator: **no change** (it already rejects not-edible, and the message already says so).
5. UI: ripe vs depleted rendered for the human; Science panel shows the patch timer. Not part of the
   creature's input.
6. Tests: depletion keeps the id; EAT on a depleted patch is rejected with `REJECTED_NOT_EDIBLE` and the
   entity survives; nutrition returns after the timer; replay/serialisation round-trips the timer; no change to
   `cozy-v2`/`cozy-v3` constants or to `mvp-0.11`.

Nothing in this list touches the controller, the checkpoint, the reward function, or the language.

**Falsification before any learning claim.** Run H4 (stale memory) and H2 (memory ablation) first, because they
can kill the design cheaply: if the creature's choice does not depend on its memory at all, D1's advantage over
D1′ disappears and the design must be revised before any expensive data collection.

---

## 6. What this proposal deliberately does not do

- It does not ask the creature to infer a hidden variable. Every outcome-relevant state is either visible or
  reconstructible from the creature's own history.
- It does not add a reward for "the right answer". Rewards remain the world's physical consequences.
- It does not script behaviour, dialogue, cooperation or teaching.
- It does not touch `mvp-0.11`, `cozy-v2` (default) or `cozy-v3` (opt-in, frozen).
- It does not claim PUSH can open routes, because nothing in the current world makes that true.
- It does not implement anything. The code changes in §5 are a proposal awaiting Anna's decision.

## 7. Open questions for Anna

1. Which design first — D1, or D1 with the D1′ variant as a declared control condition in the same run?
2. Is a 4.0-time-unit regrowth window the right depletion length, or should it be tuned to the creature's
   decision cadence (roughly 1–3 decisions per second)?
3. Should the first implementation ship as an opt-in research profile alongside `cozy-v3`, keeping the
   default world untouched?
4. Does the "same appearance, different history" population need to be *authored* into a scenario (like the
   starter-food and patch scenarios) for the first measurement, or should it arise from ordinary play?
