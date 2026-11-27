# A garden worth playing in: causal construction and artificial-life discovery

**Date:** 2026-11-27  
**Status:** Proposed, not implemented or empirically validated  
**Audience:** Neon and the Mochlings development swarm  
**Primary objective:** Make the game worth playing with the organisms we already have, without waiting for better neural controllers.

## 1. Problem and design hypothesis

Recent changes improve basic survival, family care, toys, genetic variation, feedback and presentation. Yet the owner reports that there is still very little to *do*: observing, feeding, petting and breeding are individually pleasant but do not yet constitute a compelling sustained play loop. Increasing the population to at least six is a parallel effort, not by itself a solution.

The working design hypothesis is that **player-authored environments with consequential, composable physical rules** can create enjoyable play even when the organisms have limited intelligence. The player should be able to form an intention, build something, observe an outcome, and revise the construction. Autonomous creatures should add uncertainty and individuality to that loop, rather than being required to solve sophisticated tasks before it becomes fun.

This is a product hypothesis, not a claim that the current models can discover arbitrary causal relationships, cooperate, understand instructions or learn new motor skills.

A secondary research opportunity follows naturally: player-built situations can become reproducible experiments in grounded behavior, episodic memory and generalization. Scientific questions should arise from play rather than making ordinary play a laboratory exercise.

## 2. Existing foundations and constraints

Sources in the repository: [README](../README.md), [AGENTS](../AGENTS.md), [first-five-minutes guide](HUMAN-PLAYTEST-GUIDE.md), [research methodology](../research/methodology.md), [population session](../mochi/terrarium/population_session.py), [protocol](../mochi/terrarium/protocol.py), and [PR #54](https://github.com/anicka-net/mochlings/pull/54).

The current family demo has a layered, side-view shared habitat, independent controllers, physiological drives, constrained actions, player movement of objects, persistence, real engrams, actor-specific diagnostics and CPU gameplay. The inspected population-session source already includes recent comfort petting and milestone work. PR #54 reports successful feeding, pairing and newborn feeding across its evaluated seeds; that result does not establish enjoyable play or competence in novel constructed environments.

Binding rules:

- No prompted pet/chatbot substitution, invented emotions, narrative action wrappers, hidden omniscient controller inputs, fake success events or scripted creature cooperation.
- World mechanisms may have explicitly authored deterministic physics and rules. They must be labeled as world mechanics, not learned intelligence.
- Player intervention and automatic mechanism effects must be distinguishable from creature proposals and executed actions in audit records. Preserve the existing seven-plane telemetry and actor identity boundaries.
- Keep the CPU-only, offline default runtime, deterministic seeds, validated typed commands and headless simulation. No external service, arbitrary scripting, engine migration, model fitting or new checkpoint promotion is needed for the initial slice.
- Preserve the existing family demo, save compatibility and research contracts; expose new construction as an opt-in sandbox initially.
- This is a proposal for a bounded gameplay investigation. It does not override AGENTS.md or the existing pause on model fits/new research sweeps. Escalate scope changes or actual research sweeps for approval.

## 3. Three complementary directions

### A. Garden as a living puzzle

Let the player shape the layered habitat rather than only interact with individual creatures. Use existing object placement/movement and garden systems where possible. Offer a small reusable palette: edible plants, resting places, barriers, and traversal elements supported by the actual movement system.

Example player intent: create a garden in which six residents can feed and rest independently without constant hand-feeding. A poor layout might concentrate traffic, place food too far from resting sites or exhaust renewable food. A better layout might distribute several renewable sources and shorten travel. These consequences must emerge from real world rules and actual validated behavior, not a hidden score or scripted success.

Useful feedback: visible food availability and regrowth, actual routes and consumption events, energy/fatigue trends and caretaker interventions. Let the player inspect details optionally; do not make a dashboard the main game.

**Hypothesis G1:** Players can make consequential layout choices using existing locomotion and feeding competence. A bounded comparison of matched layouts should reveal differences in observed travel, food access and assistance needs. If changing layout does not reliably affect these outcomes, the garden mechanic is not yet a useful puzzle.

Start with rearranging real existing objects. Add new traversal geometry only after checking whether navigation, collision and perception support it; never render a cosmetic bridge as if creatures can actually traverse it.

### B. Causal construction kit (recommended first priority)

Give the player a small collection of physical devices that can be connected. The interesting task is designing mechanisms, not issuing commands to the creatures. Begin with only two useful components:

| Component | Authored world behavior |
|---|---|
| Pressure plate | Occupancy in a defined physical region produces a boolean signal; deterministic debounce if needed. |
| Gate | A validated signal opens or closes an actual passage, respecting collision and safe closure. |

If dynamic gate geometry is not supportable without major navigation changes, substitute a **food dispenser** as the first actuator. It releases a bounded quantity of ordinary existing edible objects into a safe, accessible location, with visible stock/cooldown. Do not silently give food or physiological credit to a creature.

After the first slice is enjoyable, consider AND/OR junctions, a timer, toggle/latch, finite-stock dispensers, and moving platforms only where real traversal supports them. Each should expand the space of constructions, not just add a new button. No arbitrary player code is necessary.

**Concrete first play loop**

1. Place a plate on an accessible route used by the creatures; place a gate (or dispenser) elsewhere.
2. Connect them using a visible wire or connection editor. The player can manually test the signal while inspecting the actual world effect.
3. Unpause and watch an ordinary autonomous creature cross the plate. The mechanism responds to real occupancy.
4. Move the plate, redirect the gate/dispenser, or change the surrounding layout. Compare how often the device works and whether residents benefit.
5. Save the construction, reload it, and keep playing or share a reproducible layout privately.

The first useful construction must work without the creature knowing that a plate exists. It is the player's machine. For example, a plate on a well-used path triggers a small food delivery into a communal garden. The player can improve the placement based on real traffic rather than wait for a model to learn a switch.

Later constructions may use two plates to open a shared passage, a timer to coordinate a route, or a switch to enable a temporary toy. Simultaneous occupation is not evidence of intentional cooperation. Never block all access to food, rest or escape to induce a desired behavior; test challenges use optional resources and always retain a viable fallback path.

**Minimal interaction design:** placement preview, valid/invalid placement feedback, move/delete, connect/disconnect, manual test, visibly active signals, undo for construction edits where compatible with world history. In normal play, use simple visual feedback; keep signal traces and raw audit in science mode. No resource grind, tech tree, currency, mandatory quests or elaborate build economy in the pilot.

**Implementation boundary:** the simulator owns typed devices, occupancy, signals, actuator transitions and validation. The Godot client sends typed edits and displays authoritative state. Use stable world-side IDs for connections (not neural inputs). Resolve signal propagation deterministically on the simulation clock, preferably with a simple acyclic graph initially; reject cycles or unsupported links. Define tick ordering, edge/level triggering, cooldown, stock and safe placement explicitly. Persist the device graph and relevant runtime state (including pending timers if introduced), restore it reproducibly and provide legacy defaults. Device state may be visible to the player without being exposed as privileged neural input. Creature observations must remain physical cues permitted by the current perception contract.

**Hypothesis C1 (game design):** A player can construct, test and meaningfully improve a small working system with frozen current controllers, and wants to build another one. Falsifier: the outcome is independent of meaningful construction choices, or the activity is effectively debugging the simulation rather than playing.

**Hypothesis C2 (later science):** Some organisms may learn to repeat an action contingent on a device outcome. This is open, not required for C1. The current action vocabulary and memory representation may be insufficient. If so, record that limitation rather than train a shortcut or label ordinary repeated occupancy as discovery.

### C. Genetic collection and individual histories

Build on real inherited morphology, mutations and traits rather than adding a second parallel genetics system. Let the player name individuals, view parentage, compare siblings and retain a visual history of unusual variants. A family album or lightweight collection view should make it possible to recognize a descendant without reading numerical stats. Inspect existing lineage/collection/save support first and reuse it.

Example: a player has a favorite purple, reflective founder and wants to see whether its offspring inherit its appearance or expressed tendencies. Breeding must use the existing real prerequisites and inheritance, not a reward-generated cosmetic offspring.

**Hypothesis L1:** Legible lineage and real variation make the player care about particular individuals and return to see their descendants. Falsifier: individuals are interchangeable to the player, or most variation is cosmetic UI labeling without underlying inherited differences. Do not claim that acquired memories or learned skills are inherited unless separately demonstrated. Do not make rare traits an artificial loot-box grind.

## 4. A bounded pilot for Neon

Please inspect the actual integrated HEAD first, including the concurrent multi-creature work. Reuse existing primitives rather than duplicate recently merged work.

1. Audit available garden/object placement, collision/navigation, toy interactions, typed command transport, persistence and existing build UI. Record which primitives are usable as-is and choose gate or dispenser based on the cheapest *real* vertical slice.
2. Implement one opt-in construction sandbox: two device types, one link, real world-side effect, simple placement and wiring UI, one ready-to-edit example and a clear way to restart.
3. Demonstrate the full build–observe–revise loop with the current frozen family-demo controller. Do not make six-creature support a blocker: show it with the currently reliable population, then verify the larger population after its integration.
4. Report a runnable launch command, exact commit/checkpoint, screenshot or short capture of the real player interaction, known limitations, and a compact summary of tests. Stop there for human play. Do not launch five speculative implementation workstreams before someone has actually used the first device.

Suggested division only if helpful: one owner for world mechanics and tests, one for Godot interaction, integrator responsible for schema and persistence. Parallelize after agreeing on the small interface. This is not a request for a rewrite, a browser port or additional model training.

## 5. Acceptance gates and research design

### Engineering (initial slice)

- A player can place, connect, test, move and remove the two supported devices without editing files.
- At least one real autonomous traversal triggers the plate in a reproducible example; a separate manual test is clearly attributed. No forced approach or injected actor action to manufacture the demonstration.
- An actual world effect follows the connection; unlinking it prevents that effect under matched occupancy. Invalid commands and obstructed/safe closure cases are handled explicitly.
- Fixed-seed headless replay and save/load reproduce signals, device state and relevant transitions; actor memory and attribution remain correct. Legacy saves and the unmodified family demo continue to run.
- Existing CPU regression suites pass; measure decision throughput and memory for the old and new scenarios, with two and six creatures where supported. Report the actual hardware and numbers, not speculative guarantees.

### Player value (initial slice)

A short optional human playtest, not a compulsory report: can a player build a working contraption without needing an explanation of the research UI? Can they then change it to achieve a different result? Would they voluntarily build another? Observe what is confusing, repetitive or delightful. A single positive playtest is preliminary evidence, not proof of broad enjoyment. Automated test success is not a substitute.

### Subsequent scientific experiments (proposal only; run after approval)

For a claim of contingency learning, use pre-registered matched layouts and independent world seeds, randomized nonsemantic cues and slot order, identical checkpoints, and controlled exposure. Compare an active causal link with a yoked/noncontingent outcome schedule matched for resource opportunity, an unlinked sham, and a relocated or reversed contingency. Compare memory-enabled and disabled conditions where appropriate; preserve the methodology's untrained, simple learned and explicitly privileged baseline requirements. Record actual observation, action, outcome and memory retrieval, not speech as evidence of comprehension.

Candidate outcome: opportunity-normalized voluntary return to a previously encountered plate, time to re-engage after an outcome, adaptation when the causal relationship changes, and generalization to held-out layouts. Account for food proximity, occupancy frequency, novelty, innate navigation, satiation and exposure imbalance. A mere increase in crossings, incidental reward collection or a two-creature coincidence is not sufficient. If the current organisms cannot represent the relevant state or actions, report a negative feasibility result and keep the player-facing kit independent of it.

For the garden hypothesis, evaluate layout differences in assistance frequency, successful meals, travel cost and fatigue, alongside safety and resource balance; population size is a factor, not a proxy for fun. Use actor-level data nested within world seeds and distinguish player-guided outcomes from autonomous behavior.

Do not change the claim ledger to supported/established based on the proposal or on a visually convincing demonstration.

## 6. Success looks like this

The player opens the game, builds a little machine, watches a Mochling do something unexpected, moves a component and tries again. If the player becomes curious about why an individual behaves that way, the science panel is there.

The first release need not contain clever creatures. It needs a world in which the player's cleverness matters, and in which the creatures' actual behavior matters too.

**Priority:** one compelling causal-construction toy first; expand the garden and lineage collection only in response to what is genuinely fun. If the pilot is boring, document why and change direction rather than multiplying features.
