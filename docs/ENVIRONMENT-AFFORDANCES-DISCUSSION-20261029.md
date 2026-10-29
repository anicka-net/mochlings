# Three small environment affordances — discussion note (2026-10-29)

**Status: a note for discussion. Nothing here is implemented, authorised or scheduled.** No new
mechanics, no scripted tasks, no goals, no helping, teaching, cooperation or communication are added by
this document. It proposes opportunities for behaviour, not the behaviour itself.

What the 29 October audit and the failed-action study establish, and what they imply for world design:

- the creatures are not lazy; under `cozy-v2` they are *gated* (newborns spend 60–74 % of decisions
  immobilized), and `cozy-v3` cuts that without making them feed themselves;
- at contact, `APPROACH` is masked and the residual probability mass renormalises onto `EAT`, which then
  proposes eating a sibling (raw `eat` 0.0073 → post-mask 0.7823 in the verified trace);
- a rejected attempt is recorded honestly but stores `reward 0.0`; the status string never reaches the
  controller;
- `PUSH` is the **only** verb that changes another entity's position, and it currently pays a flat `+0.15`
  for any movable object — including pushing food away from the creature that wanted to eat it. It changes
  positions only: it cannot change navigation, occlusion or reach of any *other* entity (verified below).

So the largest structural gap is not "the world is too poor"; it is that the world rarely offers a
*reason* for a non-ingestive action to matter, and the model's contact-time behaviour is dominated by
mask renormalisation rather than preference. Each proposal below targets that gap with the smallest
possible world change.

---

## What the world actually supports — verified 2026-10-29 (correction)

An earlier draft of Proposal 1 assumed that an object can stand *between* a creature and its food, and that
pushing it aside opens a path. The implementation does not support that. Checked directly:

- **Navigation is static.** `HabitatTopology._build_adjacency_graph()` (`mochi/terrarium/topology.py:130`)
  builds the adjacency once, at construction, from `self.surfaces` and `self.connectors` — the authored
  ledges, floors and ramps. `find_path()` (`:190`) projects the start and target positions onto those
  surfaces (`find_surface_at`, `settle_position`) and runs Dijkstra over that fixed graph. **Entities never
  enter the graph.** A moved object cannot make any position unreachable.
- **There is no occlusion.** No line-of-sight, blocker or occlusion test exists anywhere in
  `mochi/perception/`; visibility is purely `distance <= max_distance` (15.0 m) plus the top-8-by-distance
  slot ordering (`SensoryEncoder.encode`). A moved object cannot hide or reveal anything.
- **There is no entity collision.** No creature-versus-entity or entity-versus-entity blocking exists in
  `mochi/terrarium/`; creatures follow waypoints from the static topology, and entities are only ever
  *targets*.
- **`PUSH` moves one object, and always away from the pusher.** `push_dir = (target.position -
  creature.position).normalized()`, so a creature cannot draw an object closer by pushing it; pushing food
  always increases its distance. Displacement is 1.2 m for CIRCLE/STAR, 0.5 m for SQUARE, 0.8 m otherwise
  (`mochi/terrarium/habitat.py`), then snapped onto the nearest surface projection by `settle_position`.
- **The only movable entities are also the only edible ones plus two toys.** Food (`red_berry`,
  `red_berry_2`, `green_herb`) is `is_movable=True`; `blue_star` and `wandering_mote` are movable toys;
  `yellow_rock`, `yellow_rock_2` and `nest` are `is_movable=False` (`mochi/core/entities.py`). There is no
  movable obstruction in the shipped world at all.

So four different claims must be kept apart, and only two of them are true today:

| claim | true in the current world? |
| --- | --- |
| PUSH **changes the position** of the pushed object | **yes** — and that changes that object's own distance, `rel_x`, `rel_y`, reach/contact/view status, and its distance-rank slot |
| PUSH changes the **visibility or reachability of another** object | **no** — no occlusion, no blockage; only the pushed object's own numbers move |
| PUSH changes the **navigable topology** | **no** — surfaces and connectors are static and entities are absent from the graph |
| an organism could **notice a causal relationship** between its push and a later opportunity | physically plausible *only through the pushed object's own position*, since nothing else changes; whether it notices is the open question the proposals are for |

This correction does not weaken the discussion, but it does remove the strongest version of it: the world
has no "blocked path" to open. What it has is that a creature can move food away from itself and can later
meet an object that is not where it remembers it.

---

## Proposal 1 — a moveable obstruction: **requires a mechanic that does not exist**

**Status: not available in the current world** (see the verified section above). As originally written this
proposal claimed a berry could sit behind a rock and that pushing the rock aside would open the path. Neither
half is true today: entities are not obstacles to navigation, and nothing occludes anything.

**What new physical possibilities would the world have to offer?** For the idea to mean anything, one of two
things would have to exist: entity-versus-creature blocking (so a rock in the way actually stops approach),
or occlusion in perception (so something behind a rock is not perceived or is perceived worse). Both are
missing, and each is a larger change than a new object: blocking needs a collision step in the motor path,
occlusion needs a line-of-sight test in the encoder plus a rule for what the creature perceives instead.

**Which existing perception and action channels could discover and use it?** If such a mechanic were added,
`PUSH` already exists and already displaces objects by 1.2 m (round) / 0.5 m (square), and distance ordering
already decides which slots the model sees. Nothing new would be needed on the action side; everything new
would be in the world's physics.

**What new experience could be stored in episodic memory?** "I pushed this and the thing behind it became
closer / could be touched" — an engram whose outcome carries a displacement plus a later successful
interaction. Note what the current memory format can and cannot carry: `outcome_delta` records
`displacement` and `nutrition_gained` but `EngramContent.to_vector()` projects only `delta_energy`,
`delta_hunger` and `reward` (see `docs/FAILED-ACTION-MEMORY-20261029.md`). Displacement is recorded and never
read, so the *instrumental* part of this experience would be invisible to the controller without a memory
change as well.

**What observable behaviour would distinguish adaptation from random action?** Pushes aimed at the blocking
object (not at food) followed by a path that opens, versus the same number of pushes scattered across movable
objects. Measure: pushes-at-obstruction per obstruction opportunity, and time from first obstruction contact to
first successful eat behind it. A random policy pushes the same objects; an adapting one concentrates pushes on
the one that changes access.

**Could this eventually create a meaningful reason to communicate?** Plausibly, and much later: a creature that
sees another blocked could draw attention to the obstruction. That must not be scripted now, and would have to
be measured by its effect on the listener's actions, not by how the words read.

**Honest verdict:** do not build this without a decision that adds physics. Building the object alone would
produce a new rock that the creature can push and that changes nothing, and any measured "improvement" after
it would be the measurement's artefact, not the affordance's.

## Proposal 2 — food that moves on ordinary world dynamics

**What new physical possibilities does the world offer?** A food whose position changes slowly on its own
(a drifting patch, or a berry that regrows at a different origin each time), so that eating requires
*interception* rather than arrival at a fixed coordinate.

**Which existing perception and action channels can discover and use it?** `APPROACH` plus repeated
perception; the working state already tracks `last_target_shape/colour` and contact. No new verb is
needed.

**What new experience could be stored in episodic memory?** "Food was here, then was there"; a memory
whose cue no longer matches a static place, i.e. the first experience that a remembered location can go
stale.

**What observable behaviour would distinguish adaptation from random action?** Approaches that follow the
food's current position rather than its remembered one; a measurable drop in approaches to empty
coordinates after a first miss, compared with a control in which food does not move. The discriminating
measure is *tracking*: distance to the moving food across consecutive decisions versus distance to the
same food held still.

**Could this eventually create a meaningful reason to communicate?** A moving resource is the classic
reason to share attention. As above: not now, and only measurable later.

## Proposal 3 — consequences of another creature's action, encounterable later

**What new physical possibilities does the world offer?** A pushed berry rolls and stays where it landed;
another creature can later encounter it. This is already physically true: `PUSH` displaces real entities and
`HabitatTopology.settle_position()` snaps the new position onto the nearest surface projection. That is a
position change *relative to* static surfaces, not a change *of* the topology (see the verified section above).
What no creature can do is *notice* that the object it meets is one it did not move.

**Which existing perception and action channels can discover and use it?** Perception of position change
and memory of own action. The missing piece is not a new channel but an observable trace: an entity at a
position the creature never created is the observable difference.

**What new experience could be stored in episodic memory?** "Food was not here before and is here now"
versus "I left food there" — two different episodic claims that the current 24-dim vector cannot tell
apart, because it stores cue and outcome but not provenance.

**What observable behaviour would distinguish adaptation from random action?** Approaches to a displaced
entity from the side it moved from versus approaches to untouched food; or eating an object that arrived
by another's action more readily than one it pushed itself. Note: the existing spatial history records
these events but **is not consulted by any decision path**, so this proposal would first need a
deliberate decision about whether provenance may enter perception at all.

**Could this eventually create a meaningful reason to communicate?** This is the proposal with the most
direct route to peer-to-peer speech: *"there is food over there, because I moved it"* is exactly the kind
of content that needs a listener. It is also the most dangerous to fake, so it stays last and smallest.

---

## What none of these do, and what would make them worthless

- None adds a task, a goal, a reward for cooperation, or a scripted helpful act.
- None changes the controller, the checkpoint, the masks or the vocabulary.
- A proposal is worthless if its measured behaviour is indistinguishable from the same number of the same
  verb applied to random objects. Each proposal above therefore names the discriminating measurement
  *before* anyone builds it, and a null result means the affordance did not create the opportunity it was
  supposed to.
- The cheapest first test for all three is the same: implement the physical possibility only, run the
  existing audit harness, and ask whether approach targets and push targets shift away from the current
  fixation pattern (`yellow_rock_2` took 2,498 approaches in one audit seed). If nothing shifts, the
  affordance is not being discovered, and adding memory or dialogue on top of it would be measuring our
  own script rather than the creature.
