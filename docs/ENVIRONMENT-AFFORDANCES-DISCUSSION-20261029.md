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
- `PUSH` is the **only** verb that can change the contact graph, and it currently pays a flat `+0.15` for
  any movable object — including pushing food away from the creature that wanted to eat it.

So the largest structural gap is not "the world is too poor"; it is that the world rarely offers a
*reason* for a non-ingestive action to matter, and the model's contact-time behaviour is dominated by
mask renormalisation rather than preference. Each proposal below targets that gap with the smallest
possible world change.

---

## Proposal 1 — a moveable obstruction

**What new physical possibilities does the world offer?** An object that sits between the creature and
something it needs (a berry tucked behind a rock, or a berry whose direct path is blocked), which can be
pushed aside to open the path.

**Which existing perception and action channels can discover and use it?** Nothing new is needed:
`PUSH` exists, occlusion and topology already shape `find_path`, and distance ordering already decides
which slots the model sees. The new fact is that pushing *changes which entities are reachable*, which is
observable through the same perception the creature already uses.

**What new experience could be stored in episodic memory?** "I pushed this and the thing behind it became
closer / could be touched" — an engram whose outcome is a displacement plus a later successful
interaction, i.e. the first genuine *instrumental* experience available to the architecture.

**What observable behaviour would distinguish adaptation from random action?** Pushes aimed at the
blocking object (not at food) followed by a path that opens, versus the same number of pushes scattered
uniformly across movable objects. Measure: pushes-at-obstruction per obstruction opportunity, and time
from first obstruction contact to first successful eat behind it. A random policy pushes the same
objects; an adapting one concentrates pushes on the one that changes access.

**Could this eventually create a meaningful reason to communicate?** Plausibly, and much later: a creature
that sees another blocked could draw attention to the obstruction. That must not be scripted now, and
would have to be measured by its effect on the listener's actions, not by how the words read.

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
another creature can later encounter it. This is already physically true (`PUSH` displaces real entities
and the world's topology settles them), but no creature can *notice* that the object it meets is one it
did not move.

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
