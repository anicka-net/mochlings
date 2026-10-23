# Nesting, a reversible collection, and independent exploration

The October 28 demo adds a visible, symbolic nesting ceremony, a frozen creature
collection, and manual camera movement. These are explicit world/player mechanics;
no learned mating, emotional attachment or subjective enjoyment is inferred.

Launch a fresh family with the standard CPU setup:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m mochi.terrarium.cli \
  --offline --creatures 2 --family-demo --seed 42
```

Pause, Reset, Step twice, then Pair Mochlings. During the eight simulated seconds
before birth, participating parents remain in place while a gentle nest/seed cue
shows progress. Their controllers continue proposing actions. The world executes
WAIT with `family_ceremony` status and `family` source, and assigns no experience
memory or reward to the overridden intent. F1/F3 retain the proposal and actual
execution separately. The new baby is a real independent CPU controller; cosmetic
birth cues follow the actual birth event. Pausing also pauses ceremony progress.
Old pending saves without the ceremony flag keep their original unforced delay.

Select a creature and use **Archive selected** in the family card. Confirming saves
and pauses that creature; **Collection** lists archived creatures with **Return**
buttons. Returning places the same saved creature near the nest with a stopped
motor and the current shared decision cadence. Its age, body, genome, name,
appearance, memories, context and action RNG are retained. Archived creatures do
not perceive, think, age or consume food. Controller weights are frozen shared
release artifacts, referenced by verified identity/hash instead of copied into
every creature record. This does not introduce learned individual weight changes.

Three creatures can be active. Archiving frees a slot; returning requires one.
The original first founder currently stays active because the save format uses it
as the canonical primary actor. Other founders and descendants can be archived,
including a parent of an active child, allowing further generations. Neither
archive nor return is allowed while a birth is pending. Release a creature from
the caretaker hand before archiving it.

Each successful archive/return writes a new, complete recovery save under
`saves/collections/collection-*.json` atomically **before** replacing live actor
owners. A write failure leaves active creatures and the collection unchanged.
Normal Ctrl+S saves include the collection too. To recover a particular snapshot,
launch with `--load saves/collections/<filename>.json`. There is no automatic
pruning or deletion. Loading a different world loads that world's collection;
cross-world importing is not implemented. Reset with an existing collection keeps
it and preserves lineage dependencies: founders return, and active descendants
join the frozen collection before the founder scenario resets.

Use **middle-mouse drag** or **arrow keys** to pan independently. **Z** returns to
following the selected creature; the existing follow/overview toggle remains.
Selecting another creature still changes its inspectors. Creatures outside the
camera continue simulating; camera movement itself sends no caretaker actions.

![Actual forming seed above the nest](images/20261023-nesting-midpoint.png)

![Actual frozen-child collection with a Return control](images/20261023-collection.png)

These are actual CPU/TCP/Godot captures. To inspect the saved collection immediately,
add `--load artifacts/family-play-20261023/archived-child-family.json` to the launch
command. Open Collection and Return Zaemuzu. The corresponding returned-family save
is `artifacts/family-play-20261023/family-play.json`. Both are paused.

Validation: **679 passed, 4 pre-existing xfailed** in164.73s, with final focused
archive/UI15passed and camera-cleanup1passed. Actual Godot checks covered paused
progress, birth, archive/save/return, independent camera and projection accuracy.
[Acceptance and limits](../artifacts/family-play-20261023/acceptance.json) and
[attempts/learnings](../artifacts/family-play-20261023/NOTES.md) retain the evidence.
Gemini supplied the visual/camera draft; Codex implemented the backend/collection,
reviewed and corrected integration and captured the real client. Human playtesting
for pacing and appeal remains open.
