# Two founders: feeding, peer perception and care display

This slice extends the [population transport](DEMO-POPULATION-TRANSPORT-20261022.md)
with reachable starter meals, regenerating food patches, real peer targets and a
small normal-view care card. Genetics, birth, inherited coats and a complete
family play loop remain pending. Research training and sweeps remain paused.

Launch on CPU:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  .venv/bin/python -m mochi.terrarium.cli --offline --creatures 2
```

Open the Godot project as described in the transport guide. Select either actor
in the toolbar. Normal view shows its actual energy, hunger, fatigue, motor/sleep
state and memory count, plus the next queued resource's regrowth time. F1/F2/F3
hide the card and inspect the selected actor. Placement/grabbing remains ordinary
world manipulation; the card sends no commands. A due resource blocked by the
world's eight-object capacity says “waiting for space”.

![Actual two-founder game with selected-actor care values](images/20261022-two-founders-care.png)

The screenshot is a real paused CPU session at decision 14 through loopback TCP
and Godot software rendering. No fixture, synthetic decision, speech or generated
inner narrative was used. The blue/mint coats and nearby berry positions are
**authored founder initial conditions**. These coats are not inherited. The image
is an engineering demo, not evidence of consciousness or typical behavior across
seeds. [Science view](images/20261022-two-founders-peer-science.png) shows the same
run with the second actor selected.

## Mechanism and review

- A peer is a derived position snapshot, kept separate from shared world objects.
  Perception excludes self and applies the ordinary range limit. Rounded bodies
  map to the existing circle category; rendered coat RGB maps deterministically
  through HSV to four existing color categories (near-neutral colors use yellow).
  There is no velocity slot. The frozen sensory encoder remains unchanged:
  semantic creature type, affordances, names and IDs are audit data, not tensors.
- Existing LOOK, APPROACH and RETREAT can target peers. EAT/PUSH reject against
  their non-edible/non-movable body affordances, execute WAIT and record rejection.
  There is no affection score, new social verb, collision mechanic or scripted
  social policy. Peer-directed proposals alone do not establish social cognition.
- Every physics microstep snapshots all peer positions before moving any body.
  Layered routes refresh when target geometry changes. Gaze and the selected
  science arc resolve actor rigs as well as world objects. Speech, decision,
  novelty, memory and audit paths share the peer-inclusive observation.
- Only multi-founder layered scenarios move the two existing berries near the
  founders and regrow consumed resources at their actual consumption positions
  after four simulated seconds. One-founder/flat scenarios retain the existing
  random ten-second replenishment. Queued resources now wait for capacity rather
  than disappearing when due; saved origins validate before restore and do not
  alias the input bundle.
- Numerical contact is shared by motor, validator, action masks, exploration and
  runtime working state. A 1e-9 absolute tolerance absorbs floating-point motor
  endpoints at 0.2500000000000001m. This is a runtime behavior correction; old
  recorded research trajectories are not retroactively reinterpreted.

## Attempts and limits

The first diagnostic reproduced prolonged APPROACH proposals at a stopped diagonal
motor endpoint. The strict contact comparison excluded exploration there. The
contact fix alone let the primary leave the nest at tick 5 instead of tick 18,
but did **not** prevent depletion in the original resource layout. Moving meals
nearby yielded genuine EAT at tick 2; random distant replenishment still failed
long-term feeding. Keeping resource patches local made repeated feeding possible.
This diagnoses world/controller integration; it is not a new training result.

With peers enabled, the 100-decision engineering regression records at least two
successful meals per founder and nonzero energy throughout, without caretaker
commands or policy overrides. A first 1,500-decision/600-simulated-second check
fed 113/122 meals, but the primary reached zero energy at tick 1358; neither slept.
That run preceded the moving-route review fix. Its failure is preserved. The final
run fed 116/124 meals, with primary depletion at tick 1467 (586.8 simulated
seconds), no observed sleep and both memory banks bounded at 50. Late samples
show the primary repeatedly choosing WAIT away from its feeding patch. This is
an observed failure, not an established explanation of its neural cause. Full
validation counts are recorded in the adjacent acceptance receipt.
Do not equate a prepared feeding scenario with a fun game, reliable sleep,
long-term self-maintenance or the planned ten-minute interactive family session.

GLM implemented peer perception/targeting and drafted focused checks through Vibe;
Gemini implemented the care card and Godot validator through agy. Codex diagnosed
contact/resource issues, reviewed and integrated both drafts, corrected save-test
metadata handling, moving routes, peer gaze and null card state, and executed
acceptance checks. GLM hit configured token ceilings twice; both workers are
stopped. No new purchase, fallback provider, training or GPU/service operation.

Evidence: [acceptance receipt](../artifacts/play-loop-20261022/acceptance.json),
[provider usage](../artifacts/play-loop-20261022/provider-receipt.json),
[final long run](../artifacts/play-loop-20261022/long-play.json),
[contact failure](../artifacts/play-loop-20261022/contact-before.txt),
[layered-route failure](../artifacts/play-loop-20261022/layered-peer-before.txt).
Scripts and bounded diagnostic summaries are in the same artifact directory;
native provider configs, account data and raw transcripts remain local.

Next: inherited genomes and birth, clear real event feedback and a pairing goal;
then deliberate interactive feeding/rest playtests and a reproducible family
screenshot. The late depletion/rest limitation stays open until measured again.
