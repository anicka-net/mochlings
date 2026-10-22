# Shared-world backend checkpoint — 22 October 2026

**Later same-day update:** [population transport/Godot/save integration](DEMO-POPULATION-TRANSPORT-20261022.md) is now implemented and verified. The text below records the earlier headless checkpoint.

Two actual frozen controllers now run headlessly in one habitat through
[`SharedWorldRuntime`](../mochi/terrarium/population.py), with separate
bodies, memories, contexts, action-selector RNGs and decision histories. The
normal Godot game still uses its legacy one-creature session. This is a backend
checkpoint toward the [October 28 demo](DEMO-IMPLEMENTATION-20261028.md), not
completion of the family game.

## Run and inspect

After the repository's normal environment/checkpoint setup, run from its root:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
.venv/bin/python -m mochi.terrarium.population \
  --seed 42 --actors 2 --steps 12 --audit-path /tmp/mochi-two-actors.jsonl
```

Use `--profile layered_habitat` for the layered world's physics; the default
flat profile is useful for matching the legacy baseline. `--actors 3` creates
three **founders** for capacity checks; it does not demonstrate birth. The
preview resolves the registered checkpoint locally and never substitutes
untrained weights. Offline environment variables prevent ancestor downloads.

Each JSONL line identifies an actor and decision tick and contains the seven
audit dimensions: shared world truth, that actor's observation, body before,
model input representations, proposed action, validated/executed action, and
outcome/body deltas. Model input records include the numerical sensory batch,
context tokens, selector RNG before selection, actual retrieved engrams and
selection probabilities. Simulator affordance truth stays in audit/validation
fields; the unchanged `SensoryEncoder` excludes it from learned inputs.

The measured seed-42, 12-step preview produced 24 actor records. At tick 3,
`mochi-2` proposed EAT on `yellow_rock`; validation executed WAIT with
`rejected_not_edible`, and experience processing wrote `eng_00000000`. At tick 4,
that actor retrieved this engram with similarity 0.9995. These are actual
computations and consequences; retrieval alone does not establish which input
caused the next action. Engram IDs are local to an actor's bank and must be
interpreted together with the actor ID.

## Ownership and stepping

- [`CognitionState`](../mochi/terrarium/cognition.py) owns brain/bank/appearance, cadence, utterance state and bounded
  decision/consolidation buffers. Legacy session attributes forward to its
  primary owner; save 1.4 and ordinary game behavior remain compatible.
- Habitat observation, action, motor, novelty and rest operations bind an explicit
  `CreatureState`. They never replace a global current/primary actor. Shared
  replenishment and wandering-mote motion run once per physics microstep.
- `SharedWorldRuntime` captures all observations and obtains all proposals before
  committing any action. Commit priority rotates by world tick. If two proposals
  target the last food item, only one consumes it; the other is rejected/audited.
- Physiology, working-state updates, experience writes and sleep consolidation
  belong to each actor. Shared day time and tick increment once. This first
  runtime requires a common cadence and starts at a decision boundary.
- Controller construction and individual cognition reset preserve ambient Torch
  RNG state. The legacy world-reset method still explicitly seeds Torch as before.
  Action selection uses each brain's separate selector RNG; stochastic speech is
  not exposed by the population preview.

GLM-5.3 through Vibe implemented cognition ownership in isolated commit `e953b73`.
Codex reviewed it, fixed individual-reset RNG isolation, implemented actor-explicit
habitat operations/shared stepping/audits, and ran the independent checks. Vibe
resolved `zai-glm-5-3` through Mistral, finished normally, and reported $2.297022
for this task. Including the previous checkpoint, cumulative CLI estimates are
$6.8218426; these are not a verified invoice or allowance balance. No purchase,
provider fallback, model fit or new research sweep ran.

## Verification and preliminary performance

- 192 physical snapshots match the pre-refactor baseline across two profiles and
  two seeds. Eight complete decision/save snapshots, including dialogue, match
  before/after cognition extraction, excluding timing and ambient Python RNG.
- Scripted-controller tests establish common pre-action observations, one-time
  resource consumption, rotating priority, actor-local memory/context/RNG,
  one-time ecology, independent sleep/consolidation and JSON audit fidelity.
  These scripted fixtures are not learned-policy measurements.
- Real-controller tests match a one-actor population against the legacy session's
  actions, bodies, working state, memory contents and decision histories for
  twelve steps. Two fresh two-controller populations replay identically.
- An individual-reset RNG regression failed before the fix and passed afterwards.
  One old dialogue test bypassed the session constructor; its fixture now creates
  the cognition owner while retaining its original word-history assertions.

Preliminary sequential measurements: Ryzen 7 PRO 4750G, 8 cores/16 logical CPUs,
Linux x86-64, Torch/MKL limited to two threads, 40 decisions per actor (about 16
simulated seconds), same seed/profile/checkpoint. Loading is excluded from the
wall-time rate; peak RSS includes loading. Audit construction is included; disk
logging and the Godot client are excluded. These do not certify the target laptop
or UI-latency gate.

| Active founders | Decisions/sec/actor | p95 brain decision (ms) | Peak process RSS (MiB) |
| --- | ---: | ---: | ---: |
| 1 | 39.42 | 24.26 | 984.8 |
| 2 | 19.68 | 24.38 | 1129.0 |
| 3 | 13.24 | 24.14 | 1242.1 |

Final combined local CPU/Godot regression suite: **575 passed, four expected
failures in 106.79 seconds**. Focused dialogue/cognition/population checks after
the fixture correction: 27 passed in 8.17 seconds.

## Open gates and next work

The default unattended flat-layout benchmark is not a playability success. After
40 ticks, the primary creature reaches zero energy in both the single- and
multi-creature runs. The second founder in the two-actor run feeds and retains
energy. Do not attribute the basic unattended feeding problem solely to the new
scheduler. Feeding opportunities, caretaker interaction and replenishment need
an actual play-loop check with accessible food for both creatures.

Next: actor envelopes and targeted commands, two Godot rigs/selection/inspector,
population save migration and deterministic continuation. Mutual creature
perception and creature-body interactions are pending; currently actors share
objects and consequences but do not perceive one another. Population reset/load,
async cadences, genetics/birth and the family screenshot remain unimplemented.
The existing single-creature save/IPC APIs are not population APIs. Restart the
headless preview to create a fresh population.
