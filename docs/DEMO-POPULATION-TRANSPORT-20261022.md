# Two founders in the actual Godot game — 22 October 2026

The game can now run two independent frozen CPU controllers in one shared
habitat. Each has its own body, context, selector RNG, memory bank and history.
Local selection binds the camera, speech, touch and F1/F2/F3 inspection to a
stable actor ID. This completes the transport/view/continuation slice of the
[October 28 plan](DEMO-IMPLEMENTATION-20261028.md). Genetics, birth and the
feeding/play loop remain open.

![Actual two-founder runtime with the second creature selected](images/20261022-two-founders-science.png)

This is a genuine loopback-TCP capture of the trained controllers, seed 42,
layered habitat, paused after four decisions (1.6 simulated seconds). The science
panel describes `mochi-2`; both bodies are visible. No fixture, generated reply,
child or simulated inspector was substituted. It is an engineering checkpoint,
not the final family screenshot or evidence of subjective experience.

## Launch and inspect

From the repository root, after normal environment/checkpoint setup:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
.venv/bin/python -m mochi.terrarium.cli --offline --creatures 2
```

The default remains one creature. `--creatures 3` creates three founders, not
an offspring. `--headless` runs the same server without Godot. Use the toolbar
to select an actor, then F1 for current body/selection telemetry, F2 for that
actor's memories, and F3 for its bounded decision/write/consolidation history.
Speech goes to the selected actor; pointer touch targets the body actually hit
and must be in contact range. Object placement and pointing are shared.

Save/Load use population format 1.5 in population mode. A load stages the world,
every actor and metadata before committing; it restores partial-frame cadence,
context, selector RNG, memories, inspection buffers and the touch target. A
new presentation epoch prevents stale animation events after reset/load. Old
1.2–1.4 saves load as one primary individual, and loading a population save can
restore missing actor owners from the verified checkpoint. Use population mode
(`--creatures 2`) when opening a population save. The ordinary single-creature
session retains its existing 1.4 format. Population `--log-session` is explicitly
unsupported; the separate headless population preview still emits numeric
seven-part JSONL audits.

## Implementation and review

- [PopulationSession](../mochi/terrarium/population_session.py) adapts the actual
  shared-world runtime to the existing server. World physics/ecology advance
  once per microstep; all brains observe before rotating action commits.
- [Protocol](../mochi/terrarium/protocol.py) adds IPC 1.5 actor envelopes while
  keeping the top-level compatibility view bound to the primary actor. Legacy
  1.4 JSON omits the population list; an explicitly empty 1.5 list clears the UI.
- [Persistence](../mochi/terrarium/population_persistence.py) stores shared world
  state once and independent actor state separately. Checkpoint/configuration
  preflight also checks newly constructed owners.
- [Main frontend](../terrarium/scripts/main.gd) projects selected inspection
  data without changing the source snapshot or simulation. Panel headings show
  name and ID; model telemetry itself is preserved verbatim.

GLM via Vibe implemented backend helpers, the adapter, persistence and tests.
Codex reviewed and integrated it, including staging all cognition conversions,
preserving retrieved-memory inspection on load, normalizing SAY replay targets,
physical touch rejection and additional real-controller continuation checks.
Gemini via agy implemented rig lifecycle/selection/camera/projections and frontend
checks. Codex corrected null initial telemetry, removed a local `/tmp` fixture
dependency, cleared stale actor readings/dialogue, added all-panel identity,
fixed toolbar overflow and captured the actual runtime.

The malformed-metadata reproducer initially rejected a save after changing the
live world from tick 1 to tick 21. Staging metadata first fixes this; the regression
compares the whole serialized live state after each rejection. Actual controllers
also save mid-frame after actor-specific dialogue and continue identically across
six more decisions; only measured latency/timestamp fields are excluded.

## Validation and limits

The focused transport checks cover exact decision boundaries, partial-frame
physics, once-only world time, snapshots, reset, actor-targeted speech/touch,
unknown IDs, malformed-save atomicity, legacy migration, restored actor count,
real-controller continuation and loopback TCP acknowledgements. Godot checks
instantiate the scene with two/three rigs, select another actor immediately,
clear/remove actors, handle null initial telemetry and retain legacy input.
The toolbar check fails without text clipping and passes with it.

The extended existing visual harness completed **25 real TCP frames**, including
second-actor science and learning views, with no script errors. A fresh four-step
capture verifies the corrected toolbar and supplies the image above. Godot used
Mesa llvmpipe software rendering; the display's unsupported VSync-setting warning
is not a CPU-controller failure. The final complete suite passed **597 tests with four pre-existing expected
failures in 128.84 seconds**.

The longer unattended capture reaches tick 126 with depleted bodies. This agrees
with the earlier feeding limitation: correct transport and adequate CPU capacity
are not a playability result. Actors still do not perceive each other as bodies;
mutual perception/interaction, accessible food and a rewarding caretaker loop
come next, then real inheritance/birth. The F3 panel can obscure bodies near the
lower left; final presentation framing remains to be polished.

Local evidence stays under `artifacts/population-transport-20261022/` and the
original `/tmp/mochi-transport-20261022/` work area. Native provider exports remain
local and are not source artifacts.

## Harness lessons and allowance accounting

Vibe was pinned to `glm-5-3`, verified as `zai-glm-5-3` through Mistral. The first
invocation stopped at its cumulative token limit ($6.5124378 CLI estimate); the
first continuation hit the session's cumulative turn limit ($2.585563). After
raising the cumulative turn ceiling, the final invocation produced the runnable
adapter/tests, then was interrupted after a provider call stalled ($14.4403516
reported). This task totals **$23.5383524 estimated**, or **$30.360195** including
previous recorded Vibe harness work. Neither invoices nor remaining balance were
verified. No purchase, paid fallback, training or new scientific sweep ran.

Gemini's first attempt made more than 120 successful inspection calls without a
source edit and was interrupted with its trace preserved. A narrowed continuation
of the same conversation produced the source changes and checks. This is an
observed operational result, not a controlled capability or root-cause study.
A TCP test timeout ultimately came from waiting for a nonexistent `command`
field on pause ACKs; the protocol uses the sequence. The integrated test uses an
ephemeral port and matches ACK sequences. Keep task slices narrow, avoid repeated
whole-source discovery, and distinguish CLI ceilings/test errors from model limits.
