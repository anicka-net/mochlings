# Mochlings talk demo — implementation plan for 28 October 2026

**Status:** shared-world CPU runtime, actor transport, Godot selection/inspection and population saves implemented (22 October); mutual perception, reachable feeding/regrowth and care card implemented; minimal genetics/birth and a real family capture implemented; full caregiving/play-loop acceptance remains open. Anna requested a
second Mochling, breeding, inspectable mechanisms and a more engaging habitat.
The deliverable is a real screenshot for a talk on **Wednesday 28 October,
evening**, with the repository available for a closer look. New research fits
remain paused. Actual completed slices and harness checks are recorded in
`HARNESS-READINESS-20261021.md`, `DEMO-SHARED-WORLD-20261022.md` and
`DEMO-POPULATION-TRANSPORT-20261022.md`; remaining acceptance gates below stay open until
individually verified.

This supersedes the earlier one-creature-only demo proposal. Two creatures and
breeding are deliberately included in the requested design scope despite their
later position in the original roadmap. Existing CPU, subsystem, observation,
reproducibility and epistemic boundaries remain binding. This is a bounded demo
implementation, not completion of the research milestones for genomic neural
modulation, social cognition or reproduction.

## 1. Deliverable and player experience

**A small family in a living habitat, with a window into the mechanisms behind
one creature's actions.** Target a five-to-ten-minute playable loop:

1. Meet two visually distinct Mochlings. Select either and see its own body,
   perception and recent experience. Put down food/toys and rearrange the space.
2. Watch independent creatures approach objects, consume finite resources, push
   toys and rest. A shared world creates consequences: an object moved or eaten
   by one creature changes what is available to the other.
3. Care for both until the simulation's breeding conditions are met. A player
   action pairs them; the simulation validates it and records the birth.
4. Meet one offspring with inherited appearance and body traits, a new identity
   and its own empty experience history. Compare inherited traits with parents.
5. Pause on a genuine decision and inspect the perception → body/memory → model
   proposal → validated action → outcome chain. Save/reload that family.

Breeding is a transparent simulation mechanic, not a transformer claiming a
relationship or deciding to reproduce. Social attachment, affection and general
social understanding are not prerequisites and must not be fabricated.

### The screenshot

- Main area: two parents and one offspring in the existing painted habitat,
  with a visible food/toy interaction and a readable day/night state.
- Selected-creature inspector: identity/parents, body meters, actual perceived
  cues, one retrieved memory, all action-probability rows and the executed result.
- A short inheritance comparison: which visible/body traits came from which
  parent. Keep the initial screenshot free of raw tensor dumps and tiny text.
- A compact event strip: actual birth, interaction, memory-write or rest events,
  each with an actor and simulation time. No invented narrative thoughts.
- Capture from the runtime, not a generated mockup or a composited fictional
  interface. Preserve seed, save, checkpoint identity and capture settings.

Proposed slide framing: **“A small transformer controlling an embodied creature,
with physiological dynamics, experience memory and inherited variation.”** These
are inspectable computational mechanisms; subjective experience remains an open
question, not a conclusion from the screenshot.

## 2. Starting point and the main engineering risk

Baseline: merged main `3ac6a81`. It already has the painted habitat/rig, autonomous
CPU controller, finite objects and replenishment, body drives, night rest,
episodic memories, F1/F2/F3 inspectors and save/load. Default checkpoint remains
MVP-0.11; experimental dialogue stays optional.

The architecture is currently single-creature: `TerrariumSession` owns one
`brain`, `memory_bank`, appearance and cognition timer; `TerrariumHabitat` owns
one `creature_pos`, body, motor route, working state and sleep state. Protocol
`WorldState.mochling`, save format 1.4 and Godot's single `MochlingView` reflect
that ownership. Multi-creature support is the critical path. Do not instantiate
two sessions with separate worlds and describe that as cohabitation.

## 3. Backend contracts to establish first

### World and individual state

Introduce one authoritative world with shared entities, topology, caretaker,
replenishment and day clock, plus stable-ID creature runtimes. An individual owns:

- Position, body, physiology parameters, age and motor route/state.
- Brain/controller instance, episodic bank, working state and dialogue context.
- RNG state, cognition schedule, sleep/consolidation state and action-event IDs.
- Appearance/genome, parent IDs and a bounded decision/event history.

Use ordinary dataclasses/typed structures and the existing modules. Proposed new
modules are `mochi/terrarium/creature.py`, `genetics.py` and a small `events.py` if
needed; avoid a general ECS/framework rewrite. Extract ownership from `habitat.py`
and `session.py` incrementally, retaining the current one-creature entry point.
Never swap a shared global “current creature” around existing mutable state.

All individuals start with the same trained checkpoint. Begin with independent
controller instances for correctness. Measure two/three-creature CPU/RSS before
optimizing; physical sharing of immutable backbone weights is optional later.
Never share a mutable brain/context/bank between individuals.

### Deterministic world update

- Advance shared physics/day time once per world step, not once per creature.
  Advance each individual's body/motor/sleep state at its own explicit cadence.
- For due decisions, capture the common pre-action world snapshot; build each
  actor's limited observation and obtain its neural proposal independently.
- Validate/commit proposals in a deterministic rotating actor order. If two
  creatures target the same last food item, only one consumes it; record the
  other's actual rejection/no-op. Never apply an outcome twice.
- Give each actor a saved RNG stream derived deterministically from the world
  seed and stable ID. Audit existing uses of global Python/Torch RNGs; adding a
  sibling must not silently reseed another controller.
- Perception includes other creatures only through observable appearance,
  position and motion. Exclude self; do not expose hidden creature type labels,
  parent IDs, genomes, edible flags or desired actions to the learned controller.
- Validate physical interactions with other creatures explicitly. The first
  demo needs co-presence, shared-object consequences and safe contact, not newly
  trained social verbs. Do not script the neural policy to perform affection.

### Protocol, commands and saves

Propose IPC **1.5** and save format **1.5**. Final field names must be agreed in
the first implementation slice and used by all branches.

- `WorldState.mochlings`: stable-ID creature records; shared world fields remain
  shared. Temporarily retain `mochling` as the primary-creature compatibility view.
- Inspector data and event records carry `mochling_id`, timeline epoch and decision
  or event ID. The UI renders the selected ID; selection alone changes no world,
  body, controller, memory or RNG state.
- Existing caretaker commands gain explicit actor targeting where relevant
  (touch/speech). Object placement remains world-level. Omitted actor ID maps to
  the legacy primary creature; an explicit unknown ID is rejected.
- New validated pairing command contains two distinct parent IDs. It cannot
  directly supply a child's traits, energy or memories from the client.
- New saves contain every individual's state, scheduling/RNG, genome, lineage,
  memory and working/context data, plus shared world state and event counters.
  Migrate old 1.2–1.4 saves to one primary individual; preserve their appearance
  with a neutral founder genome. Never invent a second historical creature.
- Old frontend/server combinations negotiate or reject unsupported multi-creature
  commands clearly. Compatibility fields do not make an old client multi-aware.

## 4. Inspection that is understandable and faithful

Extend the existing panels; replace their single-creature assumptions rather
than adding a second, contradictory telemetry system.

**Normal view:** click a creature or its portrait; a compact panel shows body,
current activity, a recent event and lineage. Clear hover labels explain controls.

**Inspect view:** pause/step a selected decision and show:

1. What this creature could perceive, including limited range/occlusion.
2. Its body values before the decision and any resulting changes.
3. The actual retrieved engrams, retrieval scores and their recorded outcomes.
4. Model/checkpoint identity, complete raw/post-mask verb probabilities, target
   probabilities, exploration selection and proposed action.
5. Executed action/status and the resulting physical/physiological outcome.
6. A memory write or consolidation event when one actually occurred.

Bind these fields to **one immutable decision record** with an actor/time/epoch;
do not combine current body meters with an older probability trace. Name pre-
and post-action values. Preserve the seven existing audit dimensions and offer
raw numeric/token details as an advanced expansion, not the slide's default UI.

Probabilities and retrieved memories are evidence of computation, not a complete
causal explanation. A read-only memory-ablation comparison is stretch scope:
replay a cloned saved decision twice, first verifying unmodified replay, then
removing retrieved memory. Preserve all non-memory inputs and RNG; never alter
the running creature. Label it a conditional comparison. No attention-map-as-
explanation claim, invented inner monologue or new research sweep is required.

## 5. Minimal real genetics and breeding

Implement a small explicit genome; **do not average transformer weights**. Neural
adapter/IA³/FiLM inheritance is deferred. First-generation behavioral variation
comes through inherited body parameters that the unchanged controller observes.

Proposed first loci:

| Locus | Expressed effect | Bounds/contract |
| --- | --- | --- |
| Coat palette and pattern | Existing renderer's colors/pattern parameters | Curated compatible palettes; deterministic expression. |
| Ear/tail variation | Existing supported appearance controls | Verify painted rig actually expresses the chosen fields; drop ineffective loci. |
| Metabolic rate | Hunger/energy dynamics | Narrow range around baseline; no extreme or harmful phenotype. |
| Fatigue recovery | Recovery during genuine rest | Narrow range around baseline; same world/body boundary. |

Use two alleles per locus; sample one from each parent with the birth RNG. Define
numeric expression (bounded mean) and categorical expression explicitly. Save
parental allele provenance so inheritance can be inspected. Keep mutation **off
for the first talk scenario**; deterministic recombination already demonstrates
inheritance. A different phenotype must not be falsely labelled a newly evolved
cognitive capability. Measure that physiological loci actually change physiology
under matched conditions and that neutral values preserve the baseline.

Breeding rules for the initial demo:

- Two distinct eligible adults, adequate energy, low fatigue, nearby in the nest;
  explicit player pairing action and an inspectable unmet-condition message.
- Fixed world-owned delay and cooldown; no hidden mating model or dialogue gate.
  Family cap three active creatures for this demo, preventing unbounded births.
- Child gets a new ID/age/RNG, inherited genome and expression, baseline controller,
  separate body and **empty episodic/context history**. No copied parental memories.
- The birth event records parents, seed and inheritance. Start the child visibly
  smaller through a declared juvenile presentation scale; keep visual size and
  any physical footprint consistent. Persist age and growth state.
- Save/load must neither repeat a birth nor reset its cooldown. A pending birth
  has a stable identity. Reset returns to the specified founder scenario.

No trait should be called “kindness,” “wisdom” or “attachment” based on an authored
parameter. The first implementation is inspectable appearance/body inheritance.

## 6. Make something happen: a bounded play loop

Keep the current habitat and controller. Improve activity through usable world
conditions and feedback before adding another AI system:

- Two accessible feeding spots and a shared toy area; spatial placement gives
  the player a reason to rearrange objects without forcing a single outcome.
- Reuse replenishment so interaction does not stop when food is consumed. Surface
  availability and actual regrowth events clearly; validate quantities once.
- A small event timeline: first interaction, observed memory write, rest, birth.
  A lightweight checklist can invite trying these; it must listen to real events
  and never fabricate success or prescribe the creature's next neural action.
- A visible “ready to pair” affordance ties caring for both adults to a near-term
  goal; discovering the child's inherited traits supplies the payoff.
- Readable silhouettes, selection, motion, object contact and restrained sound/
  particles make causal events legible. No decorative hearts implying affection.
- A reproducible founder save and family save support quick resets and the talk
  capture. Disclose prepared initial conditions; do not present a curated scene
  as evidence of typical behavior or a successful scientific generalization test.

Implementation update (22 October): the [feeding/peer slice](DEMO-PLAY-LOOP-20261022.md)
adds real peer targets and prepared local food patches, plus selected-actor care
values in normal Godot view. That slice was partial E. The subsequent [family slice](DEMO-FAMILY-20261022.md)
implements D’s minimal inherited traits, delayed birth, lineage/save/reset and
actual family captures. Pairing is reachable in the explicit prepared
`--family-demo` scenario; uninterrupted care and the full interactive family
playtest remain unaccepted. The long-run depletion/rest
limitation is preserved in its acceptance artifacts.

Rest/pacing update (22–23 October): [cozy-v1 care profile](DEMO-REST-20261022.md)
adds explicit physiological rest, faithful proposal/execution presentation and
lower energy expenses. A matched saved-family scripted check reduced assisted
feeds from 218 to 11 over 600 simulated seconds; all three slept/consolidated.
Actual TCP/Godot capture and save continuation passed. This advances E; human
playability and learned self-maintenance remain unaccepted. Old saves keep their
legacy dynamics, and research fits remain paused.

## 7. Work packages and acceptance gates

Suggested module ownership below is provisional; model assignment is discussed
separately. Every slice gets a small reviewable PR and runnable checks.

| Package | Main files/interfaces | Done when |
| --- | --- | --- |
| A. Individual/world separation | `session.py`, `habitat.py`, proposed `creature.py`, existing physiology/memory | Legacy one-creature behavior remains reproducible; two independent bodies/brains/banks share one world; time/resources advance once. |
| B. Multi-creature transport and view | `protocol.py`, `persistence.py`, command parsing, `main.gd`, `terrarium_view.gd`, `mochling_view.gd`, camera | Two rigs move independently; selection/targeted input works; old saves migrate; two-actor save resumes deterministically. |
| C. Faithful inspection | Actor-scoped decision records, F1/F2/F3 scripts, UI controller | Selecting A never shows B's memories; pre/post values and probabilities belong to the selected decision; inspector does not change trajectories. |
| D. Genetics and birth | Proposed `genetics.py`, `appearance.py`, body parameter config, validated pairing, persistence | Deterministic inherited traits have real effects; distinct child has empty memories; eligibility/cap/cooldown hold; reload cannot duplicate birth. |
| E. Play loop and visual clarity | Existing replenishment/day cycle, typed events, Godot UI and art | Player can feed/rearrange/observe/rest/pair and inspect offspring; bounded activity continues; real events drive feedback. |
| F. Capture and repo tour | Existing `scripts/visual_harness.py`, demo saves/launcher, README guide | One reproducible family/inspector screenshot, full-resolution original plus slide-sized copy, documented launch and concise code/evidence links. |

Critical path: **A → B → D → F**. C starts after A's record contract; E's UI/art
work can proceed with fixtures while backend ownership remains isolated. Integrate
A before multiple agents edit session/habitat/persistence. One owner per shared
file area; agree protocol fixture first to prevent incompatible frontend guesses.

## 8. Validation and resource budget

Required checks are implementation gates, not resumed training experiments:

- Deterministic two/three-creature replay and save continuation; legacy save/load
  and one-creature baseline; isolation of memory, context, physiology and RNG.
- Simultaneous consumption/shared-object conflict, identity removal/selection,
  one-time replenishment, per-creature rest/consolidation and birth persistence.
- Genetic parent/allele bounds and neutral expression; mutation disabled; child
  history empty; non-neutral body loci demonstrate their declared effect.
- Perception/audit must contain no hidden affordance or lineage answer keys in
  neural inputs. Turning inspectors on/off must not change a trajectory.
- Real Godot checks for three rigs, selection, long inspector data, all verb rows,
  camera/toolbar fit and actual screenshot rendering. Keep existing CPU/Godot CI.
- Benchmark baseline, two and three active creatures on CPU. Target at least one
  cognitive decision/second/creature, responsive input while paused/running and
  under 4 GiB process RSS on the reference machine. Record the machine and p95
  decision/UI latency; the target is a gate, not a current measurement. Retain the
  existing faster cadence when it fits. No batching/weight-sharing rewrite until
  a measured failure justifies it; no GPU requirement or new heavy dependencies.
- Run a ten-minute family session, save/reload and reset; no state-crossing,
  duplicate birth, lost input or unbounded memory/event growth.

No budget for model training, paid fallback providers or new research evaluation
banks is introduced. Existing protected-bank statuses remain unchanged.

## 9. Calendar and scope control

Dates are proposed work targets, not confidence claims about unfinished code.

| Date | Integration target |
| --- | --- |
| 22 October | Freeze actor/protocol contracts; complete A's one-to-two state separation and decisive isolation tests. |
| 23 October | B: two visible autonomous creatures, selection, command routing, persistence; first CPU measurements. |
| 24 October | C: usable actor-specific decision inspector; begin D's genome/eligibility/birth implementation. |
| 25 October | D: real offspring/lineage/inheritance saved and inspectable; first complete family play loop. |
| 26 October | E: feedback/pacing, camera/composition, targeted art; human playtest and fixes. |
| 27 October | Freeze candidate; ten-minute run, restore test, final screenshot/save and repo-tour guide. |
| 28 October daytime | Reproduce capture, inspect slide readability, final corrections only; talk in evening. |

If behind, cut optional ablation UI, new environment art, sound, elaborate growth
and dialogue work first. Preserve two real agents, real inheritance, truthful
inspection and reproducible capture. If those cannot pass the gates, surface the
failure and revise the talk deliverable with Anna; never replace it with a mock
child or a simulated inspector. Hold a known-good one-creature screenshot/save
as recovery material, explicitly separate from the requested family target.

## 10. Model orchestration

Anna's stated preferences:

- **GLM through Vibe:** hard backend work such as actor ownership, deterministic
  stepping, persistence and genetics. Pin/check the live model/provider first;
  its route previously stopped working, so availability is not assumed.
- **Gemini through agy:** actual-screen visual inspection, Godot interaction and
  art direction; targeted game assets where generation is useful. Verify the
  available image-generation route and record source/model/prompt provenance.
  Build UI text and scientific values from code/data, never bake them into art.
- **Codex:** contract/specification, integration ownership, local reproduction,
  regression checks and triage. Keep shared-file changes serialized; visual work
  receives protocol fixtures so it can proceed without editing backend semantics.

Anna subsequently authorized these assignments and use of the existing Vibe
allowance. Harness identities, actual checks, task limits and first outcomes are
recorded in `HARNESS-READINESS-20261021.md`; actor envelopes and branch ownership
are in `DEMO-ACTOR-CONTRACT.md`. The selector component has passed Godot checks;
backend ownership work is in progress. No asset generation ran for these slices. Preserve existing
provider/spending/private-source boundaries; do not assume a working fallback or
export private data simply because a preferred route is unavailable.

## 11. Talk/repository handoff

Prepare one pinned runtime scenario, one actual screenshot and a short README
path to: architecture/actor ownership, a readable decision trace, a genome/lineage
example and reproduction instructions. Explain what is fixed neural computation,
what changes through body dynamics, what changes through experience memory, and
what is inherited. Generated assets supply appearance; they do not supply fake
behavioral evidence. Leave room in the talk for questions about artificial life
and experience without claiming that these mechanisms settle them.
