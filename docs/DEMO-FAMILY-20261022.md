# A real inspectable Mochling family

The October 28 demo now has diploid coat/body inheritance, a validated player
pairing action, a delayed birth, and a genuinely new CPU-controlled child. This
is the bounded demo implementation, not completion of genomic neural modulation
or a claim about subjective experience. Research training and sweeps remain paused.

![Actual family, selected child and inherited traits](images/20261022-family-follow.png)

This is the real Godot client connected over TCP to three actual CPU controllers.
The smaller selected child has its own identity, body, model context and memory
bank. The panel displays parental allele origins and expressed factors. No
synthetic fixture, generated screenshot, invented thoughts or neural-action
substitution supplies this image. The world starts from explicitly **prepared
spatial conditions**; this is not a representative sample across seeds.

## Run the birth scenario

Start the backend from the repository with the locally installed checkpoint:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  .venv/bin/python -m mochi.terrarium.cli --offline --creatures 2 --family-demo --seed 42
```

Open `terrarium/project.godot` and run the scene (or `godot --path terrarium`).

1. Pause and press **Step** twice. In the measured seed-42 scenario both learned
   controllers approach and eat their ordinary berries, making the pair eligible.
2. Click **Pair Mochlings** in the normal-view family panel. Unmet conditions are
   shown if eligibility has changed; the client does not calculate or bypass them.
3. Advance twenty decisions with Step, or run for eight simulated seconds. One
   child appears in the nest. Select **Mochling 3** to inspect its parents, stage,
   actual body values and inherited alleles. At the birth boundary it has zero
   memories, empty model context and zero decisions.
4. Step again for the child's own neural proposal, validated action and recorded
   experience. F1/F2/F3 select that actor's actual telemetry, memories and learning
   record. Normal-view care/family cards hide while an inspector is open.
5. Save/reload the family. Reset removes the offspring and returns to the two
   founders; it does not turn the child into a historical founder.

`--family-demo` deliberately moves the two founders and existing meals into the
nest area; it changes no initial energy, hunger, fatigue, action or model output.
Without this flag, the established two-founder feeding layout remains in use.
`--creatures 3` still means three founders and immediately fills the population
cap; it is not a birth. The family scenario requires two founders.

For a reproducible paused starting point, the committed
[pending save](../artifacts/family-demo-20261022/pending-family.json) and
[newborn save](../artifacts/family-demo-20261022/newborn-family.json) can be passed
with `--load <path>` to the same backend command. The newborn save is before its
first decision. These game saves contain the actual context/RNG/memory state,
not just a picture. Their checkpoint identity must match the local installation;
saved checkpoint paths are provenance, while restoration uses the active verified
checkpoint. Follow the [transport guide](DEMO-POPULATION-TRANSPORT-20261022.md) for
installation and the [controls](playable_terrarium.md) for object placement.

## What is inherited

The genome has two alleles for each of four loci: base coat color, accent color,
metabolic-rate factor and fatigue-recovery factor. Birth selects one allele from
each parent, storing the parent ID, parental allele index and value. Mutation is
off. Each categorical coat color is expressed from an inherited allele; the
pattern seed is a deterministic combination of parental pattern seeds. Ear/tail
loci were omitted because their visible expression was not verified.

Numeric expression is the bounded mean, with factors limited to 0.9–1.1. In the
founder scenario the primary has 1.0 and the secondary 1.05, so the demonstrated
child has 1.025. These factors actually change physiological metabolism/recovery
from the baseline; they are not descriptive labels. Neutral factors preserve the
baseline exactly, and loading/resetting does not repeatedly multiply parameters.
Transformer weights are unchanged. No allele is labelled kindness, attachment,
wisdom or a new cognitive ability.

Founders start as adults at an authored age of 60 simulated seconds. The child
starts at age zero and uses a declared 0.65 juvenile presentation scale, with the
same scale applied to its peer-perception footprint. At age 60 it becomes an
adult of scale 1.0. This is a discrete presentation/growth rule; other movement
geometry is not scaled. Parent IDs, genomes and simulator affordance labels never
enter the neural sensory encoder.

## Pairing, persistence and review

Pairing requires distinct known adults, energy >= 0.65, hunger <= 0.6, fatigue <=
0.65, both inside the nest, separation <= 2.5m, available population capacity and
no pending birth/cooldown. Acceptance schedules a fixed eight-second world-owned
delay; parents walking away does not silently cancel it. The cap is three active
creatures and cooldown is 60 simulated seconds. These are authored simulation
rules. There is no learned mating decision or claim of social attachment.

The child is constructed from the same trained checkpoint on CPU, after all
existing actors complete the delivery boundary. It has independent mutable
owners and starts thinking at the next boundary. A local birth RNG, pending ID,
parental provenance, age/growth, cooldown, event ring and reset founders persist.
Save format/IPC remain 1.5 with additive family and lineage metadata. Old family-
less saves preserve their existing body parameters and appearance with explicitly
neutral legacy metadata; no child or ancestry is invented. Legacy bodies do not
display numerical inheritance claims, since their old custom parameters have no
recorded genetic origin.

GLM/Vibe implemented the backend and focused checks; Gemini/agy implemented the
family panel and frontend validator. Codex integrated and reviewed them. Negative regressions reproduced legacy
scale loss and acceptance of corrupted primary physiology. Fixes also cover
migration re-save/reset, same-parent allele forgery, checkpoint portability and
ancestor mismatch, reversed parent order, birth-position/identity handling,
command-specific errors, duplicate clicks and compact provenance layout. Validation rejects corrupt family state before live mutation.

## Evidence and remaining playability work

- Complete local CPU/Godot suite: **647 passed, 4 pre-existing xfailed**, 141.19s.
  Focused integrated review checks: 54 passed. New negative controls and exact
  acceptance details are in the [receipt](../artifacts/family-demo-20261022/acceptance.json).
- Real Godot pairing-button capture: pairing at 0.8 simulated seconds, birth at
  8.8, zero memories/context/decisions at birth, then three independent child
  decisions. [Birth image](images/20261022-family-newborn.png),
  [child science image](images/20261022-family-child-science.png).
- Headless three-controller CPU measurement on AMD Ryzen 7 PRO 4750G,
  Python 3.13.13, OMP/MKL 2 threads: 100 post-birth world steps in 8.51s,
  11.75 decisions/s per creature, per-actor p95 27.21–28.41ms,
  peak process RSS 1244.47 MiB. This measures this machine and decision workload;
  it does not certify UI input latency or performance on every four-core laptop.
- Unattended care is **not accepted**: during those 40 simulated seconds, one
  adult and the child reached zero energy; the child ate no meals. A separate
  ordinary food placement near the newborn produced PUSH/LOOK and no meal over
  twelve decisions. Moving its starting position away from the nest center also
  did not fix feeding over thirty decisions. These engineering diagnostics are
  preserved; they do not establish a neural cause or justify new training.

The standard-layout 100-decision feeding regression remains intact. The dedicated
family scenario makes breeding inspectable and reproducible; it does not make the
whole game fun by itself. Next work is a reliable, legible caregiving interaction
and a complete five-to-ten-minute interactive family playtest, including rest.
The failures above must remain visible when assessing that gate.

Caregiving update: [physical hand-feeding and its measured limits](DEMO-CARE-20261022.md)
now supplies a truthful assisted care interaction. Autonomous feeding and the
human family playtest remain open.

New family demos now use [cozy-v1 rest and care pacing](DEMO-REST-20261022.md).
Historical saves and measurements above keep their legacy dynamics.
