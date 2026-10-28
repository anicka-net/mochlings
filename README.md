# Project Mochi

A breedable tiny-transformer artificial-life game inspired by *Creatures* (1996).

> **Status:** MVP-0 through MVP-0.13 implemented  
> Embodied tiny-Transformer controller, grounded non-linguistic perception, autonomous biological physiology, constrained affordance actions, deterministic simulation, scientific 7-dimension audit telemetry, episodic memory bank (`EngramMemoryBank`), frozen-ancestor sensorimotor grounding benchmark, and multi-level layered artificial-life habitat (`mochi-terrarium` with scrolling camera and side-view continuous locomotion), and a deterministic day/night circadian cycle with sleep-gated memory consolidation.

---

The painted habitat, profile creature rig, follow camera, and opt-in science panels
are integrated with the caretaker dialogue work. See the
[latest consolidation record](docs/INTEGRATION-20261021.md),
[October 28 implementation plan](docs/DEMO-IMPLEMENTATION-20261028.md), and
[terrarium controls](docs/playable_terrarium.md).

A prepared two-founder scenario now supports real inherited traits, a delayed
birth and an independently controlled offspring. See the
[family demo guide and actual screenshot](docs/DEMO-FAMILY-20261022.md).
[Nesting, a reversible creature collection and free camera](docs/DEMO-FAMILY-PLAY-20261023.md)
make the family demo playable beyond its first birth.
[Physical caretaker feeding](docs/DEMO-CARE-20261022.md) now supports assisted care
with separate receipts and an actual mouse/F6 capture. [Rest and relaxed care pacing](docs/DEMO-REST-20261022.md) add an explicit body
reflex and a calmer demo profile. [Nonlethal energy exhaustion](docs/EXHAUSTION-20261026.md)
in the `cozy-v2` care profile makes a body at zero energy stop acting and recover
slowly on its own instead of walking on empty; hand-feeding rescues it immediately.
Autonomous self-maintenance and the human playtest remain open.

## Scientific Research Portal

Project Mochi maintains an empirical research directory governed by explicit epistemic invariants:
- **[Research Portal](research/README.md):** Scientific entry point, core questions, and roadmap.
- **[Project History](docs/PROJECT_HISTORY.md):** Attempts, negative results, corrections, and lessons across the full recorded project.
- **[Research Methodology & Invariants](research/methodology.md):** Trust boundaries, baseline honesty, and split rules.
- **[Living Claim Ledger](research/claims.md):** Status, scope, evidence, and falsification criteria for all project claims.
- **[MVP-0.12 Layered Habitat Report](research/milestones/mvp-0.12-layered-habitat.md):** Architectural design, topology specifications, and empirical validation of multi-elevation habitat.
- **[MVP-0.6 Grounding Report](research/milestones/mvp-0.6-grounding.md):** Empirical evaluation of frozen-ancestor grounding vs. shallow MLP baselines.

---

## 1. Prime Directive

A Mochling is an autonomous artificial organism governed by grounded perception, physiological state machines, and embodied action controllers. It is **never a prompted chatbot** or an LLM role-playing as a pet via system prompts.

---

## 2. Quickstart

### Prerequisites
- Python >= 3.10
- PyTorch >= 2.10.0
- NumPy >= 1.24
- Pydantic >= 2.0
- Transformers >= 4.40
- Safetensors >= 0.4
- Hugging Face Hub >= 0.25
- Pytest (for running tests)

### Environment Setup
Using `uv` (recommended) or virtual environment:
```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Or using standard `pip`:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Experimental dialogue checkpoint

The opt-in `dialogue-20261011` release adds greetings and short grounded replies.
It still fails unfamiliar-conversation and care gates. See
[experimental dialogue installation](docs/experimental_dialogue.md) for matching
code, checkpoint download, hash and launch instructions. Select it with
`mochi-terrarium --checkpoint-id dialogue-20261011`. The normal
default remains MVP-0.11.

### Published bridge checkpoints

Large bridge checkpoints are intentionally not stored in Git. The launcher resolves a named checkpoint from the local `checkpoints/` directory and, if it is absent, downloads the exact file from Hugging Face. It never silently substitutes an older bridge.

The default catalogue points to `anicka/mochlings` at pinned immutable release commits; override it with `MOCHI_HF_CHECKPOINT_REPO` or `--checkpoint-repo`.

```bash
# Fetches MVP-0.11 automatically if it is missing, then launches the layered terrarium.
mochi-terrarium

# Or fetch explicitly without launching.
python3 scripts/fetch_checkpoint.py --checkpoint-id mvp-0.11

# Require local files only.
mochi-terrarium --offline

# Two independent founders sharing the world, with actor-specific inspection.
mochi-terrarium --offline --creatures 2

# Reproduce an older named bridge explicitly.
mochi-terrarium --checkpoint-id mvp-0.7b

# Publish locally trained catalogue checkpoints atomically (requires HF authentication).
python3 scripts/publish_checkpoint.py --checkpoint-id all --repo-id anicka/mochlings
```

Downloaded files receive a local `.provenance.json` sidecar containing the Hugging Face repo/revision and SHA-256 digest. Explicit `--checkpoint PATH` arguments are strict: a missing path is an error, not a fallback request.

The [two-founder integration guide](docs/DEMO-POPULATION-TRANSPORT-20261022.md) includes an actual runtime screenshot, selection/save details and remaining demo gates. Three founders are supported for capacity checks; use the explicit
[family scenario](docs/DEMO-FAMILY-20261022.md) for an actual birth.

### Running Tests
Execute the entire test suite with a single command:
```bash
pytest
```
or via `uv`:
```bash
uv run pytest
```
The unit and integration suite runs on CPU. Godot/Xvfb presentation checks run when those tools are installed; they require a usable local display/socket environment.

### Running the CPU Inference & Memory Benchmarks
Measure CPU forward-pass latencies, parameter counts, cognitive tick throughput, and memory bank retrieval:
```bash
# Non-causal reactive transformer benchmark:
mochi-benchmark --threads 4

# Pretrained causal BabyLM autoregressive benchmark:
mochi-causal-benchmark --threads 4

# Episodic memory bank retrieval & consolidation benchmark:
mochi-memory-benchmark
```

### Pre-Training Language & Representation Evaluation
Evaluate causal ancestral language models before embodied grounding:
```bash
# Language sanity perplexity across 7 curated categories:
mochi-eval --model-id qyxu1994/instanton-childes-heavy

# Intermediate representation probing (LOOCV linear probe & cosine geometry):
mochi-probe --model-id qyxu1994/instanton-childes-heavy --layer 4

# Residual stream activation steering with matched controls:
mochi-steer --model-id qyxu1994/instanton-childes-heavy --alpha 3.0
```

### Running the Headless Demo
Run a deterministic simulated episode of a Mochling exploring its environment, managing hunger/energy, and selecting actions:
```bash
python3 -m mochi.demo --seed 42 --steps 20
```
Or via the console script:
```bash
mochi-demo --seed 42 --steps 20
```

To run with the baseline `heuristic` rule policy:
```bash
mochi-demo --seed 42 --steps 20 --brain heuristic
```

To persist the 7-dimension scientific telemetry to a JSONL audit log:
```bash
mochi-demo --seed 42 --steps 20 --save-log runs/episode_audit.jsonl
```

---

## 3. Architecture Overview

The codebase maintains strict hard boundaries across decoupled subsystems:

1. **World Simulation (`mochi.sim`):** Deterministic 2D continuous space managing positions, entities, and physical transitions under explicit integer seeds.
2. **Sensory Encoding (`mochi.perception`):** Filters world state through creature perceptual limits (distance, occlusion) into structured categorical and numerical slot tensors. Zero narrative English prose. Privileged simulator truth is strictly excluded from neural inputs.
3. **Physiology / Body State (`mochi.physiology`):** Independent homeostatic state machine (`energy`, `hunger`, `fatigue`, `curiosity`). The brain observes bodily state but cannot mutate it directly.
4. **Brain / Model Controller (`mochi.brain`):** Modular controller interface (`BrainInterface`). Implements:
   - `MochiTransformerBrain`: Reactive non-linguistic multi-slot Transformer baseline.
   - `MochiCausalBrain`: Causal ancestral BabyLM controller combining structured sensor/body prefix embeddings, rolling dialogue context, and constrained motor action query.
   - `HeuristicBrain`: Interpretable rule baseline.
5. **Action Validation & Dispatch (`mochi.actions`):** Strongly-typed action schema (`LOOK`, `APPROACH`, `RETREAT`, `EAT`, `WAIT`). Simulation validates affordances and proximity; illegal actions are safely clamped to `WAIT` and logged.
6. **Experiment Runner (`mochi.runner`):** Coordinates deterministic stepping, multi-seed trials, and batch evaluations.
7. **Logging & Telemetry (`mochi.logging`):** Rigorously logs 7 separate dimensions per tick (World State, Sensory Observation, Body State, Model Input, Proposed Action, Executed Action, Outcome/Reward) plus episodic memory retrieval state.
8. **Client / Visualizer (`mochi.demo`):** Headless ASCII inspection displaying 2D spatial maps, body gauges, action dispatches, and summary metrics.
9. **Episodic Memory (`mochi.memory`):** Sparse, content-addressable memory bank (`EngramMemoryBank`) providing one-shot experience retention without weight updates, vectorized CPU retrieval (<100 µs), salience-governed writing, and sleep consolidation.

---

## 4. Documentation & Research Notes

- [AGENTS.md](AGENTS.md): Binding architectural invariants and development rules for future coding agents.
- [docs/PLAYABILITY-AUDIT-20261026.md](docs/PLAYABILITY-AUDIT-20261026.md): Playability audit of the current family build — three ranked findings, one verified camera-interaction fix, and what remains unfixed.
- [docs/EXHAUSTION-20261026.md](docs/EXHAUSTION-20261026.md): Nonlethal energy exhaustion and slow passive recovery (`cozy-v2`): exact rule, precedence, net recovery arithmetic, persistence/rejection, presentation, real CPU trace, and limitations.
- [docs/CETANA-20261026.md](docs/CETANA-20261026.md): Cetanā study — pre-registered measurement of functional goal persistence, adaptive flexibility, outcome sensitivity and body-state dependence in the *frozen* controller. Protocol: [docs/CETANA-PROTOCOL-20261026.md](docs/CETANA-PROTOCOL-20261026.md).
- [docs/CETANA-FEASIBILITY-PILOT-20261027.md](docs/CETANA-FEASIBILITY-PILOT-20261027.md): Controlled-failure feasibility pilot — can `move_object` create a valid same-`(verb, target)` success/failure contrast? Result: no, with the measured mechanism (action region ends at ~0.98 m, outcome boundary at 1.4 m). Protocol: [docs/CETANA-FEASIBILITY-PILOT-PROTOCOL-20261027.md](docs/CETANA-FEASIBILITY-PILOT-PROTOCOL-20261027.md).
- [docs/INTEGRATION-SMOKE-20261027.md](docs/INTEGRATION-SMOKE-20261027.md): Real-client integration smoke test — the Godot client driven through real UI input against the headless backend: pairing, birth, selection, pause/resume, hand-feed, save/load, reset, and opt-in telemetry across timeline epochs. Not a human playtest.
- [docs/HUNGRY-MOCHLING-20261027.md](docs/HUNGRY-MOCHLING-20261027.md): Why autonomous feeding fails — the `eat` head is conditioned on retrieved episodic memory. Founders convert 17.0 % of eat opportunities, newborns 0.47 %; stripping a founder's memories drops its `eat` probability from 0.686 to 0.000052, and giving a newborn a founder-style memory set raises it to 0.9997. Ten seeds, frozen `mvp-0.11`, no caretaker assistance. Protocol: [docs/HUNGRY-MOCHLING-PROTOCOL-20261027.md](docs/HUNGRY-MOCHLING-PROTOCOL-20261027.md). Playtest guide: [docs/HUMAN-PLAYTEST-20261027.md](docs/HUMAN-PLAYTEST-20261027.md).
- [docs/NEWBORN-MEMORY-PROVENANCE-20261027.md](docs/NEWBORN-MEMORY-PROVENANCE-20261027.md): Binding product decision — a Mochling's episodic bank may contain only experiences it actually underwent, and a newborn starts empty. Innate dispositions, caretaker teaching and environmental scaffolding remain permitted design territory, each with its own provenance rule.
- [docs/NEWBORN-SELF-FEEDING-20261027.md](docs/NEWBORN-SELF-FEEDING-20261027.md): 1,500-decision continuation of the Hungry Mochling study — 5 of 10 newborns eventually eat at least once, 5 never do, only one seed stays ahead of its energy budget, and meals are mostly opportunistic at food that regrew nearby.
- [docs/FIRST-MEAL-FEASIBILITY-20261027.md](docs/FIRST-MEAL-FEASIBILITY-20261027.md): First-meal feasibility pilot — existing player mechanics (carrying food to the newborn) produce a genuine controller-executed first meal in 8 of 8 seeds, versus 0 of 8 with the same caretaker activity and food released far away. Protocol committed before the run: [docs/FIRST-MEAL-PILOT-PROTOCOL-20261027.md](docs/FIRST-MEAL-PILOT-PROTOCOL-20261027.md).
- [docs/MEMORY-MECHANISM-20261027.md](docs/MEMORY-MECHANISM-20261027.md): Matched counterfactual memory study — the eat decision reads the *reward field* of retrieved eat engrams (flipping only `reward` moves it as much as flipping every outcome field), while the status label, cue identity and retrieval order do not move it.
- [docs/FIRST-MEAL-CONTRAST-20261028.md](docs/FIRST-MEAL-CONTRAST-20261028.md): E1b first-meal contrast — 8 seeds × 3 arms (no food / one rooted meal / the same with regrowth) over one shared birth geometry, 1,200 decisions each. Every arm-O newborn ate the authored berry and every one of those meals was mask-selected (raw `eat` ≤ 0.18). Unsupported meals rise over the no-food arm in 8 of 8 seeds and the opportunity-adjusted rate in 4 of 8; the preregistered rule returns "skill" and this document refuses it, with the trajectory-divergence confound stated. Read-only reward-flip counterfactual: 1,106 of 1,109 later eat decisions move. Protocol: [docs/FIRST-MEAL-CONTRAST-PROTOCOL-20261028.md](docs/FIRST-MEAL-CONTRAST-PROTOCOL-20261028.md).
- [docs/TWO-HISTORIES-20261028.md](docs/TWO-HISTORIES-20261028.md): Conceptual report where the two histories meet — own experience, a place, and an individual inheriting an opportunity but not a memory. Every claim tagged measured or interpretation; explicitly refuses teaching, tradition and farming on the current evidence.
- [docs/FIRST-MEAL-DESIGN-20261027.md](docs/FIRST-MEAL-DESIGN-20261027.md): Design proposal comparing natural environmental scaffolding, caretaker-assisted teaching and an innate feeding predisposition, with one recommended smallest next experiment.
- [docs/NEWBORN-STARTER-FOOD-20261028.md](docs/NEWBORN-STARTER-FOOD-20261028.md): E1 test of the recommended environmental approach — one authored berry at the newborn's birth position, 10 seeds × 1,500 decisions, no caretaker commands. The newborn's raw `eat` probability is exactly 0.0 at its first two decisions even with the berry at 0.0 m; it pushes the berry away in 7 of 10 seeds and a founder eats it in 8 of 10; the berry then regrows at the birth spot as a standing food patch that holds the newborn near the nest. One authored meal does **not** bootstrap feeding here — in the two seeds where the newborn really ate it, later feeding did not beat the matched control. Protocol committed before the run: [docs/NEWBORN-STARTER-FOOD-PROTOCOL-20261028.md](docs/NEWBORN-STARTER-FOOD-PROTOCOL-20261028.md).
- [docs/SPATIAL-HISTORY-20261028.md](docs/SPATIAL-HISTORY-20261028.md): A world that remembers its inhabitants — an opt-in, bounded, deterministic spatial history layer in six separate categories, with a renderer-independent JSON contract and eleven tests pinning decision/RNG equivalence, reproducibility and epoch separation. A six-seed observational run (249 meals) finds two top-5 meal cells in all six seeds and 15 of 21 meal cells shared, but the mechanism is supply geometry: berries arrive as new entities at fixed coordinates and `regrow_at_origin` makes any eaten point permanent, so a hotspot is a spawning patch that survives because eating refills it in place. Not a garden, a territory or a tradition.
- [docs/PR23-INDEPENDENT-REVIEW-20261028.md](docs/PR23-INDEPENDENT-REVIEW-20261028.md): Independent scientific-method review of this PR's research package (GLM-5.3), with every finding checked against the files — twelve fixed, two rejected, three recorded as limitations. The substantive findings were claim drift rather than arithmetic.
- [docs/FIRST-MEAL-CONTRAST-PROTOCOL-20261028.md](docs/FIRST-MEAL-CONTRAST-PROTOCOL-20261028.md): E1b preregistered protocol — arms N/O/R over one shared birth geometry 3.5 m from the nest, seeds 82–89, 1,200 decisions, rooted authored food so the newborn's exploration push cannot hand it to a founder, plus a fixed interpretation rule and a read-only reward-flip counterfactual.
- [docs/SLEEP-MEMORY-READING-NOTE-20261027.md](docs/SLEEP-MEMORY-READING-NOTE-20261027.md): Reading note on the "Google sleep/memory" lead — the paper could not be identified unambiguously, so the note describes concept space only and makes no claim about its techniques.
- [docs/architecture.md](docs/architecture.md): Architectural design document, critical review of the spec, and milestone checklist.
- [docs/causal_ancestral_models.md](docs/causal_ancestral_models.md): Detailed research evaluation of BabyLM 2026 causal models (CPU benchmarks, perplexity, probing, steering, prefix design).
- [docs/licensing_third_party.md](docs/licensing_third_party.md): Third-party model licenses and dataset governance.
