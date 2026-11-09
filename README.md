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

### Play the family terrarium now

```bash
source .venv/bin/activate
python -m mochi.terrarium.cli --family-demo --offline
```

Two founders, the frozen `mvp-0.11` checkpoint and the `cozy-v2` care profile, with pairing, birth,
inspection, hand-feeding, save/load/reset, and no research flags. Step-by-step: [docs/PLAYING-TODAY-20261029.md](docs/PLAYING-TODAY-20261029.md); the detailed reference with an observation sheet for a human playtest: [docs/PLAYTEST-KIT-20261028.md](docs/PLAYTEST-KIT-20261028.md).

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
- [docs/PLAYING-TODAY-20261029.md](docs/PLAYING-TODAY-20261029.md): The shortest verified path to playing — update, launch (`python -m mochi.terrarium.cli --family-demo --offline`), pair and birth, inspect the newborn's empty memory, hand-feed, save, leave, plus the usability details a first-time player may misread.
- [docs/PLAYTEST-COZY-V3-20261031.md](docs/PLAYTEST-COZY-V3-20261031.md): Seven-question structured human playtest checklist for the frozen opt-in `cozy-v3` profile — immobilisation, purpose in movement, approach-and-eat, repeated failure, Science-panel explanations, experience-dependent behaviour, and whether anything is worth watching. Ten to fifteen minutes; no automated substitute.
- [docs/LANGUAGE-PROGRAMME-20261107.md](docs/LANGUAGE-PROGRAMME-20261107.md): Long-term language research programme — four separately-measured competences (grounded comprehension, grounded expression, learning across experience, inter-creature communication), six falsifiable hypotheses with their cheapest falsifiers, the instrument table with what each instrument cannot establish, data-governance rules (world truth may supervise targets, never enter as input; segmented-append tokenization parity), the promotion gates, the CPU-only compute budget, and the three outcomes that would falsify the whole programme.
- [docs/LANGUAGE-L0-AUDIT-20261107.md](docs/LANGUAGE-L0-AUDIT-20261107.md): Measured audit of the current language system — the exact path of caretaker text and of neural speech, the live tokenizer's prefix-space boundary defect (whole-transcript versus segmented appends differ at token 13), the 128-token drop-oldest window, what working state and engrams can and cannot contribute, the measured text→motor coupling on both frozen checkpoints, per-actor isolation and save/load reproducibility, CPU cost, the consumed evaluation sets (14000–14031, 16000–16047), and six negative findings.
- [docs/LANGUAGE-L1-PROTOCOL-20261107.md](docs/LANGUAGE-L1-PROTOCOL-20261107.md): Preregistered L1 pilot protocol with the declared question set, the declared answer lexicons, the decision rule fixed before the run, the controls, the budget, and a chronological deviations log including one lexicon gap deliberately left un-fixed.
- [docs/LANGUAGE-L1V2-RESULTS-20261109.md](docs/LANGUAGE-L1V2-RESULTS-20261109.md): The single preregistered L1v2 run on the confirmatory set (scenes 9000–9015, worlds 18000–18015) — a 140 k-parameter adapter over the frozen `mvp-0.11`, 224 counterfactual rows, EOS supervised, parity 0 mismatches; every substantive gate fails and both kill conditions fire. The answers are constant sentences (`I see a green star.` in 256/256 sessions; the 16/256 "correct" rows are exactly the one scene whose nearest cue is a green star); rotating the perceived cues changes nothing; body state was constant in all sessions; the follow-up gate is negative because the no-history arm emits a constant containing "near". Raw transcripts are printed verbatim next to every rate, and no checkpoint in the repository supports grounded conversation.
- [docs/LANGUAGE-CORRECTIONS-20261108.md](docs/LANGUAGE-CORRECTIONS-20261108.md): Review corrections to PR #44 — the 160 training rows are 20 distinct supervision triples, the 112 evaluation answers are 12 distinct strings, the eight "held-out worlds" are one world measured eight times, follow-ups had no preceding turn, tokenization parity measured the wrong thing, adapter provenance settled by content digest, and the object metric is too permissive. Adds the dataset census (with regression tests), runtime-boundary parity, EOS supervision, declared design/confirmatory scene configs, and the falsifiable L1v2 specification with arms, thresholds and kill conditions. No training run.
- [docs/LANGUAGE-L1-RESULTS-20261107.md](docs/LANGUAGE-L1-RESULTS-20261107.md): First L1 training pilot — one 140 k-parameter speech adapter, 160 authored rows, 1,200 steps in 296 s, frozen identity and tokenization parity clean; body content words generalise to fresh wording (24/32 vs 16/32 baseline) but every answer repeats itself and the object/action supervision had zero variance, so those 16/16 scores prove nothing. No promotion; gates G-B1/G-B2/G-L5 fail, outcome unmeasured, care regression open. Next run's requirements declared before it starts.
- [docs/LANGUAGE-L1-PILOT-20261107.md](docs/LANGUAGE-L1-PILOT-20261107.md): Pilot results on fresh worlds 17000–17007 — polar body questions 16/16 including fresh phrasings, greetings 8/8, objects 0/16, actions 0/16, follow-ups 0/24, verb-distribution shifts up to TV 0.057 with no semantic direction, and the branch of the decision rule the numbers force.
- [docs/PLAYTEST-GARDEN-20261031.md](docs/PLAYTEST-GARDEN-20261031.md): Garden human playtest kit with the verified launch commands, an eight-question observation sheet, the rules (do not attribute feelings, rejections are not bugs), and the boundary that human impressions are not evidence about the creature.
- [docs/PLAYTEST-KIT-20261028.md](docs/PLAYTEST-KIT-20261028.md): The full playtest kit — launch, UI tour, pairing/birth, newborn inspection, hand-feed versus the creature's own meal, food and objects, save/resume, file locations, which research options are off by default, and a six-question observation sheet for a human playtest (still unanswered: a scripted client is not a playtest).
- [docs/INTEGRATION-SMOKE-20261027.md](docs/INTEGRATION-SMOKE-20261027.md): Real-client integration smoke test — the Godot client driven through real UI input against the headless backend: pairing, birth, selection, pause/resume, hand-feed, save/load, reset, and opt-in telemetry across timeline epochs. Not a human playtest.
- [docs/HUNGRY-MOCHLING-20261027.md](docs/HUNGRY-MOCHLING-20261027.md): Why autonomous feeding fails — the `eat` head is conditioned on retrieved episodic memory. Founders convert 17.0 % of eat opportunities, newborns 0.47 %; stripping a founder's memories drops its `eat` probability from 0.686 to 0.000052, and giving a newborn a founder-style memory set raises it to 0.9997. Ten seeds, frozen `mvp-0.11`, no caretaker assistance. Protocol: [docs/HUNGRY-MOCHLING-PROTOCOL-20261027.md](docs/HUNGRY-MOCHLING-PROTOCOL-20261027.md). Playtest guide: [docs/HUMAN-PLAYTEST-20261027.md](docs/HUMAN-PLAYTEST-20261027.md).
- [docs/NEWBORN-MEMORY-PROVENANCE-20261027.md](docs/NEWBORN-MEMORY-PROVENANCE-20261027.md): Binding product decision — a newborn starts with an empty memory bank; no fabricated autobiographical experiences, no copied parental engrams, no hand-feed recorded as the creature's own eat.
- [docs/NEWBORN-SELF-FEEDING-20261027.md](docs/NEWBORN-SELF-FEEDING-20261027.md): What ten newborns actually did over 1,500 decisions with no caretaker: 5/10 ate at least once (36 meals), one seed nets positive energy, and the elevated `eat` probability is retrieval-dependent (86.5 % with a positive engram vs 38.2 % without).
- [docs/FIRST-MEAL-PILOT-PROTOCOL-20261027.md](docs/FIRST-MEAL-PILOT-PROTOCOL-20261027.md): Predeclared pilot (seeds 111–118) — food carried to the newborn's feet vs the same caretaker activity with food far away. Result: [docs/FIRST-MEAL-FEASIBILITY-20261027.md](docs/FIRST-MEAL-FEASIBILITY-20261027.md) — 8/8 vs 0/8 seeds, all meals controller-sourced, and the mechanism is contact-mask elimination plus a 26× supply difference.
- [docs/MEMORY-MECHANISM-20261027.md](docs/MEMORY-MECHANISM-20261027.md): Read-only counterfactual on retrieved engrams — flipping only the numeric reward field moves `eat` as much as flipping every outcome field, flipping only the status label moves it by exactly 0.000000.
- [docs/FIRST-MEAL-DESIGN-20261027.md](docs/FIRST-MEAL-DESIGN-20261027.md): Design proposal for a first-learning mechanic, recommending one ordinary authored berry at the birth position (E1) and why the alternatives are worse.
- [docs/NEWBORN-STARTER-FOOD-PROTOCOL-20261028.md](docs/NEWBORN-STARTER-FOOD-PROTOCOL-20261028.md): Predeclared E1 protocol (seeds 81–90 matched to control), committed before the runs. Result: [docs/NEWBORN-STARTER-FOOD-20261028.md](docs/NEWBORN-STARTER-FOOD-20261028.md) — meals 167 vs 36, and the predeclared rule says "bootstraps feeding" for two seeds only, a verdict that is overridden with the rule's defect documented.
- [docs/FIRST-MEAL-CONTRAST-PROTOCOL-20261028.md](docs/FIRST-MEAL-CONTRAST-PROTOCOL-20261028.md): Predeclared E1b contrast (seeds 82–89 × three arms). Result: [docs/FIRST-MEAL-CONTRAST-20261028.md](docs/FIRST-MEAL-CONTRAST-20261028.md) — 8/8 newborns eat the rooted berry beside them at tick 25–38, every one by contact-mask elimination; by count the effect is 8/8, opportunity-adjusted 4/8, and "skill" is refused.
- [docs/ARM-X-PROTOCOL-20261028.md](docs/ARM-X-PROTOCOL-20261028.md): Arm X declared and not run — a rooted inedible object at the birth spot, which tests whether the contact mask is specific to edible objects. Includes what it cannot show and a cheaper control (X′) for the neighbouring question.
- [docs/TWO-HISTORIES-20261028.md](docs/TWO-HISTORIES-20261028.md): The two kinds of history a Mochling leaves — earned engrams its own decisions read, and a passive spatial record no decision reads.
- [docs/SPATIAL-HISTORY-20261028.md](docs/SPATIAL-HISTORY-20261028.md): The passive spatial history recorder — schema, what it measures, integrity table of every attribution rule, boundedness, timeline/load semantics, and the ecology study (249 meals, 21 consumption cells, 15 shared).
- [docs/RENDERER-SPEC-SPATIAL-HISTORY-20261028.md](docs/RENDERER-SPEC-SPATIAL-HISTORY-20261028.md): Renderer contract for `mochi-spatial-history-v1` — units, window/epoch rules, every event kind, the six categories that must stay separate, the ambiguity overlay, and captions that must not be used.
- [docs/PR23-INDEPENDENT-REVIEW-20261028.md](docs/PR23-INDEPENDENT-REVIEW-20261028.md): Independent review of the research bundle — 12 findings fixed, 2 rejected after checking the code, 3 recorded as limitations; includes the correction of the reviewer's model attribution.
- [docs/PR24-25-RUNTIME-REVIEW-20261028.md](docs/PR24-25-RUNTIME-REVIEW-20261028.md): Two-pass independent review of the runtime diff — 13 findings fixed with a regression each, four regression tests that could not fail made able to fail, one limitation recorded.
- [docs/ACTIVITY-DIAGNOSIS-20261029.md](docs/ACTIVITY-DIAGNOSIS-20261029.md): Why the Mochlings "stand and stare" — the freeze is the authored nonlethal exhaustion gate (200-decision episodes after ~33 active decisions), and the cause is a frozen-controller/world mismatch, not a broken action path: newborns never form a positive food engram, retreat from food at contact, and aim 96 % of their rejected eat proposals at a sibling. One genuine defect found (the Science panel's `Age` label on a resets-on-gate neural counter) and one measured world-rule change (`cozy-v3` opt-in pacing).
- [docs/ACTION-TARGET-BINDING-FACTS-20261030.md](docs/ACTION-TARGET-BINDING-FACTS-20261030.md): The pipeline as implemented, with file references — eight premises verified or corrected (masks are stricter than the validator and never consult edibility; the target head is not verb-conditioned; retrieval keys carry no verb, outcome or target id), plus the causal diagram and the four facts the premises missed.
- [docs/ACTION-TARGET-BINDING-PROTOCOL-20261030.md](docs/ACTION-TARGET-BINDING-PROTOCOL-20261030.md): Preregistered read-only study — four tests (target binding, identity vs cue, action binding, positive vs negative), declared subsets and arms, the decision table fixed before collection, and three amendments written before their affected runs (structural finding, metric correction, slot-bias confound).
- [docs/ACTION-TARGET-BINDING-20261030.md](docs/ACTION-TARGET-BINDING-20261030.md): Result — in the frozen checkpoint the pointer keys are bit-identical with memory on and off (entity tokens precede memory tokens under a causal mask), while the query pathway is open and carries every targeting influence; the frozen weights do not use it reliably for the remembered object (at chance or below under a within-row conditional permutation null; the change lands on food slots whatever the memory is about; an eat memory's reward moves `approach` 45× more than `eat`). Object identity is absent (same contents at a different slot: 0.00055 → 0.52). Corrected in amendment A4 — memory-independent keys do not make memory-dependent targeting impossible — and ends by ordering the next step: train the existing query pathway first, add an explicit binding adapter only if that fails.
- [docs/BINDING-TRAINING-DATA-AUDIT-20261030.md](docs/BINDING-TRAINING-DATA-AUDIT-20261030.md): Training-data audit written before any weight was fitted — 1,399 captured rows, and the central limitation: every matched memory is a rejection (3,970 memories whose target is present are rejections; **0** successes are, because a successful eat consumes its target). Leakage table, held-out design, and the declaration that object identity cannot be held out in this world.
- [docs/BINDING-TRAINING-PROTOCOL-20261030.md](docs/BINDING-TRAINING-PROTOCOL-20261030.md): Preregistered training protocol — architectures A (low-rank query update), B (zero-initialised bilinear binding adapter) and C (memory-blind control), the fixed budget and splits, cases E1–E10, the five success criteria and the failure modes, plus amendments A5 (score deltas must be centred) and A6 (a data-construction bug found before interpreting the synthetic run).
- [docs/BINDING-TRAINING-20261030.md](docs/BINDING-TRAINING-20261030.md): Result — under the tested regime (rank-8 query update, 1,200 steps, 871 rows, margin-ranking loss) training only the existing pointer path does **not** produce binding: its learned query update is 90 % identical in every row and 99 % identical with the memory deleted, survives memory removal at 98–210 %, and never passes the selectivity bar. The explicit binding adapter does the target axis (memory-gated to 0.3–6.6 %, cue-following, sign-conditional: +53…+58 contrast with 100 % of rows right) and fails the action axis. Answers the mission question for that regime: explicit binding is needed for the target, and the action axis remains unsolved. Scoped in amendment A7 — this is not a proof that the pointer architecture is incapable of binding — and discloses that the experiment preselected the relevant memory by exact `target_id` and gave B a status flag the frozen memory vector does not carry.
- [docs/FAILED-ACTION-MEMORY-20261029.md](docs/FAILED-ACTION-MEMORY-20261029.md): Where a rejected action's information survives and where it dies — every genuine rejected `eat` is recorded with target, cue, status and reward 0.0 and retrieved thousands of times, but the status string is never projected into the 24-dim memory vector and the numeric outcome says "nothing happened". Includes the mask mechanism (raw `eat` 0.0073 renormalises to 0.7823 at contact) and a verified tick-by-tick trace.
- [docs/NEGATIVE-OUTCOME-PROTOCOL-20261029.md](docs/NEGATIVE-OUTCOME-PROTOCOL-20261029.md): Preregistered study — does a modest negative outcome stored for a genuine rejected EAT change later behaviour, and is the effect target-specific? Seeds 161–168, arms neutral (0.0) vs −0.50, the four levels kept apart, decision table fixed before collection, and amendment A1 (capture sampling only).
- [docs/NEGATIVE-OUTCOME-EXPERIMENT-20261029.md](docs/NEGATIVE-OUTCOME-EXPERIMENT-20261029.md): Result of the preregistered neutral-vs-negative outcome study (seeds 161–168) — the frozen model does read the stored reward at both the verb and the target head (target argmax flips in 16 % of replayed rows), but the effect has no direction: the perturbation lands hardest on FOOD slots and barely on the rejected entity, and in the live world the newborn's inappropriate eat attempts fall together with its meals (134 → 41), i.e. global suppression, not learning which target is inedible. Levels 1–2 hold, level 3 is inconsistent, level 4 fails. Experimental reward rule behind a research-only option, off by default; tests `tests/terrarium/test_rejection_engram_reward.py`.
- [docs/CARE-PROFILE-FREEZE-20261030.md](docs/CARE-PROFILE-FREEZE-20261030.md): Care-profile freeze — `cozy-v3` stays an opt-in research profile with its constants unchanged (`movement_expense_scale` 0.6, `exhaustion_recovery_energy` 0.0045), `cozy-v2` stays the default, no further physiology tuning or rebalance while the binding study runs. Enforced by `tests/terrarium/test_care_profile_freeze.py`.
- [docs/BINDING-MODULE-PROTOCOL-20261030.md](docs/BINDING-MODULE-PROTOCOL-20261030.md): Preregistered protocol for a bounded, research-only binding module — no oracle `target_id` selection (appearance matching only), a hard cap so one memory cannot drive the decision to certainty, bounded aggregation across several memories with explicit conflict handling, declared success criteria and a four-part memory-selection leakage check; amendments A1 (decision-level metrics), A2 (magnitude penalty, and the control-C double-zero bug), A3 (cue transplant and retrieval-order invariance).
- [docs/BINDING-MODULE-20261030.md](docs/BINDING-MODULE-20261030.md): Result — the module is bounded and stable (cap 2.0, exact zero when disabled, bit-identical under id shuffling and retrieval-order permutation) and it suppresses rejected appearances and respects action congruence, but it **fails its decisive test**: transplanting a success memory's appearance to another entity gives −1.9 (suppression) instead of +1.9, in 0–2.6 % of rows, and a memory-blind control reaches the same decision accuracy from a food/geometry prior. Verdict: negative; the binding sign belongs to the entity rather than to the memory, and the named fix (non-negative magnitude) plus a dataset where appearance does not predict the outcome are required before any live-world test.
- [docs/BINDING-MODULE-CORRECTION-20261031.md](docs/BINDING-MODULE-CORRECTION-20261031.md): Correction record after the second review — control C was not actually memory-blind (it read remembered verbs, rewards, statuses and the retrieval count; corrected, retrained, and covered by nine tests that perturb every memory field on *trained* weights), and the cue-transplant test measured aggregate rather than marginal binding against an arbitrary target. With the corrections: B still does not separate from a genuinely memory-blind prior at the decision level, but the module **does** carry a memory's cue to a new appearance with its sign preserved in 36–86 % of eligible rows (status evidence), while reward-only evidence reverses sign in 50–75 % — binding exists, valence does not follow the memory. Original artefacts preserved unchanged; corrected ones carry `v2` in the name.
- [docs/ORGANISM-FOUNDATIONS-20261109.md](docs/ORGANISM-FOUNDATIONS-20261109.md): Handoff for the consolidation — one integration branch, the review defects fixed with versioned evidence, the memory-binding diagnosis (memory changes the verb but not the selected object; the success trace is evicted at 24.0 s and deduplication keeps it at bank size 6), the single preregistered language run (constant-sentence collapse, both kill conditions fired), CPU and speech latency, and the smallest falsifiable next milestone: a memory-conditioned target pointer with stored target identity, a deduplicating write path, and speech that reads the remembered experience back.
- [docs/INTEGRATION-MANIFEST-20261109.md](docs/INTEGRATION-MANIFEST-20261109.md): Consolidation record for `integration/organism-foundations-20261109` — the four open/stacked branches that carry material neither on `main` nor superseded (#39, #41, #42, #34), the original head and resulting integration commit for each, what was deliberately not absorbed (a research hook stays inert, a measurement does not alter the frozen controller, a prototype is not a game feature), the corrected-evidence commits and the contracts that must not diverge.
- [docs/MEMORY-BINDING-M-B1-20261109.md](docs/MEMORY-BINDING-M-B1-20261109.md): Measured failure of memory-conditioned target binding on the frozen controller — a genuine harvest (engram `eng_00000000`, `bush_terrace`, reward 1.8) raises EAT to 0.934 but the pointer's first choice stays the nest at every placement (G1 0/10); removing the memory returns EAT to 0.009 and flipping only its stored outcome collapses it to 0.0001; the engram is no longer retrieved at 120 s (G6 0/2). Includes the structural reason (`EngramContent.target_id` is metadata, `to_vector()` carries no object identity), the confound audit (nest bias is indistinguishable from no-binding), and the minimal architectural change the numbers point to: a memory→target channel plus retention that keeps outcome-distinct memories.
- [docs/LIVING-LAB-L0-20261102.md](docs/LIVING-LAB-L0-20261102.md): **Design (not implemented)** — the shared explanation/evidence contract for the Living Lab: one immutable `ExplanationEvent` schema with source references, five evidence classes (observed / computed / counterfactual-model-input / experimentally-supported / hypothesis-unknown) shown as a weakest-class chip plus a "partial / not recorded" chip, agent vocabulary (brain proposed, world executed, body prevented, caretaker supplied, simulator scheduled), explicit absence semantics, six invariants (reference integrity, stable ids, no flow back into the brain, engram scope by actor+epoch, field-backed causal clauses, pinned event in L1a), a surface-by-surface mapping to real telemetry, the measured payload decision (pinned event ~0.7–0.9 KB/actor in L1a; a receipts ring storing only additive fields ≈ +2.4 KB for 8, +4.9 KB for 16; duplicating fields +4.2 KB rejected), six real fixtures with the exact captions they license, ten-plus measurable acceptance criteria and the L1a slice plan. No runtime change; no gameplay default change.
- [terrarium/art/guides/living-lab-concept.md](terrarium/art/guides/living-lab-concept.md): **Visual concept (design, not wired into gameplay)** — Gemini's "field notebook in the terrarium" language for the Living Lab: one token set, the three modes (uniform ambient mark, pinned 296 px card, lab expansion), weakest-class evidence chips plus a `Partial / not recorded` chip whenever `absence` is non-empty, equal-weight raw/post-mask numerals with the masked-out top verb shown, neutral engram styling, and six concept boards driven by the assembled fixtures. The Godot card prototype and its test suite live on `visual/living-lab-card-prototype`, which loads its strings from the single `keys` registry in `explanation_events.json`; no claim text is authored in GDScript.
- [artifacts/living-lab-20261102/harness/assemble_fixture_events.py](artifacts/living-lab-20261102/harness/assemble_fixture_events.py): The reference assembler — turns the six recorded fixtures into `ExplanationEvent` dicts with parameter-only captions, and [verify_events.py](artifacts/living-lab-20261102/harness/verify_events.py) checks that every `source_ref` resolves, every caption number equals a fixture value, caption templates contain no literal digits, and no forbidding causal/motive phrase appears.
- [docs/LIVING-LAB-RECONCILIATION-20261102.md](docs/LIVING-LAB-RECONCILIATION-20261102.md): Claim-by-claim audit of the 2026-11-02 Living Lab brief against the live repository — what is verified in code, what is only partly true (the decision rows lack sim time, epoch, actor, gate, validator reason and deltas; `body_gates` lives only in a one-step audit; engram ids are per-bank; the spatial-history sidecar is not in the frame), what the brief missed, and three corrections to its framing.
- [docs/PR-BODY-LIVING-LAB-L0-20261102.md](docs/PR-BODY-LIVING-LAB-L0-20261102.md): The PR body for the design branch — summary, the problems the contract solves, measured payload numbers, the six licensed captions, the external review and its triage, what the PR does not do, the four questions for Anna and reproduction commands.
- [docs/L1A-PLAN-20261102.md](docs/L1A-PLAN-20261102.md): Proposed smallest implementation slice — three events only (exhaustion, hand-feeding, self-eating) plus mandatory negative and rejected regression cases; file-level plan, tests, measured payload/CPU budgets, exit evidence, risks and effort.
- [docs/GEMINI-LIVING-LAB-BRIEF-20261102.md](docs/GEMINI-LIVING-LAB-BRIEF-20261102.md): Visual delegation contract — Gemini owns concepts, layout, typography and motion for the ambient mark, pinned card and lab expansion; fixed data contract, required screens driven by real fixtures, forbidden emotive or invented content, accessibility and evidence-glyph rules.
- [docs/LIVING-LAB-BRIEF-20261102.md](docs/LIVING-LAB-BRIEF-20261102.md): The originating 2026-11-02 Living Lab handoff, committed verbatim for provenance so the reconciliation can be checked against its source.
- [docs/ENVIRONMENT-AFFORDANCES-DISCUSSION-20261029.md](docs/ENVIRONMENT-AFFORDANCES-DISCUSSION-20261029.md): Discussion note only — three small environment affordances (moveable obstruction, food that moves, encounterable consequences of another creature's action), each with what it would make physically possible, which existing channels could discover it, what memory could store, the measurement that separates adaptation from random action, and whether it could ever give a reason to communicate. Nothing implemented.
- [docs/MISSION-WORLD-THAT-REMEMBERS-20261028.md](docs/MISSION-WORLD-THAT-REMEMBERS-20261028.md): Mission report — five findings, the word "skill" refused, and arm X as the cheapest next step.
- [docs/SLEEP-MEMORY-READING-NOTE-20261027.md](docs/SLEEP-MEMORY-READING-NOTE-20261027.md): A concept-space note on sleep and memory consolidation; the paper behind the lead was not identified, so it makes no claim about its techniques.
- [docs/GARDEN-20261031.md](docs/GARDEN-20261031.md): The first genuinely persistent affordance — two rooted fruit-bearing bushes that survive harvest, deplete, refill after a **measured** 35 simulated seconds and keep their identity, opt-in behind `--garden {off,g1,g2}`. Records the implementation (garden module, habitat wiring, persistence, IPC, CLI), the acceptance tests including the boundary check that plant state never reaches the neural encoder, the calibration that rejected a 4.0-unit regrowth proposal (2.42 units of travel, so the garden would never deplete), the supply/drain arithmetic and the identity audit proving that an engram's 24-d vector cannot carry instance identity.
- [docs/GARDEN-PROTOCOL-H0-H6-20261031.md](docs/GARDEN-PROTOCOL-H0-H6-20261031.md): Preregistered garden experiments, unrun — H0 mechanism replication, H1 the epistemic floor (g2 encoded tensors bit-identical), H2 the memory ablation that can kill the design cheapest, H3 revisit behaviour after depletion, H4 stale memory in identical-appearance conditions, H5 positional-versus-object-bound attachment, H6 ecological viability. Declared decision rules, seeds, falsifiers and the list of things the protocol refuses to do.
- [docs/GARDEN-EDUCATION-20261031.md](docs/GARDEN-EDUCATION-20261031.md): Educational telemetry ingredients with the line drawn explicitly — permitted recorded fields, prohibited inner-experience claims and invented narration, the observation-mode rule that forbids showing ripeness when the organism cannot perceive it, and what a learner can honestly do (predict-then-check, derive the supply/drain budget, treat a rejection as data, design an ablation).
- [docs/GARDEN-MULTISPECIES-20261031.md](docs/GARDEN-MULTISPECIES-20261031.md): Design sketch, not implemented — candidate species, the constraints any new species must satisfy (perceptible or reconstructible ripeness, appearance-collision check, calibrated timing, published supply arithmetic), what would break, and the staged rollout gated on H2.
- [docs/GEMINI-GARDEN-BRIEF-20261031.md](docs/GEMINI-GARDEN-BRIEF-20261031.md): Visual delegation contract — Gemini owns all art, animation and UI polish; the authoritative IPC fields, the five plant states, the epistemic pixel rule for `g2_hidden` (no badge, colour, icon, particle or animation may distinguish ripe from depleted when the organism cannot perceive ripeness), the deliverables, the headless acceptance tests, and the explicit list of things the renderer may not derive or invent.
- [docs/PLAY-HANDOFF-20261104.md](docs/PLAY-HANDOFF-20261104.md): Current, verified play handoff for the world as it now stands — the exact family-demo garden launch command and its quoted banner, the g2 / legacy / single-creature / `cozy-v3` variants, what the bushes look like in each state, the panel behaviour (including that `g2` shows no portion count), the save/load/reset/reconnect/back-to-legacy checks, a seven-question observation sheet, and the boundary that no automated run substitutes for a human playtest.
- [docs/HANDOFF-GARDEN-20261031.md](docs/HANDOFF-GARDEN-20261031.md): Self-contained handoff for the garden build — the dead-GitHub-credential blocker and the one question for Anna, branch state, the measured identity and timing results, the two rejected regrowth proposals, the boundary protection, Gemini's visual delegation contract and status, the preregistered H0–H6 (with H2 as the cheapest falsification), why the garden stays interesting even if learning fails, ordered open items, reproduction commands and the traps.
- [docs/PLAYTEST-GARDEN-20261031.md](docs/PLAYTEST-GARDEN-20261031.md): Garden human playtest kit with the verified launch commands, an eight-question observation sheet, the rules (do not attribute feelings, rejections are not bugs), and the boundary that human impressions are not evidence about the creature.
- [docs/architecture.md](docs/architecture.md): Architectural design document, critical review of the spec, and milestone checklist.
- [docs/causal_ancestral_models.md](docs/causal_ancestral_models.md): Detailed research evaluation of BabyLM 2026 causal models (CPU benchmarks, perplexity, probing, steering, prefix design).
- [docs/licensing_third_party.md](docs/licensing_third_party.md): Third-party model licenses and dataset governance.
