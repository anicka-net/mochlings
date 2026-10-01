# Project Mochi

A breedable tiny-transformer artificial-life game inspired by *Creatures* (1996).

> **Status:** MVP-0 Complete  
> Embodied tiny-Transformer controller, grounded non-linguistic perception, autonomous biological physiology, constrained affordance actions, deterministic headless simulation, and scientific 7-dimension audit telemetry.

---

## 1. Prime Directive

A Mochling is an autonomous artificial organism governed by grounded perception, physiological state machines, and embodied action controllers. It is **never a prompted chatbot** or an LLM role-playing as a pet via system prompts.

---

## 2. Quickstart

### Prerequisites
- Python >= 3.10
- PyTorch >= 2.0
- NumPy >= 1.24
- Pydantic >= 2.0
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

### Running Tests
Execute the entire test suite with a single command:
```bash
pytest
```
or via `uv`:
```bash
uv run pytest
```
All 28 automated unit and integration tests execute in under 2 seconds.

### Running the CPU Inference Benchmark
Measure CPU forward-pass latencies, parameter counts, and cognitive tick throughput:
```bash
python3 -m mochi.benchmarks.cpu_benchmark
# or via console script:
mochi-benchmark --threads 4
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

The codebase maintains strict hard boundaries across eight decoupled subsystems:

1. **World Simulation (`mochi.sim`):** Deterministic 2D continuous space managing positions, entities, and physical transitions under explicit integer seeds.
2. **Sensory Encoding (`mochi.perception`):** Filters world state through creature perceptual limits (distance, occlusion) into structured categorical and numerical slot tensors. Zero narrative English prose.
3. **Physiology / Body State (`mochi.physiology`):** Independent homeostatic state machine (`energy`, `hunger`, `fatigue`, `curiosity`). The brain observes bodily state but cannot mutate it directly.
4. **Brain / Model Controller (`mochi.brain`):** Modular controller interface (`BrainInterface`). Implements `MochiTransformerBrain` (PyTorch multi-slot Transformer) and `HeuristicBrain` (interpretable baseline).
5. **Action Validation & Dispatch (`mochi.actions`):** Strongly-typed action schema (`LOOK`, `APPROACH`, `RETREAT`, `EAT`, `WAIT`). Simulation validates affordances and proximity; illegal actions are safely clamped to `WAIT` and logged.
6. **Experiment Runner (`mochi.runner`):** Coordinates deterministic stepping, multi-seed trials, and batch evaluations.
7. **Logging & Telemetry (`mochi.logging`):** Rigorously logs 7 separate dimensions per tick (World State, Sensory Observation, Body State, Model Input, Proposed Action, Executed Action, Outcome/Reward).
8. **Client / Visualizer (`mochi.demo`):** Headless ASCII inspection displaying 2D spatial maps, body gauges, action dispatches, and summary metrics.

---

## 4. Documentation & Research Invariants

- [AGENTS.md](AGENTS.md): Binding architectural invariants and development rules for future coding agents.
- [docs/architecture.md](docs/architecture.md): Architectural design document, critical review of the spec, and milestone checklist.
