# AGENTS.md — Architectural Invariants & Rules for Project Mochi

This document establishes the binding architectural invariants and development rules for Project Mochi. Any AI or human developer working on this codebase must adhere to these principles.

---

## 1. Prime Directive: Organism First, Never a Prompted Chatbot

1. **No System Prompt Roleplay:** A Mochling is an autonomous artificial organism governed by grounded perception, physiological state machines, and embodied action controllers. Never turn this system into an LLM pretending to be a pet via system prompts or conversational wrappers.
2. **Epistemic Modesty:** Do not claim or infer subjective experience, qualia, or consciousness from behavioural outputs. Functional architectures (like global workspaces or engrams) are computational models, not certificates of sentience.
3. **Benign Stimuli:** Maintain an ethical research framing. Do not build experiments or mechanics around torture, cruelty, or extreme pain aesthetics. Focus on curiosity, hunger, fatigue, preference, novelty, and social play.

---

## 2. Hard Architectural Boundaries

Code must strictly respect the separation between these 8 subsystems:

1. **World Simulation (`mochi.sim`):**
   - Owns spatial coordinates, object states, and physical transitions.
   - Decoupled from neural networks. Fully deterministic under a given integer seed.
2. **Sensory Encoding (`mochi.perception`):**
   - Filters world state through creature perception limits (distance, occlusions, fields of view).
   - Produces structured numerical and categorical slots, never narrative English prose (no "You see a blue berry in front of you").
   - **No privileged-label leakage:** learned controllers must not receive simulator-semantic answer keys such as `EntityType.FOOD`, `is_edible`, nutrition, object names, or other hidden affordance truth unless an experiment explicitly studies privileged information. They must infer useful properties from observable cues and interaction outcomes. Privileged heuristic/oracle baselines may use such fields only when clearly labelled as such.
3. **Physiology / Body State (`mochi.physiology`):**
   - Internal state variables (energy, hunger, fatigue, curiosity).
   - Evolves through deterministic autonomous biological dynamics.
   - The brain *observes* body state; it **cannot** directly mutate its own body state.
4. **Brain / Model Controller (`mochi.brain`):**
   - Implements `BrainInterface`.
   - Consumes observation structures and emits a `ProposedAction`.
   - Must remain modular and swappable (from rule-based stubs to PyTorch Transformers).
5. **Action Validation & Dispatch (`mochi.actions`):**
   - Strict typing (`Action`, `ActionVerb`, `target_id`).
   - The simulation validates whether proposed actions are physically affordant and within range.
   - Illegal actions are clamped/rejected to no-ops (`WAIT`) and audited.
6. **Experiment Runner (`mochi.runner`):**
   - Drives episode execution, steps, seeds, and resets.
7. **Logging & Telemetry (`mochi.logging`):**
   - Explicitly records 7 separate dimensions per tick:
     1. Ground truth world state
     2. Sensory observation
     3. Body state
     4. Model input representations
     5. Proposed action
     6. Executed action (with status code)
     7. Outcome / reward / physiological delta
8. **Client / Visualizer (`mochi.demo`):**
   - Headless ASCII / terminal inspection first.
   - Must never be a requirement for running tests or headless experiments.

---

## 3. Hard Invariant: CPU-Only Gameplay & Runtime

> Project Mochi may use GPU acceleration for training and development experiments, but the distributed game/runtime must function without CUDA or any discrete GPU. GPU support is an optional acceleration path only.

1. **No CUDA Requirement for Normal Execution:** Importing or running the normal simulation, brain controllers, or sensory encoding must never require CUDA or any GPU hardware.
2. **First-Class CPU Inference:** CPU inference is not a degraded fallback—it is the baseline deployment target (target: standard recent 4-core laptop, 8 GB RAM, sustaining ~1–3 cognitive decisions per second per active Mochling).
3. **CPU-Only CI & Tests:** All unit, integration, and regression tests must pass entirely on CPU without warnings or errors.
4. **Clean Device Selection:** Device selection must be explicit and clean. Default device is always `"cpu"`.
5. **Agnostic Serialization:** Model formats and checkpoint loaders must load cleanly via `torch.load(..., map_location="cpu")` and never persist CUDA-bound tensors.
6. **No GPU-Bound Runtime Dependencies:** Never introduce runtime dependencies whose operational path requires a discrete GPU.
7. **CPU-Aware Architecture:** Architectural choices must be evaluated with explicit respect to CPU forward-pass latency and memory overhead.
8. **Measure Before Optimizing:** Do not prematurely mutate model architectures based on speculative performance bottlenecks; benchmark CPU latency and throughput empirically first.

---

## 4. Safety & Security Invariants

1. **Zero Text Execution:** Never pass text generated by a model or agent to `eval()`, `exec()`, `os.system()`, subprocesses, or unconstrained scripting engines.
2. **Schema Enforcement:** All actions between brain and environment must pass through validated typed schemas (Pydantic / dataclasses).
3. **No Unapproved Dependencies:** Do not add heavy external frameworks or network-dependent services without explicit architectural review. Keep dependencies minimal (`torch`, `numpy`, `pydantic`, `pytest`).
4. **Deterministic Reproducibility:** Every simulation run and test must be repeatable given an explicit seed.
5. **Learning Integrity:** Behavioural success is not sufficient if it can be explained by leaked labels, slot identity, fixed object IDs, or other shortcuts. Training/evaluation splits must include counterfactual and held-out combinations that detect shortcut learning.
6. **Baseline Honesty:** `MochiTransformerBrain` is currently a reactive, memoryless MVP-0 controller. Preserve it as a baseline/ablation; do not silently treat it as the final language-capable ancestral Mochling architecture.

---

## 5. Scope Discipline & Roadmap Rules

Do not jump ahead of the staged milestones:
- **MVP-0 (Current):** Embodied tiny controller, structured perception, body drives, constrained actions, deterministic simulation, scientific logging, CPU runtime invariant & benchmark harness.
- **MVP-1:** Genome-conditioned IA³/FiLM modulation & reaction-diffusion coat pattern.
- **MVP-2:** Sparse content-addressable engram memory bank & sleep consolidation.
- **MVP-3:** Parallel specialists & top-k global workspace bottleneck.
- **MVP-4:** Sexual reproduction via aligned genome crossover & lineage tracking.
- **MVP-5:** Cozy world, Godot graphical client, and interactive lab scanner.

**Do not implement features from future MVPs early.** Keep MVP-0 brutally simple, robustly tested, and clean.

---

### Authorized October 28 demo exception (2026-10-21)

Anna approved implementing `docs/DEMO-IMPLEMENTATION-20261028.md`: independent
creatures in one shared world, actor-specific inspection, minimal real genetics
and breeding, and the Godot presentation needed for the talk screenshot.
This narrow demo scope overrides the staged-feature restriction above; it does
not certify future research milestones. CPU runtime, organism-first boundaries,
learning integrity, privacy and publication rules remain binding. Research fits
and new experimental sweeps remain paused.

## 6. Standing Permission for Private Git Pushes

Anna explicitly authorizes ordinary commits and non-force pushes of requested
Mochlings work to `anicka-net/mochlings` while that remote repository is private.
Verify the remote identity and private visibility before pushing, then proceed
without asking for repeated confirmation. Report commits and relevant validation.

Public publication in Anna's name requires her review and explicit approval of the
concrete content first. This includes changing repository visibility, public Git
pushes/releases, public model uploads and public deployments, even while this
source repository is private. Preserve existing data, experiment, spending and
service boundaries; private-push permission does not grant force-push or deletion
permission. Recorded from Anna's instruction on 2026-10-11.
