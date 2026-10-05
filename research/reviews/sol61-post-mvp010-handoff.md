# Sol 6.1 Reviewer Handoff: Post-MVP-0.10 & MVP-0.10.1 Architecture & Integrity State

**Author:** Antigravity (Pair Programming Assistant on behalf of Project Mochi Team)  
**Date:** October 5, 2026  
**Audience:** Sol 6.1 (Independent Architecture & Code Reviewer)  
**Review Target:** Open PR #4 (`fix/mvp-0.10.1-integrity`) on `anicka-net/mochlings`  
**Current Baseline Commit:** `13079e1` (HEAD prior to MVP-0.10 commit)  
**Scope of Review:** Evolution of Project Mochi from MVP-0.7b through MVP-0.10, and the MVP-0.10.1 runtime and checkpoint integrity pass.

---

## 1. System Architecture Overview

Project Mochi is an artificial life simulation centered on an autonomous embodied organism (a "Mochling") living in an authoritative Python terrarium environment, rendered and interacted with via Godot 4.

```
                      +---------------------------------------+
                      |          Godot 4 Client UI            |
                      |  - TerrariumView / MochlingView       |
                      |  - Caretaker Hand / Pointer / Shelf   |
                      |  - Conversation Input & Speech Bubble |
                      +-------------------+-------------------+
                                          │ TCP JSON (Protocol v1.2)
                                          ▼
                      +---------------------------------------+
                      |      Python TerrariumSession          |
                      |  - 20 Hz Authoritative Physics        |
                      |  - 2.5 Hz Cognitive Cadence           |
                      |  - Player sequence reconciliation     |
                      +-------------------+-------------------+
                                          │
                  ┌───────────────────────┴───────────────────────┐
                  ▼                                               ▼
+------------------------------------+   +------------------------------------+
|       TerrariumHabitat (Sim)       |   |       MochiCausalBrain (Neural)    |
| - Continuous 2D arena (16x12m)     |   | - Frozen Ancestor (GPT-2, ~27M)    |
| - Movable toys, food, obstacles    |   | - Sensory Projectors (Body, Ent)   |
| - Useful nest (fatigue recovery)   |   | - Caretaker & Working Projectors   |
| - Wandering mote (slow dynamics)   |   | - Episodic Engram Projector        |
| - Event-based novelty tracking     |   | - 6-verb Action & Pointer Heads    |
+------------------------------------+   | - Experimental Prefix-Conditioned Speech |
                                         +------------------------------------+
```

### Commit History Since MVP-0.7b
1. `12b0f2d` — **MVP-0.7b**: Working interaction state, bounded exploration, episodic engram memory, passing scientific causal policy gate.
2. `4665bd6` — **MVP-0.8**: Playable terrarium vertical slice, Godot 4 frontend, TCP protocol v1.0.
3. `3b87535` — **MVP-0.8.1**: Fail-loud checkpoint loading, telemetry views, persistence stabilization.
4. `1cacd70` — Pointer interaction fix and coordinate system unification.
5. `8892580` — **MVP-0.8.2**: Real caretaker embodiment, sequence/ack reconciliation, grab lifecycle, pointing/touch integration.
6. `13079e1` — **MVP-0.9**: 20 Hz authoritative physics, continuous 0.8 m/s locomotion, 6-entity ecology, delayed replenishment, nursery shelf, game feel.
7. `25ee1bd` — **MVP-0.10**: Consequential sandbox (useful nest, wandering mote, curiosity decay), PUSH action, dialogue protocol (`say`), language-conditioned motor control, experimental prefix-conditioned speech, breeding design spike.
8. Current PR #4 — **MVP-0.10.1**: Runtime and checkpoint integrity pass (20 Hz authoritative physics default, fail-loud named checkpoint catalogue, Hugging Face Hub publication & provenance sidecars, safe `weights_only=True` loading, and speech query parameter qualification).

---

## 2. Subsystem Walkthroughs & Timing

### 2.1 Physics vs. Cognition Timing
- **Physics Rate:** 20 Hz (`dt = 0.05s`), integrating velocity, acceleration, boundary collisions, caretaker dragging, and wandering mote drift.
- **Cognition Rate:** 2.5 Hz (`cognition_interval = 0.4s`).
- **Timing Invariant:** Physics steps accumulate elapsed simulation time. Every 0.4s, `step_cognition()` executes sensory observation, neural inference, action validation, physiology update, working state transition, and episodic memory processing.
- Locomotion is continuous: proposed actions set motor target positions and velocities, which physics steps advance smoothly without instantaneous teleportation.

### 2.2 Protocol Evolution
- **v1.0 (MVP-0.8):** Basic world state snapshot and synthetic command dispatch.
- **v1.1 (MVP-0.8.2):** `BeginGrabCommand`, `MoveGrabbedCommand`, `EndGrabCommand`, `TouchMochlingCommand`, `PointAtCommand`, sequence acknowledgements (`player_seq`, `last_applied_player_seq`), CaretakerView.
- **v1.2 (MVP-0.10):** `SayCommand` (`text`), `last_utterance` in `MochlingStateView` and `CaretakerView`, paired delta diagnostics in `DebugTelemetryView`.

### 2.3 Action Head & PUSH Migration
- **Vocabulary:** Expanded from 5 verbs (`LOOK, APPROACH, RETREAT, EAT, WAIT`) to 6 verbs (`LOOK, APPROACH, RETREAT, EAT, PUSH, WAIT`).
- **Migration Logic:** In `load_bridge_checkpoint()`, 5-verb weights `w[0:4]` map directly to indices 0..3, index 4 is initialized for `PUSH`, and old index 4 (`WAIT`) is copied to index 5.
- **Memory Vector Migration:** Expanded from 23 to 24 dims. The projector migration preserves weights for columns 0..18 (perceptual, body, LOOK..EAT), maps old WAIT (19) to 20, and shifts outcome deltas from 20..22 to 21..23.

### 2.4 Language-Conditioned Motor Control & Experimental Speech Query
- **Dialogue Input:** Cleaned text from `SayCommand` is formatted as `Caretaker: {text}\nMochi:` and appended to `RollingInteractionContext` (bounded to 128 tokens).
- **Experimental Speech Generation:** Concatenates prefix `[BODY] [ENTITIES] [CARETAKER] [WORKING] [MEMORIES] [TEXT] [SPEECH_QUERY]` and autoregresses through the frozen LM head for a bounded window. The current trainer has no next-token speech objective; `SPEECH_QUERY` is therefore not a trained speech-policy query. Treat outputs as grounded-prefix-conditioned ancestral generation, not as evidence of trained grounded speech.
- **Subsequent Action Conditioning:** The next physical action forward pass runs through the identical context buffer, causing the motor query state to be conditioned on the dialogue history.

---

## 3. Highest-Risk Code Paths

Reviewers should pay close attention to these 10 core files:

1. `mochi/checkpoints.py`
   - Checkpoint catalogue definitions and strict resolution logic.
   - Strict non-fallback: missing explicit paths or missing catalogue entries in offline mode must raise `FileNotFoundError`/`ValueError` rather than silently degrading to older bridges.
   - Provenance sidecar generation (`*.pt.provenance.json`) with SHA-256 calculation.
2. `mochi/terrarium/cli.py`
   - Command-line arguments: `--tick-rate` defaults to **20.0 Hz** physics while cognition interval remains **0.4 s** (2.5 Hz).
   - Strict checkpoint resolution integration on startup.
3. `mochi/terrarium/server.py`
   - Authoritative physics loop stepping at `base_tick_rate` (20 Hz).
   - Paused state handling and message dispatching/broadcasting.
4. `mochi/terrarium/session.py`
   - `handle_say`: dialogue prefix formatting, rolling interaction context, grounded speech generation, and paired diagnostic delta evaluations.
   - Physics accumulation vs cognitive step execution.
5. `mochi/brain/causal.py`
   - Safe deserialization via `torch.load(..., weights_only=True)` in both `load_weights` and `load_bridge_checkpoint`.
   - Structural sequence concatenation: `[BODY, ENTITIES, CARETAKER, WORKING, MEMORIES, TEXT, QUERY]`.
   - `generate_grounded_speech`: experimental ancestral continuation conditioned on multimodal prefix.
6. `mochi/grounding/trainer.py`
   - Exclusion of `SPEECH_QUERY` from trainable parameters during supervised motor bridge training (avoiding false claims of trained speech policies).
7. `mochi/grounding/social_curriculum.py`
   - Joint curriculum: physical manipulation, caretaker embodiment, and referential language-conditioned pointer target shifts.
8. `terrarium/scripts/playtest_validator.gd`
   - In-engine Godot headless validation across 9 integration tests.
   - TEST 8 authoritative step threshold (`max_step_dist < 0.18 m`) ensuring 20 Hz cadence.
   - TEST 9 dialogue command round-trip and speech response reception.
9. `scripts/publish_checkpoint.py`
   - Hugging Face Hub publication tool for public model repositories and manifest sidecars.
10. `scripts/fetch_checkpoint.py`
    - Standalone checkpoint downloader verifying SHA-256 integrity.

---

## 4. Hugging Face Checkpoint Provenance

Bridge checkpoints are hosted on the public Hugging Face model repository:

- **Repository:** [`https://huggingface.co/anicka/mochlings`](https://huggingface.co/anicka/mochlings)
- **Ancestor Backbone:** `qyxu1994/instanton-childes-heavy` (~27M parameters, frozen)

### Published Artifacts & Cryptographic Hashes

| Checkpoint ID | Hub Filename | Local Path | SHA-256 Digest | Description |
|---|---|---|---|---|
| `mvp-0.7b` | `childes_mvp07b_bridge.pt` | `checkpoints/grounding/childes_mvp07b_bridge.pt` | `e23ea741d66170298dd16b78b823ceb9006311622d83a22d7364156d1d621235` | Working state + episodic engram bridge |
| `mvp-0.10` | `childes_mvp010_bridge.pt` | `checkpoints/grounding/childes_mvp010_bridge.pt` | `768e476750af3b449ab6739a9801883f29f66532535b6f8ccc9c1c7fc59cb922` | Caretaker embodiment + PUSH + language-conditioned motor bridge |

Both artifacts were published with JSON manifests (`*.manifest.json`) and verified via clean round-trip downloads into fresh temporary directories.

---

## 5. Verification Results & Empirical Evidence

All verification commands pass 100% on CPU:

```bash
# 1. Checkpoint resolution & safe loading tests
pytest -v tests/terrarium/test_checkpoint_resolution.py
# Result: 6 passed in 4.34s

# 2. Complete unit and integration test suite
pytest -v
# Result: 138 passed, 4 xfailed, 0 failed in 35.39s (100% CPU)

# 3. In-engine Godot playtest validator (requires Xvfb)
bash scripts/run_playtest_validation.sh
# Result: Tests 1-9 all PASSED cleanly
# TEST 8 max single-step displacement: 0.0403 m (cadence verified at 20 Hz, rejecting old 0.32 m failure)
# TEST 9 dialogue response verified: Mochling responded with grounded speech utterance
```

### Locomotion Cadence Evidence
- authoritatively simulated speed: $0.8\text{ m/s}$
- physics step duration: $\Delta t = 1 / 20\text{ s} = 0.05\text{ s}$
- theoretical displacement per step: $0.8 \times 0.05 = 0.04\text{ m}$
- empirically measured in Godot (TEST 8): **0.0403 m** (old 2.5 Hz cadence produced $\approx 0.32\text{ m}$)

---

## 6. Known Technical Debt & Assumptions

1. **Text Context & Positional Shift:**
   GPT-2 uses absolute learned position embeddings. When dialogue length varies from 0 to 20 tokens, the query token index varies from 15 to 35. Sensorimotor bridge training mitigates this via curriculum exposure, but future architectures may consider RoPE or relative position embeddings.
2. **Nest Affordance in Sensory Key:**
   The nest is represented as a physical region in the habitat and a non-food obstacle entity for spatial localization. The organism learns nest efficacy through physiological outcome feedback rather than semantic annotation.
3. **Speech Grounding Is Not Yet Trained:**
   The referential language curriculum trains physical verb/target behaviour, not next-token speech. Current speech is an experimental conditioned-generation path. A proper speech objective and matched causal evaluation are deferred.
4. **Mochling Vocalization Cadence:**
   Currently, Mochi speaks in direct response to caretaker dialogue input. Autonomous spontaneous vocalization (a `SPEAK` motor verb) is deferred to future milestones.

---

## 7. Sol 6.1 Audit Questions

We specifically ask Sol 6.1 to challenge the following 10 architectural and implementation questions:

1. **Physics / Cognition Timing:** Is the 20 Hz physics / 2.5 Hz cognition decoupled loop correctly structured and synchronized across both the Python server and Godot client?
2. **Checkpoint Resolution Integrity:** Can the checkpoint resolution logic ever silently load the wrong brain or fall back to an untrained/stale bridge checkpoint?
3. **HF Provenance & Reproducibility:** Are the published Hugging Face bridge checkpoints and local SHA-256 provenance sidecars sufficient to guarantee strict reproducibility?
4. **PyTorch Deserialization Security:** Does any unsafe PyTorch deserialization (`weights_only=False` or unvetted unpickling) remain in any runtime or test code paths?
5. **Language-Causal Claims:** Do the experimental claims regarding language-conditioned motor grounding (+43.1% directional shift) strictly follow from the test suites without confounds?
6. **Speech Qualification:** Are the claims regarding Mochling speech generation appropriately conservative, explicitly acknowledging the lack of a supervised next-token speech loss?
7. **Privileged Information Parity:** Did any simulator-ground-truth leakage or teacher private-state bypasses reappear in the perception or training pipeline?
8. **Action / Target Pointer Shortcuts:** Does the target pointer head or 6-verb policy exploit fixed object slots, ID ordering, or synthetic curriculum artifacts?
9. **Caretaker Embodiment Perceptual Boundary:** Is caretaker presence, pointing, and touch encoded strictly as a structured sensory percept rather than an authoritative behavioural override?
10. **Gameplay Failure Mode Coverage:** Does the test suite (and particularly the in-engine Godot validator) meaningfully cover real human gameplay failure modes (e.g., stale snapshots, pointer jitter, dropped packets)?

