# Sol 6.1 Reviewer Handoff: Post-MVP-0.10 Architecture & Codebase State

**Author:** Antigravity (Pair Programming Assistant on behalf of Project Mochi Team)  
**Date:** October 4, 2026  
**Audience:** Sol 6.1 (Independent Architecture & Code Reviewer)  
**Current Baseline Commit:** `13079e1` (HEAD prior to MVP-0.10 commit)  
**Scope of Review:** Evolution of Project Mochi from MVP-0.7b through MVP-0.10.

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
7. Current — **MVP-0.10**: Consequential sandbox (useful nest, wandering mote, curiosity decay), PUSH action, dialogue protocol (`say`), language-conditioned motor control, experimental prefix-conditioned speech, breeding design spike.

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

Reviewers should pay close attention to these files:

1. `mochi/brain/causal.py` (`forward_prefix_and_text` and `generate_grounded_speech`):
   - Sequence concatenation ordering: `[BODY, ENTITIES, CARETAKER, WORKING, MEMORIES, TEXT, QUERY]`.
   - GPT-2 positional embeddings: When text is present, `query_token` position shifts. The training curriculum must counterbalance text presence and slot order to prevent positional artifacts from dominating motor choices.
2. `mochi/terrarium/session.py` (`step_physics`, `step_cognition`, `handle_say`):
   - Ensure `is_paused` behaves consistently between automated tests and live interactive GUI.
   - Diagnostic paired deltas temporarily clear context tokens; verify token state is faithfully restored in all execution branches.
3. `mochi/terrarium/habitat.py` (`apply_cognitive_action`, `step_physics`):
   - Displacement physics for `PUSH` on movable items vs boundaries.
   - Event-based novelty tracking via `seen_entity_ids`.

---

## 4. Known Technical Debt & Assumptions

1. **Text Context & Positional Shift:**
   GPT-2 uses absolute learned position embeddings. When dialogue length varies from 0 to 20 tokens, the query token index varies from 15 to 35. Sensorimotor bridge training mitigates this via curriculum exposure, but future architectures may consider RoPE or relative position embeddings.
2. **Nest Affordance in Sensory Key:**
   The nest is represented as a physical region in the habitat and a non-food obstacle entity for spatial localization. The organism learns nest efficacy through physiological outcome feedback rather than semantic annotation.
3. **Speech Grounding Is Not Yet Trained:**
   The referential language curriculum trains physical verb/target behaviour, not next-token speech. Current speech is an experimental conditioned-generation path. A proper speech objective and matched causal evaluation are deferred.
4. **Mochling Vocalization Cadence:**
   Currently, Mochi speaks in direct response to caretaker dialogue input. Autonomous spontaneous vocalization (a `SPEAK` motor verb) is deferred to future milestones.

---

## 5. Verification Commands for Independent Review

Reviewers can verify the complete system using the following commands:

```bash
# 1. Run complete unit and integration test suite (100% CPU)
pytest -v

# 2. Run new causal conversation, PUSH, nest, and curiosity tests
pytest -v tests/test_causal_conversation_and_sandbox.py

# 3. Verify CPU-only runtime invariant (zero CUDA/GPU imports)
pytest -v tests/test_cpu_runtime.py

# 4. Verify in-engine Godot headless playtest validator (requires backend running)
bash scripts/run_playtest_validation.sh
```

---

## 6. Open Questions for Reviewer Attention

1. **Genome Representation (Spike v0):**
   Is the 32-gene structured genome partitioned across morphology, physiology, and neural gains appropriately dimensioned for MVP-1/4, or should neural modulation be further constrained?
2. **Dialogue Context Lifetime:**
   `RollingInteractionContext` currently uses a 128-token FIFO buffer. Should stale dialogue decay based on simulation time rather than pure token count?
3. **Target Pointer Temperature:**
   Should pointer logits apply an explicit temperature parameter per organism to control sensitivity to subtle conversational suggestions?
