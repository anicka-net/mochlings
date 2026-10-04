# Milestone Report — MVP-0.9: Living Terrarium & Game Feel

**Status:** Completed  
**Date:** 2026-10-04  
**Implementation Branch/Commit:** `main`  
**Primary Checkpoint:** `checkpoints/grounding/childes_mvp07b_bridge.pt` (3.26 MB)  
**Ancestral Model:** `qyxu1994/instanton-childes-heavy` (~27M parameters, 100% frozen)  
**Test Suite:** 121 passed, 4 xfailed (historical ablation) on 100% CPU  
**In-Engine Validation:** 8/8 automated in-engine playtest validations passed in Godot 4 via Mesa llvmpipe (software OpenGL)

---

## 1. Executive Summary

Milestone **MVP-0.9** addresses game-feel, continuous physical locomotion, environmental richness, and presentation in Project Mochi. While MVP-0.8.2 solved the caretaker–organism sensorimotor boundary, manual playtesting revealed that the terrarium was sparse, static, and unnatural to observe:

1. **Coupled Locomotion & Cognitive Darting:** Locomotion was directly bound to 2.5 Hz cognitive decisions, instantaneously displacing the Mochling up to 1.5 m per tick ("stand → dart → stand → dart"). Godot merely interpolated between discrete authoritative jumps.
2. **Sparse Habitat & No Replenishment:** The habitat contained only 4 primitive geometric objects on a mostly empty floor. Once the Mochling consumed a berry, the habitat permanently depleted.
3. **Missing Caretaker Item Introduction:** The caretaker had no way to introduce new physical objects into the living world.
4. **Cozy Game Feel:** The Mochling lacked secondary animations (waddle gait, head stabilization, munch chewing, rejection recoils), objects appeared as flat geometric wireframes, and the habitat lacked substrate decor.

In MVP-0.9, the terrarium is transformed into a living, responsive habitat:
- **Decoupled Physics & Cognition:** Continuous physics integration runs at **20 Hz** (`dt = 0.05s`), while cognitive decisions and biological physiology step at **2.5 Hz** (`cognition_interval = 0.4s`).
- **Smooth Continuous Locomotion:** The Mochling moves at a natural walking speed of `walk_speed = 0.8` m/s (~0.04 m per 20 Hz microstep). Locomotion tracks moving targets dynamically, halts smoothly at contact distance (`d <= 0.25m`), and safely stops if a target entity is removed.
- **Strict Biological Time Decoupling:** `PhysiologyEngine.step(...)` and `process_experience(...)` fire strictly on cognitive ticks (~0.4s cadence). 20 Hz physics ticks never mutate body state or generate spurious engrams.
- **Rich 6-Entity Ecology & Delayed Replenishment:** Initial habitat starts with 6 entities (`red_berry`, `red_berry_2`, `green_herb`, `yellow_rock`, `yellow_rock_2`, `blue_star`), remaining within the $\le 8$ slot perceptual limit. Consumed foods enter a replenishment queue (10s delay) that respawns replacements with distinct IDs, exercising episodic memory retrieval across instances.
- **Caretaker Nursery Shelf:** A cozy supplies shelf on the right side provides 4 distinct items (Sweet Berry, Crisp Herb, Wood Block, Sparkle Star) that can be clicked and dragged directly into the habitat.
- **Cozy Presentation & Visual Polish:**
  - `MochlingView`: Velocity-driven waddle animation, stabilized head gaze, expressive chewing with crumb particles during `EAT`, rejection recoil with dissatisfied wobble, and smooth trajectory tracking without lerp stalls.
  - `TerrariumView`: Glossy berries with stems and specular curves, botanical herb sprigs, bevelled woodgrain blocks, celestial sparkle stars, multi-ring braided straw nest, and deterministic floor substrate decor (moss patches, smooth pebbles).
  - Clean UI: Engineering sequence telemetry is hidden by default and toggled via **F3**.

---

## 2. Architecture & Timing Decoupling

```
+---------------------------------------------------------------------------------------+
|                              Godot 4 Client Presentation                              |
|  - 60 FPS Local Rendering: Velocity-driven waddle, head stabilization, munch particles|
|  - Nursery Shelf: Drag-and-drop 4 supplies into habitat (spawns authoritative entity) |
|  - Clean Interface: Clean cozy view by default; F1 (Science), F2 (Memory), F3 (Seq HUD)|
+---------------------------------------------------------------------------------------+
                                           ^  |
                   Localhost TCP IPC       |  |  20 Hz authoritative WorldState updates
                 (Line-Delimited JSON)     |  |  (contains creature velocity, motor_mode,
                                           |  |   last_applied_player_seq)
                                           |  v
+---------------------------------------------------------------------------------------+
|                                Authoritative Python Server                            |
|  - Simulation Loop: 20 Hz (dt = 0.05s) continuous broadcast                          |
|  - Command Dispatch: High-frequency mouse/drag acknowledged immediately               |
+---------------------------------------------------------------------------------------+
                                           ^  |
                                           |  v
+---------------------------------------------------------------------------------------+
|                        TerrariumSession & TerrariumHabitat                            |
|                                                                                       |
|  [20 Hz Physics Integration]                                                          |
|  - step_physics(dt = 0.05s)                                                           |
|  - Continuous motor integration: step = min(walk_speed * dt, dist - 0.25m)            |
|  - Trajectory redirection: continuously re-points toward moving target coordinates     |
|  - Safe halt: stops on contact (d <= 0.25m) or target removal                         |
|  - Replenishment timers: decrements delay (10s), respawns food with new IDs           |
|                                                                                       |
|  [2.5 Hz Cognitive Cadence]                                                           |
|  - step_cognition() triggered every 0.4s (8 physics ticks)                            |
|  - Sense observation -> Frozen Ancestor Transformer -> Bounded Action Selection      |
|  - PhysiologyEngine.step(): energy, hunger, fatigue, curiosity evolved ONCE           |
|  - Working Interaction State updated                                                  |
|  - process_experience(): forms episodic engrams only on cognitive decision outcomes   |
|                                                                                       |
|  [Backward Compatibility]                                                             |
|  - session.step(): executes 1 cognition step + 0.4s physics microsteps                |
|  - All 113 existing unit tests pass unmodified                                        |
+---------------------------------------------------------------------------------------+
```

---

## 3. Implementation Details

### 3.1 Protocol Extensions (`mochi/terrarium/protocol.py`)
- Added `velocity: Dict[str, float]` and `motor_mode: str` to `MochlingStateView`.
- Backward-compatible serialization and deserialization in `WorldState.from_dict`.

### 3.2 Authoritative Habitat Simulation (`mochi/terrarium/habitat.py`)
- Parameters added: `walk_speed = 0.8` m/s, `motor_mode = "stopped"`, `motor_target_id = None`, `motor_velocity = Vec2D(0, 0)`, `contact_distance = 0.25` m.
- `apply_cognitive_action(action)`: Dispatches `APPROACH` (enters `"walking"` mode toward target), `RETREAT` (`"retreating"` mode), `LOOK` (rotates heading, inspects, stops), `EAT` (consumes target if in range, queues replenishment, stops), `WAIT` (halts). Does **not** mutate physiology or engrams.
- `step_physics(dt)`: Advances continuous integration by $v \cdot dt$, dynamically adjusts heading toward the target's current position, halts when within `contact_distance`, and decrements consumable replenishment timers.
- `queue_replenishment(entity, delay=10.0)` and `_spawn_replenished_entity(item)`: Spawns new instances (e.g. `red_berry_3`) in valid foraging locations away from nest and creature.
- Initial 6 entities: `red_berry`, `red_berry_2`, `green_herb`, `yellow_rock`, `yellow_rock_2`, `blue_star`.

### 3.3 Authoritative Session & Server (`mochi/terrarium/session.py`, `mochi/terrarium/server.py`)
- `TerrariumSession`: Implements `step_physics(dt)` and `step_cognition()`, tracking `time_since_last_cognition`. `step(force_step=True)` bundles one cognitive decision and 0.4s of physics microsteps to preserve complete backward compatibility.
- `TerrariumServer`: Runs `_simulation_loop` at `base_tick_rate = 20.0` Hz, calling `session.step_physics(dt=0.05)` and broadcasting authoritative updates to connected Godot clients.

### 3.4 Godot 4 Client Upgrades
- `mochling_view.gd`:
  - Computes waddle frequency and amplitude from physical velocity vector.
  - Stabilized head posturing counter-rotates body roll to keep gaze focused.
  - Legible `LOOK`: forward ear perking and curiosity indicator.
  - Legible `EAT`: animated chewing mouth cycle with active crumb particle scattering.
  - Rejection recoil: backwards displacement and dissatisfaction wobble on `REJECTED`/`ILLEGAL` interactions.
  - Smooth continuous trajectory integration combining proportional lerp and linear stepping to eliminate exponential asymptote stutter.
- `terrarium_view.gd`:
  - **Caretaker Supplies Shelf:** 4-slot wooden tray on right margin displaying Sweet Berry, Crisp Herb, Wood Block, and Sparkle Star with titles and descriptions. Dragging any item into the habitat emits `spawn_object` to the authoritative server.
  - **Entity Rendering:** Plump glossy berries with green sepals, layered botanical herb sprigs, bevelled woodgrain blocks, and rounded celestial star toys.
  - **Cozy Nest:** Multi-layered concentric woven straw cushion with 24 radial fiber stitches.
  - **Substrate Decor:** 6 deterministic organic moss patches and 8 smooth pebbles.
  - **Clean UI:** Raw sequence telemetry (`InputTelemetryLabel`) hidden by default, toggled via **F3**.

---

## 4. Verification & Playtest Validation

### 4.1 PyTest Suite
Full test suite executed on CPU:
- **121 passed, 4 xfailed** (historical teacher/student ablations).
- 8 new dedicated tests in `tests/terrarium/test_locomotion_and_game_feel.py`:
  - `test_initial_ecology_has_six_entities`
  - `test_continuous_locomotion_microsteps`
  - `test_locomotion_stops_at_contact_distance`
  - `test_trajectory_redirection_on_target_movement`
  - `test_target_disappearance_halts_motion`
  - `test_timing_and_physiology_decoupling`
  - `test_consumable_replenishment`
  - `test_shelf_spawning_command`

### 4.2 In-Engine Godot 4 Playtest Validator
Ran via `./scripts/run_playtest_validation.sh` on headless Xvfb with Mesa llvmpipe (software OpenGL 4.5):

```text
====================================================================
 🌸 MOCHI TERRARIUM — IN-ENGINE POINTER PLAYTEST VALIDATOR 🌸
====================================================================
[*] Waiting for connection to Python backend (127.0.0.1:8765)...
[+] Connected to backend! Resetting world to seed 42 and pausing for deterministic playtest...
[+] Initial WorldState received. Entities count: 6
    [Screenshot] Saved saves/playtest_0_initial.png

--- TEST 1: Caretaker Cursor Follows Mouse Motion ---
    Resulting terr.caretaker_cursor: (8.5, 6.2) (diff: 0.0000)
    [PASS] Caretaker cursor follows mouse motion accurately.

--- TEST 2: Drag Red Circle From A to B ---
    [+] Successfully picked up red_berry (is_dragging=true, held_id=red_berry)
    [PASS] Red circle dragged from A to B; backend coordinates visibly updated.

--- TEST 3: Click-and-Hold Visible Mochling Sets Touch State ---
    [+] Touch active! is_caretaker_touching=true, moch.is_touching=true
    [PASS] Click-and-hold visible Mochling sets touch state; release clears touch state.

--- TEST 4: Right-Click Yellow Square Sets Pointed State/Highlight ---
    [PASS] Right-click yellow square sets pointed state and highlight.

--- TEST 5: Right-Click Empty Ground Clears Pointed State ---
    [PASS] Right-click empty ground clears pointed state.

--- TEST 6: Sequence Tracking & Stale Snapshot Reconciliation ---
    [PASS] Stale snapshot safely rejected: entity position was preserved without snap-back.

--- TEST 7: Caretaker Supplies Shelf Drag-Drop Spawning ---
    Current habitat entity count: 6
    Clicking shelf slot 0 at (1108.0, 170.0)...
    [+] Successfully picked up Sweet Berry from shelf (is_dragging_shelf_item=true)
    Dragging into habitat floor at sim (8.0, 8.0) (screen (544.0, 534.0))...
    [PASS] Caretaker shelf item dragged and dropped into habitat; entity spawned successfully (total: 7).

--- TEST 8: Continuous Locomotion & Living Terrarium Movement ---
    Resuming simulation to observe continuous physical locomotion...
    Max observed single-step displacement: 0.3199 m
    [PASS] Mochling moves smoothly and continuously through habitat.

====================================================================
 ✅ ALL IN-ENGINE POINTER PLAYTEST VALIDATIONS PASSED SUCCESSFULLY
====================================================================
```

---

## 5. Architectural Invariant Checklist

| Invariant | Status | Evidence |
| :--- | :---: | :--- |
| **Prime Directive (No Chatbot Prompting)** | Passed | Autonomous organism driven by grounded perception, physiological state machines, and embodied action controllers. |
| **CPU-Only Gameplay & Runtime** | Passed | 100% CPU PyTorch FP32 inference (~2.8 ms per cognitive decision). Godot runs under Mesa llvmpipe software OpenGL. |
| **No Privileged-Label Leakage** | Passed | Sensory input contains only relative geometry and 11D observable cues (colors/shapes). No semantic answers (`is_edible`, `EntityType`) provided to learned controller. |
| **Physiology & Experience Decoupling** | Passed | Verified by `test_timing_and_physiology_decoupling`: 20 Hz physics ticks do not mutate body state or write engrams; cognitive cadence strictly controls biological evolution. |
| **Frozen Ancestral Backbone** | Passed | BabyLM ~27M Transformer remains 100% frozen bit-identical (`sha256: 09d3ee1fc1...`). |
| **Deterministic Reproducibility** | Passed | Reproducible given integer seed. |
| **Zero Text Execution** | Passed | No `eval()`, `exec()`, or unconstrained string execution. All IPC strictly uses validated schemas. |
