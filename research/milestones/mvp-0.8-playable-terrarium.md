# Milestone Report — MVP-0.8: Playable Terrarium Vertical Slice

**Status:** Completed  
**Date:** 2026-10-03  
**Implementation Branch/Commit:** `main`  
**Primary Checkpoint:** `checkpoints/grounding/childes_mvp07b_bridge.pt` (3.25 MB)  
**Ancestral Model:** `qyxu1994/instanton-childes-heavy` (~27M parameters, frozen)  
**Test Suite:** 100 passed, 4 xfailed (historical ablation) on 100% CPU  

---

## 1. Executive Summary

Milestone **MVP-0.8** achieves the first playable, interactive vertical slice of Project Mochi. It connects the validated neural organism from MVP-0.7b (`MochiCausalBrain` with working interaction state, bounded exploration, and episodic engram memory) to an embodied, real-time graphical habitat built in Godot 4.

The core product test for this milestone was established as:
> *"There is a little creature visibly living in a small world. I can reach into that world, interact with it and its objects, and visibly observe that its actions, physiology, and memories are real rather than scripted animation."*

This test has been met with zero compromises to scientific integrity:
1. **Authoritative Science Core:** The Godot client contains no cognition or physics simulation; all transitions, sensory encoding, and neural forward passes execute in Python.
2. **Diegetic Caretaker Interaction:** The player interacts as an embodied caretaker (moving objects, petting the creature, pointing to guide sensory attention) without injecting privileged reward or food answer keys.
3. **Transparent Scientific Observability:** Live in-game overlays (F1 Science Telemetry and F2 Episodic Engram Viewer) allow researchers and players to watch raw transformer logits, validity masks, exploration decisions, and episodic retrieval in real time.
4. **100% CPU Runtime Invariant:** Both the Python simulation and the Godot frontend run on commodity CPU hardware with ~40 ms inference latency and zero GPU requirements.

---

## 2. Architecture & Subsystem Boundaries

The playable vertical slice strictly maintains the 8 architectural boundaries of Project Mochi:

```
+-------------------------------------------------------------------------------+
|                            Godot 4 Presentation Tier                          |
|  - Chibi Mochling Appearance (head/eye scale, ears, blushing, waddling gait)  |
|  - Diegetic Caretaker Cursor (touching, pointing guideline, object dragging)   |
|  - F1 Science Overlay (raw & masked action logits, CPU latency, drives)       |
|  - F2 Episodic Memory Viewer (card inspection of retrieved & formed engrams)  |
+-------------------------------------------------------------------------------+
                                      ^  |
                 Localhost TCP IPC    |  |  Player Commands
              (Line-Delimited JSON)   |  |  (point_at, touch, move_object, pause)
                                      |  v
+-------------------------------------------------------------------------------+
|                        Authoritative Python Core Tier                         |
|  - mochi.terrarium.habitat: TerrariumHabitat (16m x 12m cozy physics world)   |
|  - mochi.brain.causal: MochiCausalBrain (Frozen 27M BabyLM + 3.25MB bridge)   |
|  - mochi.brain.selection: OrganismActionSelector (validity mask + exploration) |
|  - mochi.perception.working_state: WorkingInteractionState (zero leakage)    |
|  - mochi.memory.bank: EngramMemoryBank (bounded CPU cosine similarity bank)   |
|  - mochi.terrarium.persistence: TerrariumSaveManager (full state JSON bundle) |
+-------------------------------------------------------------------------------+
```

### Protocol v1.0
Communication uses newline-delimited JSON strings over a localhost TCP socket (`127.0.0.1:8765`). This design choice:
- Introduces zero heavy third-party networking dependencies in Python (`socket`, `threading`, `json` only);
- Requires zero external plugins in Godot (`StreamPeerTCP` is built into Godot core);
- Achieves sub-millisecond IPC latency (<0.5 ms);
- Enables trivial inspection, record-and-replay, and headless automated testing.

---

## 3. Caretaker Mechanics & Physical Grounding

The player's presence in the habitat is strictly embodied and diegetic:
- **Object Manipulation:** The caretaker can pick up and reposition objects (e.g., bringing a red berry closer or moving an inedible obstacle away). The Mochling detects coordinate shifts via standard distance and field-of-view perception on subsequent ticks; no artificial notifications or privileged signals are sent.
- **Physical Petting / Comfort:** Clicking and holding on the Mochling while the caretaker hand is within reach exerts gentle, comforting tactile feedback. This triggers a subtle physiological effect (minor fatigue reduction and curiosity boost), reflected visually by blushing cheeks and a gentle floating emote.
- **Pointing & Attention Guidance:** Right-clicking on an object directs a soft attention beam toward it, setting `attended_target_id` in the sensory observation without forcing any action. The neural brain remains free to evaluate its own action probabilities.

---

## 4. Quantitative Verification & Telemetry

| Metric | Target | Measured Result | Status |
|---|---|---|---|
| **CPU Decision Latency** | $\le 100$ ms | **40–45 ms** | Pass |
| **Simulation Tick Rate** | 2–3 Hz | **2.5 Hz** (configurable) | Pass |
| **IPC Roundtrip Latency** | $\le 5$ ms | **< 0.5 ms** | Pass |
| **Bridge Checkpoint Size** | $\le 4$ MB | **3.25 MB** | Pass |
| **Backbone Parameters** | Strictly Frozen | **27.4M (100% frozen)** | Pass |
| **Trainable Parameters** | $\le 1$M | **852,485** | Pass |
| **Privileged Label Leakage** | Zero | **0 fields leaked** (`is_edible`, `nutrition` hidden) | Pass |
| **Godot Client Compatibility** | Headless & GL | **Code 0, 0 errors** on Godot 4.6 | Pass |
| **Full Test Suite** | All passing on CPU | **100 passed, 4 xfailed** | Pass |

### Deterministic Seed Trace (Seed 42)
Running the terrarium with seed 42 demonstrates:
1. Mochling spawns near nest at $(3.5, 3.5)$ with initial drives (`energy: 0.55`, `hunger: 0.75`, `fatigue: 0.15`, `curiosity: 0.60`).
2. Identifies visible objects: `red_berry` at $(10.5, 6.5)$, `yellow_rock` at $(6.5, 4.5)$, `blue_star` at $(12.5, 3.5)$, `green_herb` at $(4.5, 9.0)$.
3. Selects `APPROACH` toward nearest entity, enters contact threshold, evolves working interaction state to `contact_state=True`.
4. Inspects (`LOOK`), samples via bounded exploration, forms self-generated engram with observable sensory features and physical outcome, and records it to `EngramMemoryBank`.

---

## 5. Artifacts Created in MVP-0.8

1. **Python Terrarium Engine (`mochi/terrarium/`):**
   - `appearance.py`: Phenotype dataclass (`MochlingAppearance`).
   - `protocol.py`: Protocol v1.0 schemas and command parsers.
   - `habitat.py`: `TerrariumHabitat` simulation with caretaker interactions.
   - `persistence.py`: `TerrariumSaveManager` for session serialization.
   - `session.py`: Authoritative `TerrariumSession` coordinating simulation, brain, and memory.
   - `server.py`: Multi-threaded localhost TCP server.
   - `cli.py` & `__main__.py`: CLI runners supporting GUI and headless execution.
2. **Godot 4 Client (`terrarium/`):**
   - `project.godot`: Godot 4 configuration with `gl_compatibility` renderer.
   - `scenes/main.tscn`: Main interactive scene.
   - `scripts/main.gd`: Root orchestrator.
   - `scripts/network_client.gd`: Non-blocking TCP client.
   - `scripts/mochling_view.gd`: Procedural chibi organism drawing and animations.
   - `scripts/terrarium_view.gd`: Habitat rendering, entities, and caretaker interactions.
   - `scripts/debug_overlay.gd`: F1 science telemetry inspection overlay.
   - `scripts/memory_viewer.gd`: F2 episodic engram card viewer.
   - `scripts/ui_controller.gd`: Top bar controls and help legend.
3. **Comprehensive Test Suite (`tests/terrarium/`):**
   - `test_protocol.py`: Protocol parsing and zero-leakage checks.
   - `test_habitat.py`: Geometry, entity movement, touch interaction.
   - `test_persistence.py`: Session save/restore round-trip fidelity.
   - `test_session.py`: Authoritative stepping and command dispatching.
   - `test_server.py`: TCP socket integration test.
4. **Documentation:**
   - `docs/playable_terrarium.md`: Architecture and user guide.
   - `pyproject.toml`: Registered `mochi-terrarium` entry point.

---

## 6. Milestone Conclusion

MVP-0.8 successfully delivers a living, interactive vertical slice. The project has transitioned from headless academic benchmarking into a tangible digital terrarium where human caretakers can observe, interact with, and verify the cognitive and physiological dynamics of an embodied neural organism.
