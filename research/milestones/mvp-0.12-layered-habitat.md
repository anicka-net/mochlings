# Project Mochi — MVP-0.12 Milestone Report
## Layered Habitat Topology & Continuous Multi-Level Embodiment

**Date:** October 8, 2026  
**Status:** Complete & Verified on CPU  
**Ancestral Model:** `qyxu1994/instanton-childes-heavy` (~27M parameters, frozen bit-identical; ancestor hash `a46ef8a6c119f733`)  
**Trained Bridge Checkpoint:** `checkpoints/grounding/childes_mvp011_bridge.pt` (frozen bit-identical; SHA-256 verified)  
**World Profiles:** `layered_habitat` (36m × 14m multi-level playable terrarium) and `flat_debug` (16m × 12m research arena)  
**In-Engine Godot Playtest:** 10/10 automated pointer and interaction tests passing  
**Pytest Suite:** 289 passed, 4 xfailed (100% passing on CPU)  

---

## 1. Executive Summary & Design Vision

Prior to MVP-0.12, the Project Mochi playable terrarium operated on a flat 16m × 12m rectangular plane. While functional as an embodied benchmark visualizer, the space lacked a genuine sense of habitat, architectural place, and vertical physical presence:
- Entities sat on an undifferentiated continuous plane;
- The wandering mote appeared visually as a walking star rather than an ambient environmental stimulus;
- Mochling speech had no clear framing relative to grounded action;
- The world felt like an experiment arena rather than an artificial-life organism's dwelling.

Inspired structurally by the multi-level side-view architecture of the classic *Creatures* (1996) artificial-life environments—without copying any art, level geometry, or assets—**MVP-0.12 introduces a rich, 3-level layered habitat**:
1. **Preserved Research & Debug Arena (`--profile flat_debug`):** The legacy 16m × 12m flat environment remains untouched for controlled scientific regressions, legacy replays, and benchmark evaluation.
2. **Playable Layered Habitat (`--profile layered_habitat`):** A 36m × 14m multi-elevation terrarium featuring 7 distinct ecological zones across 3 discrete physical tiers (Nest Nook, Common Floor, Quiet Alcove, Toy Nursery Shelf, Wooden Bridge, Canopy Lookout, Greenhouse Garden Terrace) interconnected by 4 traversable ramps.
3. **Continuous Multi-Surface Locomotion:** The physical simulation translates neural intentions into continuous surface-constrained waypoint navigation across ramps and tiers at 20 Hz.
4. **Horizontal Scrolling Camera:** A smooth, invertible tracking camera scrolls dynamically across the 36m width, keeping the creature in readable focus while preserving coordinate precision for mouse interactions.
5. **Ethereal Stimulus & State Visuals:** The wandering mote is rendered as an organic glowing dust particle/firefly; Mochlings curl peacefully when resting in the nest; and dialogue is explicitly marked as experimental.
6. **Zero Brain & Weight Changes:** The neural controller, ancestral weights, and bridge checkpoint (`mvp-0.11`) remain 100% frozen, with zero privileged simulator labels leaked into observations.

---

## 2. Deterministic Habitat Topology Architecture

The layered habitat geometry is defined deterministically in `mochi.terrarium.topology` as a typed topological graph (`HabitatTopology`) composed of zones, walk surfaces, and traversable ramp connectors:

```
Level 2 (y=3.5)  [Canopy Lookout]                  [Greenhouse Garden Terrace]
                  x: [2.0, 14.0]                     x: [18.0, 34.0]
                          \                         /
                           \ (Ramp 2)     (Ramp 3) /
                            \                     /
Level 1 (y=8.0)         [Toy Nursery Shelf]  [Wooden Bridge]
                         x: [6.0, 18.0]       x: [20.0, 32.0]
                                  \           /
                                   \ (Ramp 1)/ (Ramp 0)
                                    \       /
Level 0 (y=12.2) [Nest Nook]   [Common Floor]        [Quiet Alcove]
                  x: [0.0, 8.0]  x: [8.0, 24.0]        x: [28.0, 36.0]
```

### Topological Specifications

| Level | Zone ID | Zone Name | X Bounds (m) | Elevation Y (m) | Type / Purpose |
|---|---|---|---|---|---|
| **0** | `nest_nook` | Nest Nook | [0.0, 8.0] | 12.2 | Primary bedding, resting, homeostatic recovery |
| **0** | `common_floor` | Common Floor | [8.0, 24.0] | 12.2 | Central corridor, toy play, transit hub |
| **0** | `quiet_alcove` | Quiet Alcove | [28.0, 36.0] | 12.2 | Inedible obstacle inspection, solitude |
| **1** | `nursery_shelf` | Toy Nursery Shelf | [6.0, 18.0] | 8.0 | Elevated shelf, toy exploration |
| **1** | `wooden_bridge` | Wooden Bridge | [20.0, 32.0] | 8.0 | Suspended walkway connecting upper ramps |
| **2** | `canopy_lookout` | Canopy Lookout | [2.0, 14.0] | 3.5 | High vantage point, lookout platform |
| **2** | `greenhouse_terrace` | Greenhouse Terrace | [18.0, 34.0] | 3.5 | Sweet food foraging, sunlight garden |

### Traversable Connectors (Ramps)

Ramps provide bidirectional physical connectivity between vertical tiers:
- **Ramp 0 (`ramp_floor_to_bridge`):** Connects Common Floor (Level 0, x=22.0) to Wooden Bridge (Level 1, x=22.0).
- **Ramp 1 (`ramp_nursery_to_floor`):** Connects Toy Nursery Shelf (Level 1, x=12.0) to Common Floor (Level 0, x=12.0).
- **Ramp 2 (`ramp_canopy_to_nursery`):** Connects Canopy Lookout (Level 2, x=8.0) to Toy Nursery Shelf (Level 1, x=8.0).
- **Ramp 3 (`ramp_bridge_to_greenhouse`):** Connects Wooden Bridge (Level 1, x=26.0) to Greenhouse Terrace (Level 2, x=26.0).

### Physical Surface Settling

In the layered habitat profile:
- Movable physical entities (`food`, `toy`, `obstacle`) settle onto the nearest valid surface beneath or adjacent to their position.
- Caretaker drag-and-drop operations snap dropped objects onto valid surface ledges within physics bounds.
- Non-draggable world fixtures (`nest`, `wandering_mote`) remain anchored to their functional definitions.

---

## 3. Embodied Motor Routing & Information Boundary Guarantees

### Strict Cognitive Information Boundary

A cornerstone invariant of Project Mochi is that the cognitive brain receives **only** creature-centric observations and **never** simulator-semantic answer keys or privileged world annotations.

In the layered habitat:
1. **Zero Privileged Topology Leakage:**
   - The neural controller (`MochiCausalBrain`) never receives `zone_id`, `surface_id`, `connector_id`, elevation layer indices, or planned route structures in its `Observation` or perceptual slots.
   - The brain observes only observable physical features: egocentric relative distances, angles, colors, and shapes of perceived objects, plus internal biological drives.
2. **Embodied Motor Translation:**
   - The brain proposes standard embodied action verbs (`APPROACH <target>`, `RETREAT <target>`, `LOOK`, `EAT`, `PUSH`, `WAIT`).
   - The physical embodiment subsystem (`TerrariumHabitat`) determines the physical path required to execute that motion across surfaces and ramps.
   - If the target is on a different vertical tier, Dijkstra multi-surface pathfinding resolves the intermediate waypoints (e.g. walk across Level 0 → enter Ramp 0 → ascend to Level 1 → enter Ramp 3 → ascend to Level 2).
   - Authoritative 20 Hz physics steps the creature smoothly along this trajectory at 0.8 m/s, strictly respecting ramp inclines and surface clamping.

---

## 4. Frozen Model & Weights Invariance

Project Mochi enforces strict separation between embodiment/world milestones and neural architecture changes. 

In MVP-0.12:
- **No weights were modified or retrained.**
- The ancestral language model backbone (`qyxu1994/instanton-childes-heavy`, ~27M parameters) remains completely frozen.
- The sensorimotor grounding bridge (`childes_mvp011_bridge.pt`) is preserved bit-identical.
- The named catalog resolves `mvp-0.11` as the canonical release checkpoint.
- CPU FP32 inference operates at ~35–45 ms latency per cognitive decision.

---

## 5. Frontend Presentation & Lived-In Game Feel

### Horizontal Tracking Camera with Invertible Transform

The layered habitat spans 36 simulation meters horizontally. At a standard 50 pixels/meter scale, this corresponds to an 1800-pixel wide world inside a 1280 × 800 display viewport:
- The camera smoothly interpolates (`lerp`) to center the Mochling horizontally.
- Camera scrolling is clamped between `0.0` and `(world_pixel_width - viewport_width)`.
- The coordinate projection system guarantees exact mathematical invertibility:
  $$\text{sim\_to\_screen}(\vec{p}) \longleftrightarrow \text{screen\_to\_sim}(\vec{s})$$
- Mouse motion, item dragging, pointing gestures, and touch interactions map accurately to simulation coordinates regardless of camera scroll offset.

### Procedural Side-View Structural Aesthetics

Rather than generic floating rectangles, the side-view terrarium renders distinct architectural features:
- **Level 0 (Floor):** Rich earthy soil bed with subtle grass tufting, mossy undergrowth, and stone alcoves.
- **Level 1 (Mezzanine):** Polished wooden timber shelves with structural vertical pillars anchored to the floor.
- **Level 2 (Canopy & Greenhouse):** Slanted glass ceiling trusses, sunlight warmth highlights, and garden foliage frames.
- **Ramps:** Textured wooden gangways and stair rungs connecting elevations.

### Ethereal Stimulus Redesign

The `wandering_mote`—previously rendered as an arbitrary geometric star—has been redesigned into a diegetic artificial-life stimulus:
- Visualized as a gentle, pulsing ember / glowing dust particle / terrarium firefly.
- Renders with soft multi-layered radial glow rings and organic luminosity oscillations.
- Provides a natural moving visual stimulus that engages the creature's exploratory curiosity without breaking immersion.

### Behavioral Animation States

`MochlingView` dynamically expresses physical and physiological states:
- **Nest Curling:** When resting or sleeping inside the nest at zero velocity, the creature curls into a rounded sleeping pose with closed eyes.
- **Pushing Exertion:** When exerting motor force against an obstacle, the Mochling leans forward with a braced physical posture.
- **Fatigue Waddling:** When fatigue is high, movement stride slows and ears droop.
- **Caretaker Touch Reaction:** Immediate squish deformation and joyful ear twitch upon caretaker contact.

### Transparent Dialogue Framing

The speech interface in `main.tscn` is explicitly designated as:
```text
💬 Talk (Experimental)
```
This reflects scientific modesty: caretaker text enters the causal context and biases token generation, but speech generation is not yet fully grounded or conversational.

---

## 6. Empirical Verification & Test Results

### 1. In-Engine Godot Pointer Playtest Suite (`playtest_validator.gd`)

The full end-to-end playtest harness was executed via Xvfb with the live authoritative Python server running `layered_habitat`:

```text
====================================================================
 🌸 MOCHI TERRARIUM — IN-ENGINE POINTER PLAYTEST VALIDATOR 🌸
====================================================================
[*] Waiting for connection to Python backend (127.0.0.1:40441)...
[+] Connected to backend! Resetting world to seed 42 and pausing for deterministic playtest...
[+] Initial WorldState received. Entities count: 8
    [Screenshot] Saved saves/playtest_0_initial.png

--- TEST 1: Caretaker Cursor Follows Mouse Motion ---
    Moving mouse to screen (465.0, 362.0) (sim: (8.5, 6.2))...
    Resulting terr.caretaker_cursor: (8.5, 6.2) (diff: 0.0000)
    [PASS] Caretaker cursor follows mouse motion accurately.

--- TEST 2: Drag Red Circle From A to B ---
    Position A: (20.0, 3.5) (screen: (1040.0, 227.0))
    [+] Successfully picked up red_berry (is_dragging=true, held_id=red_berry)
    Dragging to Position B: (10.0, 8.0) (screen: (540.0, 452.0))...
    Updated backend red_berry position: (10.0, 8.0)
    [PASS] Red circle dragged from A to B; backend coordinates visibly updated.

--- TEST 3: Click-and-Hold Visible Mochling Sets Touch State ---
    Visible Mochling screen pos: (265.0, 662.0) (sim: (4.5, 12.2))
    [+] Touch active! is_caretaker_touching=true, moch.is_touching=true
    [+] Backend confirmed player.is_touching=true.
    [PASS] Click-and-hold visible Mochling sets touch state; release clears touch state.

--- TEST 4: Right-Click Yellow Square Sets Pointed State/Highlight ---
    Yellow square (yellow_rock) at (31.0, 12.2) (screen: (1590.0, 662.0))
    [+] Local terr.pointed_entity_id = yellow_rock
    [PASS] Right-click yellow square sets pointed state and highlight.

--- TEST 5: Right-Click Empty Ground Clears Pointed State ---
    Right-clicking empty ground at (1.5, 1.5) (screen: (115.0, 127.0))...
    [PASS] Right-click empty ground clears pointed state.

--- TEST 6: Sequence Tracking & Stale Snapshot Reconciliation ---
    Current sequence state: sent=16, acked=16
    [PASS] Stale snapshot safely rejected: entity position was preserved without snap-back.

--- TEST 7: Caretaker Supplies Shelf Drag-Drop Spawning ---
    Current habitat entity count: 8
    Clicking shelf slot 0 at (1120.0, 152.0)...
    [+] Successfully picked up Sweet Berry from shelf (is_dragging_shelf_item=true)
    Dragging into habitat floor at sim (8.0, 8.0) (screen (440.0, 452.0))...
    [PASS] Caretaker shelf item dragged and dropped into habitat; entity spawned successfully (total: 9).

--- TEST 8: Continuous Locomotion & Living Terrarium Movement ---
    Resuming simulation to observe continuous physical locomotion...
    Max observed single-step displacement: 0.1200 m
    [PASS] Mochling movement is consistent with the 20 Hz authoritative physics path.

--- TEST 9: Caretaker Dialogue Protocol & Prefix-Conditioned Generation ('say' command) ---
    Sending 'say' command: 'look at the sweet red berry'...
    [+] Mochling responded: "hunting."
    [PASS] Caretaker dialogue input and prefix-conditioned Mochling response verified.

--- TEST 10: Layered Habitat Topology, Scrolling Camera, & Reconnection ---
    [+] Authoritative 36x14 layered habitat bounds confirmed.
    Camera scroll before: 0.0 px, after: 775.0 px
    [+] Camera scroll tracked creature across horizontal habitat.
    [+] Coordinate transform is exact under camera scroll.
    [+] Ethereal wandering mote stimulus verified.
    Testing socket reconnect...
    [+] Clean reconnection confirmed.

====================================================================
 ✅ ALL IN-ENGINE POINTER PLAYTEST VALIDATIONS PASSED SUCCESSFULLY
====================================================================
```

### 2. Comprehensive Pytest Regression Results

Executed under `HF_HUB_OFFLINE=1` on standard CPU:
```text
================== 289 passed, 4 xfailed in 216.13s (0:03:36) ==================
```
- Topology structure, reachability graph, and ramp connectivity: **Passed**.
- Creature multi-tier ascent and descent across ramps: **Passed**.
- Information boundary zero-leakage test: **Passed**.
- Persistence and save/load state round-trip across profiles: **Passed**.
- All historical checkpoints, memory consolidations, and neural regressions: **Passed**.

---

## 7. Operational Instructions

### Launching the Layered Playable Habitat
```bash
# Default mode: launches authoritative Python backend and Godot client in layered habitat
mochi-terrarium

# Explicit profile flag
mochi-terrarium --profile layered_habitat
```

### Running Controlled Research Experiments (Flat Arena Profile)
```bash
# Research arena profile for reproducible bench experiments
mochi-terrarium --profile flat_debug --headless
```

### Automated Pointer Playtest
```bash
bash scripts/run_playtest_validation.sh
```
