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

The layered habitat geometry is defined deterministically in `mochi.terrarium.topology` as a typed topological graph (`HabitatTopology`) composed of 2D zone bounding boxes, 1D traversable walk surfaces, and physically continuous ramp segments:

```
Level 2 (Canopy/Garden):
  [Canopy Lookout (y=4.0)]                    [Greenhouse Terrace (y=3.5)]
       x: [3.0, 13.0]                                 x: [14.0, 31.0]
              \                                             /
  (ramp_upper_ \                                           / (ramp_mid_
    mid_west)   \                                         /   upper_east)
                 \                                       /
Level 1 (Nursery/Bridge):
         [Toy Nursery (y=8.0)] === [Wooden Bridge (y=7.6)]
             x: [2.0, 12.0]     |      x: [13.0, 25.0]
                   \            |             \
       (ramp_lower_ \     (ramp_nursery_       \ (ramp_mid_
        mid_center)  \       bridge)            \   lower_east)
                      \                          \
Level 0 (Floor):       \                          \
  [Nest Nook (y=12.2)] === [Common Floor (y=12.5)] === [Quiet Alcove (y=12.2)]
     x: [1.0, 6.0]               x: [7.0, 25.0]               x: [26.0, 35.0]
```

### Distinction Between Zone Bounds and Walk Surfaces

To prevent ambiguity between 2D regional classifications and 1D walkable geometry, Project Mochi establishes two strictly separate concepts:

1. **Zone Bounds (`HabitatZone`, 2D AABB):**
   Axis-aligned bounding boxes $(x_{\min}, x_{\max}, y_{\min}, y_{\max})$ that partition the habitat into named biological and functional territories. Used for camera framing, regional presence classification, and debug inspection.
2. **Walk Surfaces (`HabitatSurface`, 1D Segments):**
   Continuous linear segments from $(x_{\text{start}}, y_{\text{start}})$ to $(x_{\text{end}}, y_{\text{end}})$ that Mochlings and entities physically occupy. Every junction $(x, y)$ between adjacent surfaces has identical start/end coordinates (zero vertical cliff), guaranteeing that physics integration spends arclength budgets continuously without teleports.

### Authoritative Zone Bounds (AABB)

| Level | Zone ID | Zone Name | X Range (m) | Y Range (m) | Functional Role |
|---|---|---|---|---|---|
| **0** | `nest_nook` | Nest Nook | [0.5, 7.0] | [10.0, 13.5] | Recessed nest, soft bedding, sleep recovery |
| **0** | `main_floor` | Common Floor | [7.0, 25.0] | [10.0, 13.5] | Broad corridor, transit hub, mossy ground |
| **0** | `alcove` | Quiet Alcove | [25.0, 35.5] | [10.0, 13.5] | Sheltered corner, obstacle investigation |
| **1** | `nursery` | Toy Nursery | [1.5, 13.0] | [6.5, 9.5] | Middle ledge for blocks and toys |
| **1** | `bridge` | Wooden Bridge | [13.0, 25.0] | [6.0, 9.0] | Suspended plank walkway spanning center |
| **2** | `lookout` | Canopy Lookout | [2.0, 14.0] | [1.5, 5.5] | High canopy perch (West), ambient sun |
| **2** | `garden` | Greenhouse Terrace | [14.0, 32.0] | [1.5, 5.5] | Elevated garden planters (East), sweet food |

### Authoritative Walk Surfaces (1D Line Segments)

| Surface ID | X Range (m) | Y Coordinates (m) | Type | Adjoining Transitions |
|---|---|---|---|---|
| `surf_nest` | [1.0, 6.0] | $y = 12.2$ | Flat surface | Junction with `ramp_nest_main` at (6.0, 12.2) |
| `ramp_nest_main` | [6.0, 7.0] | $y: 12.2 \to 12.5$ | Transition ramp | Connects `surf_nest` (6.0, 12.2) to `surf_main` (7.0, 12.5) |
| `surf_main` | [7.0, 25.0] | $y = 12.5$ | Flat surface | Junctions with `ramp_nest_main`, `ramp_main_alcove`, `ramp_lower_mid_center` |
| `ramp_main_alcove` | [25.0, 26.0] | $y: 12.5 \to 12.2$ | Transition ramp | Connects `surf_main` (25.0, 12.5) to `surf_alcove` (26.0, 12.2) |
| `surf_alcove` | [26.0, 35.0] | $y = 12.2$ | Flat surface | Junctions with `ramp_main_alcove`, `ramp_mid_lower_east` |
| `surf_nursery` | [2.0, 12.0] | $y = 8.0$ | Flat surface | Junctions with `ramp_upper_mid_west`, `ramp_lower_mid_center`, `ramp_nursery_bridge` |
| `ramp_nursery_bridge` | [12.0, 13.0] | $y: 8.0 \to 7.6$ | Transition ramp | Connects `surf_nursery` (12.0, 8.0) to `surf_bridge` (13.0, 7.6) |
| `surf_bridge` | [13.0, 25.0] | $y = 7.6$ | Flat surface | Junctions with `ramp_nursery_bridge`, `ramp_mid_upper_east`, `ramp_mid_lower_east` |
| `surf_lookout` | [3.0, 13.0] | $y = 4.0$ | Flat surface | Junction with `ramp_upper_mid_west` at (5.5, 4.0) |
| `surf_garden` | [14.0, 31.0] | $y = 3.5$ | Flat surface | Junction with `ramp_mid_upper_east` at (25.5, 3.5) |

### Traversable Inter-Level Ramps

| Ramp ID | X Range (m) | Y Coordinates (m) | Connects Surfaces |
|---|---|---|---|
| `ramp_lower_mid_center` | [11.5, 16.5] | $y: 8.0 \to 12.5$ | `surf_nursery` (11.5, 8.0) $\longleftrightarrow$ `surf_main` (16.5, 12.5) |
| `ramp_mid_lower_east` | [24.5, 29.0] | $y: 7.6 \to 12.2$ | `surf_bridge` (24.5, 7.6) $\longleftrightarrow$ `surf_alcove` (29.0, 12.2) |
| `ramp_mid_upper_east` | [20.0, 25.5] | $y: 7.6 \to 3.5$ | `surf_bridge` (20.0, 7.6) $\longleftrightarrow$ `surf_garden` (25.5, 3.5) |
| `ramp_upper_mid_west` | [2.5, 5.5] | $y: 8.0 \to 4.0$ | `surf_nursery` (2.5, 8.0) $\longleftrightarrow$ `surf_lookout` (5.5, 4.0) |

### Physical Surface Settling

In the layered habitat profile:
- Movable physical entities (`food`, `toy`, `obstacle`) settle onto the nearest valid surface beneath or adjacent to their position via `topology.settle_position(pos)`.
- Caretaker drag-and-drop operations, as well as socket disconnection during an active grab, settle dropped objects cleanly onto valid surfaces within bounds.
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
   - If the target is on a different vertical tier, exact state-based Dijkstra shortest-path search resolves the optimal intermediate waypoints (e.g. walk across Level 0 `surf_main` → enter `ramp_lower_mid_center` → ascend to Level 1 `surf_nursery` → traverse `ramp_nursery_bridge` to `surf_bridge` → enter `ramp_mid_upper_east` → ascend to Level 2 `surf_garden`).
   - Authoritative 20 Hz physics steps the creature continuously along this trajectory at 0.8 m/s, strictly budgeting arclength traversal ($0.04$ m per $50$ ms step) with zero junction jumping.
3. **Telemetry Boundary vs. Cognitive Observation Boundary:**
   - The topology graph, surface segments, zone bounds, and motor waypoint route exist solely within `TerrariumHabitat` and `TerrariumTopology` in the physical embodiment engine.
   - For visual inspection, this topological state is emitted over IPC in the client debug telemetry bundle and consumed by the Godot visualizer and F1 science HUD.
   - It is strictly omitted and filtered out from the `Observation` dataclass, perceptual feature slots, working interaction state, and neural model tensor inputs. Tests in `tests/terrarium/test_layered_habitat.py::test_information_boundary_zero_topology_leakage` enforce this separation across all slot fields and observation attributes.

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
