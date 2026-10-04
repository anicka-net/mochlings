# Milestone Report — MVP-0.8.2: Real Caretaker Embodiment

**Status:** Completed  
**Date:** 2026-10-04  
**Implementation Branch/Commit:** `main`  
**Primary Checkpoint:** `checkpoints/grounding/childes_mvp07b_bridge.pt` (3.26 MB)  
**Ancestral Model:** `qyxu1994/instanton-childes-heavy` (~27M parameters, 100% frozen)  
**Test Suite:** 113 passed, 4 xfailed (historical ablation) on 100% CPU  
**In-Engine Validation:** 6/6 automated in-engine playtest validations passed in Godot 4 via Mesa llvmpipe (software OpenGL)  

---

## 1. Executive Summary

Milestone **MVP-0.8.2** solves the core player–organism sensorimotor boundary in Project Mochi. Previous versions allowed manual input, but suffered from three fundamental sensorimotor defects:

1. **Stale State Overwrites & Cursor Drift:** Local mouse cursor coordinates were round-tripped through backend world snapshots, causing older serialized coordinates to overwrite active mouse motion and making the cursor appear to "move by itself".
2. **Object Snap-Back:** Dragged objects lacked an explicit lifecycle (`begin_grab`, `move_grabbed`, `end_grab`), so stale asynchronous snapshots from the simulation loop would snap recently released objects back to prior in-flight coordinates.
3. **Privileged Gestures & Lack of Neural Perception:** Pointing previously updated `Observation.attended_target_id` as an oracle simulation shortcut that bypassed sensory limits. The neural `MochiCausalBrain` had no perceptual projector for human presence or gestures and could not perceive pointing or touch.

In MVP-0.8.2, the human caretaker is established as a legitimate, physically grounded, non-privileged sensory source within the Mochling's environment:
- **Local Responsive Input:** The local caretaker pointer is tracked and rendered at 60 FPS locally without lag or snapshot overwrites.
- **Protocol v1.1 Sequence Tracking:** All player interaction commands carry monotonic `player_seq` integers. The backend echoes `last_applied_player_seq`, and the Godot frontend reconciles snapshots using optimistic local position locks until the backend acknowledges completion.
- **Grab Lifecycle:** Explicit `begin_grab`, `move_grabbed`, and `end_grab` lifecycle messages ensure seamless pick-up, movement, and release without snap-back.
- **Grounded Caretaker Perception:** A dedicated 18-dimensional `CaretakerPercept` is encoded by `SensoryEncoder` and projected via a learned `CaretakerPrefixProjector` into the ancestral Transformer prefix layout `[BODY] [ENTITIES] [CARETAKER] [WORKING] [MEMORIES] [QUERY]`.
- **Caretaker Curriculum & Verified Policy Shift:** The bridge is trained on a balanced curriculum (pointing, counter-pointing, touch soothing, holding curiosity, and idle caretaker presence) achieving:
  - **+0.9996** mean target probability delta toward pointed objects;
  - **100.0%** pointing responsiveness;
  - **100.0%** counter-pointing shift rate;
  - **100.0%** touch soothe / pause rate;
  - **Zero semantic leakage.**

---

## 2. Architecture & Sensorimotor Boundary

```
+---------------------------------------------------------------------------------------+
|                              Godot 4 Client Presentation                              |
|  - Local Pointer: 60 FPS direct mouse tracking (never overwritten by server state)    |
|  - Optimistic Drag Lifecycle: begin_grab -> move_grabbed -> end_grab                  |
|  - Sequence Reconciliation: locks local entity pos until last_applied_player_seq >= sent|
|  - Caretaker HUD: Local (x,y), Backend (x,y), Seq (sent/ack), Gesture, Touch, Point  |
+---------------------------------------------------------------------------------------+
                                           ^  |
                      Localhost TCP IPC    |  |  Protocol v1.1
               (Line-Delimited JSON)       |  |  (player_seq on all commands;
                                           |  |   player_ack responses)
                                           |  v
+---------------------------------------------------------------------------------------+
|                                Authoritative Python Backend                           |
|  - Server Decoupling: High-frequency motion yields direct player_ack (no socket flood)|
|  - TerrariumHabitat: Evaluates bounds, holds, and touch physical constraints          |
|  - SensoryEncoder: Resolves pointed_entity_id -> distance-sorted slot (0..7)         |
|  - 18D CaretakerPercept: [5 continuous, 4 gesture one-hot, 9 slot one-hot]           |
+---------------------------------------------------------------------------------------+
                                           ^  |
                                           |  v
+---------------------------------------------------------------------------------------+
|                      MochiCausalBrain (Frozen Ancestor + Bridge)                      |
|  - Ancestor: ~27M BabyLM (qyxu1994/instanton-childes-heavy), 100% frozen bit-identical|
|  - Multimodal Prefix: [BODY] [ENTITIES] [CARETAKER] [WORKING] [MEMORIES] [QUERY]      |
|  - CaretakerPrefixProjector: 18D -> 256D Linear + LayerNorm (834,566 total params)     |
|  - Action Selection: Validity Mask + Bounded Exploration (CPU FP32, ~35ms)            |
+---------------------------------------------------------------------------------------+
```

---

## 3. Protocol v1.1 Specifications

Protocol v1.1 introduces sequence tracking, lifecycles, and decoupled acknowledgement:

| Command | Fields | Response / Broadcast |
|---|---|---|
| `begin_grab` | `entity_id: str, x: float, y: float, player_seq: int` | Direct `player_ack` (or broadcast if paused) |
| `move_grabbed` | `entity_id: str, x: float, y: float, player_seq: int` | Direct `player_ack` (rate limited 20 Hz, zero socket flood) |
| `end_grab` | `entity_id: str, x: float, y: float, player_seq: int` | Direct `player_ack` (or broadcast if paused) |
| `move_hand` | `x: float, y: float, player_seq: int` | Direct `player_ack` (rate limited 20 Hz) |
| `touch_mochling` | `is_touching: bool, player_seq: int` | Direct `player_ack` |
| `point_at` | `entity_id: Optional[str], player_seq: int` | Direct `player_ack` |

### Reconciliation Rule
When receiving an incoming `WorldState` snapshot:
```gdscript
if incoming_seq < pending_reconcile_seq:
    # Retain optimistic local entity position; reject stale snapshot overwrite
    preserve_local_position(entity_id)
else:
    # Acknowledged by backend; reconcile to authoritative coordinates
    pending_reconcile_entity_id = ""
```

---

## 4. Grounded Caretaker Sensory Encoding

Rather than passing symbolic answers to the brain, the creature senses the human caretaker as an 18-dimensional numerical feature vector:

$$\mathbf{v}_{\text{caretaker}} = \begin{bmatrix} p & \frac{x_{\text{rel}}}{d_{\max}} & \frac{y_{\text{rel}}}{d_{\max}} & \frac{d}{d_{\max}} & c_{\text{touch}} & \mathbf{1}_{\text{gesture}} \in \mathbb{R}^4 & \mathbf{1}_{\text{slot}} \in \mathbb{R}^9 \end{bmatrix}^T$$

- **Presence & Relative Geometry (4 dims):** $p \in \{0, 1\}$, normalized relative coordinates, distance.
- **Physical Contact (1 dim):** $c_{\text{touch}} \in \{0, 1\}$.
- **Gesture Type (4 dims one-hot):** `NONE`, `POINT`, `TOUCH`, `HOLD_OBJECT`.
- **Pointed Target Slot (9 dims one-hot):** Distance-sorted entity slots $0 \dots 7$, plus slot $8$ for unassigned/none.
- When $p = 0$, $\mathbf{v}_{\text{caretaker}} = \mathbf{0}_{18}$.

The prefix layout in `MochiCausalBrain` is strictly indexed:
- Token 0: `[BODY]` (1 token)
- Tokens 1..8: `[ENTITIES]` (8 distance-sorted slots)
- Token 9: `[CARETAKER]` (1 token)
- Token 10: `[WORKING_INTERACTION]` (1 token)
- Tokens 11..14: `[EPISODIC_MEMORIES]` (4 slots)
- Token 15: `[ACTION_QUERY]` (1 token)

Subsequent token indices remain fixed whether the caretaker is present or absent (`caretaker_mask = 0`), preserving downstream positional embeddings.

---

## 5. Training Curriculum & Quantitative Results

A balanced curriculum was synthesized and trained using `SensorimotorTrainer` without altering the frozen ancestral backbone:
- **Pointing:** Multi-entity setups where the caretaker points at candidate items.
- **Counter-Pointing:** Contrast pairs where Entity A is nearby ($d=0.8\,\text{m}$) and Entity B is distant ($d=2.2\,\text{m}$). Without pointing, the Mochling naturally chooses Entity A; when the caretaker points at Entity B, attention shifts to Entity B.
- **Touch:** Gentle contact inducing soothing pauses (`WAIT`).
- **Holding:** Objects held by the caretaker evoke investigative interest.
- **Idle & Anchor Preservation:** 50% of exploration and working-state samples present an idle caretaker (`gesture=NONE`) to teach the model that idle presence does not disturb normal autonomous behavior.

### Quantitative Verification Gate

| Evaluation Metric | Baseline / Requirement | MVP-0.8.2 Measured | Status |
|---|---|---|---|
| **Mean Pointing Target Probability Delta** | $> +0.1000$ | **+0.9996** | **PASS** |
| **Pointing Responsiveness Rate** | $\ge 80.0\%$ | **100.0%** | **PASS** |
| **Counter-Pointing Shift Rate** | $\ge 70.0\%$ | **100.0%** | **PASS** |
| **Touch Soothe / Pause Rate** | $\ge 80.0\%$ | **100.0%** | **PASS** |
| **Bit-Identical Backbone Invariance** | $0$ modified weights | **100% Bit-Identical** | **PASS** |
| **Zero Semantic / Answer-Key Leakage** | No privileged keys | **Verified True** | **PASS** |
| **Pytest Full Unit Test Suite** | 100% pass on CPU | **113 passed, 0 failed** | **PASS** |

---

## 6. In-Engine Automated Playtest Results

Using `./scripts/run_playtest_validation.sh`, the test runs inside a headless Xvfb environment driving the real Godot 4 binary with Mesa llvmpipe software OpenGL:

- **TEST 1: Caretaker Cursor Follows Mouse Motion:** Local pointer tracked accurately ($\Delta d = 0.0000$).
- **TEST 2: Drag Red Circle From A to B:** Picked up `red_berry`, dragged smoothly across intermediate points to $(7.0, 5.0)$, released, and backend coordinates confirmed without snap-back.
- **TEST 3: Click-and-Hold Mochling Sets Touch State:** `is_touching=true` set, pet animation active, released cleanly.
- **TEST 4: Right-Click Yellow Square Sets Pointed State:** `pointed_entity_id=yellow_rock` set and highlighted with targeting reticle.
- **TEST 5: Right-Click Empty Ground Clears Pointed State:** Pointed reticle cleared on ground click.
- **TEST 6: Sequence Tracking & Stale Snapshot Reconciliation:** Synthesized stale snapshot ($seq=1$) safely rejected; object position held steady without snap-back.

---

## 7. Compliance Checklist

- [x] **Organism First:** No conversational prompt wrappers; biological drives and grounded perception govern all actions.
- [x] **Epistemic Modesty:** No claims of sentience; functional embodiment only.
- [x] **100% CPU Runtime Invariant:** Both Python backend (PyTorch FP32) and Godot frontend (Mesa llvmpipe) run on commodity CPU.
- [x] **No privileged-label leakage:** Neural model senses only observable geometry and distance-sorted slots; zero affordance or edible keys.
- [x] **Agnostic Serialization:** Bridge weights and save files load cleanly via `torch.load(..., map_location="cpu")`.
