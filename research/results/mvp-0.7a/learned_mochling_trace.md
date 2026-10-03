# MVP-0.7a Canonical Learned-Mochling Acceptance Trace

**Controller Type:** `MochiCausalBrain`  
**Pretrained Ancestor:** `qyxu1994/instanton-childes-heavy` (hash: `a46ef8a6c119f733`)  
**Trainable Parameters:** `811526` (pure bridge)  
**Initial Memory Bank Size:** `0`  
**Final Memory Bank Size:** `0`  

---

## Phase 1: Cold-Start Exploration, Rejection, and Target Redirection

- **Position:** `[11.5, 10.0]` | **Hunger:** `0.757`
- **Perceived Entities:** yellow_square_rock (square, yellow, dist=1.5), red_circle_berry (circle, red, dist=3.5)
- **🧠 Retrieved Memories:** *None*
- **Proposed Action:** `APPROACH` -> `yellow_square_rock`
- **Executed Status:** `success`

- **Position:** `[11.5, 10.0]` | **Hunger:** `0.765`
- **Perceived Entities:** yellow_square_rock (square, yellow, dist=0.0), red_circle_berry (circle, red, dist=2.0)
- **🧠 Retrieved Memories:** *None*
- **Proposed Action:** `APPROACH` -> `yellow_square_rock`
- **Executed Status:** `success`

- **Position:** `[11.5, 10.0]` | **Hunger:** `0.772`
- **Perceived Entities:** yellow_square_rock (square, yellow, dist=0.0), red_circle_berry (circle, red, dist=2.0)
- **🧠 Retrieved Memories:** *None*
- **Proposed Action:** `APPROACH` -> `yellow_square_rock`
- **Executed Status:** `success`

- **Position:** `[11.5, 10.0]` | **Hunger:** `0.78`
- **Perceived Entities:** yellow_square_rock (square, yellow, dist=0.0), red_circle_berry (circle, red, dist=2.0)
- **🧠 Retrieved Memories:** *None*
- **Proposed Action:** `APPROACH` -> `yellow_square_rock`
- **Executed Status:** `success`

- **Position:** `[11.5, 10.0]` | **Hunger:** `0.787`
- **Perceived Entities:** yellow_square_rock (square, yellow, dist=0.0), red_circle_berry (circle, red, dist=2.0)
- **🧠 Retrieved Memories:** *None*
- **Proposed Action:** `LOOK` -> `yellow_square_rock`
- **Executed Status:** `success`

- **Position:** `[11.5, 10.0]` | **Hunger:** `0.795`
- **Perceived Entities:** yellow_square_rock (square, yellow, dist=0.0), red_circle_berry (circle, red, dist=2.0)
- **🧠 Retrieved Memories:** *None*
- **Proposed Action:** `LOOK` -> `yellow_square_rock`
- **Executed Status:** `success`

- **Position:** `[11.5, 10.0]` | **Hunger:** `0.757`
- **Perceived Entities:** yellow_square_rock_2 (square, yellow, dist=1.5), red_circle_berry_2 (circle, red, dist=3.5)
- **🧠 Retrieved Memories:** *None*
- **Proposed Action:** `APPROACH` -> `yellow_square_rock_2`
- **Executed Status:** `success`

- **Position:** `[11.5, 10.0]` | **Hunger:** `0.765`
- **Perceived Entities:** yellow_square_rock_2 (square, yellow, dist=0.0), red_circle_berry_2 (circle, red, dist=2.0)
- **🧠 Retrieved Memories:** *None*
- **Proposed Action:** `APPROACH` -> `yellow_square_rock_2`
- **Executed Status:** `success`

- **Position:** `[11.5, 10.0]` | **Hunger:** `0.772`
- **Perceived Entities:** yellow_square_rock_2 (square, yellow, dist=0.0), red_circle_berry_2 (circle, red, dist=2.0)
- **🧠 Retrieved Memories:** *None*
- **Proposed Action:** `APPROACH` -> `yellow_square_rock_2`
- **Executed Status:** `success`

- **Position:** `[11.5, 10.0]` | **Hunger:** `0.78`
- **Perceived Entities:** yellow_square_rock_2 (square, yellow, dist=0.0), red_circle_berry_2 (circle, red, dist=2.0)
- **🧠 Retrieved Memories:** *None*
- **Proposed Action:** `APPROACH` -> `yellow_square_rock_2`
- **Executed Status:** `success`

---

## Explicit Causal Replay (Identical-State Policy Comparison)

### Replay: Perceptual generalization initial decision on novel entity IDs (Tick 6)

| Condition | P(EAT) | P(APPROACH) | P(RETREAT) | P(LOOK) | Selected Verb | Selected Target |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Real Self-Memory** | 0.0093 | 0.9624 | 0.0001 | 0.0281 | `approach` | `yellow_square_rock_2` |
| **B. Memory Ablated** | 0.0093 | 0.9624 | 0.0001 | 0.0281 | `approach` | `yellow_square_rock_2` |
