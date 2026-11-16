# Mochlings — First Five Minutes Human Playtest Guide

## Launch the Game

```bash
HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m mochi.terrarium.cli --family-demo --offline
```

This launches two independent founder Mochlings sharing the 36m × 14m layered terrarium on CPU using the `cozy-v3` family-demo pacing profile, `motor_foraging_v1.pt`, and `speech_grounded_v2.pt`.

For comparative research against earlier conditions, older pacing profiles remain explicitly selectable via `--care-profile cozy-v2`, `--care-profile cozy-v1`, or `--care-profile legacy`.

---

## What to Expect in the First Five Minutes

### 1. Autonomous Feeding (Zero Intervention First)
- Founders begin near the nest with mild starting hunger (~75%) and red berries nearby. They normally inspect and eat one meal within the first few seconds.
- When **satiated** (`hunger < ~25%`, `energy > ~75%`), Mochlings conserve effort and ignore nearby food rather than hoarding regrowing sprouts.
- Once **hunger climbs above ~35%**, the neural foraging adapter shifts from passive observation to approaching and eating visible food. You should expect healthy autonomous meals every ~45–60 simulated seconds whenever food is in sight.

### 2. Understanding Why a Mochling Isn't Eating or Moving
Check the **Care Card** (top-left) and **Family UI** (below it). Observed telemetry surfaces six concrete physical or policy blockers without inventing intentions:
1. **Brain proposed another action:** Edible food is visible (or within reach), yet the neural controller selected `LOOK`, `WAIT`, `RETREAT`, or another target.
2. **No food perceived:** Hunger is elevated (`>= 35%`), and no edible item is currently inside the `12m` view distance.
3. **Food out of reach / inedible:** The brain proposed `EAT`, and the world validator refused it (`rejected_out_of_range` or `rejected_not_edible`).
4. **Movement blocked or incomplete:** A walk (`APPROACH` or `Call to Nest`) is still underway or was interrupted (`rejected_unknown_target` / pause).
5. **Physical exhaustion / fatigue rest:** Energy hit `0%` (`exhaustion`: body gate holds `WAIT` during passive recovery) or fatigue hit `>= 90%` (`fatigue_rest`: mandatory 25-tick recovery).
6. **Family prerequisites unmet:** Lists exact parent shortfalls (`energy < 0.65`, `hunger > 0.60`, `fatigue > 0.65`, `not in nest`, `pair separation > 2.5m`).

### 3. Talking to a Mochling (`T`)
- Opening the **Talk** bar (`T`) lets you ask questions (`"Are you hungry?"`) or type prompts (`"eat, please"`).
- **Important:** Spoken dialogue is **observational language conditioning**, **not a validated motor command**. Asking `"eat, please"` enters the GPT-2 text context only; `MotorForagingAdapter` does not decode text instructions into `EAT`, and the speech model can still misclassify unfamiliar imperatives (for example answering `"No, I am not hungry."` at ~55% hunger).
- Look at the **Talk Fact Banner** directly beside the prompt chips (`Speech != command | Actual body: E ... H ... | Action: ...`) to compare what the Mochling *says* against its *actual body state* and *executed behavior*.

### 4. Helping Founders Reach the Nest & Raising a Child
- **Natural pairing prerequisites:** Both founders inside the nest (`radius <= 2.0m`), within `2.5m` of each other, `energy >= 65%`, `hunger <= 60%`, `fatigue <= 65%`.
- **Caretaker assistance:**
  - Click **`Call to Nest`** in the Family UI to walk adult founders back toward the nest (`CARETAKER_INTERVENTION`). If an already-nested adult still needs food/energy and proposes `EAT` on a nearby berry, it can execute `EAT` inside the nest without waiting for the timer to expire.
  - Drag food closer with **Left Click & Drag**, **Right Click** an object to point, or move your hand within `1.5m` of a creature + food and click **Hand Feed (F6)** (`HandFeedControl`) for an instant physical boost.
  - Once `Pair Mochlings` enables, click it to schedule an 8-second nesting ceremony and birth of a third Mochling (`mochi-3`) starting with `0` episodic memories.

### 5. Exploring Causality with Control Lab (`C`)
- Press **`C`** (or click **`Control Lab (C)`**) to pause/step 1 tick, capture/restore snapshots, test non-engram **BODY** input overrides, or toggle the validated neural steering vector `d_explore.pt` (`"Satiety-related neural direction (experimental)"`) and watch live **Baseline vs. Steered** counterfactual probabilities before stepping.
