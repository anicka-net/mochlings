# First playtest kit — 2026-10-28

A 15–20 minute session with the normal game. No research flags, no experiments, nothing switched
on that changes what a creature does.

- In a hurry: [docs/PLAYING-TODAY-20261029.md](PLAYING-TODAY-20261029.md) — update, launch, pair,
  inspect, feed, save, in one page.
- Launch: [the exact commands](#1-launch-it)
- What you will see: [§2](#2-what-you-see-when-it-opens)
- Pairing and the birth: [§3](#3-make-the-founders-pair-and-watch-the-birth)
- The newborn's state and memories: [§4](#4-inspect-the-newborn)
- Hand-feeding vs. the creature eating on its own: [§5](#5-hand-feeding-versus-the-creature-eating)
- Food and objects: [§6](#6-food-and-objects)
- Saving and resuming: [§7](#7-save-and-resume)
- Where files go: [§8](#8-where-things-are-written)
- What is *not* switched on: [§9](#9-what-is-not-enabled-by-default)
- Observation sheet for you to fill in: [§10](#10-observation-sheet-please-fill-this-in)

## 1. Launch it

From the repository root, with the Python environment that has `torch` and `pydantic` installed:

```bash
python -m mochi.terrarium.cli --family-demo --offline
```

(The console entry point `mochi-terrarium` works too, with the same flags.)

- `--family-demo` alone is the prepared family scenario: it now implies the two founders (the fix in
  PR #26, merged), so `--creatures` is not needed. Passing `--creatures 1` or `3` together with
  `--family-demo` is still refused, because three is not a birth.
- `--offline` means "do not download anything": the frozen checkpoint **mvp-0.11**
  (`03b754aa…`) is verified locally and the run refuses a substituted file rather than falling back.
- The console prints the checkpoint path and id, the seed, founders, server port and cognition rate
  before the window opens. In the verified run it read:

  ```
  [*] Checkpoint : …/checkpoints/grounding/childes_mvp011_bridge.pt
  [*] Checkpoint ID: mvp-0.11
  [*] Ancestor   : qyxu1994/instanton-childes-heavy
  [*] Seed       : 42
  [*] Founders   : 2
  [*] Server     : 127.0.0.1:42907 (physics: 20.0 Hz)
  [*] Cognition  : 2.5 Hz (0.4 s interval)
  [*] GUI Mode   : Headless (server only)   <- a normal run prints 'Godot 4 Client' here
  [*] Initializing neural brain and terrarium physics (CPU FP32)...
  [*] Brain initialized in 0.45s.
  [*] TCP server listening on 127.0.0.1:42907
  [+] Terrarium running! Press Ctrl+C to terminate.
  ```

  Two harmless things appear in that log and are not problems: a `RuntimeWarning` from Python's
  `runpy` about `mochi.terrarium.cli` being imported early (a side effect of `python -m`), and one
  extra `Loading weights: 100%|…| 76/76` bar shortly after the world starts — that is the newborn
  building its **own** brain at birth (`mochi/terrarium/population.py` constructs one model per
  creature, so a two-founder run loads twice at start-up and once more per birth). The smoke run's backend log
  had 23 lines, no traceback and no error line, and the client side prints
  `[launch] connected=true tick=6` followed by `backend care profile: name='cozy-v2' expense_scale=0.25`.
- A window opens with the Godot client connected to the local Python backend. If you only want the
  backend, add `--headless`; if you want to run them separately, see `docs/playable_terrarium.md`.

Everything below was verified on 2026-10-28 by driving the real Godot client against the real
backend with this exact command line (minus the flags PR #26 removes), and by launching the
command by hand under a virtual display. See [§11](#11-what-was-actually-verified).

## 2. What you see when it opens

- Top bar: **Pause**, **Step**, speed **1× / 2× / 4×**, **Save**, **Load**, **Reset**, **Science**
  (F1), **Memories** (F2), **Learning** (F3), **Help**, then one tab per creature.
- Left panel, for the selected creature: name and id, **Energy / Hunger / Fatigue** percentages,
  its current state word (e.g. *walking*, *retreating*), how many memories it holds, the next food
  regrowth countdown, and the care pace ("relaxed · nonlethal exhaustion").
- Below that: **Lineage & traits** (stage, age, parents, coat colour, metabolism and recovery
  multipliers) and **Family & pairing** (readiness and the **Pair Mochlings** button).
- **Caretaker feeding**: the **Hand-feed (F6)** button, greyed out until your hand is close enough
  to the selected creature.
- Right edge: a narrow shelf of four draggable items — a red berry, a green herb, a yellow block and
  a blue star. Hover one and its name appears ("Sweet Berry", "Crisp Herb", "Wood Block", "Sparkle
  Star"); drag one into the world to place it.
- Bottom-left: **Talk (T)** opens the conversation bar.
- Keyboard shortcuts, if you prefer them: **Space** pause/resume, **Ctrl+S** save, **Ctrl+L** load,
  **Ctrl+R** reset, **H** help, **T** talk, **F1**/**F2**/**F3** the three inspection panels, **F4**
  camera follow toggle, **F6** hand-feed, **Esc** closes a panel.
- The scene: a layered side-view habitat. The two founders stand on the ground near the nest, with
  pots and props around them. Small food items (red circles, green triangles) are scattered about.

Two things a new player may misread, worth knowing in advance: **Hunger 8 %** means *only 8 %
hungry* — a high number means a hungry creature; and the tick/model line is deliberately hidden in
normal play (`ui_controller.gd` sets it invisible), so do not go looking for it on screen.

## 3. Make the founders pair and watch the birth

1. Click **Pause** so nothing moves while you read.
2. Click **Pair Mochlings** when it is enabled. The **Recent** list at the bottom of the family panel
   adds a line like `[2.8s] Paired: mochi-1 & mochi-2`, and the line under the button changes to
   `Birth pending...` — or, during the short ceremony itself, `Weaving a new life: in 12.3s`. The
   button keeps the label **Pair Mochlings** but goes grey while a birth is pending.
3. Click **Step** repeatedly (or **Resume**) and watch the family panel. A third creature appears at
   the nest after roughly 20 decisions — in the verified run, a newborn named *Zaemuzu* at tick 27,
   with a `[10.8s] Birth: mochi-3` line added to **Recent**.
4. Click the newborn's tab (or click the creature itself) to select it. Note that once the third
   creature exists the family panel reads `Population at cap (3/3)` and pairing is greyed out until
   the population drops below the cap.

The newborn has **no memories**: the care card shows `mem=0` at birth, and the memories panel is
empty until it does something itself. It inherits a genome and a coat from its parents; it does not
inherit their memories, and nothing is written into its head for it.

## 4. Inspect the newborn

- The care card shows its **actual** body state — the same numbers the backend logs, not a smoothed
  display (verified: card `E=53.2 % H=76.0 % F=3.0 %` against the backend's `0.532 / 0.760 / 0.03`).
- **Memories (F2)** opens the memory panel for the selected creature: the count and the entries it
  actually holds. A newborn's list starts empty and grows only from its own decisions.
- **Science (F1)** and **Learning (F3)** are debug/inspection overlays: sensors, action
  probabilities and the learning plane. They are read-only views of what the model computed.
- **Help** explains the controls in plain language.

## 5. Hand-feeding versus the creature eating

These are different events, and the game tells them apart — but be exact about how, because the
on-screen evidence differs from the log lines a test harness prints:

- **Your hand-feed**: place a food item near the selected creature and press **F6** (or click
  **Hand-feed**) while the *Caretaker Feeding* panel says it is available. Afterwards that panel
  reads **`Hand-fed at 12.8s`** and the button greys out with the reason *"Place food within reach
  of the selected Mochling and hand-feed it"* until you place something else near the hand. The
  creature's body responds immediately: in the verified run Energy went 0.532 → 0.982 and Hunger
  0.760 → 0.085. Its **memory count did not change** — nothing about your action is stored as the
  creature's own experience.
- **The creature eating**: the food item disappears, the creature's Energy rises by that food's
  nutrition, and its **Memories** count goes up by one (the engram its own successful action
  wrote). That count is the only on-screen evidence that the *creature* chose the meal; the
  `X eat->food [success] src=controller` lines you may see in a terminal come from the smoke-test
  harness reading telemetry, not from the game UI. The **Recent** list shows family events only
  (births, pairings), not ordinary creature actions.
- A newborn in the normal world has an almost-zero `eat` probability until it has eaten once by
  itself: without a memory of a successful meal, the eat head is not selected. This is the honest
  state of the build — feeding a newborn by hand is *your* action and does not teach it anything the
  model reads as its own experience.

What you will most likely see in a 20-minute session: the founders eat fine (they have earned
memories), and the newborn wanders, approaches things, retreats, and rarely eats on its own. That is
the interesting part, not a bug — note what it does instead.

## 6. Food and objects

- Drag a **Sweet Berry** or **Crisp Herb** from the shelf into the world to place food (it becomes
  an ordinary food entity with ordinary nutrition). Drag a **Wood Block** to place an obstacle, and
  a **Sparkle Star** to place a toy the creatures can push.
- The **hand** follows your pointer; the status line (hidden by default) carries your pointer's
  world position when you use the Science overlay.
- Food regrows on a timer when it is eaten; the left panel shows the next regrowth countdown for
  the nearest food.
- Press **Esc** to close an open panel. **F4** toggles the camera between follow and free; scrolling
  pans, and the pointer and camera stay usable after any UI interaction.

## 7. Save and resume

- **Save** writes `saves/population_seed<seed>.json` (relative to the working directory). **Load**
  restores it. **Reset** starts the same seed again from scratch.
- A loaded save continues the same world: the same creatures, bodies, memories, food and time. A
  restore never re-runs the past and never replays old events into the new timeline.
- If you want to inspect a session afterwards, add `--log-session`; a plain run writes no telemetry.

## 8. Where things are written

| what | where |
| --- | --- |
| saves | `saves/population_seed<seed>.json` in the working directory |
| telemetry (only with `--log-session`) | `logs/sessions/*.jsonl`, one line per decision |
| spatial history (only with `--record-history`) | `logs/history/history-seed<seed>-epoch<n>.json` at shutdown |
| the frozen checkpoint | `checkpoints/grounding/childes_mvp011_bridge.pt` (`03b754aa…`, verified) |

## 9. What is *not* enabled by default

None of these run unless you ask for them, and none of them is part of the normal game:

| option | what it does | default |
| --- | --- | --- |
| `--starter-food` | places one authored berry at a newborn's birth point (E1's research scenario) | off |
| `BirthScenario` options | the research birth geometry (offset, food at an offset, patch regrowth, rooted food) | off |
| `--record-history` | writes the passive spatial record described above | off |
| the E1b / X′ studies | separate harnesses under `artifacts/`, not reachable from the game | not in the build |

The default family demo has **no** authored food near the nest, the newborn's memory bank is empty,
and nothing in the build feeds, moves or rescues a creature on its own.

## 10. Observation sheet (please fill this in)

These questions need a person at a keyboard. Nothing below has been answered by any automated test,
and the build's automated checks say nothing about how any of it feels.

1. **What was enjoyable or surprising?**
2. **What was confusing?** (controls, panels, wording, anything you had to guess)
3. **Which actions felt meaningful** — which clicks or decisions seemed to matter to the creatures?
4. **The newborn's difficulty feeding:** interesting, frustrating, or both? What did you expect it
   to do that it did not?
5. **Did the world feel alive?** What made it feel that way (or not)?
6. **Would you want to continue?** What would you want to do next?

Space for notes on anything that looked wrong:

```
(anything clipped, missing, misleading, off-screen, or that behaved differently from what the
labels promised)
```

## 11. What was actually verified

Re-verified on 2026-10-29 against the merged `main`: the real Godot client was driven against the
real headless backend through the existing harness
(`artifacts/integration-smoke-20261027/harness/run_client_smoke.py`), with
`--family-demo --seed 42 --log-session` and **no research flags**. Result: `passed: true`,
`godot_exit: 0`, zero script errors. The exact command documented above
(`python -m mochi.terrarium.cli --family-demo --offline`, no `--creatures`) was also launched by
hand under a virtual display: the banner read `Founders : 2`, `GUI Mode : Godot 4 Client`,
`Checkpoint ID: mvp-0.11`, and a real window rendered the habitat, the care card (`Rezishae`,
`Energy: 81.2 %`, `Hunger: 18.6 %`) and the family panel (`Mochlings ready to pair`).

- backend care profile `cozy-v2`; status bar model `mvp-0.11 (03b754aa)`; two founders present and
  selectable;
- pairing through the family panel's Pair button, birth at tick 27, newborn `Zaemuzu` with
  `E=0.550 H=0.750 F=0.150 mem=0.0`;
- selection via the creature selector; pause held the tick; resume advanced it; hand-feed beside the
  child; save, load and reset all worked;
- inspector panels matched the backend's own numbers; the pointer's local and backend coordinates
  agreed after UI interactions, and the camera kept following;
- opt-in telemetry: 40 lines across three timeline epochs, no duplicate `(epoch, tick)` keys.

Screenshots: `artifacts/playtest-kit-20261028/shots/` (launch, paired, birth, newborn selected,
hand-feed, after reset). They were inspected for layout faults; nothing was clipped, overlapping or
off-screen. Their visible text was then extracted and read field by field, which caught two places
where an earlier draft of this kit described the UI from memory rather than from the frames — both
corrected above: the **Pair Mochlings** button keeps its label and greys out (it is the line under it
that says `Birth pending...`), and the client UI shows a hand-feed as `Hand-fed at 12.8s` in the
caretaker panel rather than as a `src=caretaker` log line (the `src=...` action lines are the test
harness reading telemetry).

The two wording issues above (hidden tick line, percentage "hunger") are recorded rather than
changed, because changing them is a UI decision, not a bug fix. One further observation, verified in
the code rather than assumed: after **Reset** the founders start their fresh world at 60 s of age
(`FOUNDER_ADULT_AGE_SECONDS`) with **empty** memory banks, so the `Memories` count shown seconds after
a reset is earned in the new world — the backend's reset clears every engram.

**This is not a human playtest.** It is a scripted client driven through the UI. It shows the build
launches, responds, and reports its state truthfully. Whether it is pleasant, legible or engaging is
exactly what §10 asks a person.
