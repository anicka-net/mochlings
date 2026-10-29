# Human playtest — launch and observation guide (2026-10-27)

**This document is for a human at a keyboard.** Nothing below has been tested by a
human; what *was* verified is listed honestly in §6. A headless or scripted smoke
test is not a playtest and is not described as one here.

The build is the current playable terrarium as it stands: frozen `mvp-0.11`
controller, `cozy-v2` care pacing, the layered family habitat. **Nothing about the
experience was changed for this test** — no UI redesign, no behaviour change, no
difficulty tuning. The one addition is an opt-in telemetry flag (§5), off by
default, which changes no decision.

## 1. Launch

```bash
cd ~/playground/mochlings

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=. \
.venv/bin/python -m mochi.terrarium.cli \
  --offline --creatures 2 --family-demo --seed 42
```

| what | value |
| --- | --- |
| checkpoint | `mvp-0.11`, `checkpoints/grounding/childes_mvp011_bridge.pt`, sha256 `03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb` |
| seed | `42` (the documented demo seed; any integer works) |
| creatures | `2` (required by `--family-demo`) |
| care profile | `cozy-v2` (set by the family demo; nonlethal exhaustion + passive recovery) |
| habitat | `layered_habitat` (36 × 14, three levels) |
| day length | 240 simulated seconds |

Two options worth knowing:

- `--log-session` writes a telemetry trace (§5). Recommended if you expect to report
  a bug.
- `--godot-bin /path/to/godot` if `godot` is not on `PATH`.

If the checkpoint is missing the launcher fails loudly (`--offline` forbids a
download). That is intended: a missing checkpoint must not silently fall back to an
untrained brain.

## 2. First two minutes — what should happen

**The child does not appear by itself.** The family demo positions the founders and
their berries, but a birth happens only after *you* pair them. This is the single
step most likely to be missed; without it you will watch two founders eat for two
minutes and never see the newborn that the study is about.

1. **Window opens**, three levels visible, nest at the left of the common floor, two
   founders at the nest: `mochi-1` (neutral coat), `mochi-2` (pale green coat).
2. **Both founders start next to a berry** — the scenario places one beside each
   founder. They usually eat it within the first few decisions. That authored meal is
   why the founders begin play already knowing how to eat; the newborn does not.
3. **Pause, then press Step twice.** In the measured seed-42 scenario both controllers
   approach and eat their berries on those steps, which makes the pair eligible.
4. **Click "Pair Mochlings"** in the family panel. Pairing requires both founders to be
   known adults inside the nest, energy ≥ 0.65, hunger ≤ 0.6, fatigue ≤ 0.65, and
   separation ≤ 2.5 m. If a condition is unmet the panel says which one; the client
   never bypasses the rule. Accepted pairing schedules a fixed eight-second delay. Keep
   the simulation paused if you want to step through the birth deliberately.
5. **Advance about twenty decisions** (Step, or resume for eight simulated seconds).
   A child (`mochi-3`, pink coat) is born in the nest with zero memories and zero
   decisions. Select Mochling 3 to inspect its parents, stage, body values and alleles.
6. **The interesting part.** The founders keep eating; the child usually does not.
   Watch whether the *newborn* ever eats on its own, and whether its energy falls.

## 3. Controls

| key / button | effect |
| --- | --- |
| `Space` | pause / resume |
| `Ctrl+S` | save the habitat (`saves/terrarium_seed<seed>.json`) |
| `Ctrl+L` | load that save |
| `Ctrl+R` | reset the world |
| `T` | talk/type to a Mochling (if the dialogue channel is present) |
| `H` | help overlay |
| arrow keys | pan the camera |
| clicking a creature | inspect it (the panel follows the selected Mochling) |
| hand-feed button | feed the selected Mochling (counts as caretaker feeding) |

**Important for honest observation:** hand-feeding and moving objects are *caretaker
interventions*. Note every time you use one; the study question is about what
happens **without** them.

## 4. What to look for (and write down)

Keep it cheap — a sentence per item, with the wall-clock time or the simulation tick
if visible.

1. **Did the newborn ever eat on its own?** (yes/no, how many times, roughly when)
2. **Energy trend of each Mochling.** Does the newborn's energy fall steadily while
   the founders stay high? Is there an amber warning in the care card?
3. **The exhaustion state.** When energy hits zero, the creature stops acting,
   stays alive, keeps its name and memories, and recovers slowly (~80 s outside the
   nest). Does the card say *exhausted* (not sleeping, not hungry)? Does a
   hand-feed release it immediately?
4. **Movement.** Does the newborn keep shuttling back and forth without getting
   closer to food (approach/retreat alternation)? Does it walk *past* a berry?
5. **Anything that looks broken**: unresponsive keys, camera stuck, panel showing
   the wrong creature, save/load losing state.

## 5. How to report a bug without instrumentation

Run with `--log-session`:

```bash
.venv/bin/python -m mochi.terrarium.cli --offline --creatures 2 --family-demo \
  --seed 42 --log-session
```

The launcher prints the directory; one JSONL line is appended per cognition
boundary in `logs/sessions/terrarium_<timestamp>_seed_42.jsonl`. Each line has, per
Mochling: proposed verb and target, executed verb and target, status and source,
nutrition gained, energy/hunger/fatigue before and after, and whether the
exhaustion or fatigue-rest gate was active. That is enough to reconstruct what the
animal did without the player running any experiment.

Then, to report:

1. `Ctrl+S` (writes `saves/terrarium_seed<seed>.json`, ~340 KB, the complete world
   and controller state; loading it reproduces the moment exactly).
2. Copy the newest `logs/sessions/*.jsonl` file.
3. One or two screenshots (the whole window; and the care card if it shows a
   warning).
4. Your notes from §4, plus the wall-clock time of the odd event.

Send those four things. Do not try to reproduce the run first — the trace and the
save are the reproduction.

## 6. What was verified before this handoff, and what was not

Verified automatically (2026-10-27, CPU-only, offline):

- **Startup and first birth** — the family preparation sequence (`pause`,
  2 × `step`, `pair_mochlings`, 22 × `step`, `resume`) produces a live child in
  every one of the ten study seeds 81–90; the child is present from the first
  decision after birth. Nothing is verified about pairing *through the Godot panel*:
  the harness sends the same `pair_mochlings` command the panel sends, but no human
  has clicked the button in this build.
- **Selection and feeding interaction** — the same session API the server exposes
  records proposed vs executed verbs; meals (`eat`, `success`, nutrition > 0) occur
  and are audited.
- **Pause** — `pause` acknowledged, `step` advances one boundary while paused,
  `resume` restores continuous play.
- **Safe save/load** — `save_world` wrote a 339 KB state file and `load_world` into
  a *fresh* session reproduced every actor's position, energy, hunger and memory
  count exactly, with the world tick preserved (54 → 54).
- **Session logging cannot change behaviour** — a logged and an unlogged run of the
  same seed are decision-identical, asserted in
  `tests/terrarium/test_population_session_logging.py`.
- **Checkpoint identity** — every audited decision carries the frozen sha256 above.
- **Seed 42 (the documented demo seed) — pairing and birth** (re-checked 2026-10-27 after the
  research work): `pause`, 2 × `step`, `pair_mochlings` all return `ok`, the child `mochi-3` appears
  at tick 23 and acts from tick 24. This is the session-API path the panel uses; the panel itself
  has still not been clicked by a human in this build.

**Not verified:** whether the window renders correctly on your machine, whether the
frame rate is comfortable, whether the controls feel right, whether the creatures
are engaging, whether anything is actually fun. Those are the playtest's job, and
no automated test substitutes for them.

## 6a. What is deliberately **not** in this build

Everything below is overnight research from 2026-10-27. None of it is merged, enabled, or reachable
from the client; the build you are testing is the frozen baseline described in §1.

- **The 1,500-decision continuation** (`docs/NEWBORN-SELF-FEEDING-20261027.md`) — a research run, no
  build change. It found that 5 of 10 newborns eventually eat once, 5 never do, and one of ten stays
  ahead of its energy budget.
- **The first-meal feasibility pilot** (`docs/FIRST-MEAL-FEASIBILITY-20261027.md`) — a scripted
  harness that drags food to the newborn's feet for 600 decisions. It is *not* a game mechanic: the
  build has no automatic feeder, and the pilot's herding is not in the client.
- **The memory-mechanism study** (`docs/MEMORY-MECHANISM-20261027.md`) — read-only replay of recorded
  inputs. It changes no code path in the running game.
- **The first-meal design proposal** (`docs/FIRST-MEAL-DESIGN-20261027.md`) — a proposal only. No
  scenario berry at birth, no teaching affordance, no juvenile predisposition exists in this build.
- **The newborn memory-provenance decision** (`docs/NEWBORN-MEMORY-PROVENANCE-20261027.md`) — a
  written policy that the build already follows; it adds no behaviour.
- The optional telemetry flag (`--log-session`) is the only addition, off by default, and a logged
  run is decision-identical to an unlogged one.

How to tell self-feeding from hand-feeding in the trace (§5 gives the file path):

- **self-feeding** — `executed.source = controller` with `verb = eat` and `status = success`;
- **hand-feeding** — no cognition boundary is written at all; the event appears in the habitat's
  care log as `source = caretaker`, `kind = hand_feed`, and the creature's next decision simply sees
  a changed body.
So a meal in the trace is always the animal's own, and a hand-feed never appears as one.

## 7. Please do not

- Do not read this as a request to make the animals eat better; the build is
  deliberately unchanged for the baseline.
- Do not hand-feed the newborn before recording whether it ate on its own.
- Do not judge the model's competence from one session; the study found the outcome
  depends on early luck, so a good run and a bad run are both informative.
