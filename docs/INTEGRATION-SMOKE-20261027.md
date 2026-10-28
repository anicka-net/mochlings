# Real-client integration smoke test — 2026-10-27

**What this is.** An automated end-to-end run of the *actual* Godot client against the
*actual* headless Python backend, driving the client through real UI input (mouse and
key events at Control rect centres, not harness commands) and asserting on the backend's
IPC state and on the opt-in telemetry file afterwards.

**What this is not.** It is **not** a human playtest. Nobody looked at feel, frame rate,
legibility or latency. A passing run means the wiring works; it says nothing about
whether the game is pleasant to play.

Harness: `artifacts/integration-smoke-20261027/harness/{smoke_client.gd,run_client_smoke.py}`,
derived from the playability-audit harness. Machine report: `smoke-report.json`. All six
stage screenshots are in `artifacts/integration-smoke-20261027/shots/`; three are reproduced
here:

| | |
|---|---|
| ![birth](images/20261027-smoke-birth.png) | ![hand-feed](images/20261027-smoke-hand-feed.png) |

![after reset](images/20261027-smoke-after-reset.png)

The birth still shows the newborn (blue) between the two founders and the family panel's
`[10.8s] Birth: mochi-3` line. The hand-feed still shows the newborn selected
(`Zaemuzu [mochi-3]`), its inherited-allele panel, the care pace line and
`Hand-fed at 12.8s`. The reset still shows the reset world: the two authored founders back in
the nest band, the newborn gone from the selector (`Rezishae`, `Maeni` only), the family
panel cleared, and the care card on a fresh founder. The tick counter is not drawn in the
client, so "back at tick 0" is asserted from IPC, not from the image.

## What was run

- Backend: `python -m mochi.terrarium.cli --headless --offline --creatures 2
  --family-demo --seed 42 --port <free> --log-session`, frozen checkpoint
  `checkpoints/grounding/childes_mvp011_bridge.pt`, working directory a temp dir so
  telemetry lands in the documented default `<work>/logs/sessions`.
- Client: Godot 4 on Xvfb with the real `terrarium.tscn`, started with
  `-s res://scripts/smoke_client.gd`.

## Stages and what is asserted

| # | stage | how | assertion |
|---|-------|-----|-----------|
| 1 | offline launch | connect | `connected`, `care.profile.name == "cozy-v2"`, `expense_scale == 0.25` (hard assert; an earlier run printed an empty profile and the missing data was added to the IPC view rather than passed over) |
| 2 | pairing through the UI | real left-click on the Pair button's rect centre | button disabled, label becomes `Birth pending...`, then a newborn appears (20 further UI steps, tick 27) |
| 3 | newborn body | IPC | `E=0.550 H=0.750 F=0.150`, `mem=0.0` |
| 4 | newborn selection | real click on the newborn's selector tab | care card title is exactly `Zaemuzu [mochi-3]` |
| 5 | pause / resume | real click on Resume, wait 2 s, click Step | resumed `27 → 31`; paused `32 → 32` (unchanged, asserted) |
| 6 | hand-feed | drag a red berry to the child with the real hand (8 interpolated mouse moves), move the hand beside the child, press `F6` | feed card reports `Hand-fed at 12.8s` (hard assert on the ack text) |
| 7 | save | real click on Save | backend wrote `saves/population_seed42.json` (339 KB) |
| 8 | load | real click on Load | tick `35 → 32`, and decisions continue afterwards (next boundary tick 34) |
| 9 | reset | real click on Reset | tick `34 → 0`, and decisions continue afterwards (tick 3) |
| 10 | telemetry | read the JSONL file | 40 lines, `timeline_epoch` present, epochs `1/2/3` with `35/2/3` lines, **0** duplicate `(epoch, tick)` keys, `actors` non-empty in every line, required per-actor fields present, decisions logged in **both** post-load and post-reset epochs |

Final report: `passed: true`, Godot exit 0.

Alongside this smoke run, the repository suites were green on the same tree:
**783 passed, 4 xfailed** (Python CPU) and **30 passed** (Godot terrarium group).
The smoke test exercises the client and the backend together, which the suites do
not; the suites exercise the simulation and the presentation units, which the smoke
test does not.

## Two gaps found and closed during the run

1. **The care profile was printed empty.** The IPC `state.care.profile` did not carry the
   name/scale at the time of the first run, so the launch line printed nothing and no one
   would have noticed a profile regression. The stage now hard-asserts
   `profile.name == "cozy-v2"` and `expense_scale == 0.25`.
2. **A `SCRIPT ERROR` in the client.** Printing `day_cycle` assumed a dictionary; a bool
   value produced `Nonexistent function 'get' in base 'bool'`. The print was removed
   rather than papered over — the value is not part of this smoke test's contract.

3. **Hand-feed was initially not deterministic.** In the first run the `F6` ack was
   `Hand-fed at 19.6s`; in the second run the ack was empty because no edible entity was
   within reach of the hand at that moment. The stage now performs a real drag of a berry
   to within 0.45 m of the child *before* pressing `F6`, and fails the run if the ack
   does not contain `Hand-fed`. This is the honest version: the earlier "success" was an
   accident of world state, not a verified caretaking path.

## What remains unverified

- Rendering, feel, frame rate, input latency, audio: not measured. Screenshots were
  inspected to confirm the scene, the care card, the selector and the feed ack are
  actually drawn, but that is a still image, not a play experience.
- A human playtest is still required (see `docs/HUMAN-PLAYTEST-20261027.md`).
- The smoke test uses `--creatures 2 --family-demo --seed 42`; other profiles, sizes and
  seeds are not covered by it.
- Exhaustion, nesting ceremony and regrowth are not exercised here.
