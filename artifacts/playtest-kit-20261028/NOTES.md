# Playtest kit artefacts — 2026-10-28

Companion to `docs/PLAYTEST-KIT-20261028.md`.

| file | what it is |
| --- | --- |
| `smoke-report.json` | result of the real-client smoke run on the merged `main` with no research flags |
| `godot.log` | client log of that run (launch, pairing, birth, selection, pause, hand-feed, save, load, reset) |
| `shots/01_launch.png` … `06_after_reset.png` | six screenshots from that run, downscaled to 900 px |

Refreshed on 2026-10-29 against merged `main` (`d5905e2`): `passed: true`, `godot_exit: 0`, care
profile `cozy-v2`, status bar `Model: mvp-0.11 (03b754aa)`, newborn `Zaemuzu` with `mem=0.0` at
birth, hand-feed `Hand-fed at 12.8s`, 40 telemetry lines across three epochs with no duplicate keys.

The run used `artifacts/integration-smoke-20261027/harness/run_client_smoke.py`, which launches
`python -m mochi.terrarium.cli --headless --offline --creatures 2 --family-demo --seed 42
--port <free> --log-session` and drives the real `main.tscn` client through the UI.

Not a human playtest. It records that the build starts, connects, and reports its state; it cannot
speak for how the session feels.
