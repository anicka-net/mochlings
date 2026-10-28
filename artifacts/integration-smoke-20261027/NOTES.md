# Integration smoke test artefacts — 2026-10-27

| file | what it is |
|---|---|
| `harness/smoke_client.gd` | Godot scenario script: drives the real client with real input events and asserts on IPC state |
| `harness/run_client_smoke.py` | starts the headless backend in a temp cwd, starts Godot on Xvfb, then validates the telemetry JSONL |
| `smoke-report.json` | machine result: `passed`, Godot exit code, telemetry line/epoch/duplicate-key counts |
| `godot-smoke.log` | the full Godot stdout for the passing run |
| `shots/*.png` | stills at each stage (launch, paired, birth, child selected, hand-feed, after reset) |

Reproduce:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=. .venv/bin/python artifacts/integration-smoke-20261027/harness/run_client_smoke.py
```

Needs: `Xvfb` and the Godot 4 binary on `PATH`, the frozen checkpoint, and ~90 s wall time.

## Traps

- **The backend's default log dir is relative to its cwd** (`logs/sessions`). The runner
  starts the backend in a temp dir, so telemetry never pollutes the checkout.
- There is no `--log-dir` CLI flag; only `--log-session` exists.
- **`day_cycle` in IPC state is not a dictionary** in every phase — indexing it crashes
  the script (`Nonexistent function 'get' in base 'bool'`). Do not assume its shape.
- **Hand-feed needs an edible entity inside the hand's reach** as well as the child. A
  run that just presses `F6` next to a child with no food nearby produces an empty ack
  and would look like a pass if the ack is not asserted. Drag the berry first.
- Screenshots are stills: they confirm the UI is drawn, not that the game feels right.
