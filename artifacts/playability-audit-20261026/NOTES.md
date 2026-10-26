# Playability audit artifacts — 26 October 2026

Base commit `645bec6`. The findings, baseline and measurements live in
[the audit report](../../docs/PLAYABILITY-AUDIT-20261026.md). This directory holds
the reproduction harness and the raw evidence it produced.

Reproduce the backend-only timeline (real CPU controllers, no Godot):

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  .venv/bin/python artifacts/playability-audit-20261026/harness/play_session.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  .venv/bin/python artifacts/playability-audit-20261026/harness/trace_approach.py
```

Reproduce the real Godot session (needs `godot` and `Xvfb`; allocates an isolated
display and TCP port, never touches a running instance):

```bash
.venv/bin/python artifacts/playability-audit-20261026/harness/run_play.py \
  res://scripts/audit_play2.gd      # full caretaker session + camera pan check
.venv/bin/python artifacts/playability-audit-20261026/harness/run_play.py \
  res://scripts/audit_focus.gd      # the focus/arrow-key probe alone
```

`run_play.py` copies `terrarium/` to a temporary workspace and injects the
`audit_*.gd` probes beside the real client scripts. The authoritative backend is
started with its working directory inside that temporary workspace, so the
probe's `Ctrl+S` writes to the harness copy and can never overwrite the
caretaker's own `saves/`; `MOCHI_HARNESS_BACKEND_CWD` tells the probe where the
backend's relative `saved_path` resolves. `MOCHI_AUDIT_OUT` chooses the output
directory (default `/tmp/mochi-audit`); the `godot.log` there is the session
transcript. The probe exits nonzero if any of its checks fails (archive dialog,
save acknowledgement, camera pan), so the documented command cannot report
success while the regression is present.

- `baseline/unattended-timeline.json`: 200 unassisted decisions for three real
  controllers, one entry per decision with the client-visible per-actor state.
- `baseline/approach-trace.json`: the same run with motor targets, waypoints,
  motor velocity and execution status, used for the "no net travel" diagnosis.
- `evidence/camera-before.txt`: arrow-key probe before the fix (focus navigation
  eats the arrows, camera does not move).
- `evidence/camera-after.txt`: the same probe after the fix.
- `evidence/interaction-session.txt` / `evidence/interaction-session-after-fix.txt`:
  full caretaker session transcripts (pair, birth, select, drag, hand-feed,
  archive dialog, camera, F1/F2/F3) before and after the fix. The pre-fix file was
  restored from the original run after review flagged that the previously
  committed file of that name was actually an after-fix focus probe; that probe
  now lives in `evidence/focus-probe-after-fix.txt`. The restored pre-fix
  transcript shows the camera stuck at `Cam: follow (scroll: 45, 418)` after two
  right pans, `[save] exists=false`, and the archive search finding only
  `@Button@11:Rename` in the care card — the two harness defects the first review
  caught, visible in the same run.
- `evidence/keyboard-probe.txt`: `Space`, arrow and `Z` behaviour with focused
  buttons (Space and Z are unaffected by the defect).
- `evidence/regression-negative-control.txt`: **superseded, not reproduced.** This
  run recorded Test 5 failing on the press assertion against pre-fix
  `terrarium_view.gd`. Re-running the same test against the same pre-fix file
  later did not reproduce it in either `--headless` or Xvfb mode (Godot's GUI
  focus navigation does not consume the arrow in this environment, so the press
  reaches `_unhandled_input`). The file keeps its original output behind a header
  saying so; the load-bearing press evidence is `camera-before.txt` /
  `camera-after.txt`.
- `evidence/regression-negative-control-echo.txt`: the reproducible negative
  control — pre-fix `terrarium_view.gd` fails the held-key echo assertion (exit 1).
- `evidence/validator-after-fixes.txt`: the same validator on the fixed client
  (exit 0, all tests pass).
- `evidence/full-suite.txt`: `pytest -q` on the change (679 passed, 4 xfailed).

The screenshots referenced by the report are committed under `docs/images/`;
`artifacts/` stays text-only, matching the existing convention.
