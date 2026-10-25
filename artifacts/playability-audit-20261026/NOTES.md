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
`audit_*.gd` probes beside the real client scripts. `MOCHI_AUDIT_OUT` chooses the
output directory (default `/tmp/mochi-audit`); the `godot.log` there is the
session transcript.

- `baseline/unattended-timeline.json`: 200 unassisted decisions for three real
  controllers, one entry per decision with the client-visible per-actor state.
- `baseline/approach-trace.json`: the same run with motor targets, waypoints,
  motor velocity and execution status, used for the "no net travel" diagnosis.
- `evidence/camera-before.txt`: arrow-key probe before the fix (focus navigation
  eats the arrows, camera does not move).
- `evidence/camera-after.txt`: the same probe after the fix.
- `evidence/interaction-session.txt` / `evidence/interaction-session-after-fix.txt`:
  full caretaker session transcripts (pair, birth, select, drag, hand-feed,
  archive dialog, camera, F1/F2/F3) before and after the fix.
- `evidence/keyboard-probe.txt`: `Space`, arrow and `Z` behaviour with focused
  buttons (Space and Z are unaffected by the defect).
- `evidence/regression-negative-control.txt`: the new camera validator test run
  against `HEAD:terrarium/scripts/terrarium_view.gd` (exits 1 on Test 5 only).
- `evidence/full-suite.txt`: `pytest -q` on the change (679 passed, 4 xfailed).

The screenshots referenced by the report are committed under `docs/images/`;
`artifacts/` stays text-only, matching the existing convention.
