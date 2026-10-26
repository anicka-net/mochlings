# Nonlethal energy exhaustion — measurement artefacts (2026-10-26)

Text-only artefacts, per the repo convention. Produced on CPU with the frozen
`mvp-0.11` bridge; no training, no weight changes, no GPU.

## `real-cpu-recovery-trace.json`

Real family demo (`PopulationSession`, seed 42, `family_demo=True`, `cozy-v2`),
pairing requested explicitly, then the newborn driven by the real controller until
it hits zero energy, is gated, recovers and is released. 338 decision rows; every
row keeps proposal, execution, energy terms, engram-write result and both body
gates.

Headline numbers (re-derivable from the rows):

- entered exhaustion at tick 154, released at tick 360
- 206 gated decisions = 82.4 simulated seconds unassisted
- proposals while gated: approach, push, retreat (the brain kept deciding)
- executions while gated: wait only; sources: physiology only
- engram writes while gated: 0
- energy strictly increasing on every gated decision

- **release-time energy is snapshotted at the release event** and never re-read
  later: `release_energy.gate_energy_before_release_action = 0.251062` (what the
  gate saw), `release_energy.energy_after_release_action = 0.249281` (what the body
  holds once the release decision executes), and `energy_at_end_of_followup =
  0.092625` for the end of the observation window. These are three different
  quantities with three different names; an earlier version of this harness read
  the live body after the follow-up loop and printed that value as "release
  energy", which is the defect the pytest regression now guards.
- **post-release, 400 decisions**: re-entry after 61 decisions (~24 s), 2 exhaustion
  episodes, energy range 0.0–0.25106 — the unassisted starvation cycle, recorded
  rather than assumed (see the design note's honesty statement). The stored row
  list is compacted (transition-adjacent rows plus every 5th row); the summary
  statistics use the full window and the harness regenerates the complete one.
- The artefact is byte-identical across repeated runs with the same seed, checkpoint
  and environment (verified by re-running and diffing).

Regenerate with `harness/measure.py` (see its docstring for the exact command).

## `profile-comparison.json`

The same fixture (body at `energy = 0.0`, five decisions) under each care profile:
`legacy` and `cozy-v1` keep energy at exactly 0.0 with `source: controller`
(historical behaviour preserved); `cozy-v2` gates the body and energy rises every
decision.

## `godot-before-after.txt`, `godot-before-after-pre-fix.txt`, `godot-after-fix.txt`

Negative control and fixed run of the new headless presentation validator in the
same Godot 4.6.2 environment. Pre-fix files (from `5b2a6a8`) exit 1 at check (a);
the fixed files exit 0 with `[ALL PASS]`.

## `client-playthrough.txt` (+ `docs/images/20261026-exhausted-card.png`, `20261026-exhausted-rescued.png`)

Real Godot client against the authoritative backend under Xvfb (llvmpipe), driven
by `harness/audit_exhaustion.gd` through the harness `harness/run_play.py`. The
probe pauses, steps to pairing, pairs, steps to birth, selects the newborn, steps
until its body is exhausted (100 decisions), reads the care card and the hand-feed
panel, drags a berry beside it, presses F6, and steps once more. The PNGs are real
viewport captures from that run; nothing in them is drawn by the harness.

Regenerate with:

    MOCHI_AUDIT_OUT=/tmp/mochi-exh .venv/bin/python \
      artifacts/energy-exhaustion-20261026/harness/run_play.py \
      res://scripts/audit_exhaustion.gd

This is an automated caretaker probe, not a human playtest: it exercises real
input events and the real backend, but not human legibility.
