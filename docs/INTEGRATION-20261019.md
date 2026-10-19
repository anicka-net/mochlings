# Repository consolidation — 2026-10-19

Anna requested reconciliation of PR 8 and the visual work before further learning
experiments. This record is the current entry point; dated visual/research
handoffs retain their original measurements and decisions.

## Sources and scope

- Canonical main before integration: `a35a053` (PR 7).
- PR 8, `sol/terrarium-learning-loop`: `29fda72`, including caretaker dialogue,
  strict checkpoint identity, MCP/transport fixes and audited learning studies.
- Visual branch, `wip/phase2-habitat`: `372361a`, including all 20 commits since
  main and all phase-0 work through `f456a69`.
- Committed AGY diagnostic branch through `eb4c6b2` was already an ancestor of
  PR 8. All local and remote committed branch tips were covered by these sources
  at inventory time. No independent committed work needed another merge.

Integration is delivered through [PR 8](https://github.com/anicka-net/mochlings/pull/8)
to canonical `main`; source branches are retained. The histories are combined
with a merge, preserving their commits. The only
source conflict was `ui_controller.gd`: visual styling, Talk toggle and keyboard
handling are combined with PR 8's pending-submit guard, correlated acknowledgements,
10-second timeout, reconnect recovery and shared gesture/speech sequencing.
Disconnect errors stay visible even when science mode closes. Opening F2 while
paused now immediately renders the last authoritative snapshot, matching F1;
its prior blank-until-next-tick behavior was found in screenshot review. The standalone
Godot fixture now matches the styled panel types and toolbar state interface;
a CPU regression test rejects GDScript errors even if Godot exits successfully.

The painted topology-driven habitat, profile rig with procedural fallback,
follow/overview camera, Talk controls and F1/F2 panels share the same backend.
No Python organism, model, checkpoint catalogue, protocol or topology code changed
relative to PR 8 during consolidation. Default remains `mvp-0.11`;
`dialogue-20261011` stays opt-in. Failed research heads remain unpromoted.

## Verification

Code integration merge: `6621743` (parents `29fda72`, `372361a`).

- Initial complete CPU suite: 493 passed, 4 existing xfailed (169.24 s),
  including the real screenshot harness.
- After the paused-memory fix and new UI regression check: 493 passed,
  4 existing xfailed, 1 screenshot test deselected (90.86 s). The screenshot
  harness is rerun separately below to avoid overlapping graphical work.
- Standalone dialogue/panel regression and science contracts: 10 passed.
- Real Godot pointer validator: all checks passed, including network framing,
  13 presentation-integrity invariants and follow-camera test 14. No script errors.
  Isolated evidence: `/tmp/mochi-final-playtest-ylxv6vnq`; summary log copied under
  `artifacts/integration-20261019/`.
- Godot 4.6.2 used GL Compatibility with Mesa llvmpipe (software rendering).
  Xvfb emits an unsupported V-Sync warning; no discrete GPU or CUDA was used.
- Final visual rerun: first standalone attempt ended with SIGTERM (exit 143)
  after 20 PNGs, without a completed manifest or assertion output. No child
  processes remained; cause was not established. The unchanged retry completed
  successfully with all 23 frames and no script errors. Reviewed overview, follow,
  science, empty/populated memory, Talk and Help views. Of 23 frames, 21 match
  the initial capture byte-for-byte; only the repaired paused F2 panel and live
  CPU latency text differ. Evidence: `artifacts/integration-20261019/`, including
  `visual-comparison.json` and `final-visual-retry/manifest.json`.

Commands used CPU-only `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`,
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, existing `.venv/bin/python`:
`-m pytest -q`, then `-m pytest -q -k 'not test_visual_harness'`,
`scripts/run_playtest_validation.py`, and
`scripts/visual_harness.py --out artifacts/integration-20261019/final-visual-retry --seed 42`.
No checkpoint downloads or paid calls were needed.

## Preserved boundaries and remaining limitations

- The separate `mochlings-agy-care-diagnostic` worktree retains its untracked
  `mochi/experiments/terrarium_context_comparison.py` draft untouched. Its
  committed history is included; the unexplained draft is not imported.
- Ignored checkpoints, runs and local experiment evidence remain local.
- All 9 concept and 23 runtime PNGs match their provenance SHA-256 records.
  Runtime provenance now ships via a narrow `.gitignore` exception. Development
  assets with unrecorded licensing are not cleared for public redistribution.
- Creature turning uses the reviewed mirror/width ease; no authored three-quarter
  turn asset. Ear plumes remain pale on light coats. Genome-to-phenotype work
  remains deferred. See [visual history](PHASE2_HANDOFF.md).
- Latest learning result remains the failed
  [cold action-history coverage gate](../research/results/action-history-coverage-20261019/REPORT.md).
  Further research was paused for this consolidation; no acceptance threshold
  or reserved evaluation set was changed.
- Source branches and the other worktree are retained for provenance.
