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

The histories are combined with a merge, preserving their commits. The only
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

Verification results will be recorded here before the integration is pushed.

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
