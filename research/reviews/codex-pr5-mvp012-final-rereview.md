# Independent final re-review of PR #5

Reviewer: Codex

Date: 2026-10-09

Review target: PR #5 — MVP-0.12: layered playable habitat

Previous reviewed head: `7f8d6dfebb429fbc66461be64d84252253faf91b`

Reviewed head: `806ddb134d9d32fb97326d134c42df74fcf6dc25`

Branch: `feat/mvp-0.12-layered-habitat`

Scope: the complete new repair commit, closure of the three findings in the
[preceding re-review](codex-pr5-mvp012-rereview.md), independent negative and
positive persistence checks, path-boundary checks, rendering parity, and
CPU/Godot regressions. Local/remote heads matched after fetching. The final
GitHub check showed PR #5 open and unmerged at this head.

## Executive verdict

**MERGE** — Critical 0 / High 0 / Medium 0 / Low 0 / Nit 0.

All three remaining findings are closed in the executed reproductions.
Malformed current-format route/profile state raises before live mutation;
the planner's distinct terminal node fixes the near-junction reachability
failure; and the renderer now matches the repaired ledge/transition geometry.
The broader persistence changes were inspected and exercised for valid
continuation, supported legacy migration and invalid-data rollback.

Independent results: **298 passed, 4 historical strict xfails**, all ten Godot
playtests plus framing checks passed, 224 near-junction goal cases passed,
and all 182 directed surface-pair motor routes remained bounded and on valid
surfaces. No new actionable defect was found in the repair. No further code
repair is required by this review before integrating the tested head.

## Findings and closure evidence

No remaining findings.

### 1. Current-format preflight and atomic rollback — closed

Previous severity: Medium

Files: [persistence.py:303](../../mochi/terrarium/persistence.py#L303),
[test_layered_habitat.py](../../tests/terrarium/test_layered_habitat.py).

Format 1.3 now requires the profile, route list and route index. Legacy
missing-field migration is handled separately. Unknown surfaces, malformed
route items, nonfinite coordinates, off-surface points and invalid index
types/bounds raise errors instead of silently clearing/restoring bad state.
Additional numeric checks cover bounds, positions, headings, motor velocity
and entity coordinates/radius. Decoding remains staged before committing.

I loaded the actual trusted MVP-0.11 checkpoint and exercised public
`load_world` dispatch with twelve modifications to a valid save:

- unknown route surface;
- out-of-range index;
- off-surface waypoint;
- JSON-string `"Infinity"` coordinate;
- absent current-format route;
- absent current-format index;
- absent current-format profile;
- fractional index;
- nonfinite bounds;
- nonfinite entity coordinate;
- nonfinite creature heading;
- invalid memory capacity reached late in decoding.

All twelve raised `ValueError`. Every case preserved the complete persisted
state snapshot (excluding timestamp), destination object references, brain
context and selector references, habitat/selector RNG states, Python RNG and
Torch RNG. The live RNG states were deliberately advanced after creating the
save, so they differed from its saved states. The late memory-capacity failure
therefore tests restoration of live RNG after decoding saved RNG, rather than
passing because the two happened to be identical.

Positive continuation also passes through actual public save/load dispatch.
The previously failing green-herb save loaded into a session carrying another
target route moved from `(6.478913143,12.343673943)` to
`(6.517226194,12.355167858)` on the next step, exactly matching uninterrupted
motion and spending 0.04 m. Actual base-implementation format-1.2 output still
loads as `flat_debug`, 16×12, with no topology. The production checkpoint
identity remains MVP-0.11 with SHA-256
`03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`.

These checks establish the reproduced schema/rollback and continuation
contracts; they do not claim authentication of every possible edited save or
exhaustive validation of arbitrary future schemas.

### 2. Near-junction terminal-goal collision — closed

Previous severity: Medium

File: [topology.py:212](../../mochi/terrarium/topology.py#L212).

The goal now has an explicit `GOAL` search identity distinct from arrival
junctions and is recognized before ordinary visited-state handling. The exact
previous start `(3,12.2)` and target `(6.0002,12.20006)` now yield a two-segment
route. A validated approach stays in walking mode and advances to `(3.04,12.2)`
on the first 50 ms integration.

An independent sweep tested terminal positions from both adjoining surfaces
of every canonical junction, using offsets 0, 0.000001, 0.00005, 0.0001,
0.0002, 0.00049, 0.00051 and 0.001 m. All **224 cases** returned a path ending
at the projected target. This includes boundaries around both the previous
goal tolerance and rounding precision.

The independent alternative-route oracle still agrees with the selected
route for `(15.7,3.5)` to `(16,12.5)`: **32.463874139 m** via the nursery and
center ramp. The extra heap counter prevents vector-ordering ties. These
checks concern the supported canonical geometry, not hypothetical arbitrary
future topology graphs.

### 3. Visual/physical transition parity — closed

Previous severity: Low

File: [terrarium_view.gd:611](../../terrarium/scripts/terrarium_view.gd#L611).

The nest ledge now ends at x=6, alcove begins at x=26, and nursery ends at
x=12. All three transition ramps are drawn with the same endpoints as the
authoritative topology. The new parity test passed, and the real Godot scene
rendered the changes successfully; I inspected its initial screenshot.
Coordinates remain duplicated constants rather than a general renderer of
arbitrary topology, which is adequate for the current fixed layout. No new
renderer abstraction is required for this repair.

## Independent regression results

```text
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -v
298 passed, 4 xfailed in 58.61s

HF_HUB_OFFLINE=1 bash scripts/run_playtest_validation.sh
exit code 0
framing/reconnect/frame-bound/local-drag cleanup checks: PASS
all ten in-engine playtests: PASS
observed maximum snapshot displacement: 0.0800 m
```

No pytest warnings or skips. The four xfails remain the strict historical
MVP-0.7a failures; current failures were not suppressed. Godot emitted the
environmental software-display V-Sync warning. The scrolled rock was pointed
at screen `(815.3826,662)`, inside the viewport, with backend confirmation.

The independently repeated motor matrix covered **182 directed routes** among
the 14 canonical surfaces. All arrived within contact, all sampled positions
lay on a valid surface, and no integration exceeded the budget beyond floating
precision: maximum **0.04000000000001749 m**, maximum surface error zero.
The original large jump, stale-route continuation and old-save profile
reproductions remain resolved. Earlier independently confirmed retreat,
disconnect-settling and flat-control fixes are unchanged by this commit.

The complete repair diff was inspected. No brain, sensory encoder, training,
checkpoint catalogue or publication changes were introduced. No new unsafe
deserialization path or dependency was added. Both historical PR #5 reviews
and the original Sol audit remain intact. `git diff --check` passed.

## Scientific scope and remaining limits

- Physics routing remains an authored actuator under a frozen policy. The
  route matrix directly sets motor targets to isolate geometry; it does not
  establish new learned navigation or policy generalization.
- The Godot camera component still uses a locally forced creature position
  in test 10. Its scrolled pointer/protocol interaction is now exercised, but
  an authoritative creature/camera traversal and scrolled drag/drop/touch are
  not comprehensively tested. Interpret the evidence at that scope.
- The nominal scheduler remains 20 Hz. The per-integration tests prove the
  bounded movement invariant; the 0.0800 m snapshot sample is not a fresh
  wall-clock cadence benchmark. Synchronous heavy cognition can still slow
  wall time as previously documented.
- No new speech training or language/memory experiment was performed.
  Prefix-conditioned ancestral generation, supervised motor routing and
  authored memory gating retain their existing scientific qualifications.
- No training, complete historical benchmark rerun or fresh HF binary
  download was performed. The unchanged trusted checkpoint and positive
  loader path were exercised locally.
- The milestone/PR still quote the initial 289-test run and old playtest
  transcript. Those belong to the initial head. This report supplies the
  repaired head's current 298-test evidence and explicitly identifies the
  camera condition; use it for the integration decision rather than treating
  the older transcript as a current-head execution record.

## Merge gate and handoff

The remaining code-review gate is satisfied for
`806ddb134d9d32fb97326d134c42df74fcf6dc25`. There are no outstanding repair
findings from this pass. Approval applies to this tested head and the
documented canonical layout/scientific scope.

This report is left uncommitted. No source, tests, checkpoints, historical
reviews or tracked results were modified in this pass. No merge, PR creation,
publication, commit or push was performed. The last GitHub check confirmed
PR #5 **OPEN**, unmerged, at the reviewed head.

Ephemeral evidence: `/tmp/mochi-pr5-final-rereview-{pytest,godot,preflight,edge-repros,public-repros,path-repro}.log`,
`/tmp/mochi_pr5_final_rereview_preflight.py`, the earlier reproduction/oracle
scripts referenced in the preceding review, and
`/tmp/mochi-final-playtest-0rp3l0y8/` for Godot logs/screenshots. The decisive
conditions and results are recorded here for repository continuity.
