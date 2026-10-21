# Continuous Integration

The workflow in `.github/workflows/tests.yml` runs two jobs on every pull
request and every push to `main`. Both run on stock `ubuntu-latest` runners,
CPU-only, with no GPU and no local training machine required.

## Job 1 — `python-tests` (Python CPU tests)

The broad, deterministic Python suite: `uv run pytest -q` over the whole
`tests/` tree (including `tests/terrarium/`).

- Python 3.11 with the frozen `uv.lock` (`uv sync --frozen --extra dev`), so
  dependency resolution is reproducible.
- The four catalogue checkpoints (`dialogue-20261011`, `mvp-0.7b`, `mvp-0.10`,
  `mvp-0.11`) are fetched with `scripts/fetch_checkpoint.py`, which verifies
  each artifact against its pinned SHA-256 before installing it. The ancestor
  and bridge Hugging Face repos are public, so CI fetches anonymously.
- Results are cached (`~/.cache/huggingface` + `checkpoints/`) across runs.
- Every executable test runs: assertions are not weakened and no regression is
  converted to xfail.

### Excluded: missing historical (archival) evidence

Two regression tests in `tests/test_learned_mochling.py` depend on
**historical MVP-0.7a training artifacts** that are not published anywhere:

| Test | Required artifacts |
| --- | --- |
| `test_bridge_checkpoint_size_and_freezing` | `checkpoints/grounding/childes_mvp07a_bridge.pt` |
| `test_fair_random_transformer_control_specification` | `checkpoints/grounding/random_control_seed{42,123,456}_bridge.pt` |

Policy: these artifacts are **never regenerated, approximated, or
substituted** — a fabricated stand-in would defeat the provenance guarantees
the tests protect. Each test carries a narrow
`pytest.mark.skipif(..., reason=...)` keyed on the presence of the genuine
files, so:

- On machines where the real artifacts exist (e.g. the original training
  machine), the tests execute automatically.
- In CI (and any checkout without the artifacts) they are reported as
  **skipped** with an explicit reason naming the missing evidence — visible in
  the pytest summary — rather than failing or being silently deselected.

The evidence side of MVP-0.7a —
`research/results/mvp-0.7a/*.json`, including the canonical learned-mochling
trace and the random-control aggregate metrics — **is committed to the
repository** and always tested, including the strict `xfail` gate-failure
regressions.

### CPU-dependent numerical equivalence

`tests/test_readout_retention.py::test_residual_matches_native_algebra_and_ignores_padding`
compares batched and single-row GEMM evaluation paths. Their floating-point
reduction orders need not be bit-identical on different CPU microarchitectures.
The test runs on **every runner**, including GitHub Actions, with a bounded
FP32 numerical-equivalence assertion (`rtol=1e-5, atol=1e-6`) for that
comparison. Its other exact assertions remain unchanged. No CI-specific skip
is needed.

### Optional-dependency skips (not exclusions)

A handful of tests skip via `pytest.importorskip("mcp.server")` because the
optional `mcp` extra is not installed in CI. These are the test authors' own
guards, not CI deselection; installing the extra would enable them.

## Job 2 — `godot-tests` (Godot terrarium tests)

A pinned Godot 4.6.3-stable Linux build (SHA-256 verified against the
official GitHub release asset) is installed on PATH, together with Xvfb and
the Mesa GL/X11/Wayland runtime libraries the editor binary links against. The job runs the existing Godot-dependent validation
infrastructure — no parallel or competing test system:

| Test file | What it validates |
| --- | --- |
| `tests/terrarium/test_visual_calm_phase0.py` | Headless presentation unit tests (`presentation_unit_tests.gd`) plus static pointer/nest/calm rendering contracts |
| `tests/terrarium/test_conversation_ui_integration.py` | Headless conversation UI validator (`conversation_feedback_validator.gd`) |
| `tests/terrarium/test_visual_epistemic_integrity.py` | Pointer/protocol integrity against a real session (no privileged-leak presentation, timeline epochs, presentation sync) |
| `tests/terrarium/test_visual_harness.py` | Full visual harness: real Godot GL rendering under Xvfb against the live headless backend, deterministic screenshots + manifest |
| `tests/terrarium/test_learning_plane_ui.py` | Headless learning-plane panel validator (`learning_plane_panel_tests.gd`) plus panel static and scene-wiring contracts |

These tests already guard themselves with `shutil.which("godot")` /
`shutil.which("Xvfb")` skips; in this job the binaries are present, so they
execute instead of skipping. The `mvp-0.11` checkpoint (the distributed
default) is fetched with the same SHA-256 verification and caching as in Job 1.

## Reporting

- Checkout uses `persist-credentials: false` in both jobs so untrusted PR
  test code cannot read the write-scoped GitHub token from checkout config.
  The token is supplied explicitly only to the final PR reporting step.
- Both jobs `tee` the pytest output and, on pull requests, post the pytest
  summary line (pass/fail/skip/xfail counts) back to the PR, so outcomes and
  exclusions are visible without opening the Actions log.
- On failure, the PR comment also lists the failing tests and appends a tail
  of the failing step's log (via `gh run view --log-failed`), so setup-stage
  failures are diagnosable from the PR alone.
- On failure, pytest logs, session logs, and the harness outputs are uploaded
  as workflow artifacts (7-day retention).

## Determinism notes

- No test introduces randomness beyond the repo's own seeded RNGs; the suite
  is CPU FP32 with fixed seeds.
- Checkpoint downloads are pinned by catalog SHA-256, the Godot binary by
  release-asset SHA-256, and Python dependencies by `uv.lock --frozen`.
