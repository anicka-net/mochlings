# Fix log: codex-glm-metrics-review.md (Round 1)

Review: `research/reviews/codex-glm-metrics-review.md` (Codex, 2026-10-06, REQUEST CHANGES)
Reviewed head: `5df9abf`
Fix head: this commit.

## Findings 1 + 2 (High) — historical loader integrity

**FIXED.**

- `mochi/brain/causal.py:load_historical_bridge_checkpoint` rewritten:
  - invalidates `brain.checkpoint_identity` on every successful load and
    records research provenance separately in
    `brain.historical_checkpoint_provenance` (source SHA-256, schema,
    migrations applied, seeded-init modules);
  - defines an era-essential schema (`body_projector`, `entity_projector`,
    `memory_projector`, `verb_head`, `target_query_proj`,
    `target_entity_proj`, `action_query_embed`, `null_target_logit`);
    only `caretaker_projector`, `working_projector`, `speech_query_embed`
    may be absent; a metadata-only payload raises;
  - preflights every tensor (exact key set, shape, dtype, finiteness)
    BEFORE any mutation, so a failed load leaves the brain bit-identical;
  - calls `checkpoint_identity(path)` first, so a tampered file carrying a
    catalogue-reserved filename is refused (no side door);
  - rejects contradictory historical PUSH capabilities.
- New tests (all executed, see evidence):
  - `test_historical_load_invalidates_verified_identity`
  - `test_historical_load_rejects_metadata_only_payload` (weights proven unchanged)
  - `test_historical_load_late_failure_leaves_brain_unchanged` (weights proven unchanged)
  - `test_historical_load_rejects_contradictory_push_capability`
  - `test_historical_load_guards_canonical_filenames`
  - `tests/terrarium/test_review_identity.py::test_cross_weight_restore_is_refused`
    — the reviewer's exact reproduction (real `TerrariumSession`, save,
    tampered checkpoint copy `+1.0` on `body_projector.proj.bias`,
    historical load, restore attempt). Before the fix the restore succeeded;
    now the load clears the identity and the restore raises
    `ValueError: ... identity/configuration mismatch`.

## Finding 3 (High) — stochastic causal-use fallback

**FIXED.**

- `SimpleMLPController.get_action_probabilities` added: a deterministic
  probability replay mirroring the causal brain's interface, including
  `memory_mode` (`full` / `none` / `neural_only` / `gating_only`). Consumes
  no RNG.
- `mochi/grounding/closed_loop.py`: the stochastic `memory_enabled`-toggle
  fallback is **removed**; causal credit requires a deterministic
  probability replay. The directional test is extracted into the
  module-level `memory_effect_is_directional` (testable).
- Neural vs. authored-gating attribution added:
  `causal_memory_use_neutral_rate`/`_count` and
  `causal_memory_use_gating_rate`/`_count` alongside the aggregate.
- Affected closed-loop results recomputed with the fixed metric (evidence
  below); reports updated with the decomposition and an explicit note that
  the aggregate includes authored gating.
- Tests (executed): memory-blind MLP scores **0.0** (with a non-vacuity
  assertion on `self_generated_memory_retrieval_count > 0`); evaluation is
  reproducible across identical runs; a memory-blind net with a rejection
  memory scores neural 0.0 / gating 1.0; a positive-memory net scores
  neural 1.0 / gating 0.0.

## Finding 4 (Medium) — stamps bound to file bytes and counts, not inputs

**FIXED.**

- `mochi/checkpoints.py`: `suite_content_digest` (canonical serialization
  of every sample), `model_effective_digest` (live model weights), and
  `model_config_fingerprint` (memory gating/similarity/verbs). Metric
  semantics version bumped to `"3"`.
- `evaluate_offline_holdouts` / `evaluate_closed_loop_comparison` (0.7b)
  and `run_holdout_evaluations` / `run_closed_loop_evaluations` (0.7a) now
  stamp with suite content digests and live-model digests instead of
  checkpoint filenames and sample counts.
- Tests (executed) reproduce the reviewer's cache-defeat scenario in both
  directions: same count + changed label -> recompute; same file + changed
  live weights -> recompute; matching stamp -> cache reused (zero new
  evaluator calls).

## Finding 5 (Medium) — re-run script overwrites native-era evidence

**FIXED.**

- `scripts/rerun_evaluations.py`: default is now `RERUN_ONLY=07b` (the
  supported current-layout re-measurement only). The 0.7a path is opt-in as
  `RERUN_ONLY=07a-port`, writes to
  `research/results/mvp-0.7a-layout-port/` (never the native directory),
  refuses a port target equal to the native directory, seeds all
  constructions (`PORT_INIT_SEED = 42` — the reviewer measured up to 0.21
  max verb-probability drift from ambient init), and writes
  `PORT_PROVENANCE.json` with source digests, layout, and seeds.
- The 0.7b baseline construction in `rerun_07b` is also seeded now.
- `research/results/mvp-0.7a/MEASUREMENT_NOTE.md` updated to document the
  immutability guarantee and the port directory.
- Test (executed): default `main()` calls only the 0.7b path; the port path
  raises `ValueError` when targeted at the native directory.

## Finding 6 (Medium) — zero-contact interpretation

**FIXED** (report wording, no new experiments per the reviewer's own
recommendation).

- `mvp-0.7-online-experience.md`: the "policy learned to transition out of
  zero distance" inference is removed. New interpretation caveat cites the
  reviewer's replay (one APPROACH then 39 LOOKs, nearest distance
  1.33–2.89 m, 38/40 looped ticks): zero Round-2 contact states mean
  reduced contact *exposure*, not demonstrated escape; the near-100%
  disagreement rates are consistent with the distant LOOK loops.
  `CLAIM-012` downgraded to "Partially: reduced contact exposure".

## Finding 7 (Medium) — mixed measurement eras and unlabeled teacher trace

**FIXED** (report).

- Section 3 labeled as a **historical teacher demonstration**
  (`InformationLimitedTeacherBrain`, original milestone era), explicitly not
  produced by the neural controllers.
- Section 2 geometry table labeled historical, with the current run's
  counts noted from `pipeline_summary.json`.
- Re-measurement note now scopes what was re-measured (sections 4–6) vs.
  preserved historical artifacts (sections 2–3).
- Intro contact counts corrected to 148–152; Round-0 reward row corrected
  to 2.35–2.48 (port) from `pipeline_summary.json`; latency values match the
  recomputed committed JSONs.

## Finding 8 (Medium) — pretraining causal wording

**FIXED** (wording + code comment; no new experiments per the reviewer).

- `mvp-0.7-online-experience.md`: `CLAIM-010` downgraded to "Suggestive
  single-run comparison" with the confounds named (bridge seeds 42 vs. 123,
  vocabulary 16k vs. 50,257, one run per condition, baseline also failing).
- `online_experience_pipeline.py` comment narrowed to the same scope.

## Finding 9 (Low) — bank restoration on failed collection

**FIXED.**

- `mochi/grounding/rollout.py`: collection loop wrapped in `try/finally`;
  the bank restoration runs in `finally`; the comment's side-effect claim is
  scoped to the bank.
- Test (executed): an injected `decide()` failure propagates and the
  caller's original bank is still attached afterward.

## Also fixed

- The pytest warning from the review ("Converting a tensor with
  requires_grad=True to a scalar") — the migration test now detaches
  before the float conversion. The suite is warning-free.

## Verification evidence

Full suite after all fixes (includes `tests/test_provenance.py` verifying the
updated reports against the committed JSONs):

```
227 passed, 4 xfailed in 38.78s
```

Focused new-test files:

```
$ .venv/bin/python -m pytest tests/test_review_fixes.py -q
29 passed in 4.49s

$ .venv/bin/python -m pytest tests/terrarium/test_review_identity.py -q
1 passed in 4.29s
```

Recomputation under the fixed metric (deterministic replay + attribution),
using the existing checkpoints (no retraining):

- 0.7b offline holdouts: **bit-identical** to the previously committed
  values for all three models (childes/baseline/simple_mlp) — confirming
  the stamp/metric changes do not alter offline evaluation.
- 0.7b acceptance trace: gate **PASSED**, all six strict criteria true.
- 0.7b closed-loop: trajectories unchanged (survival, memories, loops);
  MLP aggregate causal steps 310 -> 280 under the deterministic replay;
  new attribution: childes neural 1.00 (36) / gating 1.00 (61); baseline
  neural 0.90 (113) / gating 1.00 (129); MLP neural 1.00 (280) / gating
  1.00 (10).
- 0.7 closed-loop: trajectories unchanged; MLP aggregate causal steps
  66 -> 144; attribution: childes neural 1.00 (120) / gating 1.00 (50);
  baseline neural 1.00 (13) / gating 0.00 (0); random control neural 1.00
  (121) / gating 1.00 (20); teacher 0.00 / 0.00.

## Self-check

1. **Not verified by running code:** the Godot client validator (the
   reviewer ran it; no Godot changes are in this delta and the suite covers
   no Godot code paths — environmental, CHANGED-UNVERIFIED by omission);
   the `RERUN_ONLY=07a-port` full evaluation (the path is implemented and
   unit-tested, but actually producing a port measurement set was not
   requested and was not executed).
2. **Claim-to-diff check:** every code claim above points at
   `mochi/brain/causal.py`, `mochi/grounding/baselines.py`,
   `mochi/grounding/closed_loop.py`, `mochi/grounding/rollout.py`,
   `mochi/checkpoints.py`, `mochi/experiments/mvp07b_pipeline.py`,
   `mochi/experiments/learned_mochling_acceptance.py`,
   `mochi/experiments/online_experience_pipeline.py`,
   `scripts/rerun_evaluations.py`, or the two named report files — all
   present in this commit's diff. Every number in the report edits was
   extracted from the recommitted JSONs in this session (commands above).
3. **Smoke list:** the reviewer's merge-gate list maps to: gate items 1-6
   fixed (findings 1-9 above); gate item 7 (full CPU pytest on the
   resulting head) — `227 passed, 4 xfailed` above; Godot checks not
   re-run here (see 1).
