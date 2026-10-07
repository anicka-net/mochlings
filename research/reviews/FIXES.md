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

---

## Round 2 — re-review findings (codex-glm-phase2-rereview.md)

Review head: `3d65e68`. All five re-review findings addressed.

### R2-1 (High) — malformed capabilities mutate before failing

**FIXED.** `load_historical_bridge_checkpoint` now resolves, validates, and
converts `supported_verbs` (rejecting unknown and empty lists) BEFORE any
module or query parameter is applied. Provenance is also prepared before
mutation. Any failed load — schema, capability, or tensor — now leaves the
brain bit-identical including its previous checkpoint identity.

Tests executed:
- `test_malformed_capabilities_fail_before_mutation_and_preserves_identity`
  (weights unchanged, identity preserved, provenance untouched)
- `test_empty_capabilities_rejected_before_mutation`
- `tests/terrarium/test_review_identity.py::test_failed_historical_load_preserves_identity_and_restore`
  — the reviewer's requested re-run of the save/restore test with a
  malformed-capability failure injected: the failed load changes nothing and
  the original save restores legitimately.

### R2-2 (High) — three separate reads of a mutable path

**FIXED.** The loader reads the file exactly once
(`_read_checkpoint_bytes`), then derives the canonical-filename identity
check, the payload (`torch.load(io.BytesIO(content))`), and the provenance
digest from that single captured snapshot. No filesystem read occurs after
capture.

Test executed: `test_single_byte_snapshot_atomic_against_path_replacement` —
a monkeypatched read returns the original bytes and then replaces the path
with tampered bytes; the loader applies the ORIGINAL payload, the provenance
digest attests the captured bytes, and exactly one read occurs.

### R2-3 (Medium) — selector configuration missing from cache identity

**FIXED.** `model_config_fingerprint` now includes the action selector's
`contact_threshold`, `reach_distance`, `p_base`, `w_curiosity`, `w_hunger`,
`w_harmful`, `p_max`, plus `context_max_tokens` and encoder
`max_entities`/`max_distance`.

Test executed: `test_selector_config_change_invalidates_cache` — the
reviewer's exact repro (p_max 0.40 -> 0.0): identical config reuses the cache
(zero new evaluations); the selector change forces recomputation.

### R2-4 (Medium) — raw pointer changes receive directional credit

**FIXED.** Target validity masking extracted from the acting selector into
`mochi/brain/selection.py:apply_target_validity_mask` (shared by actual
selection and both probability replays — same implementation, no RNG). Both
`get_action_probabilities` implementations now report the VALID motor
selection as `selected_target_id` and keep the raw pointer separately as
`raw_selected_target_id`/`raw_selected_slot`. WAIT reports a null target.
Directional credit therefore reflects valid-policy target changes only.

Tests executed:
- `test_invalid_raw_pointer_change_gets_no_directional_credit` — the
  reviewer's exact counterexample (rejected object at 0.1 m, two
  out-of-reach objects, raw pointer flips, valid selection identical):
  no credit.
- `test_valid_target_change_gets_directional_credit` — in-reach target
  change receives credit.
- `test_wait_selection_reports_null_target_in_replay`.
- Renamed `test_mlp_causal_evaluation_is_deterministic` ->
  `test_causal_evaluation_replay_is_deterministic` with the ScriptedBrain
  scope stated in its docstring (reviewer's naming note).

Recomputation under the valid-target replay: the recorded 0.7 trajectories
reproduce exactly (the reviewer's probe found no counterexample occurrences
in them); 0.7b closed-loop causal counts moved because valid-policy target
differences are now counted where the raw pointer previously hid them
(childes aggregate 61 -> 139, neural 36 -> 39, gating 61 -> 106; MLP
280 -> 300; baseline neural 113 -> 126). The 0.7b report table and metric
definitions updated accordingly; the 0.7 report numbers are unchanged.

### R2-5 (Medium) — recomputed metrics not propagated to pipeline summary

**FIXED.** `rerun_07_closed_loop` now refreshes
`pipeline_summary.json:final_closed_loop_comparison` from the same
recomputed results and stamps a
`final_closed_loop_comparison_remeasured` marker. Executed: the summary's
`mlp_final` causal count is now 144 and byte-identical to the comparison
file (verified in this session's run output).

### Verification evidence (Round 2)

```
$ .venv/bin/python -m pytest tests/test_review_fixes.py -q
36 passed in 3.91s

$ .venv/bin/python -m pytest tests/terrarium/test_review_identity.py -q
2 passed in 4.50s

$ .venv/bin/python -m pytest tests -q
235 passed, 4 xfailed in 37.05s
```

Recomputation under the final code (existing checkpoints, no retraining):
0.7b holdouts bit-identical; 0.7b acceptance gate PASSED; 0.7 closed-loop
identical to the previous recompute; 0.7b closed-loop counts as reported
above; `pipeline_summary.json` synchronized with a remeasured marker.

### Self-check (Round 2)

1. **Not verified by running code:** the Godot client validator (no Godot
   code changed; environmental), and the full `RERUN_ONLY=07a-port`
   evaluation (opt-in path, implemented and unit-tested, not requested).
2. Every code claim points at `mochi/brain/causal.py`,
   `mochi/brain/selection.py`, `mochi/grounding/baselines.py`,
   `mochi/checkpoints.py`, `scripts/rerun_evaluations.py`, or the two
   report files — all in this commit's diff. All numbers extracted from the
   recommitted JSONs this session.
3. The re-review's merge-gate list maps to: items 1-5 fixed above; item 6 —
   CPU pytest on the resulting head (`235 passed, 4 xfailed`); the isolated
   Godot validator was not re-run here.

## Round 3 — Codex closure before the authorized PR #4 merge

Review: `codex-glm-phase3-rereview.md`, input head
`c2152188bed3a69b9b2aa123925f5145326e4940`.
Anna requested these final fixes and authorized merging the combined work,
superseding the previous instruction to keep PR #4 unmerged. The existing
PR branch was fast-forwarded to include all seven GLM repair commits; no
new PR was created.

### R3-1 (Medium) — ancestor forward configuration omitted from cache identity

**FIXED.** `mochi/checkpoints.py:model_config_fingerprint` now includes the
ancestor configuration dictionary, its selected attention backend, and the
actual `context.max_tokens` field. Metric-stamp semantics are version 4;
old stamps are refused rather than relabeled as new measurements.

Executed regressions construct equal-weight brains with LayerNorm epsilon
1e-5 and 1e-2, verify different policy probabilities, and exercise the actual
closed-loop cache: unchanged inputs reuse it, changed configuration
recomputes it. The second regression changes the actual context limit.

```
$ HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests/test_final_review_closure.py -q -k 'ancestor_config or context_limit'
..                                                                       [100%]
2 passed, 7 deselected in 3.48s
```

### R3-2 (Medium) — configured verb masks differ between replay and acting

**FIXED.** Both causal and MLP probability replays pass the acting selector's
contact and reach settings to the existing shared verb-mask function.
Four regressions cover both controllers and both threshold changes, compare
the complete valid-verb mask and post-mask probabilities with actual greedy
selection, and check replay does not change selector RNG or bank state.

```
$ HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests/test_final_review_closure.py -q -k configured_replay
....                                                                     [100%]
4 passed, 5 deselected in 3.63s
```

### R3-3 (Low) — report numbers contradict refreshed measurements

**FIXED.** The 0.7 report's five CPU decision-latency cells, runtime
discussion, baseline aggregate-count footnote and new aggregate-count row
agree with the existing comparison JSON. The runtime wording describes
complete decision latency rather than just a Transformer forward pass.
`verify_mvp_07` validates the specific model columns, row widths and footnote;
three regressions deliberately corrupt the latency cell, count cell and
footnote and require rejection.

Correction to the Round-2 log: its statement that "the 0.7 report numbers
are unchanged" was inaccurate. The updated comparison had baseline
aggregate count 72 while the report still said 66, and its newly measured
latencies differed from the report. That earlier statement is preserved
above as audit history; the discrepancy is repaired in this round.

```
$ HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests/test_final_review_closure.py tests/test_provenance.py -q
.............                                                            [100%]
13 passed in 3.64s
```

### Combined-branch verification

All nine new regression cases failed on the reviewed input before repairs:

```
9 failed in 5.70s
```

Full CPU suite with the combined GLM/Codex source:

```
$ HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -v
======================= 244 passed, 4 xfailed in 30.46s ========================
```

The four strict xfails remain the documented historical MVP-0.7a failures.
No pytest warnings were emitted.

Isolated Godot wrapper, exit 0:

```
$ HF_HUB_OFFLINE=1 bash scripts/run_playtest_validation.sh
PASS: split UTF-8, reconnect framing, frame bound, local drag cleanup
    Max observed single-step displacement: 0.0806 m
 ✅ ALL IN-ENGINE POINTER PLAYTEST VALIDATIONS PASSED SUCCESSFULLY
```

All nine playtests passed; the software-display V-Sync warning is
environmental. Snapshot displacement is a smoke check, not a new scheduler
measurement. No latency benchmark, training, native-era artifact overwrite,
or HF publication was performed. Existing stamp-version-3 measurements
remain historical evidence; future evaluations recompute them under the
new configuration fingerprint instead of silently reusing them.

### Final self-check

1. All three findings were verified by executed regressions. No finding
   remains CHANGED-UNVERIFIED or NOT DONE. Full training, optional 0.7a
   layout-port evaluation and new wall-clock cadence measurement were not
   required by this closure and were not performed.
2. Every repair claim corresponds to the diff in `mochi/checkpoints.py`,
   `mochi/brain/causal.py`, `mochi/grounding/baselines.py`,
   `mochi/reporting/provenance.py`, the 0.7 milestone report, or
   `tests/test_final_review_closure.py`. The executed evidence is pasted
   above. Previous audits remain unchanged.
3. The review's smoke list is covered above: forward-configuration cache
   invalidation, configured replay parity/purity, report drift rejection,
   full CPU suite and isolated Godot validation. GLM branch incorporation
   is a fast-forward to the reviewed input, preserving its entire history;
   the authorized final push/merge SHA is recorded in PR #4.

## Round 4 — MVP-0.11 milestone review (codex-mvp011-review.md)

Review verdict: REQUEST CHANGES (0 Critical / 1 High / 4 Medium / 1 Low).
Reviewed head: `86dd2d0`. The reviewer independently reproduced every
substantive recorded result (closed-loop for all three controllers,
acceptance trace, caretaker/language metrics, suite 271 passed / 4 xfailed).
All six findings are addressed below with executed evidence.

### Finding 1 (High) — default launch requires an unpublished checkpoint

Status: FIXED.

`LATEST_CHECKPOINT_ID` is reverted to `mvp-0.10` with an explanatory comment;
the mvp-0.11 entry stays catalogued with `hf_commit="pending-publication"`
(download fails closed). New regression
`test_default_checkpoint_resolves_from_empty_checkout` resolves the default
from an EMPTY root, asserts the pinned revision is a real 40-hex commit (not
`pending-publication`), and asserts the downloader received exactly
`{repo_id, filename, revision}`. The CLI-default assertion returns to
`mvp-0.10`.

```
$ .venv/bin/python -m pytest tests/terrarium/test_checkpoint_resolution.py -q
..............                                                           [100%]
14 passed in 3.50s
```

### Finding 2 (Medium) — full pipeline cannot reuse its own baseline artifact

Status: FIXED.

`train_mvp011_models` now loads a cached `baseline_mvp011_bridge.pt` via
`load_historical_bridge_checkpoint` (same handling as the 0.7b baseline in
`rerun_evaluations.py`; the loader keeps the single-read snapshot, digest,
ancestor-hash, and preflight-before-mutate checks, and the log confirms no
migration and no seeded module filling for this current-layout payload). The
cached childes path additionally recovers training provenance from the
artifact's recorded `metadata.base_checkpoint_sha256` and refuses to proceed
if it disagrees with the current base artifact's digest. New executed test
`test_cached_pipeline_loads_all_three_saved_artifacts` runs the reviewer's
exact scenario against the real saved artifacts:

```
$ HF_HUB_OFFLINE=1 .venv/bin/python - <<'PY'
from mochi.experiments.mvp011_pipeline import train_mvp011_models
models, meta = train_mvp011_models([], [], epochs=0, force_retrain=False)
PY
--- Loading Existing Childes-Heavy Checkpoint (childes_mvp011_bridge.pt) ---
--- Loading Existing Baseline Checkpoint (baseline_mvp011_bridge.pt) ---
[historical-load] baseline_mvp011_bridge.pt: 5-verb-era=False, modules filled from seeded init: none, identity invalidated (layout port)
--- Loading Existing SimpleMLP Checkpoint (simple_mlp_mvp011.pt) ---
loaded keys: ['baseline', 'childes', 'simple_mlp']
training_meta: {'childes': {'base_checkpoint_sha256': '768e476750af3b449ab6739a9801883f29f66532535b6f8ccc9c1c7fc59cb922', 'training_run': 'cached_artifact'}}
CACHED PATH OK
```

### Finding 3 (Medium) — caretaker regression depends on leftover memory

Status: FIXED.

`evaluate_mvp011_caretaker_language` now defines the state contract in code:
an empty episodic bank is attached for the measurement and the caller's bank
is restored in `finally`; the metrics JSON records `evaluation_state` with
the contract. Executed reproduction of the reviewer's state table (same
verified checkpoint, seed 777):

```
cold-1 (fresh brain):            delta=0.9502 resp=1.000
bank after acceptance trace:     4
cold-2 (after acceptance trace): delta=0.9502 resp=1.000   <- order-independent
caller bank restored:           4
warm raw (no contract):          delta=0.5285 resp=0.825   <- the confound is real
```

cold-1/cold-2 match the reviewer's independent fresh-brain measurement
(0.9502 / 100.0%) exactly. The committed
`research/results/mvp-0.11/caretaker_language_metrics.json` was regenerated
under the cold contract (thresholds still pass). New tests
`test_caretaker_regression_uses_cold_empty_bank_and_restores_caller_state`
and `..._restores_state_on_evaluator_failure` verify the contract and the
failure path with a stub brain (bank empty during evaluation, caller bank
restored even when the evaluator raises).

### Finding 4 (Medium) — rerun leaves a stale successful summary

Status: FIXED.

`rerun_evaluations.py` gains `sync_011_summary(results_dir, acceptance,
caretaker)`, called at the end of `rerun_011`: it refreshes `gate_passed`,
`criteria`, and `caretaker_language_regression_passed` from the freshly
recomputed reports, preserves historical fields, and records the refresh in
`summary["remeasured"]`. Executed pass-to-fail regression
(`test_rerun_summary_sync_flips_pass_to_fail`):

```
$ .venv/bin/python -m pytest tests/test_mvp011_pipeline.py -q
...........                                                             [100%]
11 passed in 4.53s
```

(with the summary fixture starting `gate_passed: true` and the recomputed
reports failing; the test asserts the summary flips to false while
`training` provenance is preserved). The committed summary was also synced
from the current reports:

```
summary: gate=True caretaker=True remeasured=rerun_evaluations RERUN_ONLY=011
```

### Finding 5 (Medium) — comparison claim too strong

Status: FIXED (wording only, no new training).

`research/milestones/mvp-0.11-environment-dynamics.md` §3.2 now states the
descriptive result in the reviewer's terms ("In this run, the continued
Childes controller survived 9/10 ... compared with 4/10 ... and 2/10 ..."),
explicitly names the unmatched prior training (MVP-0.10 supervised bridge on
a different pretrained ancestor vs fresh controllers), states that
backbone/pretraining/supervision are not held constant, and states that a
same-ancestor continuation ablation would be required for any causal claim
about the training procedure.

### Finding 6 (Low) — seeded spawn fallback violates distance constraints

Status: FIXED.

`_spawn_seeded_layout._sample_position` now raises a clear `ValueError`
naming the entity, world size, and constraints instead of returning the last
rejected position. Executed:

```
$ .venv/bin/python -m pytest tests/test_environment_dynamics.py -q
......................                                                  [100%]
22 passed in 1.17s
```

including the reviewer's exact scenario
(`ToyWorld(seed=42, width=6, height=6, dynamics="mvp-0.11")` now raises
`ValueError: Cannot place 'food_...`) and a new sweep asserting the 1.5 m /
1.0 m invariants hold across 50 default-size seeded worlds.

### Documentation cleanup observations (not numbered findings)

Status: FIXED.

- Milestone report suite count corrected (264 -> 271, now 278 with the new
  regression tests) and "byte-for-byte" limited to legacy stepping behavior,
  noting the additive `to_dict()` logging keys.
- `learned_mochling_trace.md` title is now profile-aware: legacy keeps the
  historical "MVP-0.7b" title (frozen evidence regenerates identically);
  the mvp-0.11 trace is titled "MVP Learned Mochling Acceptance Trace (world
  dynamics: mvp-0.11)". The committed trace was regenerated and its JSON
  verified bit-identical to the committed record:

```
gate: True
title: # MVP Learned Mochling Acceptance Trace (world dynamics: mvp-0.11)
regenerated trace JSON identical to committed record
```

- §3.4 and §5 of the milestone report updated for the cold-contract
  caretaker numbers and the reverted default checkpoint.

### Full-suite evidence

```
$ .venv/bin/python -m pytest tests -q
278 passed, 4 xfailed in 38.18s
```

No pytest warnings. The four xfails remain the strict historical MVP-0.7a
acceptance failures.

### Final self-check

1. Not verified by running code: the empty-checkout default resolution test
   uses a stub downloader (real Hub fetch would need network and the real
   published bytes; the test verifies the request contract and the installed
   artifact instead). Everything else was executed and pasted above.
2. Every claim corresponds to the diff (`mochi/checkpoints.py`,
   `mochi/experiments/mvp011_pipeline.py`, `mochi/experiments/mvp07b_pipeline.py`,
   `mochi/sim/world.py`, `scripts/rerun_evaluations.py`, the milestone
   report, the mvp-0.11 result files, and the three test files) or to a
   pasted command output above.
3. The review's merge-gate/test-gap list is covered: (1) empty-checkout
   default resolution + default kept on the published checkpoint; (2)
   executed cached full-pipeline load with the real saved baseline and
   research-loader alignment; (3) caretaker state contract with restoration
   including the failure path, order-independence verified by execution;
   (4) pass-to-fail summary sync regression; (5) narrowed claim wording and
   exhausted-placement error. No retraining, no offline-holdout
   recomputation beyond what is shown, and no HF publication were
   performed; the reviewer's executed reproductions of the training-era
   results remain valid.

## Round 5 — MVP-0.11 re-review (codex-mvp011-rereview.md)

Review verdict: REQUEST CHANGES (0 Critical / 0 High / 1 Medium / 1 Low).
Reviewed head: `ab186f9`. Five of the six original findings closed; this
round closes the remaining two.

### Re-review finding 1 (Medium) — caretaker state contract incomplete
(dialogue context not isolated; None bank not restored)

Status: FIXED.

`evaluate_mvp011_caretaker_language` now snapshots BOTH the caller's bank
reference (including `None`) and the caller's `context.token_ids` list,
installs an empty bank AND clears the dialogue context for the evaluation,
and restores both in `finally` unconditionally (the `if prior_bank is not
None` condition is gone, so an originally absent bank is restored as absent
on success and on evaluator failure). The recorded `evaluation_state` field
now states the full contract
(`caller_state_restored: memory_bank_and_dialogue_context_including_absent_bank`).

New tests:

- Stub tests run with both an existing bank and `bank=None`, asserting the
  bank is empty and the context is empty during both evaluators, and the
  caller's exact bank object and context tokens are restored — including
  when the evaluator raises
  (`test_caretaker_regression_uses_cold_state_and_restores_caller_state`,
  `test_caretaker_regression_restores_state_on_evaluator_failure`).
- A real-brain order-independence regression
  (`test_caretaker_regression_is_dialogue_order_independent_real_brain`)
  reproduces the re-review's dialogue condition against the actual
  checkpoint: the brain holds the legitimate frame "Caretaker: red\nMochi:"
  (10 tokens via the real tokenizer) and no attached bank. Executed:

```
$ .venv/bin/python -m pytest tests/test_mvp011_pipeline.py -q
............                                                           [100%]
12 passed in 43.20s
```

The test asserts the cold metrics (+0.9502 delta, 100% responsiveness,
100% touch-soothe — vs. the re-review's retained-dialogue 0.4819 / 100% /
5% without the contract), the dialogue tokens intact afterwards, and
`memory_bank is None` afterwards. RNG behavior is unchanged, per the
re-review.

The committed `caretaker_language_metrics.json` was regenerated under the
completed contract (same cold numbers; new `evaluation_state` record):

```
delta=0.9502 resp=1.000 touch=1.000 thresholds=True
evaluation_state: {'memory_bank': 'empty_cold_start',
 'dialogue_context': 'cleared_during_evaluation',
 'caller_state_restored': 'memory_bank_and_dialogue_context_including_absent_bank',
 'note': 'checkpoint-only retention; independent of preceding experiments'}
```

### Re-review finding 2 (Low) — cached-artifact test creates checkpoints
when prerequisites are missing

Status: FIXED.

`test_cached_pipeline_loads_all_three_saved_artifacts` now:

1. checks ALL THREE saved artifacts (`childes_mvp011_bridge.pt`,
   `baseline_mvp011_bridge.pt`, `simple_mlp_mvp011.pt`) plus the base
   checkpoint, and skips with an explicit prerequisite message naming what is
   missing (an ordinary state on a machine holding only the published base);
2. runs against isolated copies in `tmp_path`
   (`checkpoints_dir=tmp_path`), so the repository's
   `checkpoints/grounding` can never receive files from this test;
3. asserts the file set in `tmp_path` is unchanged after the call — the
   fresh-training branch can never be entered silently.

Executed in the suite run below. The re-review's redirected-empty-directory
scenario now skips instead of creating `baseline_mvp011_bridge.pt`,
`childes_mvp011_bridge.pt`, and `simple_mlp_mvp011.pt`.

### Full-suite evidence

```
$ .venv/bin/python -m pytest tests -q
279 passed, 4 xfailed in 83.14s (0:01:23)
```

No pytest warnings. The four xfails remain the strict historical MVP-0.7a
acceptance failures. Suite runtime grew ~45s from the real-brain dialogue
regression, which loads the 27M ancestor and runs two 40-trial evaluators.

### Final self-check

1. Nothing is CHANGED-UNVERIFIED: both fixes were verified by executed
   regressions, including the real-checkpoint dialogue condition from the
   re-review's own reproduction table. No training, no closed-loop or
   holdout recomputation, and no HF publication were performed or needed;
   the re-review confirms those recorded results remain valid on this head.
2. Every claim corresponds to the diff
   (`mochi/experiments/mvp011_pipeline.py`,
   `tests/test_mvp011_pipeline.py`, the milestone report §3.4, and the
   regenerated `caretaker_language_metrics.json`) or to pasted output above.
3. The re-review's merge gate: (1) dialogue + bank isolation with None
   restoration and executed success/failure regressions — done and pasted;
   (2) cached-load regression harmless when artifacts are absent (skip +
   isolated copies + no-write assertion) — done; (3) descriptive wording,
   released mvp-0.10 default, and current checkpoint bytes are preserved
   untouched in this commit.

## Round 6 — authorized MVP-0.11 publication and default promotion

User-authorized ("go for both") after the re-review. No review findings
were open at this point; this records the gated release actions.

### 1. Atomic Hub publication

```
$ HF_TOKEN=$(cat ~/.hf-token) .venv/bin/python scripts/publish_checkpoint.py --checkpoint-id mvp-0.11
Validated mvp-0.11: childes_mvp011_bridge.pt (sha256=03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb)
 ✅ ATOMIC RELEASE SUCCESSFUL
    Repository: anicka/mochlings
    Commit SHA: df4a18ac71a883885fd43cb77e7b423c2cd2f164
    Operations: 3 files staged and committed atomically
```

The uploaded manifest records checkpoint id, filename, sha256, ancestor
model/hash, and the payload's own 6-verb vocabulary. The published artifact
was independently re-downloaded from the pinned revision and its SHA-256
verified against both the catalogue and the manifest (executed above:
`HUB ARTIFACT VERIFIED`).

### 2. Default promotion

`mvp-0.11` catalogue `hf_commit` is now the immutable release commit
`df4a18ac71a883885fd43cb77e7b423c2cd2f164` and `LATEST_CHECKPOINT_ID` is
`mvp-0.11`. The CLI-default and empty-checkout resolution tests follow the
catalogue. Executed live end-to-end resolution of the default from a
genuinely empty root (real Hub download, not a stub):

```
resolved: /tmp/.../checkpoints/grounding/childes_mvp011_bridge.pt
sha256: 03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb
provenance sidecar: True
EMPTY-ROOT DEFAULT RESOLUTION OK (live Hub download, digest verified)
```

### Full-suite evidence

```
$ .venv/bin/python -m pytest tests -q
279 passed, 4 xfailed in 71.11s (0:01:11)
```

No pytest warnings. The four xfails remain the strict historical MVP-0.7a
acceptance failures. Milestone report §5, the header, and the terrarium
note now record the published commit and the promoted default.

### Final self-check

1. Nothing unverified: publication, Hub re-download verification, and the
   live empty-root default resolution were all executed and pasted above.
2. Every claim corresponds to the diff (`mochi/checkpoints.py`,
   `tests/terrarium/test_checkpoint_resolution.py`, the milestone report)
   or to pasted output.
3. The original review's distribution concern is closed by construction:
   the default now points at an immutable published revision, verified by a
   real download, not only by a stubbed transport.
