# Independent re-review of GLM's MVP-0.11 repairs

Reviewer: Codex

Date: 2026-10-07

Previous reviewed head: `86dd2d036809ce46d7414a7c4c6c63d2f17655c4`

Reviewed head: `ab186f9d48f41fd3d4c885137b19f516fe7d6eb9`

Branch: `fix/mvp-0.11-environment-dynamics`

Scope: the complete repair commit, closure of the six findings in
[the original MVP-0.11 review](codex-mvp011-review.md), and independent
regression checks. No open PR exists for this branch at the time of review.

## Executive verdict

**REQUEST CHANGES** — Critical 0 / High 0 / Medium 1 / Low 1 / Nit 0.

Five of the six previous findings are closed. The released default is again
MVP-0.10; the actual cached model path loads all three saved artifacts; failed
evaluation reruns now update the summary; the report correctly describes the
unmatched training comparison; and exhausted placement searches raise an
error. Independent execution produced **278 passed, 4 historical strict
xfails**, with a passing isolated Godot validation.

The original caretaker-state finding is partially fixed. Clearing the bank
reproduces the recorded cold numbers when dialogue context is empty, but
the wrapper still uses a caller's existing dialogue and fails to restore a
caller whose bank was `None`. Its claim to measure the checkpoint alone and
restore caller state is consequently still too strong. One new regression
test also writes unintended checkpoint files before failing when the saved
MVP-0.11 artifacts are absent. Both remaining repairs are localized; no
training, architectural redesign or HF publication is required by them.

## Findings

### 1. The checkpoint-only caretaker state contract remains incomplete

Severity: Medium

Area: Scientific evaluation controls and caller-state restoration

File(s): [mochi/experiments/mvp011_pipeline.py:340](../../mochi/experiments/mvp011_pipeline.py#L340),
[mochi/brain/causal.py:509](../../mochi/brain/causal.py#L509),
[tests/test_mvp011_pipeline.py:109](../../tests/test_mvp011_pipeline.py#L109)

Evidence:

The repaired wrapper attaches an empty bank, but never clears the rolling
dialogue context. The caretaker evaluator calls `get_action_probabilities`
and `decide`, both of which consume that context. The language evaluator
uses its own explicit text and is unaffected by this particular carryover.

Independent reproduction used the actual verified MVP-0.11 checkpoint,
identical generated scenes (seed 777), and an empty evaluation bank in both
conditions. Before each condition the brain was reset to seed 42. The
second condition then appended the legitimate dialogue frame
`Caretaker: red\nMochi:` through `context.append_text`, adding ten tokens.

| Output | Empty dialogue context | Caller dialogue retained |
| :--- | :--- | :--- |
| Mean pointing target delta | 0.9502 | 0.4819 |
| Pointing responsiveness | 100% | 100% |
| Touch WAIT rate (`touch_soothe_rate`) | 100% | 5% |
| Reported regression thresholds passed | true | true |

The predicate remains true because the current thresholds check language
and pointing, not the touch WAIT rate. The issue here is state isolation,
not a claim that the current committed no-dialogue recording fails its
thresholds. Its updated cold metrics reproduced every recorded field in
the fresh and post-acceptance cases tested.

There is also an explicit cleanup defect:

```python
finally:
    if prior_bank is not None:
        childes_brain.attach_memory_bank(prior_bank)
```

Starting from `memory_bank=None`, successful evaluation leaves the temporary
bank attached. Injecting an evaluator exception leaves it attached as well.
The output nevertheless records `caller_bank_restored=True`. Starting with
an actual bank restores that exact object and preserves its contents; those
cases pass. The new stub tests cover only an existing bank and expose no
dialogue context, so they miss both remaining failures.

Selector RNG state was unchanged in the executed reproductions. No separate
RNG defect is claimed.

Why it matters:

The reported retention metric still depends on prior interaction state that
is absent from its provenance. The wrapper also changes an unattached caller
into one with an attached bank, including on failure. The documented
checkpoint-only, order-independent contract has not been fully implemented.

Recommended fix:

Snapshot the caller's context tokens and exact bank reference, including
`None`. Evaluate with empty context and the temporary empty bank, then
restore both in `finally`, without a condition that omits `None`. Record the
actual normalized state contract. Add tests using a real brain with nonempty
dialogue, and success/failure tests with an originally absent bank. The
committed no-dialogue metrics need no training to reproduce; keep existing
RNG behavior unless a separate seeded-state requirement is introduced.

### 2. The cached-artifact regression test creates new checkpoints when its prerequisites are missing

Severity: Low

Area: Test isolation and missing-artifact behavior

File(s): [tests/test_mvp011_pipeline.py:51](../../tests/test_mvp011_pipeline.py#L51)

Evidence:

The test checks only whether the MVP-0.10 base file exists. It then calls
`train_mvp011_models([], [], epochs=0, force_retrain=False)` using the
repository's default checkpoint directory. `force_retrain=False` does not
prohibit initialization/saving when destination files are absent.

I executed the actual test function with its model-output directory redirected
to an empty temporary directory, leaving the actual canonical base available:

```text
test outcome: AssertionError
files written before failure:
  baseline_mvp011_bridge.pt
  childes_mvp011_bridge.pt
  simple_mlp_mvp011.pt
generated Childes bytes match MVP-0.11 catalogue: false
```

The test enters all three zero-epoch fresh branches, then fails its
`training_run == "cached_artifact"` assertion. Without output redirection,
these files would be created in `checkpoints/grounding`. No actual gradient
training was performed, and this reproduction touched no valuable artifacts.
Strict hash verification prevents the generated Childes file from being
accepted as the canonical MVP-0.11 bridge.

Why it matters:

This is intended to be a cached-load regression, but on a machine with only
the published base it fails after installing incomplete experimental files
in the working repository. MVP-0.11 is explicitly still unpublished, so that
prerequisite combination is ordinary rather than an exotic failure case.

Recommended fix:

Check for all three actual saved artifacts before the cached-load test, and
skip with an explicit prerequisite message if any are absent. Prefer isolated
copies in `tmp_path` and assert that the fresh-training branch is never
entered. Do not let a read-only cached-path check create repository artifacts.

## Closure of the original six findings

| Original finding | Status | Independent check |
| :--- | :--- | :--- |
| Unpublished checkpoint promoted to default | Closed | CLI again selects MVP-0.10. Empty-root resolution requested immutable commit `d93f05159c57d62368168e39810e050cde55eff7` and installed bytes from the real verified MVP-0.10 artifact through a controlled downloader. No catalogue digest was patched in this reproduction. |
| Full pipeline cannot reuse baseline artifact | Closed | Actual `train_mvp011_models([], [], epochs=0, force_retrain=False)` loads childes/baseline/MLP, recovers the recorded base hash and labels the load `cached_artifact`. The baseline research loader applies no migrations or seeded module filling. |
| Leftover caretaker evaluation state | Partially closed | Fresh and post-acceptance no-dialogue evaluations reproduce the new cold JSON. Existing caller bank is restored intact. Dialogue dependence and `None` cleanup remain finding 1. |
| Stale pass/fail summary on rerun | Closed | Executed the actual rerun function with failing controlled evaluations: acceptance and caretaker flags changed to false, criteria updated and refresh provenance recorded. |
| Training comparison overclaims continuation effect | Closed | Report names the different ancestors and unmatched prior supervision, treats 9/10 versus 4/10 versus 2/10 as descriptive, and requires a same-ancestor ablation for a causal claim. |
| Invalid placement returned on exhaustion | Closed | The exact 6×6/seed-42 case raises an informative placement error. Added tests enforce both spacing minima over 50 default-size seeds. |

The legacy trace title remains unchanged; new-profile markdown is correctly
labeled with its dynamics. Historical review documents and the original Sol
review are preserved. No newly unrestricted deserialization was introduced:
the added metadata read also uses `weights_only=True` on CPU.

## Executed validation and limits

```text
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -v
278 passed, 4 xfailed in 32.06s
```

No pytest warnings. The four xfails remain the strict historical MVP-0.7a
failures, not current acceptance exceptions.

The isolated Godot wrapper exited 0: framing/reconnect/frame-bound/drag-cleanup
checks and all nine playtests passed. It tests the distributed default
MVP-0.10 brain, which is the appropriate default-runtime regression here.
Maximum observed snapshot displacement was 0.0806 m; this is a movement
smoke check, not a new scheduler benchmark. Its software-display V-Sync
warning was environmental.

Actual cached artifacts, default resolution using real verified bytes,
cramped-world failure, caretaker context/bank cases, failed-rerun summary
updates and the missing-artifact test path were exercised independently.
The empty-root resolution check controlled network transport; it did not
perform a new live HF download. The unchanged release's publication was
already verified in the previous runtime work.

No full training run, full offline-holdout recomputation, or repeat of the
three complete closed-loop benchmarks was performed here. Those recorded
trajectories were independently reproduced on the preceding head; this
commit changes neither their checkpoint bytes nor the default-size stepping
rules. The cold caretaker results were remeasured in this pass.

## Remaining merge gate and handoff

1. Finish the checkpoint-only caretaker contract: isolate and restore dialogue
   as well as the bank, preserve an originally absent bank, and execute the
   corresponding success/failure regressions.
2. Make the cached-load regression harmless when MVP-0.11 artifacts are absent.
3. Preserve the corrected descriptive wording, released MVP-0.10 default and
   current checkpoint bytes. These two fixes require no HF publication or
   retraining. Run the focused regressions and normal CPU/Godot checks on
   the resulting head before approving integration.

Execution logs/scripts are under `/tmp/mochi-mvp011-rereview-*` and are
ephemeral. The decisive outputs and reproduction procedures are recorded
above. This new review is left uncommitted; no source, test, checkpoint,
previous review or result artifact was edited. No PR was created, and nothing
was pushed, published or merged in this pass.
