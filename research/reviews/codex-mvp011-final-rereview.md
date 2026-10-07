# Independent final re-review of GLM's MVP-0.11 repairs

Reviewer: Codex

Date: 2026-10-07

Previous reviewed head: `ab186f9d48f41fd3d4c885137b19f516fe7d6eb9`

Reviewed head: `4850139b3737e2b1dbac6463a447117185805a28`

Branch: `fix/mvp-0.11-environment-dynamics`

Scope: the complete new repair commit, both findings from the
[preceding re-review](codex-mvp011-rereview.md), independent real-checkpoint
and missing-artifact reproductions, and CPU/Godot regression validation.
Local and remote branch heads matched after fetching. GitHub reported no
open PRs for the repository during this pass. PR #4 was already merged;
this review concerns the subsequent MVP-0.11 branch.

## Executive verdict

**MERGE** — Critical 0 / High 0 / Medium 0 / Low 0 / Nit 0.

Both remaining findings are closed. Evaluation now clears and restores
dialogue as well as memory, including an originally absent bank. With the
actual verified checkpoint, the formerly confounded dialogue condition
reproduces every committed metric under the completed cold-state contract.
The cached-artifact regression now skips before loading when prerequisites
are missing and operates on temporary copies when they are available.

Independent execution produced **279 passed, 4 historical strict xfails**
and a passing isolated Godot validator. No new actionable defect was found
in the repair. This is approval of the reviewed code and documented scope;
no merge, PR creation, checkpoint publication, training or source repair was
performed in this pass.

## Findings and closure evidence

No remaining findings. The two previous findings are closed as follows.

### 1. Caretaker state isolation and restoration — closed

Previous severity: Medium

Files: [mochi/experiments/mvp011_pipeline.py:343](../../mochi/experiments/mvp011_pipeline.py#L343),
[tests/test_mvp011_pipeline.py:143](../../tests/test_mvp011_pipeline.py#L143),
[caretaker_language_metrics.json](../results/mvp-0.11/caretaker_language_metrics.json).

The wrapper snapshots the caller's context tokens and exact bank reference,
installs an empty bank and clears dialogue, then restores both in `finally`.
Restoration is unconditional, so `None` remains `None`. The committed JSON
and milestone report state this complete contract.

Independent execution loaded the actual saved childes bridge through the
strict production loader. Each condition ran both real 40-trial evaluators
with their specified seed 777. The post-acceptance conditions followed the
actual seed-42 MVP-0.11 canonical acceptance trace, which passed its gate.
Dialogue was appended through the real tokenizer and contained ten tokens.

| Caller state before evaluation | Pointing delta | Pointing responsiveness | Touch WAIT rate | Differences from committed JSON |
| :--- | ---: | ---: | ---: | :--- |
| Fresh; no bank or dialogue | 0.9502 | 100% | 100% | None |
| Acceptance-trace bank; no dialogue | 0.9502 | 100% | 100% | None |
| Acceptance-trace bank; `Caretaker: red\nMochi:` dialogue | 0.9502 | 100% | 100% | None |
| No bank; same dialogue | 0.9502 | 100% | 100% | None |

Every metric and metadata field matched the current committed JSON in all
four conditions. Red/green language deltas remained +0.8430, with 100%
directional success. The caller's exact bank object and bank contents,
context object, token-list identity and token values were preserved in these
success cases. Selector RNG state was unchanged.

I also injected exceptions separately into the caretaker and language
evaluators, each with an absent bank and an attached bank. The injected
evaluator appended tokens before raising. All four failure cases propagated
the error and restored the caller's bank and original dialogue. These checks
exercise both evaluator failure locations rather than relying solely on the
new stub regression. The suite's real-checkpoint dialogue regression passed.

The previous retained-dialogue result (0.4819 pointing delta and 5% touch WAIT)
is historical evidence of the defect before isolation; it is not a result of
the completed checkpoint-only evaluation. Touch WAIT remains a measured
policy output, not evidence of subjective soothing or a speech capability.

### 2. Cached-artifact regression isolation — closed

Previous severity: Low

File: [tests/test_mvp011_pipeline.py:49](../../tests/test_mvp011_pipeline.py#L49).

The test checks the base checkpoint and all three saved destination artifacts
before invoking the pipeline. It copies the saved artifacts into `tmp_path`
and passes that directory explicitly to the loader. The available-artifact
test passed against the actual checkpoints in the full suite.

I independently invoked the actual test function with temporary prerequisite
directories for five cases: all three saved artifacts absent, each saved
artifact absent separately, and the base absent while all saved artifacts
were present. Existing prerequisites pointed to the real files. The pipeline
loader was guarded to fail if invoked. Every case raised the intended pytest
skip, named the missing prerequisite, invoked the loader zero times, and
created no output files.

A separate actual cached-model call loaded childes, baseline and SimpleMLP
without training, reported `training_run=cached_artifact`, and recovered base
SHA-256 `768e476750af3b449ab6739a9801883f29f66532535b6f8ccc9c1c7fc59cb922`.
Hashes of all three repository checkpoint files were unchanged across the
independent reproduction script. No zero-epoch artifacts were generated.

## Executed validation

```text
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -v
279 passed, 4 xfailed in 73.18s (0:01:13)
```

No pytest warnings or skipped tests. The four xfails remain the strict
historical MVP-0.7a acceptance failures; no current acceptance failure was
suppressed. All twelve MVP-0.11 pipeline tests passed, including real cached
artifact loading, dialogue isolation and failed-rerun summary synchronization.

```text
HF_HUB_OFFLINE=1 bash scripts/run_playtest_validation.sh
exit code: 0
PASS: split UTF-8, reconnect framing, frame bound, local drag cleanup
all nine in-engine playtests: PASS
maximum observed snapshot displacement: 0.0806 m
```

The server log confirmed the distributed default MVP-0.10 checkpoint. This
is a default-runtime regression check; the displacement is a movement smoke
measurement, not a new wall-clock cadence benchmark or a demonstration of
MVP-0.11 ToyWorld dynamics in Godot. The validator emitted an environmental
software-display V-Sync warning. The server log also contained the existing
`runpy` module-preimport warning; neither caused validation failure, and this
commit does not change the launcher or server.

The independent reproduction script checked all recorded caretaker/language
fields, success and exception restoration, missing-prerequisite skips,
cached models and unchanged checkpoint hashes. `git diff --check` passed.

Execution evidence is in `/tmp/mochi-mvp011-final-rereview-pytest.log`,
`/tmp/mochi-mvp011-final-rereview-repros.log`,
`/tmp/mochi-mvp011-final-rereview-godot.log`, and the isolated validator's
`/tmp/mochi-final-playtest-e7mu8g9z/` directory. The reproduction script is
`/tmp/mochi_mvp011_final_rereview_repros.py`. These temporary artifacts are
ephemeral; the decisive conditions and results are recorded above.

## Remaining limits and handoff

All six original findings and both preceding re-review findings are now
closed, using this pass and the earlier executed closure evidence. The
original and preceding reviews are preserved. Corrected descriptive model
comparison wording and the released default remain intact.

No complete training run, full offline holdout recomputation or repetition
of the three complete closed-loop benchmarks was performed in this pass.
Their non-latency results were independently reproduced earlier; this repair
changes evaluation state handling and tests, not checkpoint bytes or world
dynamics. The canonical acceptance trace and caretaker/language measurements
were rerun here. Single-training-run evidence still cannot isolate the effect
of continuation from different ancestors and unmatched prior supervision.

MVP-0.11 changes ToyWorld dynamics, not TerrariumHabitat. Its bridge remains
unpublished with `hf_commit=pending-publication`; the distributed default
correctly remains the published MVP-0.10. Publication and promotion require
their separately authorized release step and an immutable real Hub commit.
This code approval does not assert that a clean checkout can download the
unpublished MVP-0.11 artifact.

The language result remains narrow supervised routing under the documented
randomized generator and controls, without a reserved compositional holdout.
Speech remains ancestral generation conditioned on a sensory/text prefix;
there is no new speech training or evidence of grounded speech. Existing
memory gating and heavy-cognition scheduler limitations remain as documented
in the runtime integrity work and are unchanged by this repair.

No further code repair is required by this review before integrating the
reviewed branch. This report is left uncommitted for the next repository
handoff. No source, tests, checkpoints, historical reviews or tracked results
were modified; nothing was pushed, published or merged.
