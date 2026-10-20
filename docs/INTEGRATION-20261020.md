# PR 11/12/13 integration — 20 October 2026

Anna requested merging PR 11, PR 12 and PR 13. PR 2 was already merged and was
not part of this integration. The private repository identity was verified as
`anicka-net/mochlings` before pushes/merges. Source branches and the separate
AGY worktree/draft are preserved.

## Included work and review

- PR 11 (`cc0d2fb`): six completed wording/history research studies and their
  source/protocol/audit evidence; 86-report history. No checkpoint promotion.
- PR 12 (`6e21ac5`): CPU and real Godot GitHub Actions jobs, pinned checkpoint
  checks and Godot asset digest, explicit archival-checkpoint skips. Retain its
  numerical FP32 GEMM assertion and `persist-credentials: false` checkouts.
- PR 13 (`81a70be` before integration fixes): deterministic day/night illumination,
  functional night/nest/WAIT rest state, fatigue bonus and sleep consolidation;
  protocol 1.3 and save 1.4 with older format support. Clock/illumination are not
  added to learned-controller input representations.

PR 13 carried older copies of `.github/workflows/tests.yml`, `docs/ci.md` and
`tests/test_readout_retention.py`. Resolve those three overlaps with PR 12's newer
versions. This preserves credential isolation and runs the numerical test in CI,
without reinstating the old GitHub-only skip.

The review found incomplete day-cycle save restoration. A sleeping habitat
reloaded with `is_sleeping=False` even though its positive sleep streak survived.
Legacy saves loaded into an existing world could retain that world's clock and
sleep flags. Current-format saves also accepted a missing day-cycle block.

Four focused regressions fail before the fix (4 failed, 17 deselected, 3.49 s).
Fix `71045d9`: derive active sleep from the restored streak, reset clock/sleep
state when loading an older save, and require the day-cycle block for format
1.4. The configured day length is retained for older saves. Day/night plus
persistence tests pass: **26 passed in 5.51 s**. These changes preserve active
sleep immediately on load and prevent old-world rest state leaking into a save.

## Validation scope and research provenance

Combined validation is executed on the local integration of all three PR heads
plus the restore fix. Existing research modules, protocols, reports and raw
receipts remain unchanged from the approved PR 11 head. Frozen research hashes
refer to their historical revisions; new runtime and CI/test changes do not
rewrite those manifests or create new research results.

Default neural checkpoint remains MVP-0.11; optional dialogue-20261011 remains
experimental. MVP-0.13 names the terrarium feature milestone, not a newly trained
or accepted language model. No training, GPU/paid model call, model upload,
service interruption, export or public publication was performed.

Local execution logs are in ignored `artifacts/integration-20261020/`.

Combined CPU suite on `71045d9`, including the real Godot screenshot harness:

```text
526 passed, 4 xfailed in 102.90s (0:01:42)
```

Command: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q`. The four expected failures
already existed; no test was deselected. Separate sequential
`scripts/run_playtest_validation.py` exits zero: split UTF-8/reconnect framing,
pointer interaction, all 13 presentation-integrity invariants and follow camera
pass. The software renderer reports an unsupported V-Sync setting at shutdown.

PR 12 merged as `791821a`; PR 11 merged as `139e3d2`. Adding those actual remote
merge commits to the local integration changes no file relative to tested
`71045d9`. PR 13 receives the resolved integration and restore fix, then its
latest-head CI is checked before merge. Source/CI validation is separate from
new model behavior or a new scientific acceptance claim.
