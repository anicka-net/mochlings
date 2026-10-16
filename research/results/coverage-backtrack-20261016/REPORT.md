# Positive-step retention backtracking — stopped at retention gate

Completed 2026-10-16. Neither the original study nor this follow-up permits a
fresh comparison. No novel candidate accepted.

Source and protocol were frozen in `d598835` after the full language-coverage
updates failed. This separate study reused the exact same data, objectives and
saved proposed updates, with no further optimizer steps. For each arm it tried
FP32 `torch.lerp(baseline, full_update, alpha)` on the predeclared descending
positive grid [0.5, 0.25, 0.125, 0.0625], selecting the first point preserving
old exact teacher-forced reply counts of at least 7914/7915 and 8551/8560.
Each attempted head was saved before its fit checks. Rehearsal failure allowed
early rejection without contrast evaluation. There was no zero-step fallback.

| Arm | Alpha | Rehearsal / 7915 | Contrast / 8560 | Old retention |
|---|---:|---:|---:|---|
| Control | 0.5 | 7914 | 8551 | Pass; selected |
| Novel | 0.5 | 7913 | Not run | Fail |
| Novel | 0.25 | 7914 | 8550 | Fail |
| Novel | 0.125 | 7914 | 8550 | Fail |
| Novel | 0.0625 | 7914 | 8550 | Fail |

The selected control fitted all 512 added replies, improved the same weighted
objective, preserved all 131 non-head parameter tensors and 54 protected payload
tensors, matched 28 raw-language losses and 24 motor cases, and passed the old
120-turn / 24-episode fixture. First/tail cache-gradient checks passed. No
positive novel step retained both old fit counts, so added-fit and original
dialogue checks were not run for that arm. Actual check counts differ between
arms; this is not a compute-matched training comparison.

Both arms had to pass before ANY fresh scoring. Consequently all 87000 scoring
was skipped, including baseline and control. The original failed study's 86000
fixture was also never scored. Reserved 22000 remains hash-only and unchanged.
These failures concern exact teacher-forced training fit, not measured semantic
free-generation regressions. The finite grid does not establish impossibility
for every positive step or every training method.

Independent retrospective verification is recorded in `verify.py` and
`verification.json`: every saved head equals its declared FP32 interpolation,
every recorded old fit is recounted, the first-passing-step rule and stop gates
match, reused data hashes match, and selected control serialization, invariants,
weighted objectives and original transcript metrics check out. Full CPU
regression: 456 passed, four existing expected failures (93.45 seconds).

Plan: `research/tasks/coverage-backtrack-plan-20261016.json`.
Raw local artifacts: `runs/coverage-backtrack-20261016`.
Portable receipts and checkpoint hashes: `receipts/`.
PR #8 stays draft and unmerged while Gemini works on visuals. Runtime defaults,
MCP installation, model exports and the selected best candidate are unchanged.
