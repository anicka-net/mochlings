# Fixed uniform-bias initialization control

Follow-up protocol and source frozen in `ef8863d`, before preparing or fitting
any shifted head. Plan: `research/tasks/retention-slack-plan-20261016.json`.
Source: `mochi/experiments/terrarium_retention_slack.py`; the underlying algorithm
remains the unchanged `terrarium_decision_retention.py` from `684b17c`.
Local raw root: `runs/retention-slack-20261016`.

The preceding penalty study preserved old fits but stopped after 18 iterations
without improving added fit. This separate initialization control asks whether
starting on the boundary of the outside-token protection constraint contributed
to that stall. It tests a fixed +1 FP32 bias shift across all 49 corrected bank
tokens for both loss arms. In ideal arithmetic this preserves their relative
ordering and improves their margins over unchanged outside tokens. The initial
head's exact old fits remain 7914/7915 and 8551/8560, with no newly lost old rows;
added fit remains 416/512. It is an initialization, not a qualified candidate.

The original baseline's protection masks and FP64 gold correction anchors are
reused byte-for-byte, rather than shifted. All 131 non-head parameter tensors,
novel training rows and caches, objective definitions, coefficient 0 versus
1000, margin 0.02, CPU/thread settings and 300-iteration / 600-evaluation /
360-second budgets stay the same. No adaptive bias, coefficient, extra steps,
restart or interpolation is allowed. Both final heads and optimizer traces are
saved before gates.

Final qualification requires the original old counts, added fit >=487/512,
zero newly lost baseline-correct old rows, protected payload/frozen parameters,
raw language/motor checks, cache-gradient checks and original 120/24 dialogue.
The warmstart preflight only checks old decision preservation; its expected
failure of the final added-fit threshold cannot open fresh evaluation.

The exact never-scored 88000 fixture is reused by hash from the preceding study;
there is no phrase or world resampling. Only a qualified retained arm can open
fresh scoring of the original **unshifted** baseline plus trained retained head.
The unconstrained arm is included only if it independently meets the same final
gates. Failed earlier studies remain failed; 86000/87000 remain unscored and
reserved 22000 is hash-only. Formal untouched confirmation is still necessary
before promotion, even if exploratory whole-episode criteria pass.

This tests initialization and optimization conditioning, not architecture size
or a theorem about constraint feasibility. Runtime defaults, MCP installation,
model exports and Gemini visuals are unchanged; PR #8 stays draft and unmerged.
No paid APIs, GPU, new dependencies or service interruptions are involved.

## Results — closed at added-fit gate

| Fit | Old rehearsal / 7915 | Old contrast / 8560 | Added / 512 | Newly lost baseline-correct old rows |
|---|---:|---:|---:|---:|
| Shifted initialization | 7914 | 8551 | 416 | 0 |
| Unconstrained | 7911 | 8530 | 507 | 27 |
| Decision penalty | 7914 | 8553 | 418 | 0 |

The penalty arm preserves all old correct decisions, rescues two old contrast
fits and gains two added fits. It remains below 487/512 and does not qualify.
The unconstrained arm loses three rehearsal and 24 contrast baseline-correct
rows, partly offset by contrast rescues. All fresh 88000 scoring remains closed,
including baseline. No original-dialogue re-gate is run for the failed fits.

Unconstrained fitting used 324 closures in 115.35 seconds; penalty fitting used
127 closures in 48.66 seconds. Initial base objective is 0.02073190 (the bias
shift changes correction regularization); final penalty-arm base objective is
0.01877066 and its unscaled penalty is 7.46427e-14. Actual work differs despite
identical caps. Timings are local observations, not isolated benchmarks.

Independent verification passed: exact bias-only warmstart, original unchanged
constraint anchors and data hashes, first/final objectives, optimizer receipts,
serialized heads, all fit counts and lost-row indices, 131 frozen parameters,
54 protected payload tensors, raw language 28 and motor 24. This initial shift
does not solve the added-data learning requirement.

The original outside guard is sufficient but conservative: it forbids any
decrease in gold correction even when the gold token still dominates all
outside competitors. A separately frozen
[true-margin follow-up](../exact-retention-20261016/REPORT.md) measures the actual
fixed outside maxima and replaces this guard with the full-vocabulary decision
margin. It retains the same strict acceptance gates and does not reclassify
either failed study as passing.

Final workstream validation: 460 CPU tests passed, four existing expected failures
(83.21 seconds). See [workstream summary](../decision-retention-20261016/SUMMARY.md)
and its validation receipt. Completed 2026-10-17, Europe/Prague.
