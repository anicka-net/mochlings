# Larger CPU evaluation budget for the fixed retention objective

Source and protocol frozen in `08ec5de` before preparation or fitting.
Plan: `research/tasks/retention-budget-plan-20261016.json`.
Source: `mochi/experiments/terrarium_retention_budget.py`.
Raw root: `runs/retention-budget-20261016`.

The immediately preceding precision check reaches its configured evaluation
boundary at 601 closure calls (nominal `max_eval=600`), preserving every old
baseline-correct row and reaching added fit 434/512. Its final gradient maximum
0.00505406 is above the unchanged 1e-7 criterion. This provides a concrete reason
to test more local CPU work, following Anna's earlier request to consider the
budget when repeated issues persist.

Only `max_eval` changes from 600 to 1800 and the wall limit from 360 to 1080
seconds. Maximum iterations stays 300; the previous run used 78. Expected fitting
time is about 11 minutes on the same two CPU threads at the preceding measured
rate, with an 18-minute wall limit. The installed line-search implementation may
emit one extra closure at its nominal boundary; actual counts are reported.

The full-vocabulary decision penalty, coefficient 1000, margin 0.02, base
objective, 0.001 correction penalty, old/novel data and weights, 75,122 protected
tokens, verified outside maxima, same saved +1-bias **initial** head, numerical
floors 1e-14 and gradient tolerance 1e-7 stay fixed. This is a new fit from the
same starting state, not a resumed optimizer or an adaptive cap increase.
Every 100 closures the wrapper logs the trial objective and lowest objective
tested so far. Those include rejected line-search points; they are not accepted
iterates, fit counts or whole-episode results. Logging does not select a head.

The causal budget comparison is against the immediately preceding retained fit.
The older coefficient-zero reference is reused explicitly and is neither
budget- nor precision-matched. Data, initialization and tensor SHA checks remain
binding. The audit compares the first 500 closure records between equal-start
runs as a further deterministic-prefix control.

Qualification gates are unchanged: old >=7914/7915 and 8551/8560, added
>=487/512, zero newly lost baseline-correct old rows, 131 frozen / 54 protected
payload tensors, raw language 28 / motor 24, cache-gradient parity and original
120 turns / 24 episodes. Only qualification of the retained arm opens fresh
scoring of the original unshifted baseline and new head on the exact never-scored
88000 fixture. Failed reference arms are not scored. All prior failed trials
stay failed; 86000/87000 stay unscored, reserved 22000 is hash-only, and separate
untouched confirmation remains necessary before promotion.

No architecture, default runtime, MCP installation, export, visual, GPU,
dependency, paid API or service change is made. PR #8 stays draft and unmerged.

## Results — larger budget gives no additional fit gain

The fit ends at the unchanged iteration cap: 300 iterations, 1,600 closure
evaluations, 591.27 seconds. Old exact fit stays 7914/7915 and 8553/8560 with
zero newly lost baseline-correct rows. Added fit stays **434/512**, exactly the
shorter run's count, below the 487 gate. All fresh 88000 scoring is skipped,
including baseline. No original-dialogue re-gate is run for the failed fit.

Final total objective is 0.01484632035068 versus the shorter run's
0.01484632582371, a decrease of only 5.47e-9. Final gradient maximum is
0.00504854 versus 0.00505406. The larger run uses 300 iterations (the unchanged
cap), rather than exhausting its raised 1,800-evaluation setting. These measured
results do not support simply continuing to raise raw iteration/evaluation caps.

Independent verification passed: the first **500 complete closure records are
bit-exact** with the shorter run, original data and start match, objective and
gradient recomputation agree, all actual old token predictions / fit counts /
lost-row indices match, and 131 frozen tensors / 54 protected payload tensors /
raw language 28 / motor 24 remain exact. The read-only numerical diagnostics
below briefly overlap fitting, so timings are not isolated hardware benchmarks.

Two additional frozen diagnostics narrow the next question:

- [Rival audit](../retention-rival-audit-20261016/REPORT.md): no active maximum-rival
  ties; fixed small-step differences agree with autograd. The suggested local
  non-smooth-tie explanation is falsified at the saved shorter-run head.
- [Conditioning preflight](../retention-conditioning-20261016/REPORT.md): the
  supported feature Gram condition is 29,217.8, below the predeclared 1e6 trigger.
  Although an invertible coordinate transform preserves scores to 7.42e-14,
  the gate fails and **no whitening fit is launched**.

Old-answer protection is established for the audited training rows, but the new
wording learning requirement is unmet. The next diagnostic should examine the
curvature and scaling introduced by the retention penalty before another model
or budget change. That mechanism is a hypothesis, not a result established here.

Final workstream validation: 460 CPU tests passed, four existing expected failures
(83.21 seconds). See [workstream summary](../decision-retention-20261016/SUMMARY.md)
and its validation receipt. Completed 2026-10-17, Europe/Prague.
