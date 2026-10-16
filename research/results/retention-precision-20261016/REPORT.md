# Optimizer progress-floor check

Protocol/source frozen in `1917cd1` before preparation or fitting.
Plan: `research/tasks/retention-precision-plan-20261016.json`.
Source: `mochi/experiments/terrarium_retention_precision.py`.
Raw root: `runs/retention-precision-20261016`.

The preceding true-margin study stopped at 16 iterations / 186 evaluations with
gradient maximum 0.08468445 despite a 1e-7 gradient tolerance. Saved accepted
state and installed LBFGS source identify the absolute loss-change floor as the
stopping condition (4.64410e-11 < 1e-10), not an iteration or evaluation cap.
The diagnosis and failed study are preserved unchanged.

This new fit starts from the identical saved +1-bias initialization; it does
not resume a previous fit. Loss, all old/novel data and exposure weights, 75,122
protected tokens, measured outside maxima, coefficient 1000, margin 0.02 and
correction penalty 0.001 are unchanged. CPU two-thread caps remain 300 iterations,
600 evaluations and 360 seconds, with gradient tolerance 1e-7 and history 20.
Only two numerical stopping thresholds change: optimizer absolute progress
floor 1e-10 -> 1e-14, and the internal strong-Wolfe bracket-width floor
1e-9 -> 1e-14. Both settings change jointly; their effects are not isolated from
one another. Patches are scoped to this experiment process and restored after
fitting. No runtime optimizer changes are made.

The causal comparison is with the immediately preceding retained fit, which has
identical objective, data, initial state and caps. The reused coefficient-zero
reference has the old numerical floors and is not a precision-matched control.
Actual iterations, evaluations and CPU time may differ under the equal caps.
No adaptive threshold, restart, new data, interpolation or extra cap is allowed.

All original qualification gates remain: old >=7914/7915 and 8551/8560, added
>=487/512, zero newly lost baseline-correct old rows, frozen/payload/raw language/
motor/cache-gradient invariants, original 120 turns / 24 episodes. Only a
qualified retained arm can open fresh scoring. The same never-scored 88000 fixture
and original unshifted baseline are reused without resampling. Earlier studies
remain failed, 86000/87000 remain unscored and reserved 22000 stays hash-only.
Separate untouched confirmation remains required before promotion.

No model architecture, runtime default, MCP installation, model export, paid
API, GPU, dependency, service or visual change is included. PR #8 stays draft.

## Results — closed at added-fit gate

The tighter progress floors reach old 7914/7915 and 8553/8560, added 434/512,
with zero newly lost baseline-correct old rows. Added fit rises from the preceding
421 to 434, but remains below 487; all fresh 88000 scoring stays closed, including
baseline. No original-dialogue re-gate is run for the failed fit.

The optimizer uses 78 iterations and 601 closure evaluations in 224.59 seconds.
The configured `max_eval` is 600; the installed strong-Wolfe implementation can
emit one extra evaluation at the final budget boundary. The actual count is
reported rather than silently treated as 600. The final base objective is
0.01484632037, total 0.01484632582, unscaled penalty 5.45099e-12, and minimum
protected full-vocabulary margin 0.01999768. Final gradient maximum is 0.00505406,
still above 1e-7. This run reaches the evaluation boundary, rather than the
earlier absolute loss-change floor.

Independent verification passed: optimizer group uses 1e-14, same saved start
and original protection mask, reused already-verified outside maxima by SHA,
first/final objectives and gradients, all actual old predictions / fits /
lost-row indices, 131 frozen tensors / 54 protected payload tensors, raw language
28 and motor 24. The original diagnostic reference uses its older numerical
floors; only the retained-versus-prior-retained comparison isolates this joint
precision intervention under equal nominal caps.

The measured non-converged evaluation-boundary result motivates one separately
frozen [larger local CPU budget](../retention-budget-20261016/REPORT.md). Data,
loss, starting state, numerical floors and qualification gates stay fixed.

Final workstream validation: 460 CPU tests passed, four existing expected failures
(83.21 seconds). See [workstream summary](../decision-retention-20261016/SUMMARY.md)
and its validation receipt. Completed 2026-10-17, Europe/Prague.
