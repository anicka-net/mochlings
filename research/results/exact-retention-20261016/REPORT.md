# True full-vocabulary decision-margin retention

Source, protocol and unit check frozen in `6c407d1` before measurement or fitting.
Plan: `research/tasks/exact-retention-plan-20261016.json`.
Source: `mochi/experiments/terrarium_exact_retention.py`.
Raw root: `runs/exact-retention-20261016`.

The two preceding studies used a sufficient but conservative outside-token
guard: never decrease an old correct gold token's correction. That can forbid
safe changes where every outside competitor remains below gold. This separate
study replaces that guard with the actual full-vocabulary decision margin.
It preserves the previous negative results and changes none of their gates.

For all 75,175 old tokens, preparation forwards the original baseline on frozen
cached hidden/perceptual/word features in batches of 128, removes the 49
corrected bank IDs and records the largest remaining logit. The recomputed
outside log-sum-exp is bit-exact with the old compressed cache on every token.
Outside maximum vector SHA:
`7a2809464050bad3325f3eb7253090d8448a583f075865b67b2e85ce8eb70d15`.
Outside logits stay frozen because only the same existing bank head is updated.

The loss sums squared violations of a 0.02 gold margin over the maximum of the
48 other corrected bank logits and the frozen outside maximum, on all 75,122
tokens in the original baseline-correct old replies. No gold-correction anchor
remains. The penalty coefficient is still 1,000, with unchanged base objective,
0.001 correction penalty, 90% old / 10% novel exposure and data. The exact saved
+1-bias initialization is reused. CPU LBFGS retains the 300-iteration /
600-evaluation / 360-second cap; there is no adaptive coefficient, restart,
extra step or interpolation.

Only the retained arm is newly fitted. The saved coefficient-zero reference
from the initialization study is reused: identical warmstart, base objective,
data, optimizer and cap. This is explicitly **not a newly compute-matched fit**.
Its saved unweighted penalty trace has the earlier anchor definition and cannot
be compared with the new penalty values. Its weighted base/total objective and
actual fit counts remain valid controls.

Qualification still requires old counts >=7914/7915 and 8551/8560, added fit
>=487/512, zero newly lost baseline-correct old rows, 131 frozen tensors / 54
protected payload tensors, raw language 28 / motor 24, gradient-cache parity and
original 120 turns / 24 episodes. Finite penalties do not guarantee these gates.
Only a qualified retained arm can open any fresh scoring; failed arms stay
closed. The original unshifted baseline is the fresh comparison reference.

The never-scored 88000 fixture is reused exactly by SHA, without resampling
questions or worlds. Earlier failed studies remain failed; 86000/87000 stay
unscored and reserved 22000 is hash-only. Core exploratory acceptance is unchanged,
and separate untouched formal confirmation remains necessary before promotion.
This is an optimization-method test, not a claim about architecture limits.
Runtime/defaults, MCP installation, exports and Gemini visuals stay unchanged;
PR #8 remains draft and unmerged. No paid APIs, GPU, new dependencies or service
interruptions are involved.

## Results — closed at added-fit gate

The new retained fit reaches old 7914/7915 and 8553/8560, added 421/512,
with zero newly lost baseline-correct old rows. That is five more added fits
and two old rescues relative to baseline, but 421 remains below 487. All fresh
88000 scoring stays closed, including baseline; no original-dialogue re-gate
is run for this failed fit. The reused unconstrained reference remains at old
7911/8530 and added 507, losing 27 old baseline-correct rows.

The fit uses 16 iterations / 186 closures in 62.52 seconds. Final base objective
is 0.01766183596; the unscaled true-margin penalty is 1.68225e-9. Minimum
protected full-vocabulary margin is 0.0199590. Both individual-decision and
original old-count retention gates pass; added fit fails.

Independent audit passed: every outside maximum and normalizer replayed exactly,
protection mask and start state, first/final objectives, all actual old token
predictions and fit/lost-row counts, 131 frozen tensors, 54 protected payload
tensors, raw language 28 and motor 24. Final objective gradient maximum is
0.08468445 against a configured gradient tolerance of 1e-7. This is not evidence
of gradient convergence or of an architecture limit.

## Measured stopping condition

`diagnose_optimizer.py` checks the saved optimizer state against the installed
PyTorch 2.14.1+cu130 LBFGS source (source SHA in `optimizer-stop.json`). Execution
is entirely on CPU. The accepted loss changes by 4.64410e-11, below the absolute
change tolerance 1e-10. Maximum parameter step is 7.84375e-9, above its floor;
the gradient criterion is not met, 16 < 300 iterations and 186 < 600 evaluations.
The previous gradient dot search direction is negative beyond its threshold.
These saved values and the source's check ordering identify **loss-change
termination**, rather than gradient convergence or budget exhaustion.

The separately frozen
[precision check](../retention-precision-20261016/REPORT.md) starts from the same
initial head with the same objective and caps, tightening the optimizer and
line-search progress floors. It does not resume this run or alter its failed
gate result. This is an optimizer-method diagnosis, not a capacity claim.

Final workstream validation: 460 CPU tests passed, four existing expected failures
(83.21 seconds). See [workstream summary](../decision-retention-20261016/SUMMARY.md)
and its validation receipt. Completed 2026-10-17, Europe/Prague.
