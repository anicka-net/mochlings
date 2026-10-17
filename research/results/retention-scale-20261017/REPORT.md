# Mean retention penalty control

Protocol/source frozen at 833c04d before preparation or fitting. Plan:
`research/tasks/retention-scale-plan-20261017.json`. Raw root:
`runs/retention-scale-20261017`. One offline two-thread CPU fit.

The preceding local curvature diagnostic measured penalty curvature 718615
versus base curvature .02321 along the same direction. This control changes
only the penalty scaling: coefficient 1000 times the sum of squared violations
becomes coefficient 1000 times their mean over all 75,122 protected tokens.
The implementation uses the identical summed-loss function with effective
coefficient 1000/75122 = .01331168. The denominator counts every protected
token, including currently inactive constraints; it never changes during fitting.

This changes the objective tradeoff rather than preserving its optimum. It
tests whether gentler retention pressure permits useful learning while still
meeting the actual old-reply gate. It does not establish an equivalent
preconditioner, global feasibility, or a general model-capacity conclusion.

Same saved +1 initialization, training examples/features/exposure weights,
49-by-192 plus bias head (9457 scalars), true full-vocabulary margin .02,
correction MSE .001, 300 iterations / 600 evaluations / 360 seconds, numerical
floors 1e-14. The matched comparator is the preceding precision study under
these same nominal caps; actual work can differ. The reused coefficient-zero
reference has older floors and is diagnostic only.

No restarts or adaptive weights are allowed. All prior failed studies remain
failed. Qualification requires old counts >=7914/7915 and 8551/8560, zero newly
lost old correct replies, added >=487/512, frozen 131 / payload 54 / language 28 /
motor 24 / first-and-tail cache-gradient checks, then original 120 turns and
24 episodes. A failed fit keeps all fresh 88000 scoring closed, including
baseline. Any qualifying head still requires fresh exploratory evaluation and
separate untouched confirmation before promotion. Reserved 22000 stays hash-only.

No runtime, default, architecture, visuals, dependency, GPU, paid service or
deployment changes. PR #8 remains draft and unmerged.
