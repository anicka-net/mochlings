# Saved-head rival and directional audit

Rule/source frozen in `f5b2464`, with warning-free scalar conversion finalized in
`8139075`, before measurement. This is a numerical diagnostic of the saved
434/512 precision-run head; it creates no candidate and performs no optimizer
step, generation, fit scoring or held-out access. The separate budget fit is
unchanged.

Only two protected tokens have active margin penalties. Their leading rival
has no ties at thresholds 0, 1e-12 or 1e-9; the minimum gap to the second rival
is **9.27077 logits**. Thus active rival ties do not explain the gradient at
this saved point.

The autograd gradient norm is 0.0896114 (maximum component 0.00505406). Along its
unit negative direction, smooth derivatives predict rates -0.0896114 / +0.0896114
for the two signs. Fixed finite-difference probes give:

| Parameter step | Positive direction rate | Negative direction rate |
|---|---:|---:|
| 1e-6 | -0.00692666 | +0.445911 |
| 1e-8 | -0.0860484 | +0.0931744 |
| 1e-10 | -0.0895759 | +0.0896472 |
| 1e-12 | -0.0896262 | +0.0895967 |

Small-step rates agree with autograd. A fixed 1e-6 probe reduces the objective
from 0.01484632582371 to 0.01484631889704. That numerical point was not retained
as a model or used for qualification. Larger steps show strong curvature; the
1e-4 positive step increases the objective. The gradient is locally meaningful,
but these measurements neither prove global feasibility nor establish a model
capacity limit. The tie hypothesis is falsified at this point; no claim is made
about every point along the optimizer's trajectory.

All predeclared steps, including increases, appear in `result.json`.
`run.py` and `research/tasks/retention-rival-audit-20261016.json` reproduce the
diagnostic from frozen training artifacts. No acceptance gate was changed.
