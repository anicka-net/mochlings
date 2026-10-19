# Active retention curvature — completed local diagnostic

Frozen at c0ca8fe before measurement. Same saved 434-fit head and training
tensors as the rival audit. No fitting, generation or candidate export.

Two active protected tokens (53963, 69134) have margin violations 2.32e-6 and
2.31e-7. The weighted penalty Hessian has rank two, with nonzero eigenvalues
699,774 and 718,615. Along its stiffest unit direction, base-loss curvature is
0.02321: the ratio is about 31 million. Analytic gradients and Hessian-vector
products agree with autograd under the frozen tolerances.

The projected negative base gradient has slope -0.008096 and negligible active
penalty curvature. A fixed 1e-6 step decreases the full objective. Larger 1e-4
and 1e-2 positive steps activate other constraints and increase the objective;
the active rank-two subspace is only a local description. All both-sign probes
are preserved in `result.json`.

This establishes large local stiffness from the summed penalty and available
local descent. It does not establish that stiffness alone caused the prior fit
plateau, that tangent projection solves the global problem, or that the head
can satisfy both training gates. The feature-whitening trigger remains failed.

Next control: divide the summed penalty by the fixed 75,122 protected-token
count, retaining coefficient 1000 on the resulting mean. This changes the
objective tradeoff; it is not merely an equivalent optimizer reparameterization.
Actual whole-reply retention and added-fit acceptance gates stay unchanged.
