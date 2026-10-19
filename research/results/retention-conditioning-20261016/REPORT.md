# Conditioning preflight — whitening fit not launched

Source/rule frozen in `597ee83` before measurement. Only training features and
the unchanged warmstart are inspected; no model is fitted or generated.

The weighted uncentered Gram matrix covers 77,831 old-plus-added token vectors,
with the existing intercept represented explicitly: 193 dimensions. All 193
eigenvalues exceed the fixed support cutoff of 1e-12 times the largest value.
Minimum eigenvalue is 0.0006638664, maximum 19.3966889 and supported condition
**29,217.8**.

The predeclared trigger required supported condition >1e6, plus full numerical
parity. An invertible transform with fixed relative ridge 1e-8 preserves all
warmstart token corrections within 7.42e-14 and folded coefficients within
2.38e-14, retaining exactly 9,457 scalars. Parity passes, but the conditioning
trigger fails. **No whitening fit runs**, and no cutoff or ridge is retuned.

This does not prove whitening could never help, or that the complete retention
objective is well-conditioned. Feature Gram geometry and the curvature from a
strong margin penalty are different quantities. The latter remains a separate
hypothesis for future diagnosis. The ongoing fixed-budget run was not modified.

`result.json` contains the complete measurements and transform hash. The local
ignored `transform.pt` is a numerical coordinate map, not a trained controller.
Recipe: `run.py`; frozen plan:
`research/tasks/retention-conditioning-20261016.json`.
