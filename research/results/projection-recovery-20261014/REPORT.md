# Matched readout recovery after conditioning projection

Completed frozenab7b1c7, before reading the preceding76000projected fresh score.
One2048freshAdamW stage from fixedprojected9a8a99, same existing141632 speech
parameters/eight tensors and7915+8560rows/caches/schedules/rates. Canonical-word
MSE1 and residualMSE1 target the projected initializer. New77000..77047/22queries;
no new training data, architecture, hyperparameter sweep or intermediate selection.

| Endpoint | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Projected initializer | 197 | 20 | 184 | 48 | 120 | 24 |
| Archived native continuation | 213 | 25 | 216 | 48 | 120 | 24 |
| Recovery stage | 202 | 19 | 193 | 48 | 120 | 24 |

Recovery restores some training fit (rehearsal7905→7909/7915,contrast7903→8357/8560)
and five fresh turns relative to its own poor initializer, but loses one complete
episode and remains11turns/sixepisodes below matched native. Native's216/240cold
aggregate passes, but several cold kinds fail. All endpoints fail full acceptance.
This does not justify further recovery steps or retuning this projection.

Independent saved-checkpoint audit verifies ordinary loading,15fresh serialized
replies,123frozen parameters,28raw losses,24motor cases,54payload tensors,actual
2048CPU optimizersteps and unchanged rows/caches/schedules. Nonempty tail-history
live/cache losses and eight gradients match. All2048losses preserved;134.565s
optimization overlaps an earlier independent projection audit and is not an
isolated performance measurement. Runtime/default/MCP/rollback unchanged;
reserved22000..22063 remains closed/hash-only. No GPU/paidAPI/publication/export.

The useful privileged current-conditioning oracle remains a diagnostic (217vs201,
28rescues/12harms), not a deployable path. Fixed canonical vector matching fails
in learned fresh behavior even after this recovery stage. A separately frozen
training-only adaptive semantic objective starts again from unmodified readout4k,
rather than extending this failed projection. It must retain the same full gates.
