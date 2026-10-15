# Training-only semantic prototypes and fixed control

Completed prospectivebf1d201 and matchedf0a7e2d, frozen before primary fresh scores.
Both start from unmodified readout4k, ordinary141632 runtime speech parameters in
eight tensors; no runtime prototype/classifier/routing added. Add supervised
current-question/type cosine-CE (temperature0.1, coefficient0.1) on306 existing
training strings/11 types,32 extra balanced queries per step. External704-scalar
prototypes are trained at0.003 in primary and held at exactly0 in control. Both
use the same initial prototypes, data, schedules,2048 updates and frozen78000 fixture.

| Endpoint | Fresh /240 | Complete /48 | Cold /240 |
| --- | ---: | ---: | ---: |
| Initial4k |203|21|210|
| Native continuation |204|21|207|
| Learned prototypes |204|21|205|
| Fixed prototypes |205|21|202|

All retain120/120 original turns,24/24 original episodes and48/48 warm greetings.
Every endpoint fails full acceptance. Primary fits the auxiliary target better
(final all-query loss0.052541 vs0.234067 fixed), without broad behavioral benefit.
The controls are shared draws on the same fixture, not independent replications.

Independent verification checks ordinary loading and prototype absence from runtime,
123 exact frozen parameters,54 protected payload tensors,15 exact serialized replies
per endpoint, actual2048 CPU optimizer steps/nine states, unchanged grounded data/
caches/schedules, nonempty eight-gradient cache parity, exact auxiliary features
and both auxiliary gradients. Fixed final prototypes are bit-exact with initialization.
Training receipts record28 raw language losses and24 motor cases per endpoint.
Final fit: learned7911/7915 and8414/8560; fixed7911/7915 and8420/8560. This is training
fit, not heldout acceptance. Prototype gradients/moments exist even with lr0.

Full CPU suite436 passed and4 existing xfails. Timings overlap other work and
are not isolated performance evidence; runtime graph is unchanged. Reserved
remains closed/hash-only; no promotion or further steps on these endpoints.
