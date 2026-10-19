# Fresh evaluation of constrained word-conditioning projection

Completed frozeneff892a; no endpoint passes acceptance. All candidates are fixed
before the new76000..76047/22query fixture. No further optimization/selection.

| Endpoint | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed readout4k | 211 | 23 | 211 | 48 | 120 | 24 |
| Archived native6k | 211 | 23 | 210 | 48 | 120 | 24 |
| Constrained projection | 204 | 19 | 201 | 48 | 120 | 24 |

Projection improves some fresh kinds relative to native: outcome8→11/16,
need3→5/6,state37→40/43,hunger18→19/23. It harms visual descriptions16→7/16,
sleepiness6→4/8,thanks16→14/16,why29→26/32. Thus a76% training-conditioning
MSE reduction does not imply heldout behavior improvement. The stronger217/240
privileged conditioning oracle used exact type substitution on consumed74000
native prefixes; it is not this learned linear projection or a fresh episode score.

Checkpoint9a8a99e... is an ordinary model with only the current word matrix
changed. Independent verifier replays15serialized fresh answers, verifies every
nonword state and previousword half exact, all28 rawlanguage losses exact and
54 protectedpayload tensors unchanged. Original120/120+24/24 and warm48/48
remain perfect; other original fresh/episodes/per-kind/cold gates fail. All
raw transcripts stay local; summarize.py independently recounts per-kind/episode
counts and records endpoint pair differences. Reserved staysclosed/hash-identical.

No model parameters, framework, runtime classifier/dictionary or service change.
CPU2threads; fixed architecture is unchanged. Plan freezing/hashing/import work
overlaps some generation, and the error-gradient audit overlaps native's last
generation after all fixed-input benchmarks. These generated timings are not
isolated laptop performance certification. No GPU/provider spending/publication.

The separately frozen recovery stageab7b1c7 was designed from the observed
contrast-training fit regression before reading projected fresh scores. It gives
the existing head one matched2048-step adaptation stage on unchanged training
rows, then uses new77000worlds/questions. This future test must retain all gates;
no acceptance or promotion follows from the positive offline oracle alone.
