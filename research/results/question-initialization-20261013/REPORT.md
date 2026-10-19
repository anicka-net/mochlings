# Word-conditioner initialization ablation — 2026-10-13

Preserving the parent's learned word matrix improves fresh and original scores over zero initialization at the same budget, but acceptance still fails. Cold performance is lower than the zeroed control. The result supports retaining the useful prior; it does not establish that initialization alone solves the remaining gaps.

| Model | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 196 | 21 | 193 | 47 | 120 | 24 |
| Zeroed /2,048 | 199 | 18 | 201 | 46 | 111 | 19 |
| Preserved /2,048 | 208 | 24 | 194 | 47 | 115 | 21 |

Protocol/source `77718ef` preceded fresh fixtures and optimization. Same parent, all7,915 rehearsal plus2,737 contrast rows, four readout sections, rates, seed20261013 and exact2,048-step schedules;65,536 response presentations. The sole initialization difference is `speech_utterance_conditioner.weight`: preserved norm11.45655 versus zero. Every other initial state tensor is equal. Live/cache losses and all eight gradients match with preserved initialization. Fresh62000–62047 worlds and22 phrasings were frozen and checked disjoint before model calls; these are now consumed.

The parent and archived neutral control are evaluated on the same fresh fixture as the preserved candidate. No interim selection, architecture change, evaluation-target training or reserved evaluation occurs. The canonical thresholds and matcher remain unchanged. Compared with zero initialization, preservation adds nine fresh turns and four original turns, but loses seven cold turns; neither candidate passes acceptance. This is one seed and schedule. Generated history can diverge, so turn changes are not identical-prefix interventions.

Frozen parameters,28 raw-language losses,24 matched-input motor cases and54 payload tensors remain exact. Saved-checkpoint replay and nonempty-context cache loss/gradient checks pass; see [checkpoint-verification.json](checkpoint-verification.json). Full offline CPU suite:411 passed, four existing expected failures,67.82s. [summary.json](summary.json), [initialization-check.json](initialization-check.json) and [validation.json](validation.json) retain counts and checks.

Anna authorized iteration until the dialogue gates are met. The next frozen iteration trains only the word matrix, keeping numerical/body readouts fixed, and compares plain updates with a training-only constraint preserving word-conditioning outputs for canonical legitimate training questions. This tests readout interference and knowledge preservation without an inference module or larger backbone. It is a further hypothesis, not a claim that the five remaining original failures have been localized to one module.

Parent rollback and installed runtime/MCP remain unchanged. No GPU, paid API, new delegation, public publication or model promotion occurred. Reserved22000–22063 stays hash-identical and closed.
