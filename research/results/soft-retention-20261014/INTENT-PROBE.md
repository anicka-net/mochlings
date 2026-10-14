# Frozen question-type readout diagnostic — 2026-10-14

A fixed offline linear readout classifies all22 consumed67000 questions from mean token embeddings. A larger or contextual encoder is not justified by missing question-type information on this fixture alone.

Prospective7d9e63b. Training uses306 unique question strings from legitimate rehearsal and counterbalanced contrast data, each with one consistent type label;11 types, one vote per string. Test strings are disjoint and were already consumed by the prior dialogue experiment. Current questions only, no body/world/answer/history input. Compare512-dimensional mean token embeddings with512-dimensional frozen final contextual hidden means, per-row L2 normalization, training-only centering and label-prior intercept, dual ridge alpha1.0 fixed before fitting. No hyperparameter or endpoint selection. Same ten label-permutation seeds for both representations. No runtime classifier is introduced.

| Representation | Train /306 | Consumed test /22 | Shuffled-label correct /22 |
| --- | ---: | ---: | --- |
| Mean token embedding | 304 | 22 | 1,2,2,2,1,3,3,4,1,3 |
| Mean contextual hidden | 300 | 21 | 1,0,1,0,2,1,1,7,0,3 |

The synthetic one-hot control reproduces all11 classes. All model-state values remain exact. The model is CPU-only with two threads. [Results](intent-probe.json) preserve individual predictions and protocol hash; the [script](intent_probe.py) preserves the readout and controls.

This measures information accessible to this specific readout. It does not show that the speech decoder uses that information, locate a feature causally, establish fresh dialogue acceptance, or prove the information is absent where the readout fails. Vocabulary, length and phrasing remain correlated with type. The tiny consumed test cannot establish broad encoder superiority; no matched suffix/layer contrast or causal patching was run. Probe extraction overlapped speech evaluation, so those evaluation timings are not isolated CPU latency measurements. Optimization itself had already completed.

A training-only semantic alignment objective is a possible next test if soft retention fails: guide new training paraphrases toward familiar same-type conditioning while retaining genuine answer supervision. This is a hypothesis, not implemented or authorized as a runtime mapper. Frozen 22/22 separability plus prior conditional familiar-word rescues supports testing decoder use before increasing encoder capacity.
