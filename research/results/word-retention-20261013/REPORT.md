# Word-only adaptation and canonical question retention — 2026-10-13

A training-only constraint preserves all original dialogue answers while allowing adaptation to new training wording. This resolves the original-retention gate in this phase, but fresh, cold and warm gates still fail. The next controlled phase broadens genuine training wording under the same constraint and budget.

| Model | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 181 | 11 | 178 | 47 | 120 | 24 |
| Word-only plain | 198 | 19 | 190 | 47 | 119 | 23 |
| Word-only anchored | 196 | 18 | 189 | 47 | 120 | 24 |

Prospective protocol/source d673c36 preceded fresh63000–63047 worlds/22 phrasings and optimization. Both preserve the parent word matrix and freeze all other138 model-state tensors, including numerical/body readouts. Same7,915 rehearsal+2,737 contrasts,2,048 steps and65,536 response presentations; only65,536 scalar word weights train. Optimizer times:121.94s plain and118.72s anchored. No development examples entered training.

The anchored optimizer projects updates off the span of the72 canonical legitimate training questions represented separately as current and previous question features. Rank144 leaves880 input directions and56,320 effective free parameters. Basis construction uses no evaluation questions, target labels or runtime intent dictionary. Protected conditioning drift is1.3003e-7, below the frozen1e-4 ceiling. This is a numerical retention constraint, not localization of a semantic feature. See [protection-receipt.json](protection-receipt.json) and [summary.json](summary.json).

The anchor loses two fresh turns and one cold turn versus plain on this fixture, and restores one original turn. This is a single schedule/seed and generated histories can differ; no identical-prefix causal effect or broad semantic guarantee is claimed. The parent already fails one warm Hi on the new histories, so the warm failure is not solely introduced by adaptation. Original set preservation is measured; fresh generalization remains insufficient. No candidate is promoted, and reserved22000–22063 stays closed and hash-identical.

Full offline CPU suite for this phase:412 passed, four existing expected failures,52.38s. Frozen parameters,28 raw language losses,24 matched-input motor cases and54 payload tensors remain exact. Serialized replay matches all15 checked turns per variant. Nonempty-context live/cache checks match the one trainable gradient tensor. Teacher-forced complete response+EOS fit: plain7,899/7,915 rehearsal and2,700/2,737 contrasts; anchored7,866/7,915 and2,608/2,737. These are training-fit measurements, not free-generation acceptance; see [checkpoint-verification.json](checkpoint-verification.json). Runtime, default checkpoint and installed MCP remain unchanged; no GPU, paid API, new delegation or public publication occurred.
