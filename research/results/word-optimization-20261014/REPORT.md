# Word learning rate and true optimizer continuation — 2026-10-14

Both interventions improve training fit and some held-out scores, but neither meets the unchanged dialogue gates. All original dialogue answers remain correct. A separate training-position audit identifies a data-design confound to test before further model or budget escalation.

| Model | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 172 | 5 | 172 | 47 | 120 | 24 |
| Corrected /2,048, lr1e-4 | 206 | 21 | 199 | 47 | 120 | 24 |
| Continued /4,096, lr1e-4 | 212 | 24 | 206 | 47 | 120 | 24 |
| Corrected /2,048, lr3e-4 | 210 | 21 | 211 | 47 | 120 | 24 |

Initial prospective9dce22b; amended3c5bcf6 before any66000 development dialogue evaluation. Same parent,7,915 rehearsal+8,098 corrected contrast rows, cached features, single word matrix and rank144 canonical-training retention constraint. All other138 model-state tensors stay exact. The higher-rate arm restarts from the same parent with the exact corrected2,048-step sampling schedules; only the word learning rate changes. The budget arm loads the actual saved2,048-step checkpoint and AdamW state, verifies CPU shapes/rate/step and advances a predeclared covering2,048-step extension to4,096. Each segment covers every row. Final endpoints only, fixed parent/control comparators, fresh66000–66047/22 phrasings now consumed, no reserved evaluation or promotion.

Valid extension124.39s plus original117.93s =242.32s cumulative optimization. Higher-rate arm130.58s. Actual AdamW endpoints4096 and2048 respectively; cumulative response presentations131,072 and65,536. Architecture, inference path and model memory footprint remain unchanged. Fixed-forward benchmark samples differ between the extension-schedule arm and original-schedule arms; their recorded medians cannot be treated as matched-input latency comparisons. This phase provides no four-core laptop acceptance claim.

Complete teacher-forced response+EOS fit: original corrected7,858/7,915 rehearsal and7,109/8,098 contrasts; continued7,875 and7,470 (92.24% contrasts); higher rate7,880 and7,657 (94.55%). Improved fit does not establish convergence or a capacity ceiling. Fresh generated histories can diverge; cold comparisons use the same isolated inputs. [Summary](summary.json) retains paired rescues/harms and per-kind rates. Neither variant reaches216/240 fresh or cold,39/48 complete episodes, all per-kind thresholds or48/48 warm greetings. Original120/120+24/24 passes throughout.

V1 stopped after116.44s optimization at a frozen-digest assertion, before saving a candidate or running held-out dialogue. The continuation loader had not configured training flags before the initial digest: the real bare model had131 trainable parameter tensors, configured model1. All139 state values are equal before/after configuring flags, while the digest changes because it selects parameters by requires_grad. V2 configures eval/freeze flags before snapshots; the new regression test covers that order. Source, plan, log and V1 final AdamW state remain preserved. [Loader diagnosis](v1-loader-diagnosis.json) and [failure log](v1-execution.log) retain the interruption. V1 and V2 final AdamW state/group fields and file SHA are bit-identical at4096; [verification](v1-v2-optimizer-verification.json). V1 endpoint model weights were not saved, so no direct endpoint-weight identity is claimed. Failed-attempt compute is additional to the valid runs.

[Checkpoint verification](checkpoint-verification.json):15 serialized replies per valid arm reproduce exactly; nonempty-prefix live/cache loss and one trainable gradient match. Frozen parameters,28 raw language losses,24 matched-input motor cases and54 payload tensors remain exact. CPU416 tests pass, four existing expected failures; [validation](validation.json).

The [position audit](../question-position-audit-20261014/REPORT.md) finds all34 new state/hunger/sleepiness phrasings confined to single prefix positions and source-history variants. Its performance effect remains untested. Prospectiveec4e0e9 tests within-world/kind current-question rotations at the same2,048 steps and lr3e-4, against the preserved higher-rate control on fresh67000. Question/world frequencies, row targets, observations, memories, priors, original contrasts and sampling schedules stay fixed; changed language features are rebuilt from faithful prefixes. No new model capacity or runtime rule is added.

Parent/default/MCP/rollback unchanged. No GPU, paid API, delegation, private-data export or public publication occurred. Reserved22000–22063 remains closed and hash-identical.
