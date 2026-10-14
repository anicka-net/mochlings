# Matched gold-history explanation coverage — 2026-10-14

Filling omitted valid histories improves fresh explanations modestly over matched eligible-history expansion, but no endpoint meets the dialogue gates.

| Model | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed readout initialization | 202 | 20 | 206 | 47 | 120 | 24 |
| Eligible-history extension | 203 | 21 | 208 | 47 | 120 | 24 |
| Omitted-history extension | 207 | 23 | 207 | 47 | 120 | 24 |

Prospective0ec09a8; fresh71000–71047/22 phrasings now consumed. Both start the same saved readout-stage parent and train141,632 existing speech scalars with fresh AdamW2,048 steps/65,536 response presentations, identical rates/clip/decay, canonical-conditioning MSE1.0 and speech-residual MSE1.0. Each has6,144 cumulative experimental training-stage steps after the original E3 parent (three fresh optimizer stages, not moment continuation). No runtime, backbone or model-parameter addition.

Each retains all7,915 rehearsal+8,098 base contrast rows and cached values exactly, appending462 why examples:42 genuine native gold-history prefixes times11 existing why phrasings. Treatment uses prefixes omitted by the inherited old-parent prior-correctness gate; control cycles through previously eligible prefixes matched jointly on current question, previous type and target. The appended joint counts are exact, both use the same covering contrast-index schedule and original rehearsal schedule. Other physical/history covariates differ between matched prefixes. Genuine training worlds50000–50063 only; no consumed development examples enter optimization.

Raw and active-input audits cover16,475 rows per arm without contradictions. Omitted13,062 unique/3,413 same-target duplicates; eligible12,940/3,535. Added data passes live/cache loss and eight-gradient checks; augmented checks cover both old first12 and added tail12 before and after optimization. All123 frozen parameters,28 raw language losses,24 matched motor cases and54 payload tensors stay exact. Fifteen serialized replies per arm reproduce exactly; nonempty unregularized live/cache gradients match; actual optimizer stage2,048 and all state CPU. Full CPU421 passed, four existing expected failures,59.76s.

Teacher-forced complete response+EOS fit: eligible7,911/7,915 rehearsal+8,436/8,560 contrasts; omitted7,911+8,410. On the added462 examples, the initial parent scores383 control/349 omitted, and final models454/424. Thus omitted contexts are harder for this parent on the full added set, even though isolated first-batch losses would suggest otherwise. This fit is not free-generation acceptance. [Checkpoint verification](checkpoint-verification.json) retains details.

Fresh why21/32→24/32 versus the matched control, four additional total fresh turns and two complete episodes; cold208→207. Relative to the fixed parent, omitted adds five fresh turns/three episodes and one cold turn. Warm47/48 fails throughout; fresh207/240 and23/48 episodes remain below216 and39. No broad coverage-only or capacity conclusion follows. One clarification prompt, “Can you describe an object I have not identified for you?”, also has an indefinite/ability reading; its Yes/No outputs are not clean evidence of reference failure. Preserve all scores as authored, do not remove/relabel it to claim acceptance, and use explicit referential wording in future prospective fixtures. Other failing kinds and episode counts independently preclude acceptance.

The independent posthoc verifier initially read the common base cache receipt rather than each distinct child receipt. Training had correctly checked child receipts before optimization. The failed script/log remain local; [receipt diagnosis](verifier-receipt-diagnosis.json) records hashes. The corrected verifier checks each entire child manifest and own receipt; no model, cache, score, protocol or threshold changed. It then passed.

The [recent-history diagnostic](../recent-history-20261014/REPORT.md) is also negative; no runtime context change follows. It overlapped some generation/reference timing after optimization and treatment fixed-input benchmarking. Recorded timings are not isolated laptop acceptance measurements.

Parent/default/MCP/rollback unchanged. Reserved22000–22063 remains closed/hash-identical. No promotion, GPU, direct paid API, private-data export or publication.
