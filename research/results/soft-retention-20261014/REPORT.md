# Soft canonical-conditioning retention — 2026-10-14

Soft retention improves the matched fresh and cold counts modestly, retains all original dialogue answers, and still fails the dialogue gates.

| Model | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 162 | 6 | 164 | 45 | 120 | 24 |
| Archived hard constraint | 208 | 24 | 197 | 48 | 120 | 24 |
| Soft penalty | 214 | 26 | 202 | 48 | 120 | 24 |

Prospective ffa20ff, amended1f7d6b0 before data generation: the overlap guard rejected four reused phrasings before any brain load or evaluation. The partial preparation directory and rejection log remain preserved. Fresh68000–68047/22 phrasings are now consumed. Same parent, exact7,915 rehearsal+8,098 counterbalanced contrasts, frozen caches,2,048 row-index schedules, lr3e-4, AdamW/clipping/decay and65,536 response presentations. The single intervention replaces hard vector projection by coefficient1.0 times mean squared canonical-conditioning drift. Only65,536 word-conditioning parameters train. Both current and previous canonical questions contribute to the penalty; no development questions enter it. Inference and serialization remain ordinary embedding-mode code.

Optimization124.115s. Final canonical-conditioning MSE0.00468210; largest absolute canonical change0.780963, versus the former1e-4 hard ceiling. The experiment deliberately permits internal-vector drift; it does not relax any required behavioral retention gate. Complete teacher-forced response+EOS fit7,896/7,915 rehearsal and7,759/8,098 contrasts (95.81%). This is not generated dialogue acceptance.

Fresh214/240 falls short of216, complete26/48 falls short of39, and cold202/240 falls short of216. Fresh see62.5%, why78.125%; cold see31.25%, state52.5%. Warm48/48 and original120/120+24/24 pass. The hard comparator also scores48 warm greetings on these questions, so this phase does not establish that softening caused warm-greeting recovery. Fresh gains6 turns/two episodes, cold gains5 turns; this is a small fixture-specific result, not broad convergence evidence.

All138 nonword model states,28 raw language losses,24 matched motor cases and54 payload tensors remain exact. Fifteen saved replies reproduce exactly. Nonempty live/cache loss and one trainable gradient match; endpoint verification uses unregularized reply loss as an independent check. Full CPU418 passed, four existing expected failures,53.62s. The penalty's exact-zero and analytic-gradient check passes. Probe extraction and later CPU tests overlap parts of evaluation, so recorded timings are not isolated laptop latency measurements.

The separate [offline diagnostic](INTENT-PROBE.md) finds22/22 consumed questions linearly classifiable from existing mean token embeddings, versus21/22 contextual means, with shuffled-label controls. This supports testing how the speech decoder learns paraphrases before adding encoder capacity; it is not a causal or runtime-classifier result. Prospective3688c84 adds only a training-time alignment loss toward parent canonical within-type conditioning means, against this soft endpoint and the parent on fresh69000.

[Summary](summary.json) retains parent comparisons, complete counts and all per-kind rates. Parent/default/MCP/rollback unchanged. Reserved22000–22063 remains hash-only and closed. No GPU, paid API, delegation, private-data export, publication or promotion.
