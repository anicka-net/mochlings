# Counterfactual cold-history curriculum

Completed frozen e0cd426 from unmodified readout4k. Old data contains no cold
see/tried/happened rows in either rehearsal or contrast. Append7150 training-only
human-dialogue resets to genuine physical snapshots: current question retained,
previous question cleared, observations/memories unchanged. Why alone changes
target to “Why what?”, matching the established cold evaluator. No new worlds,
query strings, heldout examples or runtime components are introduced.

All old7915 rehearsal and8560 contrast rows/cache values remain exact. New
contrast pool15710 has a new balanced covering schedule; same2048 AdamW updates,
16+16 responses per update, rates, canonical MSE1 and effective residual MSE1.
Raw and active-input audits cover23625 total rows,17368 unique inputs and6257
same-target duplicates, with no contradictory targets. First/tail/per-kind
live/cache losses and eight gradients match before optimization.

| Endpoint | Fresh /240 | Complete /48 | Cold /240 | Warm /48 |
| --- | ---: | ---: | ---: | ---: |
| Initial4k |203|22|209|47|
| Native continuation |203|22|212|47|
| Cold curriculum |202|22|218|47|

All retain120/120 original turns and24/24 original episodes. All fail full
acceptance. The curriculum gains six cold turns versus native but loses one
fresh turn, with no episode gain. Cold sleepy and tried still fail per-kind
thresholds; fresh see, state and Why also fail. This is no significant overall
heldout progress and does not justify promotion or blind extra training steps.

The pool size, history distribution, Why target distribution and schedule change
together; this is not an amount/target-distribution-matched single-variable test.
Counterfactual resets on genuine physical snapshots are not new world traces.
Contextual caches are legacy/inactive; only the embedding arm was used.

Independent saved-checkpoint verification checks ordinary loading,15 exact fresh
serialized replies,123 frozen parameters,54 protected payload tensors, actual
2048 CPU optimizer steps/eight states, old contrast rows/cache-prefix exactness,
unchanged rehearsal and nonempty tail-history eight-gradient cache parity.
Training fit is7909/7915 rehearsal and15327/15710 contrast, not free generation.
Training receipts preserve all2048 losses,28 raw language checks and24 motor cases.

The prerequisite cache audit stopped twice on hidden batching drift; original
failures remain preserved. Exact creation-batch provenance replay passed before
this training started. See ../cache-integrity-20261015/REPORT.md. Full CPU suite
438 passed+4 existing xfails; later focused cold/adapter checks4 passed. Training
and some evaluation timings overlap independent checks and are not isolated
performance measurements. Runtime/MCP/default/rollback unchanged; reserved
22000..22063 remains closed/hash-only. No paid API/GPU/publication/export.
