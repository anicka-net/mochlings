# Cache audit and batching diagnosis

Completed, with two stopped audits preserved. The first regrouped hidden replay
failed atol1e-6/rtol1e-5 on44/420864 rehearsal elements, max1.847744e-6.
The next naive adjacent12-row replay recovered rehearsal exactly but stopped on
contrast batch2748, max1.907349e-6. Neither failed protocol is relabeled passed.

All7915 rehearsal and8560 contrast rows have bit-exact current/previous word
features, sensory fields and aligned target labels. Rehearsal replay covers63
original batches/756rows and is bit-exact in all four cache fields.

Source inspection showed contrast creation geometry:8275 word-coverage rows,
filtered to8098, then changed rows rebuilt as a separate sequence, followed by
462 appended Why rows. The final prospective protocol a720c13 reconstructs that
lineage and replays49 creation batches covering all165 previously selected rows
(one per query plus seeded random extras). Selected rows comprise51 original,
113 replaced and1 appended. Every selected hidden value and other field is
bit-exact; all model states remain exact. No optimizer or heldout inputs used.

The observed discrepancy is explained by changed batch/padding geometry in the
stopped audits. This clears the cache check for the prepared cold curriculum;
it does not claim every hidden row was replayed. No numeric tolerance was loosened.
Protocols9431442,bb0093f,a720c13; runnable modules in mochi/experiments. Raw cache
and recomputed tensors remain under the corresponding runs directories.
