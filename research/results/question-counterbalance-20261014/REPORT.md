# Within-world question counterbalancing — 2026-10-14

Removing the lexical-position association gives mixed, small changes and does not meet the dialogue gates.

| Model | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 183 | 14 | 187 | 47 | 120 | 24 |
| Archived higher-rate control | 214 | 32 | 206 | 47 | 120 | 24 |
| Counterbalanced | 212 | 31 | 208 | 47 | 120 | 24 |

Prospective ec4e0e9; fresh67000–67047/22 phrasings now consumed. Same parent, word-only65,536 parameters, rank144 hard canonical protection,2,048 steps,65,536 presentations, lr3e-4 and exact old sampling schedules. All7,915 rehearsal and2,737 original contrast rows remain unchanged. Of5,361 retained broader rows,4,719 current questions move within world/kind; question/world frequencies, targets, observations, memories and prior questions/replies remain fixed. Sixty-two warm-Hi or unsuitable-full-prior rows stay fixed. Every source prefix is reconstructed exactly before intervention; changed frozen hidden/word features are rebuilt. All labels and sensory cache values remain bit-identical. All34 state/hunger/sleepiness phrases now span all six positions and both source styles. Need already did so before treatment. Source-style at index0 is producer metadata; actual prior is empty.

Raw and active-input audits cover16,013 rows,12,600 unique and3,413 same-target duplicates, with no conflicting targets. Both original and changed first12 examples pass live/cache loss and gradient checks. [Preparation](preparation.json) retains the assignment profiles and checks.

Teacher-forced complete response+EOS fit is7,881/7,915 rehearsal and7,625/8,098 contrasts (94.16%). This is not held-out generation accuracy. All138 nonword states,28 raw language losses,24 motor cases and54 payload tensors remain exact. Protected conditioning changes by at most1.399e-7. Fifteen serialized replies reproduce exactly; nonempty live/cache loss and one trainable gradient match. Full CPU suite:417 passed, four existing expected failures.

The matched control is stronger on fresh turns by two and complete episodes by one; counterbalancing is stronger on cold turns by two. No broad improvement or capacity limit is established. Fresh sleepy50%, why65.625% and clarify75%; cold sleepy50%, why46.875% and clarify75%. Original retention passes, warm47/48 fails. [Summary](summary.json) includes all per-kind rates. Comparing these counts with a prior phase's different questions would confound the intervention with fixture difficulty.

A separate [input constraint audit](constraint-geometry.json) uses only consumed questions and no fitting or speech generation. Every fresh current-question vector has27.9–70.7% of its norm outside the protected span. Canonical Hi has zero residual and its conditioning changes only at floating-point scale. Thus the constraint does not entirely block new-word adaptation; this does not show whether it blocks useful directions or causes errors. The next bounded test replaces exact internal-vector protection with a fixed canonical-conditioning penalty, retaining all empirical acceptance gates, training data and runtime architecture.

Parent/default/MCP/rollback unchanged. Reserved22000–22063 stays closed and hash-identical. No GPU, paid API, delegation, private-data export or publication occurred. No promotion is authorized by this exploratory result.
