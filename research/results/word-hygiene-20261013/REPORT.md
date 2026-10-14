# Corrected training wording — completed 2026-10-14

Removing two unsuitable authored question/target pairs corrects training integrity but does not improve measured dialogue acceptance. The preserved broader candidate performs slightly better on the matched fixture. Original dialogue retention remains complete.

| Model | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 168 | 7 | 168 | 46 | 120 | 24 |
| Broader /2,048 | 203 | 18 | 199 | 47 | 120 | 24 |
| Corrected /2,048 | 202 | 17 | 194 | 47 | 120 | 24 |

Prospective70af1c2 before new65000–65047 fixture, preparation and optimization. The128 current occurrences and49 further retained-history occurrences of two open degree questions supervised withYes/No are removed into a separate phase. Historical data, candidate and scores remain intact. All2,737 original contrasts and7,915 rehearsal rows survive;8,098 contrast rows remain. Questions, targets, grounded observations, memories and all four cached tensor fields of retained rows are exact subsets. Selection uses whole-response+EOS token indices. Raw16,013 rows/12,471 unique inputs/3,542 same-target duplicates, no contradictory targets; active-input consistency follows by subset of the verified source corpus. Live/cache loss and the one trainable gradient tensor match. Same parent, anchored word-only matrix, rates,2,048 steps/65,536 responses and rank144 protected training-question span; optimization117.93s. No inference operation or architecture changes.

All fresh, episode, cold and warm gates still fail; original120/120+24/24 passes. Effects are small and this single schedule provides no broad conclusion that data cleaning hurts performance. The fix is justified by unsuitable supervision, independently of this outcome. Generated histories can diverge, and65000 is now consumed. No reserved scoring, promotion or evaluation-target training occurs.

All138 nonword state tensors,28 raw language losses,24 matched-input motor cases and54 payload tensors remain exact. [Checkpoint verification](checkpoint-verification.json) reproduces15 saved replies exactly and checks live/cache gradients at nonempty prefixes. Teacher-forced complete response+EOS fit:7,858/7,915 rehearsal and7,109/8,098 contrasts (87.79%). Offline CPU414 tests pass, four existing expected failures; [validation](validation.json).

The subsequent frozen19-case [current-question diagnosis](../word-path-anchor-20261014/REPORT.md) finds contributions from both text and numerical features, with interactions. It supplies conditional evidence only. The next frozen9dce22b optimization phase compares actual AdamW continuation to4,096 cumulative steps against2,048 steps at three times the learning rate, each matched to this archived2,048-step candidate on fresh66000. Same corrected data, model, protected canonical inputs and gates. The incomplete training fit motivates a bounded optimization test; a capacity ceiling or benefit from larger models is not established.

Rollback/default/MCP unchanged. No GPU, paid API, delegation, private-data export, public publication or reserved calls. [Summary](summary.json) and [preparation](preparation.json) retain counts and hashes.
