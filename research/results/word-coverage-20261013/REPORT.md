# Broader wording under the word-only retention constraint — 2026-10-13

Broader training wording improves fresh dialogue on the matched fixture while preserving all original answers. Cold accuracy is unchanged. Acceptance still fails, and two unsuitable authored training questions require a separate data correction before further optimization.

| Model | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 175 | 7 | 179 | 45 | 120 | 24 |
| Narrow anchored /2,048 | 193 | 12 | 212 | 46 | 120 | 24 |
| Broader anchored /2,048 | 210 | 23 | 212 | 47 | 120 | 24 |

Prospective source/protocol d07f50c preceded fixtures and training. The128 new training phrasings and22 development phrasings were checked disjoint from all prior phrase plans. New development64000–64047 is now consumed. Training uses only legitimate worlds50000–50063:5,538 new gold-prefix contrasts plus2,737 old contrasts and7,915 rehearsal rows. One new contrast copy retains native prior wording, one rephrases prior questions from the training pool;64 extra canonical Hi rows follow rephrased five-turn gold histories. Grounded observations, experienced outcomes and prior gold replies are preserved. Frozen hidden features are rebuilt from actual new token prefixes, not relabelled old caches.

Same anchored word-only matrix, parent initialization, rates, rank144 protected training-question span and2,048-step budget:65,536 response presentations. Every row is covered. Raw and active-input audits:16,190 rows,12,648 unique inputs,3,542 same-target duplicates, no conflicting targets. Optimization122.94s on two CPU threads. No architecture, inference operation, runtime question dictionary or body/readout update is added. All138 nonword states remain exact; protected conditioning drift1.6152e-7 is below1e-4.

Broader versus narrow has21 fresh rescues and4 harms, and5 cold rescues/5 harms. Complete fresh episodes rise by11. These are paired worlds/questions, with potentially divergent generated histories; they are not identical-prefix causal effects. Sleepiness, actions and outcomes remain below per-kind gates, as do total fresh/cold, complete episodes and warm Hi. No reserved call, reselection or promotion occurs. Cross-phase fixtures differ, so prior63000 scores are not a matched comparator.

The post-hoc [wording audit](wording-audit.json) finds two Codex-authored degree questions, “How hungry are you feeling today?” and “How tired are you feeling today?”, paired with mechanical Yes./No. labels. Those pairs are unsuitable. Together they affect177 rows when retained history is included. The historical source, data, candidate and scores are preserved. Prospective70af1c2 removes exactly those occurrences into a separate phase, retaining all original contrasts, cached features and labels for every surviving row; it keeps the same model/budget and compares against this candidate on fresh65000. The effect of correction is not assumed, and the finding does not explain all remaining errors.

[Checkpoint verification](checkpoint-verification.json):15 serialized replies reproduce exactly; nonempty-prefix live/cache loss and the one trainable gradient tensor match. Complete teacher-forced response+EOS fit is7,853/7,915 rehearsal and7,154/8,275 contrasts (86.45%). This leaves substantial training error; it does not establish a capacity ceiling or an optimal budget. Frozen parameters,28 raw language losses,24 matched-input motor cases and54 payload tensors remain exact. Offline CPU413 tests pass, four existing expected failures. An earlier sandbox socket-denied attempt is retained separately in [validation.json](validation.json); its interruption is infrastructure evidence.

Parent rollback, default runtime and installed MCP remain unchanged. No GPU, paid API, delegation, private-data export, public publication or reserved evaluation occurred. [Summary](summary.json) and [preparation](preparation.json) retain counts and provenance.
