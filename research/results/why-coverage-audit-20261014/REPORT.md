# Gold-history why coverage audit — 2026-10-14

The inherited producer omits42/107 valid gold-history body prefixes because an earlier parent answered the previous question incorrectly. All107 have unchanged past/current body state and a well-defined explanation after the supplied correct gold reply.

The old correctness gate was appropriate for matched gold-versus-own-history experiments, where a mistaken own-history answer makes its explanation ambiguous. The broader gold-only producer retained the same gate while inserting gold prior replies. This narrows valid coverage; it is not evidence of contradictory labels or proof that the omission caused held-out failures.

| Previous type | Included prefixes | Omitted prefixes |
| --- | ---: | ---: |
| State | 26 | 26 |
| Hungry | 25 | 7 |
| Sleepy | 9 | 5 |
| Need | 5 | 4 |
| Total | 65 | 42 |

Omitted targets:14 sleepy reasons,11 curious,10 hungry,4 not sleepy and3 not hungry. Every previous-type/target combination with omissions also has a previously included prefix. This permits a matched experiment: add the42 omitted real native prefixes times11 existing why phrasings (462 rows), versus462 rows at previously included native prefixes matched on current question, prior type and target. Preserve all existing rows and the same optimizer budget/schedules across arms. This isolates the practical effect of expanding hard-history support more tightly than adding unmatched examples, although physical state, lexical priors and other history covariates still differ between matched prefixes.

All inputs are existing legitimate training worlds50000–50063 and their saved parent transcripts. No development examples, new model calls or optimizer updates are used by this audit. [Audit](audit.json) retains each source record, label table and file hashes; [script](audit.py) reproduces the counts and checks past/current body equality. The source is `coverage.broaden`: its parent-correctness argument is passed to `history.targets` before gold prior replies are inserted. Historical experiments remain preserved as executed.
