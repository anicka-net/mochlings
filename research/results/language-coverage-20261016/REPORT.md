# Matched language coverage — stopped at training retention gate

Completed 2026-10-16. No candidate accepted and no fresh evaluation performed.

The study asked whether new body-question wording helps the existing learned
body-gated speech head, compared with an equal exposure to repeated source rows.
The architecture, underlying 131 parameter tensors, physiological buffers, old
data and old exposure schedule stayed fixed. Only the existing 9,457 head scalars
were optimized. This is a training-fit result, not evidence of generalization.

The prospective source was committed in `790314a`, with final guarded phrases
and source hashes in `84e98c9`, before fitting. A preparation command completed
after the first commit; the final corrected bytes were used by preparation and
committed before either fit. The manifest hash independently matches that final
plan. No outcome-dependent protocol edit occurred.

Each arm contained 512 paired rows (470 unique source rows, 42 repetitions),
32 role/kind/body strata with 16 draws each, and 2,656 reply/EOS tokens. Novel
rows rephrased a current body question or the visible previous body question in
a Why prefix; world state, memories, target and other utterances were preserved.
Sixteen authored training phrases were disjoint from the old question banks and
the prepared fresh bank. These are new phrase/body combinations, without new
physical body states or filling the previously audited missing boundary cells.
Both arms used 90% old token exposure and 10% row-balanced added exposure, the
same warm start, and CPU LBFGS capped at 100 iterations / 200 evaluations /
300 seconds, with a 0.001 correction penalty.

| Head | Old rehearsal / 7915 | Old contrast / 8560 | Added / 512 |
|---|---:|---:|---:|
| Baseline on control data | 7914 | 8551 | 510 |
| Baseline on novel data | 7914 | 8551 | 416 |
| Full control update | 7914 | 8549 | 512 |
| Full novel update | 7911 | 8530 | 507 |

Both arms exceeded the added-fit requirement of 487/512 but failed the unchanged
old-fit requirements of 7914 and 8551. The novel arm gained 91 complete added
training replies and lost three rehearsal and 21 contrast fits. These counts
require exact teacher-forced gold reply plus EOS; they do not establish how many
actual greedy replies became semantically wrong. Original 120-turn re-gates were
not run for these failed full updates. ALL fresh 86000 scoring, including the
baseline, was skipped. Reserved 22000 remains hash-only and unchanged.

Control used 106 closures in 25.56 seconds; novel used 105 in 28.80 seconds,
both reaching 100 iterations. Timings overlap other audits and are not isolated
performance comparisons. Last-20-closure relative objective improvements were
0.000695 and 0.003996 respectively; these do not show that more budget would
resolve retention.

Independent executed checks in `verify_data.py` and `verify_heads.py` verified
all changed token prefixes, unchanged physical facts, exact control subsets,
all novel frozen forward caches at their original 12-row batch geometry,
full-vocabulary compressed normalizers and weights, optimizer receipts and
objectives, serialized heads, every training-fit count, 131 frozen tensors,
54 protected payload tensors, 28 raw-language losses and 24 motor cases.
Full CPU regression: 456 passed, four existing expected failures.

Frozen plan: `research/tasks/language-coverage-plan-20261016.json`.
Raw local evidence and checkpoints: `runs/language-coverage-20261016`.
Portable receipts and checkpoint hashes are under `receipts/`; independent audit
results are adjacent JSON files. Model weights remain local and ignored.

The separately frozen [backtracking follow-up](../coverage-backtrack-20261016/REPORT.md)
also stopped at retention. Neither study changes runtime defaults or promotes a
model. The next useful discriminator is a training-only conditional generation
audit of lost exact fits, using the existing semantic grader and baseline replay
controls. That would diagnose the metric; it cannot retroactively pass these
gates or authorize their fresh scoring. No such audit has run here.
