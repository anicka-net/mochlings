# 91 — Full body/context cache preparation

**Status:** completed at the preparation gate. Protocol frozen at `bc5357e` on
21 October 2026, before neural execution. This extends the
[physical fixture and pilot study](../body-context-fixtures-20261020/REPORT.md).
Anna approved the full-cache continuation; no optimizer, free generation,
held-out evaluation or model promotion is part of this step.

The question is preparation fidelity and resource cost for all 12,544 curriculum
rows and their 12,544 matched repetition controls. Candidate failure layers are
input drift, response-index bookkeeping, cached/live feature differences,
incomplete normalization and inaccurate resource extrapolation. These are
teacher-forced caches, not generated behavior or new physical trajectories.

Use the unchanged parent
`runs/why-coverage-20261017/novel/candidate.pt`, SHA-256
`eeff7dd70f71ab32a9f506310481769b80eefbba76f5752811cc3882f79fb459`, custom loader
`terrarium_body_gated_logits.load_gated`, ancestor
`qyxu1994/instanton-childes-heavy`. CPU/two threads, offline artifacts, evaluation
mode, only the existing 9,457-scalar head temporarily requiring gradients for
backward verification. Frozen runtime/helper code remains from PR14; fetched
main advanced independently to `c62874c` with PR15's learning-plane backend and
was not merged into this study. Concurrent learning-plane branch `4a243dd`
was preserved. The results do not validate integration with that backend.

Original fixture order and contiguous batches of 12 remain fixed; the final
batch has four rows. Before expansion, replay the first 12 old pilot rows per
arm with live/cache loss and gradients; a zero-hidden corruption must fail.
Live/cache parity covers all original batches containing the frozen 112 pilot
indices, plus first/middle/final batches: 109 batches, 1,300 rows per arm.
Compression checks every response/EOS position against the full vocabulary and
checks full/compressed zero-delta loss/head gradients in blocks of 128 positions.
Separate clean-load replay checks the first/middle/final original-layout batches:
28 rows per arm. This is subset parity/replay, not all-row live verification or
an entire second full-cache construction.

Budgets are aggregate construction 2,678 seconds (44.63 min), verification
600 seconds and total wall 3,300 seconds (55 min), peak process RSS 4 GiB.
Cooperative checks stop at block boundaries; no automatic retries, resampling,
budget increases or partial checkpoint selection. All sources, fixtures, old
pilot caches, parent and protected-bank hashes must match before and after.

Both arms have exactly the following target counts. Repetition controls sample
2,235 original source/index records with replacement; they are not 12,544
independent source observations. All full-set memory banks are empty.

| Target | Rows per arm |
| --- | ---: |
| Why what? | 8,448 |
| Because I am hungry. | 1,280 |
| Because I am sleepy. | 1,280 |
| Because I am curious. | 512 |
| I am not hungry. | 512 |
| I am not sleepy. | 512 |

The finite authored convention yields clarification for unsupported,
unrecognized and missing antecedents. That makes clarification 67.35% of rows;
it is a supervised distribution, not measured natural dialogue prevalence. A
later fit must check correct-reason retention and calibration to avoid replacing
current errors with over-clarification. Maximum retained history is 69 tokens
for curriculum and 107 for repetition. There is no retrieval validation here.

The single frozen execution passed; no neural retries or budget amendments.
The preflight positive checks passed on both old pilot caches, and both
zero-hidden corruptions were rejected before expansion. The separately executed
serialized-artifact verifier also passed, rejecting one deliberately corrupted
label per arm without modifying the original cache files.

| Measurement | Repetition control | Curriculum |
| --- | ---: | ---: |
| Cached rows | 12,544 | 12,544 |
| Response/EOS positions | 58,368 | 58,368 |
| Construction time | 512.18 s | 396.05 s |
| Live/cache parity batches / rows | 109 / 1,300 | 109 / 1,300 |
| Maximum live/cache loss difference | 6.33e-8 | 4.77e-7 |
| Compressed loss/gradient blocks, every position | 456 | 456 |
| Maximum denominator decomposition error | 7.11e-15 | 7.11e-15 |
| Clean-load bitwise replay rows | 28 | 28 |
| Hidden-cache tensor bytes | 391,532,544 | 391,532,544 |
| Compressed tensor bytes | 68,640,768 | 68,640,768 |

All live/cache and zero-delta gradient checks passed the frozen tolerances;
parameter gradients were checked for both existing head tensors. Every token
label was mapped exactly to the 49-token bank, retaining the full outside-bank
logsumexp. The independent serialized verifier checked all 25,088 row boundaries,
116,736 response/EOS labels, compressed labels/shapes/finiteness, receipts and
frozen identities in 4.15 seconds, with zero neural inference. This verifies
teacher-forced preparation, not generation-only first-token boosts or behavior.

Aggregate construction **908.23 seconds (15.14 minutes)**, verification/preflight/
compression/save/replay **191.80 seconds**, total run **1,103.61 seconds (18.39
minutes)**. Small remaining wall overhead includes dataset loading and indexing.
Peak RSS **2,225.39 MiB (2.17 GiB)**. All ceilings passed. Construction was below
the pilot's 22.32-minute linear estimate; context mix, execution overhead and
machine load differ, so this is not an inference-speed improvement. It measures
the preparation workload on this machine, not laptop gameplay or generation.

The all-parameter digest remained
`c9b80a10fcc9374f3153dbee14083663bf8f2299070581ca640f354b7bea21e1`.
All frozen inputs, checkpoint and protected-bank hashes remained unchanged.
No optimizer step, free generation, fresh-bank scoring or saved model checkpoint.
Both arms' full caches have empty memories; retrieval is outside this evidence.
The physical curriculum still contains authored finite histories and only two
appearance variants. No new claim of language capability or behavioral progress.

The preparation gate is complete. Next prepare a concrete matched fit proposal:
unchanged parent baseline, equal-budget repetition and curriculum arms updating
only the existing 9,457-scalar calibrator; common retention objective and frozen
old primary/parent-correct gates. The 67.35% clarification mass makes retention
of supported explanations and false-clarification checks necessary. Reuse the
existing small-head fit machinery; do not introduce a new model architecture or
run a parameter sweep merely because the caches are available. Freeze exact
weights, optimizer limits, decision rules and fresh-exchange protocol before
fitting. Alias-grader calibration remains separate. No fit was launched here.

Default MVP-0.11 and opt-in dialogue-20261011 remain unchanged. Bank 94000 is
consumed; 86000/87000 remain unscored and 22000 hash-only. No GPU/paid inference,
dependency/service mutation, model upload or public publication. Main/PR15 and
the separate dirty worktree were preserved.

Evidence: [frozen protocol](PROTOCOL.md),
[task/input hashes](../../tasks/body-context-full-cache-20261021.json),
[execution receipt](receipt.json), [independent verification](verification.json),
[data recount](data-summary.json), [raw log](attempt-1.log), and executed
[driver](run.py)/[verifier](verify.py). Bulky local artifacts remain under
`runs/body-context-full-cache-20261021/`; receipts bind both raw caches, compressed
arrays and row-offset files by SHA-256. Old fixtures and pilot evidence remain
immutable.
