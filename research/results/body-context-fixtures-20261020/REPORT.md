# 90 — Physical body/context fixtures and CPU cache pilot

**Status:** completed at the preparation gate, 20 October 2026. Physical fixture
construction frozen at `89ee34b`; pilot code/inputs frozen at `04348f7` before
neural execution. One build and one pilot attempt, both passed. No optimizer,
free generation, full-dataset cache, held-out scoring or checkpoint promotion.

The question was whether the proposed balanced body/query/history curriculum
could be instantiated as genuine simulator observations and cached faithfully
at a feasible CPU cost. This is preparation evidence, not a behavioral result.
Potential preparation failures included duplicate sensory worlds, stale history
annotations, privileged-label leakage, cached/live feature differences and an
incorrect compressed vocabulary normalizer.

The previous [symbolic curriculum](../body-context-curriculum-audit-20261020/CURRICULUM.md)
and its 12,544 recipes remain immutable. A model-free design probe found that
plain layered-habitat resets of seeds 20000 and 20001 have identical visible
scenes. The fixture protocol therefore seed-randomizes observable shapes/colors
before freezing construction, independently of body, targets and recipe indices.
Geometry and affordances remain from the reset habitat. These are two sensory
appearances, not evidence of broad world diversity or unseen environments.

Each appearance has 64 prescribed body initial conditions. Authored antecedent
replies are supervision fixtures, including unsupported/unrecognized examples;
they are not newly observed parent mistakes. The target convention is the prior
assistant-authored finite policy_v2, not human-reviewed general semantics or a
runtime rule. No learned controller directly mutates body state.

| Fixture check | Result |
| --- | --- |
| Physical initial conditions and deterministic replays | 128 each |
| Curriculum/repetition rows | 12,544 per arm |
| Distinct curriculum numerical/context inputs | 12,544 |
| Supported / unsupported / unrecognized / missing contexts | 4,096 / 4,096 / 4,096 / 256 |
| Hidden-label, consistent-ID and source-order invariance checks | 384 |
| Observable color positive controls | 128 |
| Separate reconstruction/recount | All 128 frames and 12,544 rows verified |
| Deliberately corrupted target/history/token records rejected | 3 |
| Construction / separate verification | 6.71 / 8.24 seconds |

Repetition rows copy old source records selected by exact target and hunger/
fatigue flags; sampling is with replacement. Old files are unchanged. New copies
carry corrected history-count metadata and the original annotation/source index.
The fixture receipt counts repairs, including repeated occurrences. This does
not create new independent control evidence.

The outcome-independent SHA selection takes one row in each of 96 warm strata
(previous kind × HF flags × antecedent × history mode), plus 16 cold HF/EC
strata. The 112 curriculum rows cover both appearances, both current wordings,
and both previous wordings per kind. Their matched repetition controls also
number 112. Each arm has 512 teacher-forced response/EOS positions. Both selected
arms have **zero nonempty memory banks**; this pilot does not validate retrieval
or nonempty-memory caching. No neural output selected fixtures.

Common parent is `runs/why-coverage-20261017/novel/candidate.pt`, SHA-256
`eeff7dd70f71ab32a9f506310481769b80eefbba76f5752811cc3882f79fb459`, loaded through
`terrarium_body_gated_logits.load_gated`; ancestor `qyxu1994/instanton-childes-heavy`.
CPU, two threads, offline local artifacts, evaluation mode, no warm-up. Only the
existing 9,457-scalar calibrator temporarily requires gradients for backward
checks. No optimizer or weight update occurs. Frozen pilot ceiling: 420 seconds.

| Pilot measurement | Repetition control | Curriculum |
| --- | ---: | ---: |
| Cache construction | 6.350 s | 5.605 s |
| Live/cache loss and gradient verification, all 112 rows | 6.922 s | 6.355 s |
| Parity batches, including final four rows | 10 | 10 |
| Corrupted hidden-cache rejection | Passed | Passed |
| Full-vocabulary split/zero-delta gradient batches | 4 | 4 |
| Maximum denominator decomposition error | 7.11e-15 | 7.11e-15 |
| Cache tensor bytes | 3,434,496 | 3,434,496 |
| Compressed tensor bytes | 602,112 | 602,112 |
| Clean model-load cache replay | Bitwise equal | Bitwise equal |

Loss tolerance was absolute/relative 1e-6; gradient absolute 1e-6, relative 1e-5;
full-vocabulary normalizer absolute/relative 1e-10. All batches passed. The
compressed bank preserves 49 target token scores plus the logsumexp of every
other vocabulary score; at zero added linear correction its loss and gradients
match the existing head. These are teacher-forced training-objective checks.
They do not check free-running responses or generation-only first-token boosts.

Entire pilot took **41.60 seconds**, including clean-load replay; observed peak
RSS **1,259.45 MiB**. Parent loading took 0.354 s and clean loading 0.286 s.
The all-parameter digest remained
`c9b80a10fcc9374f3153dbee14083663bf8f2299070581ca640f354b7bea21e1`.
Source, fixture, parent and protected-bank hashes rechecked unchanged. Runtime
used CPU tensors throughout; installed PyTorch has a CUDA-capable build, but
this path used no CUDA/GPU. Environment versions are in the resource receipt.

Full sets contain 58,368 response/EOS tokens per arm. Exact tensor-shape
arithmetic projects 391,532,544 hidden-cache bytes and 68,640,768 compressed bytes
per arm, excluding model/Python/allocator overhead. Linear row-count scaling of
the two observed cache times gives **1,338.94 seconds (22.32 minutes)** for both
full caches. A conservative proposed cache-construction ceiling is **2,678
seconds (44.63 minutes)**. This is an extrapolation: full context-length mix and
machine load may differ. It excludes full parity/replay, fitting and evaluation.
No full-cache or fit budget has been executed or authorized by this measurement.

The preparation gate passed. The next concrete step is a bounded full-cache
protocol, then a separately reviewed matched parent/repetition/curriculum fit
proposal. Keep parent-correct retention, old primary gates, separate alias-grader
calibration and genuinely fresh whole-exchange confirmation. Finite authored
unsupported cases may help coverage; this pilot provides no evidence they
improve generated explanations. No behavioral acceptance claim follows.

Default MVP-0.11 and opt-in dialogue-20261011 remain unchanged. Bank 94000 is
consumed; 86000/87000 remain unscored and 22000 hash-only. No paid inference,
GPU, dependency/service change, public publication or model upload.

Evidence: [fixture protocol](PROTOCOL.md), task JSONs
[`body-context-fixtures-20261020.json`](../../tasks/body-context-fixtures-20261020.json)
and [`body-context-cache-pilot-20261020.json`](../../tasks/body-context-cache-pilot-20261020.json),
[build receipt](build-receipt.json), [verification](verification.json),
[pilot receipt](pilot-receipt.json), [resource arithmetic](resource-estimate.json),
[fixture manifest](manifest.json), [selection](selection.json) and
[raw pilot log](pilot-attempt-1.log). Executed builder, verifier and pilot are
alongside this report. Bulky local data remain in
`runs/body-context-fixtures-20261020/` and `runs/body-context-cache-pilot-20261020/`;
manifest/receipts bind their identities. No failed neural attempts were retried.
