# Full body/context cache preparation — frozen protocol

Anna's 21 October continuation approves the next full-cache preparation step.
No optimizer, fit candidate, neural generation, grading, fresh bank or model
promotion is part of this run. Keep the PR14 source independent of concurrently
advanced main (PR15). The parent and physical fixtures remain as verified in
[report 90](../body-context-fixtures-20261020/REPORT.md).

Question: can all 12,544 rows per arm be cached and exactly compressed within
the pilot-derived CPU budget? Potential failure layers include input drift,
incorrect response-index bookkeeping, cached/live feature differences, incomplete
vocabulary normalization and resource extrapolation error. No behavioral claim.

Freeze code/task/input hashes before neural execution. Recheck every source,
parent, pilot and fixture hash before and after. Protected bank is hash-only.
Use CPU/two threads, offline artifacts, common custom-loaded parent; only the
existing 9,457-scalar head temporarily requires gradients for verification.

Control gates before expansion: replay the first 12 rows of each old pilot cache
with live loss/head gradients (positive), then a zero-hidden corrupted cache
must fail (negative/tampering). Preserve raw failure and stop if any gate fails.

Construct repetition control first, then curriculum, all 12,544 rows each in
original order. Reuse cache_rows on contiguous original-layout batches of 12;
last batch has four rows. Record every response/EOS label and row-index mapping.
Do not deduplicate repeated controls or treat them as independent evidence.
All tensors remain CPU and detached. Save raw hidden and compressed arrays.

Live/cache loss and head-gradient parity covers every original batch containing
one of the frozen outcome-independent 112 pilot row indices, plus first, middle
and final batches. Explicit offsets are frozen in JSON. This checks selected
full-layout batches, not every full-set row. Keep atol/rtol 1e-6 for loss,
atol 1e-6 and rtol 1e-5 for gradients. Every response position receives an exact
49-token-bank plus outside-logsumexp decomposition (atol/rtol 1e-10), and every
128-position block receives a full/compressed loss and zero-delta gradient check.
All label IDs must belong to the bank; no vocabulary renormalization shortcut.

A separate clean model load per arm replays first/middle/last original-layout
batches, requiring bitwise hidden/label/sensory/utterance equality. This is subset
replay, not an entire second cache construction. Require unchanged full-parameter
digest. Recheck serialized shapes, label mapping and artifact hashes separately
without neural inference before declaring preparation complete.

Budgets: aggregate two-arm cache construction 2,678 seconds (44.63 minutes),
verification 600 seconds, total wall 3,300 seconds (55 minutes), process peak RSS
4 GiB. Per-block checks stop at the next boundary; these are cooperative ceilings.
No automatic retries, outcome-selected substitution or budget increase. Preserve
partial artifacts/logs on any failure. Cache-only ceiling comes from report 90;
verification adds broader original-layout checks and full-set compression.

No whole-conversation acceptance or training follows from passing this gate.
Next is a concrete matched parent/repetition/curriculum fit proposal with retained-
correct and old primary gates, separate alias calibration and fresh whole-exchange
confirmation. Existing default models and bank boundaries remain unchanged.
