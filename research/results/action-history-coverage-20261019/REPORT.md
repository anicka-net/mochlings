# Matched cold action/outcome coverage — 2026-10-19

Adding cold action/outcome examples improves cold **training** fit from218/256
to255/256 while preserving every starting-correct retained reply. The matched
warm-repetition control scores213/256 on the same cold probe. This improvement
does **not** transfer to the new exploratory fixture: coverage scores178/240
fresh turns and193/240 cold turns versus starting181/240 and195/240. Both fitted
arms fail acceptance. No candidate is promoted or exported.

## Frozen design and data

Protocol/source initially frozen cdbccde; pre-fit schema correction42c09ca;
prepared data and independent audit locked206cda6; unchanged acceptance recount
frozen cd0265c; qualified-fit results and first-score entry94ba940.

Both arms start the same failed exploratory research head eeff7dd7, the prior
balanced-Why candidate. Runtime/default head remains untouched. Only the existing
9457-scalar192→49 calibrator is trainable; word projection and all131 other
parameter tensors remain frozen.

Training sources contain888 tried and888 happened rows, all warm. Select only
existing rehearsal action/outcome rows:8 kind/target groups,32 source records per
group, balanced over each group's available H>=.35/F>=.85 strata.24 strata are
populated; missing physical combinations are not invented. SHA20261019:index
ordering, cycling only when a stratum is too small, yields256 source records,
248 unique source rows. Each target receives64 added rows per arm.

For each source record:

- Control receives two identical warm copies.
- Coverage receives one cold and one warm copy.

Cold removes dialogue tokens and previous-question features. Current question,
physical state, stored memories, seed and target remain identical. Past-action
answers do not require prior dialogue; their targets are preserved. No88000,
90000 or92000 wording/snapshots enter training. Control has248 unique active
inputs plus264 duplicates; coverage494 unique plus18 duplicates. Repeated cases
are not independent evidence.

Retain the old16475 rows, prior-body512 and prior-Why512. Exposure is
.729old+.081body+.09Why+.10added, preserving the previous .81/.09/.10 ratio
inside the .90 retained mass. Added loss is equally weighted per reply+EOS row.
Protect **80239** tokens from all starting whole-gold+EOS-correct rows:

| Retained set | Starting correct rows | Protected tokens |
| --- | ---: | ---: |
| Rehearsal | 7914/7915 | 37139 |
| Contrast | 8554/8560 | 38001 |
| Prior body wording | 497/512 | 2575 |
| Prior Why | 506/512 | 2524 |

The original75122-token mask remains a subset. Exact full-vocabulary squared
margin hinges target.02, weighted1000/80239; correction MSE.001. Reuse old+body
outsideMAX by hash, measure Why outsideMAX and verify full-normalizer parity.

Both fits use CPU2, LBFGS lr1/history20,300 iterations/600 requested evaluations/
360 seconds, gradient tolerance1e-7, main and strong-Wolfe change floors1e-14.
No adaptive caps, loss weights, restarts or candidate backtracking.

## Training results and gates

| Measure | Starting | Warm control | Cold coverage |
| --- | ---: | ---: | ---: |
| Own added rows /512 | control512; coverage474 | 512 | 511 |
| Common cold probe /256 | 218 | 213 | 255 |
| Coverage warm rows /256 | 256 | — | 256 |
| Rehearsal | 7914 | 7914 | 7914 |
| Contrast | 8554 | 8555 | 8554 |
| Prior body | 497 | 498 | 497 |
| Prior Why | 506 | 507 | 506 |
| Newly lost retained correct rows | — | **0** | **0** |

The common cold probe is coverage training data; it is neither control training
data nor a held-out generalization set. Both arms must fit their own added
rows>=487/512. Coverage additionally needs cold>=244/256 and warm>=244/256;
control has512 warm rows and no invented cold qualification criterion.

Both qualify. Control runs300 iterations/371 evaluations in121.454s; coverage
300/396 in128.759s. These are iteration-capped fits, not convergence claims.
Minimum protected full-vocabulary margins.013247/.012066: the finite penalty
is soft, and executed FP32 no-loss gates remain authoritative.

Both pass131 frozen tensors,54 protected payload tensors,28 exact raw-language
cases,24 exact motor cases, first/tail live-cache gradient checks on all5 datasets,
and original120 turns/24 complete episodes. Independent audit reconstructs
selection, paired supervision, all added caches, mask including original subset,
outsideMAX/LSE, exposure weights, start/end objectives, optimizer receipts,
serialized head casts, actual FP32 predictions and all fit/loss counts.

## First exploratory92000 evaluation

Only after both arms qualify and the independent fit audit passes, score starting,
control and coverage on the same48 new seeds92000..92047 and22 newly authored
phrases guarded against90 prior plans. Prepared fixture/hash and pre-score entry
are frozen. **92000 is now consumed.** New seeds and wording differ from90000;
counts across those two fixtures are not paired performance comparisons.

| Measure | Starting | Warm control | Cold coverage |
| --- | ---: | ---: | ---: |
| Fresh turns /240 | 181 | 179 | 178 |
| Complete fresh episodes /48 | 9 | 8 | 8 |
| Cold turns /240 | 195 | 196 | 193 |
| Original turns /120 | 120 | 120 | 120 |
| Original episodes /24 | 24 | 24 | 24 |
| Warm Hi /48 | 48 | 48 | 48 |
| Overall acceptance | FAIL | FAIL | FAIL |

Unchanged acceptance: fresh>=216/240, complete episodes>=39/48, greeting>=95%,
each other kind>=80%; cold>=216/240 and every kind>=80%; original perfect and
warm Hi48/48. All arms fail fresh and cold gates; no formal confirmation follows.

Selected per-kind counts expose the limits:

| Scope / kind | Starting | Control | Coverage |
| --- | ---: | ---: | ---: |
| Fresh tried /16 | 12 | 12 | 13 |
| Fresh happened /16 | 12 | 11 | 12 |
| Fresh Why /32 | 26 | 26 | 23 |
| Fresh state /42 | 34 | 32 | 32 |
| Fresh thanks /16 | 12 | 13 | 13 |
| Fresh see /16 | 4 | 4 | 4 |
| Fresh clarification /16 | 1 | 1 | 1 |
| Fresh sleepy /11 | 5 | 5 | 5 |
| Cold tried /16 | 16 | 16 | 14 |
| Cold happened /16 | 12 | 12 | 12 |
| Cold Why /32 | 28 | 28 | 28 |
| Cold see /16 | 11 | 11 | 10 |
| Cold clarification /16 | 3 | 4 | 4 |

Coverage versus starting: fresh2 rescues/5 harms (net-3); cold3 rescues/5 harms
(net-2). Control: fresh3/5 (net-2), cold1/0 (net+1). No optional-Because,
assertion-preserving correctness flips. The fixed alias grader is unchanged.

Cold coverage harms include two red-triangle descriptions becoming Not yet,
two successful-push answers becoming Not yet, and one rejected-eating outcome
becoming I tried to eat it. Source snapshots and empty dialogue are matched
across heads. Fresh histories can differ, so warm endpoint changes are descriptive
rather than matched-prefix causal effects. All changed replies are preserved in
`paired-changes.json`; full gate/count reconstruction is in `score-recount.json`.

CPU-only paths run with2 threads. Fixed-input **batch** forward medians are
.6980/.7175/.7229s; this benchmark is not single-creature decision latency.
Fresh generated turn means are.2170/.2164/.2154s; cold means.1365/.1375/.1371s.
No new hard CPU latency threshold or hardware-general claim is introduced.

## Preparation correction and verification

The first preparation84753 stopped before any fitting or free-generation evaluation:
the authored evaluation schema used result keyclarify where the generator expects
ambiguous. Teacher-forced training caches and starting predictions had completed;
the early receipt uses “speech evaluation” to mean free generation. Preserve the
failed root, traceback and hashes. Correct the key without
changing any22 strings,48 seeds, training recipe, objective or fit caps; add an
early schema check and rerun preparation84034. **All25 completed training
artifacts from the failed attempt are byte-exact after the correction.** The
corrected preparation and independent replay audit precede fit locking.

Final sequential full CPU suite: **465 passed,4 existing xfailed in53.44s**.
The new pairing tests exercise preserved answers/evidence, independent copies,
exact cold prompts and malformed-history rejection. No heavy experiment ran
concurrently with the full MCP test suite. Validation receipts and raw artifact
hashes accompany this report. No runtime, installed checkpoint, default, MCP,
visual, GPU, paid service, dependency or public-publication changes.

## Interpretation and next step

The coverage gap was real, and filling it improves fitting of the added familiar
training conditions without sacrificing retained replies. That is insufficient
to repair generalization to new wording and seeds. The new cold action failures
and warm Why losses show that one-class coverage patches can still leave or
create errors outside the protected training inputs. More iteration budget is
untested; the near-perfect added fit supplies no positive evidence for choosing
that as the next intervention.

Next cheapest test: a frozen **full-cohort cold wording replay** on consumed92000,
covering all240 cases and both starting/coverage heads. Replace current text and
question features jointly with two training-frequency-selected familiar phrases
per kind while keeping physical state, memories and empty dialogue fixed. Include
all original controls and repeated loads; historical archives contain parsed
outputs, so capture raw outputs/tokenIDs prospectively without claiming unavailable
historical token equality. This can distinguish local query-presentation effects
from failures that persist under familiar wording before another data fit.
Do not alternate class-specific training patches or copy consumed wording into
training. Any later curriculum should balance intents/history jointly if the
diagnosis supports it, with the same retention and new whole-episode gates.

All prior failed studies remain failed.88000/90000/92000 consumed;
86000/87000 remain unscored;22000 hash-only. No promotion/export or formal
confirmation. PR8 remains OPEN+DRAFT, separate from Gemini's visual work.
