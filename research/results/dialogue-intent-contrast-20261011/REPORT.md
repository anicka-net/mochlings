# Targeted intent contrasts and CPU continuation — 2026-10-11

Completed the predeclared 4,000-step speech-only continuation. On the fresh development set, turns improved from 165/240 to 204/240 and complete generated exchanges from 8/48 to 25/48. The selected candidate fails conversation acceptance. No reserved evaluation, motor continuation, checkpoint promotion, runtime change or public model publication occurred.

## Prospective protocol and supervision

Plan/code committed 479db29 before optimization: ../../tasks/dialogue-intent-contrast-plan-20261011.json.
Parent SHA 4ee35c0afde43dafae529c5f6322de68a9b50ebb28f16c22dc1ff8416a98e061.
Fresh training 30000..30127 and development 31000..31047; prior 286 training exchanges retained. New development wording excludes all prior phrase sets. Training excludes the original reserved wording and broader 21000 development/22000 reserved exact wording. Old rehearsal includes previously converted development wording and is not independent acceptance evidence.

Data has 1,583 five-turn training exchanges/7,915 rows: 128 native, 129 cue counterfactuals, 32 existing body contrasts, 256 matched body-intent exchanges, 688 matched action/outcome exchanges, 64 cold/contextual reason exchanges and 286 inherited training exchanges. The body contrasts hold full observations, retrievals and the first three dialogue turns fixed while varying the question and approved response. The action/outcome contrasts use the same genuinely experienced post-action snapshot, keeping earlier history fixed. No simulator-semantic labels or intent tags are supplied to brain inputs. Targets reuse numerical body supervision and observed working-state outcomes; they are authored labels, not emergent semantics.

Version 2 added 64 no-antecedent/contextual reason exchanges before any new baseline evaluation or optimization, motivated by the previously recorded standalone Why failures. V1 plan/data is preserved in the raw run. Identical reconstructed input checking found 4,678 unique inputs and 3,237 same-target duplicates with zero contradictory targets. Rows are correlated; duplicates/common warm prefixes are not independent evidence. The existing reserved 22000..22063 fixture remains byte-identical and unevaluated.

The existing trainer receives 8 explicit kind-balanced extra responses in addition to 16 paired-body, 8 original and 8 parent-own-history responses: 40 responses per batch. This deliberately changes data and sampling allocation together; their contributions are not isolated. Default sampling is preserved when the new option is zero. Rates, optimizer, contrast-token objective, ancestor, speech architecture and motor path remain unchanged. Only four existing speech sections train. Checks at 2,000 and 4,000 steps select by complete exchanges then turns.

## Generated development results

| Checkpoint | Correct turns | Complete five-turn exchanges |
|---|---:|---:|
| Parent | 165/240 (68.75%) | 8/48 (16.67%) |
| Step 2,000 | 195/240 (81.25%) | 18/48 (37.50%) |
| Selected step 4,000 | 204/240 (85.00%) | 25/48 (52.08%) |

Selected SHA ed1c40e60e7f55d24f1686aba441c5451e352a9ce80935fe635790ab1dfed406.
The 90%turn/80%episode gates are unchanged. Outcome, visible-cue, sleepiness, attempted-action and reason kinds also fall below 80%. The previous 192/240 broader-development result uses different words/worlds and must not be compared as a before/after measurement here.

| Kind | Parent | Selected |
|---|---:|---:|
| clarify | 100.0% | 93.8% |
| greeting | 93.8% | 100.0% |
| happened | 50.0% | 62.5% |
| hungry | 54.2% | 83.3% |
| need | 71.4% | 100.0% |
| see | 50.0% | 75.0% |
| sleepy | 75.0% | 75.0% |
| state | 78.0% | 85.4% |
| thanks | 100.0% | 100.0% |
| tried | 25.0% | 68.8% |
| why | 37.5% | 75.0% |

Teacher-forced exact whole-response fit rose from 21759/22649 to 22589/22649. Training fit does not establish held-out conversation reliability.

## Retention and first/warm controls

Original consumed development remains 120/120 turns and 24/24 exchanges for parent and selected child; original inputs are rehearsal/regression evidence. All 48 warm Hi extensions pass for both models. All 54 checked preserved tensors—including motors, ancestor/query bridges, care classifier, disabled attention adapters, speech protocol flags and the frozen first body-conditioner layer—are exact. Raw per-item ancestral language losses are exact across all 28 items.

On 240 single-turn controls from the genuine fresh snapshots, parent scores 175/240 and candidate 210/240. Removing the antecedent changes Why targets to Why what?; clarification of those cases improves 9/32 to 29/32. The candidate still fails the 90%overall first-question gate and multiple kind gates. One-turn controls are not complete conversations. WarmHi and familiar-wording controls extend/replay the already recorded generated histories, with explicit stored retrievals and separately tokenized question/reply segments.

Researcher-supplied familiar current wording scores 223/240 for parent and 225/240 for candidate at those same snapshots/prefixes. The wording gap shrinks from 58 to 21 correct turns; this is an oracle diagnostic using fixture intent labels, not held-out acceptance or a deployed paraphrase mapper.

## Input-path isolation

After selecting/failing the candidate, a separate prospective path plan froze all 36 mechanical development errors and 36 unique correct controls, matched on kind and preferring identical current question wording. These are retrospective selected cases, not population-frequency estimates. Plan: ../../tasks/dialogue-word-path-plan-20261011.json. Prediction: familiar current-word features rescue more selected errors than familiar transcript text alone.

The model receives user words through transcript tokens and a separate averaged-embedding word feature. Four diagnostic arms independently familiarize those paths while holding weights, observations, explicit memories, previous question and archived generated prefixes fixed. Features-only preserves the exact transcript token IDs; text-only preserves the exact word-feature tensor SHA. All 72 original replies reproduce and all separation assertions pass.

| Arm | Errors rescued | Correct controls harmed |
|---|---:|---:|
| original | 0/36 | 0/36 |
| both_familiar | 28/36 | 4/36 |
| features_only | 23/36 | 4/36 |
| text_only | 15/36 | 1/36 |

Both paths influence these failures. The feature-only arm rescues 23 cases and harms 4 controls; text-only rescues 15 and harms 1. Familiarizing both rescues 28 and harms 4. These artificial mismatched text/feature combinations and researcher-selected familiar questions do not establish a layer localization, deployable fix or larger-model necessity. No norm/profile/SVD claim is made. The remaining eight failures under both familiar paths further limit a pure wording explanation.

## Transcript and verifier audit

All 36 selected-candidate errors are retained in FAILURES.json with raw question, target and reply plus Codex retrospective annotations. Two replies report movement after the fixture's successful eating event, demonstrating actual event-claim errors. Several state questions receive Yes rather than a state report. Other failures mix cue descriptions, attempts, outcomes and reasons.

Four strict-matcher failures may be compatible or indirectly informative: one sleepy statement answers a Yes target, two eating-action questions receive the actual less-hungry outcome, and one unknown-outcome question receives Not yet. Mechanical scoring remains unchanged; these assistant annotations are neither human judgments nor independent grading. The remaining contradictions and incomplete exchanges still block acceptance.

## Next decision

Do not extend this run or tune on reserved data. The targeted supervision improved the declared development set and cold-reason clarification, while word-feature and transcript controls show continuing representation sensitivity. The next bounded design should compare a speech-only language/utterance representation adaptation against this readout-only baseline with identical supervision, a declared compute budget and fresh development wording/worlds. Existing optional speech attention adapters are a possible test arm; cache validity, motor/raw-language isolation and CPU inference latency must be verified before using them. This is a next-experiment proposal, not an implemented replacement or evidence that a larger backbone is required.

## Provenance and executed checks

Anna requested continuation. Gemini Flash 3.8-medium drafted generic opaque-snapshot contrast/sampler helpers and synthetic tests. Its exact init identity, SUCCESS result and zero tool calls were verified. Only a 2,747-character generic specification was sent; no repository source, actual records/transcripts or checkpoint data went to Gemini. Codex authored phrases/labels/protocol, reviewed/corrected independent per-turn copies and integration kind fields, integrated the sampler, ran preparation/training/controls/path isolation, and inspected outputs.

Full offline CPU suite:378 passed,4 existing xfails in 70.89 s. Focused helper/parity checks pass 10 tests. Existing MCP integration needs local sockets: the initial sandbox run hit socket.sendall PermissionError and was interrupted; the approved run passes without changing test assertions. Actual training frozen-parameter assertions and raw-language equality passed. CPU timing figures in raw metrics include changing concurrency and are not a controlled performance comparison.

No GPU, paid API, external teacher/judge, production interruption, default-catalogue/MCP change, Wisdom Care Stage A modification or public publication. Fresh closed-loop care was not run after the failed speech gates; unchanged motor tensors do not prove care preservation under different generated speech. Curated receipts/hashes are in VALIDATION.json. Raw records/checkpoints stay underruns/dialogue-intent-contrast-20261011; candidate training/candidate.pt is unpromoted.

Reproduce preparation and training with the existing modules and frozen plan. Validate with terrarium_intent_validation, then reproduce the bounded path diagnosis with terrarium_word_path and its frozen plan; all commands require offline models, CUDA disabled and a new output directory. Original source/default checkpoints remain available as rollback.
