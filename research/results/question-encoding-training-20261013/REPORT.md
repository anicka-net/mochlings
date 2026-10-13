# Matched question representation training — 2026-10-13

Frozen contextual question features perform worse than averaged token embeddings at the matched training budget. Neither final candidate passes dialogue acceptance; both regress original retention. Keep the parent and installed care model unchanged.

| Checkpoint | Fresh turns /240 | Complete exchanges /48 | Cold turns /240 | Warm Hi /48 | Original turns /120 | Original exchanges /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untouched parent | 164 | 4 | 173 | 46 | 120 | 24 |
| Embedding mean | 202 | 23 | 221 | 47 | 111 | 19 |
| Frozen contextual mean | 178 | 14 | 207 | 46 | 105 | 17 |

Embedding mean reaches 84.17% fresh turns and 47.92% complete exchanges; contextual mean reaches 74.17% and 29.17%. Frozen criteria require 90% turns, 80% complete exchanges, greetings≥ 95% and every other kind≥ 80%; original 120/120+24/24, warm 48/48, cold≥ 90% with every kind≥ 80%. Both arms fail fresh, original retention and warm gates. Embeddings pass the aggregate cold rate but fail its per-kind gate; contextual features fail both cold gates. No reserved evaluation, promotion or runtime change occurred.

## Prospective comparison

Anna authorized this comparison after the exact-reuse CPU preflight. Codex froze plan/source/tests in **e56442b** before generating the fresh development fixture or performing optimization. Parent: `runs/speech-adapter-20261012/readout/candidate.pt`, SHA `e3b0390a9fc6c22638f7a2bf970ec21262ed3c6190d9dc206a06000e2d38cbd4`.

Both arms start from that parent and zero the existing word-conditioning matrix before optimization. Their initial logits/loss are identical. The parent row in the score table retains its original matrix and is a reference, not the neutralized initial policy. Common changes from the parent include neutral initialization, expanded rehearsal and contrast training. Therefore parent-relative improvements cannot be attributed uniquely to representation choice or stronger retention coverage. The matched embedding-versus-contextual comparison isolates the representation treatment within this initialization and schedule.

The two arms consume the same genuine current/previous question tokens, capped separately at 128, with the same 1024-wide feature shape. Embeddings average frozen input vectors; contextual features independently run each question through the frozen causal ancestor, average final hidden states and apply the same per-vector layer normalization. No target, fixture kind, observation or prior reply enters either question encoder. Genuine prior dialogue and numeric observations still enter the shared frozen speech path, unchanged between arms.

There are 22 fresh development phrases and 48 worlds, seeds 60000–60047, checked against prior phrase plans and training before freeze. One initially proposed phrase was detected as previously used and replaced before the prospective commit or any development calls. All development wording in the frozen plan is disjoint; these development worlds/phrases are now consumed. No original-retention or reserved answers were added to training.

## Coverage, budget and caches

Both arms train on all **7,915** legitimate prior training rows and the same **2,737** existing gold-history contrast rows. Raw and actual active-input audits for each arm find 10,652 rows,7,311 distinct inputs,3,341 same-target duplicates and zero contradictory targets. Prior training and contrasts have no world-seed overlap with the original retention fixture. See [data-accounting.json](data-accounting.json) and the manifest in [summary.json](summary.json).

Both arms use CPU/two threads, optimizer seed 20261013, disabled dropout,2,048 steps and 16 rehearsal+16 contrast responses per step: **65,536 response presentations per arm**. Balanced kind order and shuffled without-replacement cycles ensure every rehearsal row appears at least once and every contrast row at least seven times. This is broader coverage than the previous 1,342-row subset, without an evaluation-target leak; it does not guarantee held-out retention.

Only the same four existing speech readout sections are trained, comprising 141,632 effective parameters. The first body layer, ancestor, prefix/query/motor parameters and adapters remain frozen; attention adapters are disabled. Fixed AdamW rates are 0.0003 for the speech decoder,0.003 for numeric/body readouts and 0.0001 for word conditioning, with gradient clipping at 1. Final step only, no interim development scoring, candidate selection or reselection. Optimization takes 130.10 seconds for embeddings and 124.70 seconds for contextual features, under the 900-second ceiling per arm.

Frozen hidden states, sensory tensors and target labels are built once per data pool and are bit-identical between arm caches. Word-feature tensors differ. Offline token-keyed memoization prepares frozen contextual training vectors efficiently; it consumes no answer labels. Evaluation uses the verified one-entry previous-question reuse path and clears the entry at episode resets. Each arm's cached loss and all eight trainable gradient tensors match the direct live calculation before and after optimization. Rehearsal contains 37,145 response tokens and contrasts 11,885. Initial live losses match exactly between arms:1.025145769 rehearsal and 0.390925109 contrast. See [cache-receipts.json](cache-receipts.json) and [shared-cache-parity.json](shared-cache-parity.json).

Cache preparation overlapped the regression suite, so its elapsed receipts are not isolated latency benchmarks. Parent baseline, arm optimization and evaluation ran sequentially with no owned competing compute job.

## Results by question kind

| Kind | Total | Parent fresh | Embedding fresh | Contextual fresh |
| --- | ---: | ---: | ---: | ---: |
| Clarify | 16 | 8 | 15 | 15 |
| Greeting | 48 | 37 | 44 | 43 |
| Happened | 16 | 15 | 13 | 14 |
| Hungry | 23 | 12 | 17 | 18 |
| Need | 9 | 9 | 9 | 9 |
| See | 16 | 16 | 10 | 8 |
| Sleepy | 9 | 6 | 8 | 5 |
| State | 39 | 26 | 37 | 26 |
| Thanks | 16 | 16 | 15 | 15 |
| Tried | 16 | 3 | 12 | 10 |
| Why | 32 | 16 | 22 | 15 |

Relative to embeddings, contextual features rescue 9 fresh errors and harm 33 successes, net 24 fewer correct turns. These are matched-world score differences: earlier generated replies diverge, so they are not identical-prefix causal interventions. There is one seed, pooling choice and fixed rate/budget per arm. The evidence supports a negative result for this configuration, not that contextual encoding is intrinsically incapable or that a larger model is required.

Embeddings lose 9 original turns; contextual features lose 15. [retention-errors.json](retention-errors.json) lists unchanged canonical expected/generated answers. No matcher or score was adjusted. Failures include body-question selection and antecedent reasons. Frozen-parameter preservation does not preserve speech behavior when these readouts change.

## Training fit and budget tradeoff

Post-hoc complete teacher-forced response-plus-EOS fit:

| Arm | Rehearsal fit | Contrast fit |
| --- | ---: | ---: |
| Embedding mean | 7,879/7,915 (99.55%) | 2,716/2,737 (99.23%) |
| Contextual mean | 7,813/7,915 (98.71%) | 2,642/2,737 (96.53%) |

This is selected training data under teacher forcing, not free-generation or held-out acceptance. The contextual arm retains a measurable optimization/fit deficit, while the embedding arm generalizes poorly despite near-complete training fit. More training might close some contextual fit gap; these observations do not establish that it will repair new wording or retention.

A **bounded doubling to 4,096 total steps per arm** is a defensible next budget test before considering a bigger ancestor. The additional 2,048 optimization steps represent roughly 125–130 seconds per arm on this host. This run did not persist optimizer state, so a faithful doubled-budget test must rerun from the frozen neutral initialization, replay the original schedule prefix and verify the 2,048-step model tensors match the archived candidate before extending. Total optimization is therefore estimated at roughly 250–260 seconds per arm, not a directly resumable 125-second continuation. These are estimates, not completed measurements. It adds no parameters, model memory or inference cost. Freeze both doubled-budget schedules and evaluate the existing 2,048-step and extended 4,096-step checkpoints on fresh development worlds/questions, with original retention still mandatory and no reserved scoring. The current 60000 development fixture cannot be reused as fresh acceptance or to select intermediate checkpoints.

Keep architecture and rates fixed for that budget-only test. Both arms neutralized a previously trained word matrix, so conclusions are conditional on relearning that path. If training fit saturates and held-out/retention gates remain poor, stop extending steps and diagnose initialization, prefix dependence and retention interference instead. Do not automatically enlarge the backbone or change pooling/rates in the same comparison. A training-budget increase is cheap here; its behavioral value remains uncertain.

The preceding CPU preflight found about 18 ms for short contextual questions and 56 ms at 128 tokens with previous-vector reuse, versus sub-millisecond embedding means. Contextual features therefore impose extra inference work without demonstrated quality benefit in this trial. Losing the previous vector costs about 112 ms; an exceptional 150 ms recovery allowance remains a future protocol choice. None of these measurements constitutes full-loop four-core laptop acceptance. The larger-backbone option requires a separate CPU/memory preflight and a quality hypothesis; this negative result does not justify it by itself.

## Integrity and artifacts

Both arms preserve frozen parameter digests, all 28 raw-language losses, 24 matched-input motor cases and 54 payload tensors/protocol buffers exactly. Reloaded checkpoints reproduce 15 checked development turns per arm. Additional nonempty-history batches after serialization match live/cache loss and all eight gradients. [checkpoint-verification.json](checkpoint-verification.json) also contains complete training fit.

Contextual checkpoint metadata explicitly records `question_feature_mode=contextual` and `experimental_loader_required=true`. It must be replayed with the experiment's explicit contextual mode wrapper; loading it through the normal embedding-feature runtime would use the wrong representation. No normal loader or installed checkpoint was changed. Both artifacts remain experimental and unpromoted.

The fixed 16-response hidden-forward medians are about 773 ms embedding and 757 ms contextual. That measurement excludes the separate question encoder and uses identical frozen architecture, so the small difference is timing noise, not a contextual speedup. Generated-turn latencies also depend on answer length and correctness and are not a matched encoder-overhead benchmark.

Final offline CPU suite: **409 passed, four existing expected failures, 68.66 seconds**, no skipped tests or warnings. [validation.json](validation.json) records the log hash and scope. Source did not change afterward. Existing Transformers emits an informational default-loss fallback during raw-language checks; recorded loss values and preservation checks remain exact.

Checkpoint SHA-256:

- Embedding: `d6f6c72dca53b4cad4ee4203bd44d700e3e2393e088eada5194c3a32701a58b0`
- Contextual: `ea84cc733aa702b4a044c7f2b44b6642520f700a2a87814ec27c320a409835e6`

Plans, receipts and evidence hashes are in [artifact-sha 256.json](artifact-sha 256.json). Raw datasets, caches, full execution logs, transcripts and checkpoints remain local under `runs/question-encoding-training-20261013/`. Codex implemented, executed and verified this comparison using existing reviewed helpers; no new delegation, external judge, paid API or GPU job occurred. Reserved 22000–22063 remains hash-identical and unevaluated. Installed MCP/default care and parent rollback are untouched. All owned jobs are complete.
