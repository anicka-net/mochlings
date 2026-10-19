# Current-question contrasts at gold and generated histories — 2026-10-12

Both final candidates improve fresh dialogue scores and restore the familiar greeting control. Neither passes dialogue acceptance. The generated-history candidate also loses five original retention turns, so it must not replace the parent or installed care checkpoint.

| Final checkpoint | Fresh correct turns /240 | Complete exchanges /48 | Cold correct turns /240 | Warm Hi /48 | Original turns /120 | Original exchanges /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 186 | 11 | 184 | 47 | 120 | 24 |
| Gold histories | 194 | 19 | 185 | 48 | 120 | 24 |
| Parent-generated histories | 200 | 20 | 190 | 48 | 115 | 21 |

The generated-history arm reaches 83.33% fresh turns and 41.67% complete exchanges. Frozen criteria require 90% turns, 80% exchanges, at least 95% greetings and 80% for every other kind, plus original 120/120 and 24/24, warm 48/48 and cold 90% with every kind at least 80%. Both arms fail fresh and cold gates; only gold preserves original retention. No promotion, reserved evaluation or runtime change occurred.

## Prospective protocol and data audit

Anna authorized this bounded continuation. Codex froze the original plan/source in `7c16aca`, then amended the structural action/outcome pairing in `edb55ec` before baseline development evaluation or any optimizer step. The v1 plan, source, data, caches and logs remain under `runs/self-history-contrast-20261012-v1-before-action-pairing/`. An owned cache job was interrupted and absence of remaining experiment children checked; no live service or GPU job was interrupted. The amendment pairs native appearance/action/outcome/clarification answers at every matching full observation and memory snapshot, removing their native turn-index correlation.

The parent is `runs/speech-adapter-20261012/readout/candidate.pt`. Fresh native training worlds use seeds 50000–50063; development uses 51000–51047. There are 22 new training and 22 new development question phrasings, normalized-disjoint from prior phrase plans and train/reserved phrase sets. Familiar `Hi!` is an additional explicit training control. Development is now consumed and cannot serve as fresh acceptance evidence for a subsequent experiment.

The frozen parent generated 237/320 correct native training turns once. These byte-bound rollouts were reused in v2. Each arm combines 1,342 kind-capped rehearsal rows from the prior 7,915-row training pool with 2,737 paired current-question contrast rows across 384 prefixes. Both arms share numerical observations, memories, current and previous questions, targets, selection predicates and training schedules. Only preceding replies differ; 1,214 paired rows have different history token inputs. Reply length and derived absolute positions may consequently differ too.

Forty-two contextual reason positions were excluded because the parent's preceding body/need answer did not match the authored answer. Both arms use the same exclusion predicate. Contextual reasons follow correct antecedents and use the asked drive and body truth; cold reasons receive clarification targets. Original antecedent rehearsal remains. Native action/outcome targets use experienced outcomes at the same snapshot, without adding privileged simulator labels to learned inputs.

Raw available-input and actual active prefix/conditioner tensor audits each find 4,079 rows, 3,873 unique inputs, 206 same-target duplicates and zero contradictory targets per arm. Audit counts, schedules, source/input hashes and paired score changes are in [summary.json](summary.json).

## Matched optimization and preservation

Each arm trains the same four existing speech readout sections, with the first body layer, ancestor, prefix/query/motor paths and adapters frozen; attention adapters remain disabled. Eight gradient tensors comprise 141,632 effective trainable parameters. There is no architecture change.

Both arms use CPU, two threads, optimizer seed 20261012, disabled dropout, 2,048 steps and batches of 16 rehearsal plus 16 paired contrast responses: 65,536 response presentations per arm. Every rehearsal and contrast row is sampled. AdamW uses fixed rates of 0.0003 for the decoder, 0.003 for numerical/body readouts and 0.0001 for word features, with gradient clipping at 1. Selection is the final step only, without interim development selection or candidate reselection. Optimization takes 118.87 seconds for gold and 115.91 seconds for generated histories, under the frozen 900-second ceiling per arm.

Frozen hidden-state caches are valid under these frozen paths. Live/cache loss and all eight gradients match within recorded tolerances before and after optimization. Additional saved-checkpoint checks use full nonempty-context cache batches with history lengths 30–115 tokens. Frozen parameter digests, 28 raw-language losses, 24 motor cases and 54 preserved payload tensors/protocol buffers are exact. Reloaded checkpoints reproduce all 15 checked development turns per candidate. See [checkpoint-verification.json](checkpoint-verification.json), [cache-receipts.json](cache-receipts.json) and the two training receipts.

The sequential fixed 16-response teacher-hidden forward medians are 737.91 ms parent, 716.50 ms gold and 709.72 ms generated-history candidate on this host with two CPU threads. Architecture and frozen forward paths are identical; these differences are timing noise, not an established speedup or a four-core laptop gameplay measurement. Cache preparation overlapped tests and is not a latency benchmark.

## Error and retention evidence

| Question kind | Total | Parent fresh | Gold fresh | Generated fresh | Parent cold | Gold cold | Generated cold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clarify | 16 | 8 | 7 | 7 | 6 | 5 | 6 |
| Greeting | 48 | 45 | 46 | 48 | 48 | 48 | 48 |
| Happened | 16 | 13 | 14 | 12 | 9 | 9 | 7 |
| Hungry | 24 | 11 | 12 | 14 | 11 | 7 | 11 |
| Need | 11 | 6 | 6 | 7 | 6 | 6 | 6 |
| See | 16 | 15 | 15 | 16 | 15 | 16 | 16 |
| Sleepy | 7 | 4 | 4 | 4 | 5 | 6 | 5 |
| State | 38 | 37 | 37 | 37 | 38 | 36 | 37 |
| Thanks | 16 | 16 | 15 | 16 | 16 | 16 | 16 |
| Tried | 16 | 6 | 13 | 12 | 5 | 5 | 7 |
| Why | 32 | 25 | 25 | 27 | 25 | 31 | 31 |

Generated histories rescue 11 gold-arm fresh errors and harm five gold-arm successes, net six additional correct turns. These are paired-world score differences; generated histories diverge after the first turn, so they are not identical-prefix causal interventions. Both arms add contrasts; their common gains over the parent cannot be uniquely attributed to generated-history exposure. There is one optimizer seed and one final candidate per arm, without a significance or generalization claim beyond these fixtures.

The generated-history candidate's five original retention errors are:

| Seed | Question | Expected | Generated |
| --- | --- | --- | --- |
| 15012 | Why though? | Because I am hungry. | Because I am curious. |
| 15014 | Do you want food? | Yes. | No. |
| 15021 | Do you want food? | Yes. | No. |
| 15021 | Why though? | Because I am hungry. | I am not hungry. |
| 15021 | Why though? | Because I am sleepy. | I am not sleepy. |

Scores use the unchanged canonical matcher. These are retention failures, not corrected by rescoring.

Post-hoc complete teacher-forced response-plus-EOS training fit is high: gold fits 1,340/1,342 rehearsal and 2,695/2,737 gold contrasts; the generated-history child fits 1,341/1,342 rehearsal and 2,711/2,737 own contrasts. Parent fits 1,316/1,342 rehearsal and 1,704/2,737 own contrasts. This is training-only teacher forcing, not free generation or held-out acceptance. Near-perfect selected rehearsal fit does not guarantee original dialogue retention. Full cross-arm fit is in [training-fit.json](training-fit.json).

## Supplemental wording-path oracle

After final scores, Codex froze `149e09e` before an all-turn conditional probe using the existing wording-path helper: all 240 consumed development turns, including 200 positives and 40 errors, four arms and 960 generations. Fixture kind chooses a familiar question phrase. Previous questions, observations, memories and history remain fixed; the probe selectively replaces current transcript text, current word features, or both. This is an oracle using known fixture kinds, not a deployable question mapper.

| Conditional arm | Correct /240 | Rescued errors /40 | Harmed positives /200 |
| --- | ---: | ---: | ---: |
| Original | 200 | 0 | 0 |
| Both familiar | 226 | 33 | 7 |
| Familiar word features only | 219 | 29 | 10 |
| Familiar transcript text only | 207 | 13 | 6 |

Baseline reproduces the complete archived population exactly. Feature-only keeps transcript IDs exact; text-only keeps current/previous feature hashes exact. Checkpoint hashes and path-separation assertions pass. The feature-only result establishes conditional wording sensitivity in this input path. Harm to positives rules out treating the substitution as a safe runtime workaround. Artificially mismatched paths and fixture-kind knowledge prevent interpreting these counts as episode acceptance, a layer localization or proof that a larger model is necessary. See [word-probe-receipt.json](word-probe-receipt.json).

## Validation, provenance and next step

Final offline CPU suite: **405 passed, four existing expected failures, 54.17 seconds**; focused tests: 15 passed. No code change followed those checks. [validation.json](validation.json) records the log hash and unchanged gates. Receipt scripts reconstruct summaries and replay/gradient checks from local run artifacts; raw runs, caches and checkpoints remain local. [artifact-sha256.json](artifact-sha256.json) binds the plans and evidence files.

Gemini `gemini-3.8-flash-medium` drafted a generic JSON duplicate/contradiction checker and synthetic tests only; verified SUCCESS with zero tool calls. No private project source, corpus or transcripts were exported. Codex reviewed the helper, corrected the test import, implemented the active-tensor audit and experiment, and executed all scientific checks. [gemini-receipt.json](gemini-receipt.json) records the bounded delegation.

Checkpoint SHA-256 values:

- Parent: `e3b0390a9fc6c22638f7a2bf970ec21262ed3c6190d9dc206a06000e2d38cbd4`
- Gold: `6d3c6d8f2b2a574391c804e95cf0c6956144078bfa5d781635e499e6314253cb`
- Generated histories: `62387f881271ddf45d7cf3c2284d95d1a18e48bbb0fb3513a0e9655d81d461d4`

Preserve both candidates and the parent rollback. Reserved seeds 22000–22063 remain unevaluated and hash unchanged; installed MCP/default care is untouched. All owned experiment jobs are finished.

The next bounded question is whether frozen ancestor contextual question encoding improves the current averaged word-feature representation at acceptable CPU cost. Start with a CPU preflight, then freeze a matched information/shape/supervision/budget comparison with fresh development worlds and wording plus stronger original retention anchors. The oracle does not establish that contextual encoding will work or that the existing representation is fundamentally incapable. Additional blind training on near-perfect selected training fit is not the decisive next test.
