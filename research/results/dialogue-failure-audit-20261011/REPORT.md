# Development dialogue failure diagnosis — 2026-10-11

Completed development-only isolation. Changing current questions to familiar training wording improved strict target matches from 192/240 to 231/240. Correcting previous replies alone scored 189/240. On these fixtures, current wording is a stronger measured bottleneck than erroneous preceding replies. This does not establish a general model capability limit or successful new conversation acceptance.

## Frozen method

Plan: ../../tasks/dialogue-failure-audit-20261011.json, saved before new generations.
Selected existing speech checkpoint SHA 4ee35c0afde43dafae529c5f6322de68a9b50ebb28f16c22dc1ff8416a98e061.
All 48 already-consumed development worlds 21000..21047, five turns each.
No reserved data was opened or evaluated; 22000..22063 remains reserved.

Four arms use identical stored observations and explicit retrieved memories, CPU inference with two threads, greedy generation and the existing 16-token response limit. Baseline reconstructs complete exchanges from its own reproduced replies. The other arms replay independent turns using archived generated or authored correct preceding replies. Only the current question changes in the familiar-wording arms, using the first declared training phrase for that kind. All preceding questions and previous_question metadata remain original, including unfamiliar wording. These are controlled conditional predictions, not newly executed physical-world episodes.

Reconstruction appends each question and each reply as separate tokenizer calls with the original 128-token rolling cap. Actual input token IDs and combined input digests are retained in raw artifacts. All 240 baseline replies and the 48 failures reproduce exactly. Every repeated equal input digest produces the same reply. The detached live memory bank is restored after replay, including exceptions; empty stored retrievals remain empty.

## Measured comparison

| Arm | Correct turns | Rescued vs baseline | Harmed vs baseline | All-five-correct groups |
|---|---:|---:|---:|---:|
| generated_history | 192/240 | 0 | 0 | 16/48 |
| gold_history | 189/240 | 2 | 5 | 16/48 |
| familiar_question | 231/240 | 44 | 5 | 40/48 |
| gold_history_familiar_question | 234/240 | 43 | 1 | 43/48 |

Only baseline groups represent reproduced complete exchanges. Conditional groups combine independently replayed answers and cannot be treated as episode acceptance. Gold history changes the actual input in 71/240 turns; remaining turns are no-op controls. Familiar wording changes it in 240/240 turns.

| Kind | Generated history | Gold history | Familiar wording | Both |
|---|---:|---:|---:|---:|
| clarify | 12/16 | 12/16 | 16/16 | 16/16 |
| greeting | 47/48 | 47/48 | 48/48 | 48/48 |
| happened | 16/16 | 16/16 | 14/16 | 15/16 |
| hungry | 21/24 | 21/24 | 24/24 | 24/24 |
| need | 6/8 | 6/8 | 7/8 | 7/8 |
| see | 15/16 | 15/16 | 16/16 | 16/16 |
| sleepy | 8/8 | 8/8 | 8/8 | 8/8 |
| state | 29/40 | 28/40 | 39/40 | 39/40 |
| thanks | 14/16 | 14/16 | 15/16 | 15/16 |
| tried | 10/16 | 10/16 | 15/16 | 16/16 |
| why | 14/32 | 12/32 | 29/32 | 30/32 |

Familiar wording rescues 44 baseline failures while introducing five others. It improves contextual reasons from 14/32 to 29/32. A familiar-question control uses information the model already saw in training; this establishes wording sensitivity rather than held-out generalization. Gold history alone rescues two turns and harms five, so simply replacing erroneous replies does not account for the dominant deficit in this test.

## Transcript inspection and scoring limits

All 48 baseline failures are retained in FAILURE-TABLE.md and FAILURES.json, with the four outputs, targets and assistant annotations. Codex inspected these retrospectively; they are neither human judgments nor independent model grading. Mechanical scoring remains unchanged.

The baseline error distribution is reason 18, state 11, attempted action 6, clarification 4, hunger 3, thanks 2, need 2, visible cue 1 and greeting 1. Nine state answers request a compatible activity rather than explicitly reporting the requested state. Two action answers report the actual outcome instead of naming the action. One reason gives a plausible alternative explanation. Such indirect replies can be relevant while failing the existing equivalence matcher. Two hunger questions use "Could you eat a bite?", which can ask capacity or willingness rather than the threshold used by the authored Yes/No target. These are rubric/fixture limitations; no scores were retroactively relaxed.

Two answers explicitly claim a past push where the fixture records no interaction. Another states a desire to eat instead of the recorded past attempt. Numerous reason questions receive a greeting, thanks, clarification or object description. These failures warrant correction even if some indirect replies are accepted manually. Full annotation counts: {'meaning_mismatch': 31, 'indirect_state_response': 9, 'question_target_ambiguity': 2, 'alternate_reason': 1, 'intention_instead_of_attempt': 1, 'indirect_action_response': 2, 'unsupported_past_action': 2}.

## Next discriminating repair

Prepare a small training contrast set that distinguishes state, request, reason, attempted action and experienced outcome at identical available observations/history. Use multiple unambiguous paraphrases for each intent, and multiple prior-question phrasings for reason answers. Avoid treating capacity/willingness wording as a uniquely physiological question. Preserve the old failed development fixtures as diagnostics; do not train on their exact held-out questions or consume reserved 22000..22063 for tuning.

Before optimizing, declare a new development wording/world split with the same meaning coverage and fixed scoring. Measure wording invariance at matched snapshots, then complete generated exchanges, then frozen-candidate reserved acceptance and closed-loop care. The control scores do not justify a runtime paraphrase mapper, simulator-authored answers, forced replies or a model replacement. No new training or repair is claimed here.

## Delegation and executed verification

Gemini Flash 3.8 medium drafted generic replay/validation/comparison helpers and synthetic tests. Model identity and zero tool calls were verified in the event log. It received only a generic 2,943-character schema/specification; no repository source, actual experiment data, archived transcripts or checkpoint paths/hashes were transmitted. The first launch failed on sandbox sockets/log writes. An escalation carrying the original source/transcript task was rejected by automatic approval review and never executed; the reviewed generic task ran from /tmp through approved escalation.

Codex reviewed and integrated the code, corrected list-level memory decoding and first-turn previous_question serialization, wrote the local experiment runner, ran all 960 generations, and inspected the actual results. Focused CPU checks: 18 passed in 4.36s, covering the audit and existing broader-data preparation. Positive/negative matcher checks, corrupted checkpoint hash rejection, seed/target validation, separate tokenizer segments, bounded context, explicit empty memories, per-item memory decoding, duplicate/coverage rejection and bank restoration passed. The checkpoint SHA remains unchanged. No runtime code, installed MCP, frozen Stage A asset, GPU job or live service was changed.

Source and raw-result hashes are in VALIDATION.json; delegation receipt is GEMINI-PROVENANCE.json. Raw per-turn observations are referenced through the original fixtures; generated replies and actual input token IDs are in runs/dialogue-failure-audit-20261011/replay. Reproduce with:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python -m mochi.experiments.terrarium_dialogue_diagnosis --plan research/tasks/dialogue-failure-audit-20261011.json --output runs/NEW-AUDIT-DIRECTORY
```
