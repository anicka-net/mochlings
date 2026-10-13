# Doubled question-readout training budget — 2026-10-13

Doubling optimization from 2,048 to 4,096 steps improves fresh dialogue modestly and restores warm greetings. Neither representation passes acceptance; original retention still fails, and cold accuracy does not improve. Keep the installed care model and parent rollback unchanged.

| Representation / steps | Fresh turns /240 | Complete exchanges /48 | Cold turns /240 | Warm Hi /48 | Original turns /120 | Original exchanges /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untouched parent | 194 | 12 | 189 | 48 | 120 | 24 |
| Embedding /2,048 | 193 | 17 | 202 | 46 | 111 | 19 |
| Embedding /4,096 | 201 | 19 | 202 | 48 | 112 | 20 |
| Contextual /2,048 | 192 | 17 | 203 | 44 | 105 | 17 |
| Contextual /4,096 | 203 | 21 | 197 | 48 | 110 | 18 |

At 4,096 steps, embeddings reach 83.75% fresh turns and 39.58% complete exchanges; contextual features reach 84.58% and 43.75%. Criteria remain 90% turns, 80% complete exchanges, greetings≥ 95% and every other kind≥ 80%; original 120/120+24/24, warm 48/48 and cold≥ 90% with each kind≥ 80%. Both final candidates fail fresh, original and cold gates. Warm greetings alone pass. No candidate is promoted and reserved evaluation remains closed.

## Frozen inputs and replay gate

Anna authorized this bounded doubled-budget test. Codex froze plan/source/test in **b8870cf** before fresh fixture generation or optimization. Parent remains `runs/speech-adapter-20261012/readout/candidate.pt`, SHA `e3b0390a9fc6c22638f7a2bf970ec21262ed3c6190d9dc206a06000e2d38cbd4`.

Architecture, rates, optimizer seed 20261013 and initialization are unchanged from the previous comparison. Both representations zero the existing word-conditioning matrix before training. Their data are the same 7,915 legitimate rehearsal rows and 2,737 gold-history contrasts; both use the exact frozen caches, validated by hashes and unchanged source/ancestor paths. Numeric observations, targets, hidden states, sensory features and schedules are shared; only question representation differs. No evaluation answers enter training.

The first 2,048 schedule entries exactly reproduce the previous indexed batches. Additional 2,048 entries use shared kind-balanced covering cycles, seed 20261114, on the same data. Each arm receives **131,072 response presentations**, doubling the previous 65,536, with 16 rehearsal+16 contrast responses per step. Every row is covered in each half. Dropout stays disabled; only the same four existing readout sections, 141,632 effective parameters, train. AdamW rates and gradient clipping are unchanged. This extends one deterministic trajectory; it is not a multi-seed result.

The earlier experiment did not save AdamW state. This run reconstructs it by replaying the original prefix, not by restarting the optimizer at the saved weights. Before step 2,049, **all 139 model-state tensors match** the archived endpoint exactly for both arms. Each complete 2,048-loss prefix also matches its archived trace exactly. Midpoint and final CPU optimizer states are now retained locally with hashes, alongside the model checkpoints. The tampering test detects altered weights and state shape. A mismatch would have blocked extension; none occurred. Replay receipts are embedded in [summary.json](summary.json).

Fresh development uses seeds 61000–61047 and 22 new phrasings, checked against prior phrase plans and training before freeze. Two proposed phrases were found in prior plans and replaced before the prospective commit or model calls. The frozen 22 phrases are disjoint. Both 2,048 references and 4,096 final endpoints are evaluated on this same new fixture, alongside the parent. Existing 60000 development is consumed and contributes no acceptance evidence here. The 61000 fixture is now consumed too. No model selection, interim development scoring or reselection occurs within training.

## Budget effects and error distribution

| Kind | Total | Embedding 2,048 | Embedding 4,096 | Contextual 2,048 | Contextual 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clarify | 16 | 4 | 5 | 2 | 2 |
| Greeting | 48 | 45 | 47 | 45 | 48 |
| Happened | 16 | 11 | 13 | 12 | 14 |
| Hungry | 23 | 17 | 19 | 18 | 22 |
| Need | 9 | 8 | 8 | 9 | 7 |
| See | 16 | 16 | 16 | 16 | 16 |
| Sleepy | 9 | 7 | 8 | 4 | 6 |
| State | 39 | 31 | 26 | 32 | 31 |
| Thanks | 16 | 15 | 16 | 16 | 16 |
| Tried | 16 | 13 | 15 | 15 | 15 |
| Why | 32 | 26 | 28 | 23 | 26 |

On fresh dialogue, additional steps rescue 18 embedding errors and harm 10 successes, net+8; contextual training rescues 17 and harms 6, net+11. Original retention changes by+1 embedding and+5 contextual, still eight and ten errors below the 120/120 requirement. Original canary scores of the 2,048 references reproduce the earlier 111/105 counts exactly.

Cold embedding gains seven predictions and loses seven, net zero. Cold contextual gains six and loses twelve, net−6. State questions illustrate the tradeoff: fresh embedding falls 31→26/39, while cold contextual falls 39→32/39. **Cold clarification is 0/16 at both budgets for both representations.** More training on the existing questions does not resolve that held-out wording gap.

These changes are paired-world counts. Earlier generated answers can diverge, so they are not identical-prefix causal interventions. The fixture has correlated turns within 48 worlds, one optimizer seed and one extension schedule. The 2-turn/2-exchange final advantage of contextual features over embeddings is descriptive, not established superiority. Different prior development wording had different score patterns; cross-fixture comparisons do not isolate training budget.

The canonical matcher is unchanged. [retention-errors.json](retention-errors.json) lists all final expected/generated original failures. Repeated checks on this fixed legacy canary establish retention failure; they are not fresh generalization evidence.

## Training fit and allocation decision

Complete teacher-forced response-plus-EOS fit on the same training rows:

| Representation | Rehearsal 2,048→4,096 | Contrast 2,048→4,096 |
| --- | --- | --- |
| Embedding | 7,879→7,899 /7,915 (99.55→99.80%) | 2,716→2,725 /2,737 (99.23→99.56%) |
| Contextual | 7,813→7,884 /7,915 (98.71→99.61%) | 2,642→2,707 /2,737 (96.53→98.90%) |

This is post-hoc training fit, not free-generation or held-out acceptance. Additional optimization does close part of the contextual fitting gap, and fresh scores rise, so the budget increase has measurable value. However, nearly complete training fit coexists with substantial fresh, cold and retention failures. Two endpoints do not prove convergence or an absolute capacity ceiling. They also do not establish that another blind doubling will repair the remaining errors. Full scores are in [training-fit-comparison.json](training-fit-comparison.json).

Total optimizer time is 246.38 seconds for embeddings and 271.68 seconds for contextual features, including midpoint verification/optimizer-state saving, below the 900-second ceiling per arm. No parameters or per-forward inference modules are added by extra optimization. Actual generated-turn duration can still change with response length, errors and host load; a constant architecture is not a guarantee of constant complete-response latency. No GPU or paid compute was used.

The next discriminating comparison should isolate **initialization**: preserve the parent's learned embedding-word conditioner versus zeroing it, using the same existing data, rates and 2,048 schedule, and evaluate against the archived neutralized 2,048 control on fresh development wording/worlds. Both current arms remove a previously trained word matrix, so they spend part of their budget relearning an existing useful path. Whether that causes the retention/generalization tradeoff is untested; broader rehearsal and later weight changes could also contribute. A matched ablation can test it without enlarging the model or inference cost.

Hold automatic step escalation while testing this mechanism. If preserving initialization does not help, separate numerical/body-readout interference from question-wording coverage with matched controls before changing architecture. A larger backbone still needs its own quality hypothesis, CPU/memory preflight and owner decision. This experiment does not show that one is necessary.

## Integrity and artifacts

Both final candidates preserve frozen parameter digests, all 28 raw ancestral language losses,24 matched-input motor cases and 54 payload tensors/protocol buffers exactly. Direct/cache loss and all eight trainable gradients match after optimization. Independent serialized checks reproduce 15 development turns per final candidate and verify loss/gradients on nonempty-context batches. [checkpoint-verification.json](checkpoint-verification.json) contains those checks and training fit.

Contextual checkpoints require the explicit experimental contextual-feature wrapper. Metadata marks the feature mode and loader requirement; using the normal embedding runtime would supply the wrong representation. Installed runtime/default care, MCP process configuration and parent rollback remain unchanged. Existing frozen caches and source are preserved; immutable reuse is by hash-bound symlink, without editing earlier runs.

Final offline CPU suite: **410 passed, four existing expected failures, 46.22 seconds**, no skips or warnings. [validation.json](validation.json) records the test-log hash. Tests finished before isolated model evaluation/training. No source change followed the suite. Fixed hidden-forward timing excludes the question encoder; generated lengths and shared-host conditions prevent treating differing generation times as a matched full-runtime performance conclusion. This is not four-core laptop acceptance.

Final checkpoint SHA-256:

- Embedding: `82b7d1b55811c5510643fd802096d53542b095c94872735a9312efb675995111`
- Contextual: `683a28937002fe3d14f2c9e4c466fa5f75381e33f25b2c3163697ea94cdc2327`

Plan, source, replay, optimizer, raw transcript and receipt hashes are bound in [artifact-sha 256.json](artifact-sha 256.json). Full local evidence is under `runs/question-budget-20261013/`. Codex implemented, executed and verified this comparison with existing reviewed helpers; no new delegation or private-data export occurred. Reserved 22000–22063 remains hash-identical and unevaluated. All owned jobs are finished, and neither model is promoted.
