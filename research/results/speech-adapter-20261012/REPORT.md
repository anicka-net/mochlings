# Matched speech-attention adapter pilot — 2026-10-12

The existing speech-only attention adapters showed no benefit over matched
readout continuation within this fixed CPU budget. Both finished at 174/240
fresh development turns. Neither passes the dialogue acceptance gates; neither
is promoted. This is a bounded negative result, not evidence that adapters or
the ancestral model cannot work at other budgets.

## Frozen method

Anna requested the next step and authorized Gemini implementation assistance.
Codex froze plan and source in `d0b6129` before optimizer steps. Gemini
Flash 3.8 medium supplied a generic integer sampling helper and synthetic tests;
Codex reviewed it and implemented, tested and executed the experiment. No private
source, examples or transcripts were sent to Gemini; its verified tool-call
count is zero. See `gemini-receipt.json`.

Both arms start from the same selected intent-contrast checkpoint (`ed1c40…406`)
and the same 7,915-row training pool. A frozen kind-balanced schedule supplies
256 batches of eight responses, 2,048 response presentations and 1,570 distinct
sampled rows. Both use identical batches, constant module learning rates,
AdamW, clipping at 1.0, disabled dropout, seed 20261012 and two CPU threads.
The final step is the only candidate; there is no interim development selection.
The wall ceiling is 1,800 seconds per arm. Readout-only trains 141,632 parameters;
attention adds the already implemented upper-two-layer rank-eight QKV adapters,
for 174,400. Equal supervision and step count do not mean equal FLOPs or
parameter count. Actual training took 97.68 and 126.95 seconds respectively.

All batches use live `hidden_targets` forward passes and backpropagation. The old
detached hidden cache would be invalid with trainable attention adapters and is
not used in either arm. Preflight reproduced identical zero-adapter hidden states
and loss, and verified nonzero gradients to both adapter output matrices.

Fresh development uses seeds 41000–41047 and 22 new question phrasings, disjoint
from prior declared wording and actual training questions. Five-turn evaluation
uses each arm's generated preceding replies, stored numerical observations and
explicit experienced-outcome memories. Scoring and gates are unchanged. The
original development set is consumed retention evidence. Cold controls contain
one question per fixture; absent-antecedent reasons target clarification. Warm
controls append `Hi!` after each actual generated exchange.

## Results

| Arm | Fresh turns | Complete exchanges | Cold turns | Warm Hi | Original turns |
|---|---:|---:|---:|---:|---:|
| Parent | 178/240 (74.17%) | 9/48 | 161/240 | 46/48 | 120/120 |
| Readout continuation | 174/240 (72.50%) | 11/48 | 167/240 | 46/48 | 120/120 |
| Readout + attention | 174/240 (72.50%) | 10/48 | 166/240 | 46/48 | 120/120 |

Required fresh turn/exchange rates are 90%/80%, with greeting ≥95% and each
other kind ≥80%. Both candidates fail fresh overall, exchange and several kind
gates, cold overall/kind gates, and the 48/48 warm greeting gate. All original
24 exchanges remain complete. Full kind counts and gate booleans are in
`summary.json`; these 240 turns are correlated within 48 worlds, not 240
independent trials. The earlier 85% development score used different wording and
worlds and is not a directly comparable baseline here.

Relative to readout-only, attention rescues two turn scores and harms two. One
rescue answers the body state, one names the visible yellow star. One harm
answers a sleepiness reason with a hunger denial; another reports the failed
eating outcome instead of the requested attempted action. Generated histories
can diverge, so these are paired-world score differences, not identical-prefix
causal effects. Both trained arms' warm errors are replies of “You are welcome.”
to `Hi!` at seeds 41008 and 41032. The current greeting is familiar training
wording, which makes history/previous-question interference a useful next
controlled diagnostic.

## Integrity and CPU cost

Both arms preserve every frozen parameter, all 28 raw ancestral language losses
exactly, the frozen body classifier and speech protocol flags, and 24 sampled
motor-output cases. Checkpoint checks preserve 54 tensors for readout-only and
49 outside the intentionally trainable adapters for attention. Reloading each
saved candidate reproduces 15 checked generated turns exactly. After training,
disabling the adapters changes speech hidden states (maximum sampled absolute
difference 0.01773) while raw ancestral and motor logits remain exact; temporary
hooks are removed. This verifies the intervention operated on the intended path,
not that it represents a particular semantic feature.

On the current Ryzen 7 PRO 4750G host, with two threads and sequential arms,
median fixed-input speech hidden forward times for the same eight-response batch
are 346 ms readout-only and 334 ms attention (ratio 0.966, below the 1.25 ceiling).
Small timing differences do not establish a speedup. Median generated turn times
on 15 training-fixture turns are 202/197 ms, with potentially different generated
lengths. These are local measurements, not a four-core laptop deployment claim.
Environment, preflight and artifact hashes are recorded beside this report.

The existing 22000–22063 reserved set remains byte-identical and unevaluated.
No runtime/MCP change, care rollout, motor training, GPU use or publication took
place. The installed care model and previous experimental parent remain intact.

## Next bounded question

Before more optimization, freeze retrospective replay controls for the new
failures, especially the warm greetings: independently vary previous-question
features and generated transcript history at fixed observation, memories and
current question. Determine whether interference is attributable to the separate
word-feature path or the speech-context path. This development set is now
consumed; any later acceptance experiment needs new development wording/worlds.
The single-seed, short-budget pilot does not justify a larger-backbone necessity
claim or automatically justify a longer adapter sweep.

## Reproduction and validation

Use `python -m mochi.experiments.terrarium_speech_adapter` with `prepare`,
`preflight`, `baseline`, and `run --arm readout|attention` in a fresh checkout
with the original input artifacts restored and an empty output run location.
Preparation now refuses to overwrite existing evidence and creates its output
directory. Source/sampler fingerprints were recorded manually before optimization;
preparation now records these and the source snapshot automatically. These
post-experiment packaging fixes do not alter optimization/evaluation.
The executed runner snapshot is preserved locally as `executed-source.py`,
hash-bound to the original manifest and source commit `d0b6129`. The frozen plan and local manifest bind parent/data/schedule/source
hashes. `summarize.py` recomputes counts and gates; `verify_checkpoints.py` checks
serialized replay and adapter isolation. Raw checkpoints and transcripts remain
local under `runs/speech-adapter-20261012/`.

Focused CPU checks: 28 passed; final evidence-preservation/fingerprint checks: 7 passed.
Full final offline CPU suite: **385 passed, 4 existing expected failures** in
46.76 seconds. Receipt and log digest: `validation.json`.
