# Familiar-question exchanges on new physical seeds — 19 October 2026

Completed comparison, frozen at **7e143e7** before speech scoring. A capture
mistake caused the initial independent audit to fail; a separately frozen
134-call evidence repair and corrected audit subsequently passed. Original
outputs, source, protocol and failed audit remain intact. No training/promotion.

## Question and method

The earlier cold replays show large wording effects and one successful fixed
shape/colour question. Does familiar wording also help complete generated
exchanges on new physical seeds, with actual replies retained as history?
Competing explanations include transfer beyond the old snapshots, effects that
vanish with accumulated history, and task/rubric or corpus associations.

Use 24 newly constructed physical seeds **94000..94023**, absent from the five
current training-row sources and the consumed 92000 fixture. Eight body, eight
experience and eight clarification episodes, each five turns. Construct and
hash the fixture before speech scoring, using the existing deterministic
builder. Body drives, visible shapes/colours and prescribed action outcomes
supply authored labels. This is generated dialogue over stored physical
snapshots; the model does not autonomously generate these world trajectories.

Compare three fixed wording conditions on the same physical evidence:
original wording (the 22 already consumed 92000 question strings) and two
training-frequency-selected phrase sets. The description questions use both
previously frozen explicit shape/colour variants. Other intents use the two
ranks from the earlier full-cohort replay. Selection of the description pair
precedes its first study; its rank-2 success was known before this new-world
protocol. Both ranks remain in this comparison, without per-case selection.

At each turn retain the model's actual generated replies and update the actual
previous-question features. No gold reply replaces a generated history. Brain
inputs receive observations and words, without task-type or answer annotations.
The fixture author uses type annotations to assign experimental questions;
this is not a runtime intent router or an unfamiliar-language evaluation.

First reproduce all 480 archived complete-exchange original turns on consumed
92000, then score 720 new-world turns (24 episodes × 5 turns × 3 conditions ×
2 heads). Repeat all three conditions on the first three new episodes from
clean loaders: 90 calls. Six frozen-head loads, CPU2 greedy decoding, 16-token
cap, 128-token context, 600-second total cap, no retries or adaptive phrases.
Both original research heads are unchanged (`eeff7dd7`, `c520b423`).

## Results

| Head | Original turns /120 | Familiar 1 | Familiar 2 | Original complete /24 | Familiar 1 | Familiar 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting | 88 | 116 | 117 | 1 | 20 | 21 |
| Coverage | 92 | 116 | 117 | 4 | 20 | 21 |

Relative to original, starting familiar 1 rescues 31 turns and harms 3; familiar
2 rescues 30 and harms 1. Coverage rescues/harms are 27/3 and 26/1. Complete
exchange rescues are 19/20 starting and 16/17 coverage, with zero original
complete exchanges lost. Improved whole-exchange counts do not erase the turn
harms or the remaining failed exchanges. No gate was relaxed or model accepted.

Both heads produce **identical parsed replies** under each familiar phrase set
across all 120 turns. Original replies differ at nine turns. Both familiar
conditions have 8/8 descriptions and 14/16 Why replies. Familiar 1 also misses
two unattempted-action replies; familiar 2 misses one unknown-outcome reply.
Every other type is perfect under either familiar set. Exact by-type counts,
paired gains/losses and unique inputs are in `summary.json`. All 120 input
digests in each head/condition are unique; conditions remain paired on the same
24 worlds, not independent samples.

Remaining failures, the same in both heads:

| Condition | Seed / turn | Reply | Authored target |
| --- | --- | --- | --- |
| Familiar 1 | 94005 /3 | Because I am sleepy. | Because I am hungry. |
| Familiar 1 | 94009 /3 | I do not know yet. | Not yet. |
| Familiar 1 | 94020 /1 | Because I am hungry. | Because I am sleepy. |
| Familiar 1 | 94021 /3 | I do not know yet. | Not yet. |
| Familiar 2 | 94011 /4 | Because I am hungry. | I am not sleepy. |
| Familiar 2 | 94021 /4 | It moved. | I do not know yet. |
| Familiar 2 | 94023 /2 | Because I am curious. | Because I am sleepy. |

The fixed grader distinguishes an attempted-action question from an outcome
question; `I do not know yet.` is not silently accepted as `Not yet.`. Raw
outputs remain available for assessing that rubric separately. Why labels are
fixture-authored; they are not a certificate of the model's reasoning process.

## Instrumentation failure and versioned repair

The first independent audit correctly rejected the run: memory-bearing calls
had empty capture lists. The runner's patch installed `project`, the original
bound method, where it intended `projected`, the recording wrapper. The wrapper
around generation still checked every explicit Engram argument, and native
generation consumed those memories. The missing field was projection evidence;
we did not infer that solely from reply success.

Preserve all 1,290 original records byte-for-byte and the initial audit traceback
(`initial-audit-failed.log`). Freeze repair protocol/driver/audit **44129ce**.
Replay **every 120 memory-bearing original call**, plus the first empty-memory
call in each phase/head/condition group (14 controls), selected by memory
presence rather than output success. Reconstruct the exact prefix from actual
archived replies; same physical evidence, current/previous questions, seed and
frozen parameters. Correctly patch the projection wrapper.

All **134 replays** match the original raw reply, greedy tokens, first hidden,
sensory and word tensors, input IDs and digest exactly. All 120 nonempty
projection calls capture the expected actual Engram list and embedding/mask
hashes; 14 empty controls invoke no projection. The corrected independent audit
checks all 1,290 original rows, all supplemental rows, complete append-by-append
rolling prefixes, all memory-bearing condition/head/repeat invariants and five
corrupted-record rejections. Original record fields are not backfilled or
rewritten. See `audit-v2.log`, `validation.json`, and the sibling
`familiar-memory-audit-20261019/` source and receipts. The original v1 runner and
verifier stay frozen as evidence; they are not a template for new capture code.

Original execution: **280.5819 s**, 1,290 calls, all EOS, no retries/cap hits;
all 480 prior parsed controls and 90 clean-loader repeats exact. Historical
warm archives lack raw/token captures; only the new prospective repeats claim
raw/token identity. Supplemental repair: **44.4416 s**, 134 exact replays,
within its 120-second cap. Parameter/file/reserved hashes remain unchanged.

## Interpretation and next decision

This establishes a large familiar-wording effect in complete generated exchanges
on new physical seeds under the existing fixture generator. It is stronger than
the preceding consumed single-turn diagnosis. Wording and physical-seed transfer
remain separate: the new worlds use known question strings, prescribed physical
outcomes and authored labels. It does not meet unfamiliar-conversation, arbitrary
reference, autonomous-care or release acceptance. Pointed targets in experience
fixtures are also moved nearest; this study does not isolate pointer binding.

The lack of head differences under familiar wording and the preceding added
training fit do not support simply increasing optimizer budget as the next fix.
Test the remaining Why cases under full versus immediately preceding-pair
history, retaining both current/previous questions and actual preceding reply.
Include all 16 Why cases and all three wording conditions, not just failures.
The separately frozen description-channel factorial also tests which query
input path accounts for its earlier recovery. These support a later jointly
balanced wording/history curriculum, not alternating isolated class patches.

## Evidence and boundaries

- `research/tasks/familiar-exchanges-20261019.json` and sibling `prepare.py`.
- `mochi/experiments/terrarium_familiar_exchanges.py` (frozen v1 instrumentation).
- `research/tasks/familiar-memory-audit-20261019.json` and sibling repair driver.
- Corrected audit: `research/results/familiar-memory-audit-20261019/verify.py`.
- Local original/supplemental attempts: `runs/familiar-exchanges-20261019/` and
  `runs/familiar-memory-audit-20261019/`.

94000..94023 is now consumed. 86000/87000 remain unscored; 22000 hash-only.
No training, new controller, default/optional-release change, GPU/paid call,
dependency, MCP/service/visual mutation, export or public publication.
The fixture-transformation test passed before scoring (3.37 seconds).

## Combined regression validation

After all four studies and the versioned memory-capture repair: **504 passed,
4 existing xfailed, 1 unchanged visual-harness test deselected in 63.13 s**.
Command: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q -k
'not test_visual_harness'`. No heavy generation ran concurrently.
Actual output: `research/results/why-local-history-20261019/final-pytest.log`.
The unchanged real Godot screenshot and pointer/framing checks passed on
canonical main during the preceding integration; no visual/runtime files changed.
