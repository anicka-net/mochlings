# Why observation/transcript input factorial — 19 October 2026

Completed, protocol/selection/driver/audit frozen **cffe38c** before generation.
All 368 draws and audit checks passed. No training or runtime/model change.

## Question and fixed selection

The supporting-row study generates all 40 training answers correctly while
represented new question-pair conditions can fail. Do differences in the
physical observation, transcript context, or their interaction contribute?
Numerical current/previous question vectors are identical in these matched
conditions. Hash differences alone do not establish causation.

Keep every supported case/wording pair from the preceding source profile:
**23 pairs**, spanning 13 new physical Why cases and 17 distinct source rows.
Choose the minimum `(source path, row index)` from every supporting row for each
pair, independent of generation performance. Match exact current question,
previous question, authored target and hunger/fatigue threshold flags. Include
all four familiar new-case Why errors and all 19 supported successes for each
head. Nine other familiar case/wording conditions have no exact supporting row;
they are outside this matched comparison, not counted as failures or removed
from the preceding full-cohort reports.

For each pair and head, cross the **whole structured observation** and the
**whole tokenized transcript context**. S denotes source, N denotes new case:

- SS: source observation and exact stored source tokens.
- NN: new observation and exact previously generated new-case history tokens.
- SN: source observation, new-case transcript.
- NS: new observation, source transcript.

Current/previous numerical query features remain identical across all cells.
Stored memories are empty. SS uses its original source seed; other cells use
the new-case seed. Greedy eval-mode decoding removes sampling variation; both
baseline cells must reproduce prior raw/token/first-input captures exactly.
No labels or task IDs enter model inputs. Matching on authored labels is an
explicit offline diagnostic selection, not an acceptable runtime lookup.
Source transcripts contain authored training histories; new transcripts retain
actual model replies. Their difference is broader than history length alone.

All 92 baseline calls precede 92 mixed-input calls. All 184 cells repeat from
clean loaders: 368 total, six unchanged parameter digests. CPU2 greedy decoding,
16-token cap, 128-token context, 180-second total cap, no retries. Capture actual
raw/tokens/first inputs; verify sensory hashes follow the assigned observation
and numerical query hashes stay fixed. No internal activation is transplanted.
The independent audit reconstructs selection and inputs and rejects five
corrupted records.

## Results

Accepted Why replies out of 23 fixed pairs:

| Head | SS | NN | SN: source observation | NS: source transcript |
| --- | ---: | ---: | ---: | ---: |
| Starting | 23 | 19 | 20 | 22 |
| Coverage | 23 | 19 | 19 | 22 |

Against NN, source transcript NS rescues **three errors with zero harms** for
both heads. Source observation SN rescues two but harms one starting success
and two coverage successes. No best-cell-per-case score replaces these fixed
conditions. Paired counts are in `summary.json`.

Both heads have the same four NN failures:

| Wording / seed / turn | Authored target | SN reply | NS reply |
| --- | --- | --- | --- |
| Familiar 1 /94005 /3 | Because I am hungry. | Because I am sleepy. | Because I am hungry. |
| Familiar 1 /94020 /1 | Because I am sleepy. | Because I am sleepy. | Because I am sleepy. |
| Familiar 2 /94011 /4 | I am not sleepy. | Because I am not sleepy. | I am not sleepy. |
| Familiar 2 /94023 /2 | Because I am sleepy. | Because I am sleepy. | Because I am curious. |

The last case is restored by changing the observation but not by changing the
transcript. Some local errors depend on observation/context interaction; the
result does not support attributing every failure solely to history.

**Rubric limit:** the unchanged primary alias grader rejects `Because I am not
sleepy.` for `I am not sleepy.`. That is a plausible equivalent negative
explanation, so its fixed-rubric failure should not be described as a proven
contradictory bodily claim. It remains scored incorrect here. Any prospective
alias/rubric extension needs its own complete positive/negative controls and
fresh evaluation; do not silently relax old gates or cherry-pick a semantic
rescore of these consumed cases.

All 92 controls and 184 clean-loader repeats exact. All 368 calls terminate with
EOS, no retry/cap hit. All bound source/checkpoint/reserved hashes unchanged.
**116.9447 seconds**, within cap. Parameters frozen on all six loads. See
`execution.json`, `validation.json`, `generation.log` and `audit.log`.
The 23 pairs repeat source rows and physical cases; they are not 23 independent
worlds or new confirmation episodes.

## Interpretation and next decision

Under this fixed source matching, transcript replacement recovers three observed
errors with the new physical observation unchanged. This is a causal effect of
that input replacement, not proof that longer history helps generally or that
source/gold histories are deployable. Replacing the whole observation also
changes outcomes and can introduce harms. Neither intervention identifies a
particular bodily scalar, sensory slot, hidden layer or unique mechanism.

The useful direction is jointly robust observation/context conditioning, with
success retention and clearer semantic evaluation. A larger backbone or more
optimization steps has no demonstrated necessity from these controls: the
existing heads fit supporting rows and recover many decisions under input
changes. Before another fit, prospectively isolate observable body variables
from other perceived cues in the observation-sensitive cases while retaining
success controls, and calibrate the negative-explanation rubric separately.
Any proposed training curriculum should counterbalance current/previous query,
physical/body conditions and dialogue context together, preserving all old
correct decisions and new whole-exchange/untouched confirmation gates.

This is conditional input-factorial evidence on now-consumed cases, not a new
runtime, blanket history filter, natural-language normalizer, autonomous-care
success or model promotion. The strongest whole-exchange evidence remains the
prior new-physical-seed familiar-wording comparison (21/24 complete exchanges).
Do not add conditional rescues to that count without executing new trajectories.

Protocol: `research/tasks/why-input-factorial-20261019.json`. Frozen driver and
independent audit: `run.py`, `verify.py` here. Raw attempts:
`runs/why-input-factorial-20261019/attempts.jsonl`. No new seed/phrase, training,
model/default/runtime/MCP/service/visual/GPU/paid/dependency/export or publication
change. 94000 consumed, 86000/87000 unscored, 22000 hash-only.

The package CPU suite passed after the first four studies: 504 passed,
4 existing xfailed, 1 unchanged visual-harness test deselected, 63.13 s. This
sixth study adds standalone research scripts/data; all 368 executed calls,
92 exact controls, 184 repeats and five-tamper audit provide its additional
verification. No further full-suite run is claimed.

Final package selection/copy/channel focused checks also pass: four tests; actual
output is in `focused-pytest.log`. All seven frozen input manifests (six studies
plus the capture repair) still match after completion. Project history links
cover all 86 tracked reports exactly once.
