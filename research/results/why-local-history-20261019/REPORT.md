# Why: preceding-pair versus full dialogue history — 19 October 2026

Completed conditional replay, frozen **6f6e8b2** before generation. All 384 draws
and independent audit passed. No training, runtime history filter or promotion.

## Question and method

The new-world exchange study retains two Why errors per familiar phrase set.
Does irrelevant earlier dialogue contribute, or do errors persist with the
immediately relevant question/reply intact? Other possibilities include current
wording effects and authored-target ambiguity after an incorrect prior reply.

Keep **all 16 Why cases** from the now-consumed 94000..94023 fixture, all three
wording conditions and both research heads. First reproduce all 96 full-history
calls from the previous study, including raw output, tokens and first-input
hashes. Then remove only turns earlier than the immediately preceding question
and actual generated reply: 96 interventions. Current question, previous-question
features, observation, body, memories, seed and authored target stay fixed.
Neither previous reply nor previous question is replaced with a gold answer.

The first Why in a two-turn prefix is an identity control. All 192
case/head/wording/history combinations repeat from clean loaders. Greedy CPU2,
16-token cap, 128-token context, 240-second total cap, no retries or new phrases,
seeds or training. All stored Why memories are empty. The audit independently
reconstructs append-by-append token histories and their digests, checks unchanged
sensory/word features and six frozen parameter digests, and rejects five
corrupted records. Positive/negative fixed-alias controls precede generation.

## Results

Correct Why replies out of 16. Rescues/harms compare the same cases under local
versus full history, without selecting the better prefix per case.

| Head | Wording | Full | Local pair | Rescues | Harms |
| --- | --- | ---: | ---: | ---: | ---: |
| Starting | Original | 9 | 12 | 4 | 1 |
| Coverage | Original | 10 | 12 | 3 | 1 |
| Starting | Familiar 1 | 14 | 15 | 1 | 0 |
| Coverage | Familiar 1 | 14 | 15 | 1 | 0 |
| Starting | Familiar 2 | 14 | 15 | 1 | 0 |
| Coverage | Familiar 2 | 14 | 15 | 1 | 0 |

Both heads rescue familiar-1 seed 94005/turn 3 (`Because I am hungry.`) and
familiar-2 seed 94011/turn 4 (`I am not sleepy.`). They still fail familiar-1
94020/turn 1 after a state question, saying hungry instead of sleepy; and
familiar-2 94023/turn 2 after a need question, saying curious instead of sleepy.
The immediately preceding reply was correct in **all 16 familiar cases**, so
those remaining errors are not explained by a wrong preceding answer.

Original wording loses a previously correct hungry explanation at 94014/turn 4
in both heads, becoming `Which one?`. For original wording the preceding reply
was correct in only 12/16 starting and 11/16 coverage cases. Restricted to those
subsets, starting improves 6→9 and coverage 7→8 correct. Retain that distinction:
a fixture-authored explanation target need not justify an already wrong reply.
Full per-case changes are in `changes.json`; aggregate counts in `summary.json`.

All 96 raw/token/input controls and 192 clean-loader repeats exact. Sensory and
current/previous word tensors remain unchanged; the altered factor is older
transcript history. All 384 calls terminate with EOS, no retry/cap hit. Bound
source/input and reserved hashes unchanged. **126.3137 seconds**, within cap.
See `execution.json`, `validation.json` and logs. Counts are paired repeated
prefixes, not independent populations or an unfamiliar-language success rate.

## Interpretation and next decision

Older transcript history contributes to some observed Why errors under fixed
current/previous questions and physical state. Removing it helps each familiar
phrase set by one case without observed familiar-case harms here. It neither
repairs all Why cases nor provides a universal runtime history policy: original
wording introduces a new failure, and other intents/full exchanges have not been
executed under this filter. Conditional gains must not be added arithmetically
to the prior complete-exchange count as if that new policy had actually run.

The supported next direction is joint wording/history robustness, including
body-state and need explanations with a correct preceding answer, rather than
another isolated class patch or a blind larger-model/budget escalation. Before
training, audit coverage and label consistency across current/previous query,
body combinations, older distractor dialogue and actual/gold reply histories.
Any later candidate keeps retained-response, new whole-exchange and untouched
confirmation gates; a favorable conditional prefix is not a candidate release.

Protocol: `research/tasks/why-local-history-20261019.json`. Frozen driver and
independent verifier: `run.py`, `verify.py` here. Original attempts remain at
`runs/why-local-history-20261019/attempts.jsonl`. The 94000 bank is consumed;
86000/87000 unscored and 22000 hash-only. No new seed, training, model/runtime/
default/MCP/service/visual/GPU/paid/dependency/export or public-publication change.

## Retrospective preparation for the next test

A source-only coverage profile was computed **after** the generation results;
it is descriptive, without additional model calls. All five input training-row
files contain 18,011 raw rows, including 2,235 Why rows. Previous-question types:
state 655, hungry 397, need 356, sleepy 315, empty 512. Targets include 678 sleepy,
445 hungry, 262 curious, 183 not-hungry, 155 not-sleepy and 512 `Why what?`.
Counts include repeated rows and do not represent optimizer exposure or
independent examples. Reproduce with `source_support.py`; full counts and input
hashes are in `source-support.json`.

The two remaining familiar local-history errors are **not absent** under a
coarse query/body definition: the exact current/previous question strings,
authored target and hunger/fatigue threshold flags occur four times for
familiar-1 94020/1 and twice for familiar-2 94023/2. Ignoring wording, the matching
previous-type/target/body strata occur 204 and 110 times. Full observations,
continuous body values and earlier histories are not matched, so these are not
identical model inputs. Marginal coverage alone cannot explain or repair them.

The next cheapest discriminating test is to replay **all supporting source
rows under a prospectively fixed selection rule**, checking actual greedy
reply-plus-EOS fit and feature/history differences against the consumed cases.
That distinguishes failed learning of represented training conditions from
transfer failure across physical/context combinations before changing the
curriculum, capacity or optimizer budget. At the time of this profile, that
replay was proposed and unrun. It was subsequently frozen and completed as
`why-supporting-rows-20261019`: both heads generated all 40 selected source rows
correctly. See that separate report for execution evidence and the next decision.

## Combined regression validation

After all four studies and the versioned memory-capture repair: **504 passed,
4 existing xfailed, 1 unchanged visual-harness test deselected in 63.13 s**.
Command: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q -k
'not test_visual_harness'`. No heavy generation ran concurrently.
Actual output: `research/results/why-local-history-20261019/final-pytest.log`.
The unchanged real Godot screenshot and pointer/framing checks passed on
canonical main during the preceding integration; no visual/runtime files changed.
