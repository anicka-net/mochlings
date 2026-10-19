# Full-cohort cold wording replay — 2026-10-19

Status: completed conditional diagnosis, protocol frozen in `6f0eb80` before
generation. All 1,506 scheduled calls and the independent audit passed. No
training, runtime change or candidate promotion was performed.

## Question and competing explanations

The cold-coverage fit improved its added training cases but failed the consumed
92000 generalization fixture. Two remaining explanations are sensitivity to
current-question presentation and failures that persist even with familiar
questions. Historical parsed outputs might also fail to reproduce, or the fixed
alias grader may miss acceptable language. Original replay controls gate all
interventions; prospective raw outputs and tokens expose parsing differences.
This test does not settle general model capability or grader completeness.

## Frozen method

Use all 240 consumed cold cases from 48 five-turn fixture episodes with the
starting research head `eeff7dd7` and coverage head `c520b423`. First reproduce
all 480 historical parsed replies and fixed-alias grades (195 and 193 correct).
The archive has no historical raw responses or token IDs; prospective captures
cannot establish their historical identity.

Count literal question occurrences across all five coverage-training row sets:
18,011 rows, including duplicates. Select the two most frequent questions per
intent, with lexical tie breaks, before generation. These are raw row counts,
not exposure-weighted frequencies or independent observations. No phrase is
selected by evaluation performance.

Jointly replace current text and current-question features with each selected
phrase. Observation, body, memories, seed, empty dialogue and targets stay fixed;
Why targets are `Why what?` because the prior dialogue is absent. This changes
question presentation as one coupled factor, without isolating its two channels.
Some familiar questions are less referentially specific; preserving the target
is an authored evaluation assumption, not proof of semantic identity.

Fixed schedule: 480 controls, 960 familiar-question generations, then 66 repeats
from clean model loads (first case per 11 intents, all three conditions, both
heads). Greedy CPU decoding, two threads, 16-token cap, 128-token context,
600-second total cap. No adaptive phrases, retries, new seeds, or training.
All parameters remain frozen. Stored retrievals are the only memories.

Capture raw output, parsed first line, actual greedy token decisions including
EOS, input token IDs, first hidden/sensory/question-feature hashes, and actual
memory projection hashes. The independent verifier checks cohort coverage,
retokenization, unchanged physical inputs, alias grading, original controls,
clean repeats, both-head input identity, source/checkpoint hashes and four
corrupt-record rejections. Positive and negative grader controls precede the run.

## Results

| Head | Original /240 | Familiar 1 /240 | Familiar 2 /240 |
| --- | ---: | ---: | ---: |
| starting | 195 | 231 | 236 |
| coverage | 193 | 234 | 234 |

Per-intent correct counts (original / familiar 1 / familiar 2):

| Intent | Cases | Starting | Coverage |
| --- | ---: | --- | --- |
| clarify | 16 | 3 / 16 / 16 | 4 / 16 / 15 |
| greeting | 48 | 48 / 48 / 48 | 48 / 48 / 48 |
| happened | 16 | 12 / 14 / 16 | 12 / 14 / 16 |
| hungry | 21 | 21 / 21 / 21 | 21 / 21 / 21 |
| need | 6 | 6 / 6 / 6 | 6 / 6 / 6 |
| see | 16 | 11 / 13 / 12 | 10 / 13 / 11 |
| sleepy | 11 | 8 / 11 / 11 | 8 / 11 / 11 |
| state | 42 | 26 / 42 / 42 | 26 / 42 / 42 |
| thanks | 16 | 16 / 16 / 16 | 16 / 16 / 16 |
| tried | 16 | 16 / 12 / 16 | 14 / 15 / 16 |
| why | 32 | 28 / 32 / 32 | 28 / 32 / 32 |

Starting familiar 1 rescues 43 original errors and harms 7 original successes;
familiar 2 rescues 42 and harms 1. Coverage rescues/harms are 45/4 and 44/3.
These are paired counts for each fixed phrase rank; no best-phrase-per-case
score is substituted for the observed scores. Phrase ranks refer to each intent's
own frequency-selected strings, not one global question.

State, sleepy and Why are perfect under both familiar variants for both heads.
Clarification rises from 3/16 to 16/16 for starting and from 4/16 to 16/16 or
15/16 for coverage. All action/outcome cases are correct under familiar 2;
familiar 1 retains errors and introduces some harms. Shape/colour descriptions
remain the weakest intent.

Three description cases per head fail under both familiar variants. These sets
are different: starting flat turns 42/102/192; coverage 42/102/222. Turn 192 was
originally correct for starting; turn 102 was originally correct for coverage.
Thus “neither familiar variant correct” does not mean “no tested wording works”.
All referenced targets are visible and pointed at in the stored observations.
Starting emits `Why what?`; coverage often emits a body-state or outcome reply.
These are intent/content errors under the fixed rubric, not just spelling changes.
The more generic familiar descriptions also weaken reference specificity, so
this does not isolate a grounding mechanism.

The 480 original controls match archived parsed strings and grades. All 66
clean-loader repeats match prospective raw output, parsed output, token IDs,
input digests and captured hashes exactly. All six loads preserve frozen
parameter digests. No token cap is hit: all 1,506 calls terminate with EOS.
Independent audit reconstructs all four tamper rejections and the source and
reserved-file hashes. A separate recount checks the exact phase/case order.

Each 240-case original condition contains 217 unique serialized input digests;
each familiar condition contains 203. First-decision neural input hashes have
the same counts. Repetitions are retained, not counted as independent evidence.
The two familiar variants and both heads also share physical snapshots. No
confidence interval or population-wide success rate is inferred from these counts.

CPU2 generation completed in 414.79 seconds, within the frozen 600-second cap.
No draw failed or was retried. Final CPU regression results are recorded below.

## Interpretation and next decision

Joint question presentation has a large, reproducible effect on this consumed
cohort. Familiar phrasing recovers many correct replies without changing model
weights, physical evidence or dialogue history. This narrows the main deficit
toward wording robustness; it does not establish an erased-knowledge mechanism,
a runtime repair, or unfamiliar-conversation acceptance. The previous training
candidate's failed fresh/cold gates remain failed.

The next cheap diagnostic should keep all 16 description cases, including stable
controls and new harms. Compare the already tested generic familiar questions
with two source-only description questions that explicitly request shape and
colour, selected prospectively by frequency with lexical tie breaks. The source
contains such wording, so it need not invent a template or use held-out data.
This tests whether description specificity accounts for the residual errors
before adding capacity or another class-specific training patch. Freeze the new
schedule first; do not select wording by observed generated success or present
another consumed replay as generalization. This proposed diagnostic has not run.

A later training proposal should balance intent and dialogue-history conditions
jointly, preserve all retained correct decisions and keep fresh whole-episode
and untouched confirmation gates. A larger optimizer budget has no demonstrated
benefit here: the preceding fit already achieved 255/256 cold training cases.


## Scope and evidence

This is conditional replay of stored snapshots, not newly executed world
transitions or fresh whole-episode success. Consumed 88000/90000/92000 remain
consumed; 86000/87000 stay unscored and 22000 is checked by hash only. Neither
head is promoted. Default remains MVP-0.11 and dialogue-20261011 stays opt-in.
No visual, protocol, MCP, service, GPU, paid, dependency or publication changes.

- Protocol: `research/tasks/cold-wording-replay-20261019.json`.
- Driver: `mochi/experiments/terrarium_cold_wording_replay.py`.
- Independent audit: `verify.py` beside this report.
- Raw attempts and execution receipt: `runs/cold-wording-replay-20261019/`.

## Regression validation

Focused phrase-selection and target-preservation test passed before generation.
Final CPU suite: **494 passed, 4 existing xfailed, 1 visual-harness test
deselected in 94.23 seconds**. Command: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q
-k 'not test_visual_harness'`. The unchanged visual harness previously passed on
consolidated main and was excluded from this research-only rerun. No experiment
ran concurrently with the full MCP regression suite.
