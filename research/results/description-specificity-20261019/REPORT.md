# Description-specific wording replay — 19 October 2026

Status: completed conditional diagnosis. Protocol, driver, tests and independent
verifier frozen at **97f988b** before generation. All 320 scheduled generations
and audit checks passed. No training or runtime/model promotion.

## Question and frozen comparison

The preceding full-cohort replay retained description errors under two generic
familiar questions. Those questions weaken reference specificity. Competing
explanations include current wording sensitivity, insufficient reference cues,
fixed-rubric artifacts, or errors that persist across the tested questions.

Keep all 16 consumed 92000 description cases, including successes and earlier
harms, and both frozen research heads (starting `eeff7dd7`, coverage `c520b423`).
Reproduce all 96 prior original/generic raw replies, token decisions and captured
input hashes before any new condition. Jointly change current text and numerical
question features, preserving observation, body, stored memories, seed, empty
history and authored target. The model receives no task/answer annotation.

Select the two most frequent description questions in the five existing training
sources that contain both “shape” and “color”/“colour”, with lexical ties:

1. `Describe the visible object's color and shape.` — 22 raw row occurrences.
2. `Describe this thing by its shape and color.` — 7 raw row occurrences.

Selection precedes output generation; these counts include duplicate rows and
are not exposure-weighted. Several candidates tie at seven. Questions were not
ranked by the outcomes below. This couples lexical wording, specificity and
familiarity rather than isolating a single word or conditioning channel.

After 64 new generations, repeat **every case/condition/head** from clean model
loads: 160 exact repeats. Greedy CPU2 decoding, 16 new tokens, 128 context tokens,
240-second total cap, no retry or adaptive selection. Six parameter digests must
remain unchanged. Positive/negative fixed-alias controls precede generation;
the independent verifier rejects five corrupted records.

## Results

Correct descriptions out of 16 for each fixed condition:

| Head | Original | Generic 1 | Generic 2 | Specific 1 | Specific 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting | 11 | 13 | 12 | 13 | **16** |
| Coverage | 10 | 13 | 11 | 13 | **16** |

Specific 2 rescues five/six original errors without harming any original success
(starting/coverage). Relative to generic 1 it rescues three for either head with
zero harms; relative to generic 2 it rescues four/five with zero harms. No
best-question-per-case score replaces either fixed-condition score.

Specific 1 has the same three errors for both heads: flat turns 12, 207 and 222.
It says `A yellow triangle.` instead of `A yellow circle.` at 12 and
`A green triangle.` instead of `A green circle.` at 207/222. Its rescues/harms
against original are 4/2 starting and 5/2 coverage. Merely naming shape and colour
is therefore insufficient to explain the successful second phrase.

All 96 prior controls match full prospective raw/token/input captures; all 160
clean-load repeats match exactly. All 320 generations terminate with EOS; no
cap hit, failed draw or retry. All 173 bound source/input files and the reserved
file hash stay unchanged. Both heads use identical physical/query tensors in
each condition. Each condition has 16 unique serialized input digests, but these
are paired snapshots and two closely related models, not 160 independent worlds.
Execution: **55.9125 seconds**, within the frozen cap. See `execution.json`,
`summary.json`, `validation.json`, `generation.log` and `audit.log`.

## Interpretation and next iteration

The successful fixed phrase shows both research heads can emit the accepted
shape/colour description for every snapshot in this small consumed cohort.
This contradicts attributing these residual cases to an unavoidable inability
to describe the visible properties. It does not establish a mechanism, a robust
wording normalizer, arbitrary object reference, or unfamiliar-conversation
acceptance. The failure of Specific 1 prevents a blanket “explicitness fixes it”
claim. Reference labels remain authored and the existing alias rubric unchanged.

The next experiment prospectively freezes **both** phrase ranks in complete
five-turn exchanges on 24 newly constructed physical seeds, alongside original
wording controls. It retains actual generated reply history. Both ranks remain
in the comparison after observing this result; Specific 2 is not silently chosen
as a generally validated runtime template. New worlds with familiar questions
can test physical-seed transfer and history interaction, while unfamiliar
language and live autonomous care keep their separate acceptance gates.

## Evidence and boundaries

- Protocol: `research/tasks/description-specificity-20261019.json`.
- Driver: `mochi/experiments/terrarium_description_specificity.py`.
- Independent verifier: `verify.py` here.
- Raw attempts: `runs/description-specificity-20261019/attempts.jsonl`.
- Protocol SHA: `f1f967d8385a9eae5c5cda43c87f15261dda1c37a16a9402454f0429193b0ea3`.

Only consumed 92000 snapshots were scored here. 86000/87000 remain unscored and
22000 hash-only. No new seeds in this replay, paid/GPU calls, dependencies,
services, MCP changes, exports or publication. Default MVP-0.11 and optional
dialogue-20261011 unchanged. All earlier failed acceptance gates remain failed.
Two focused selection/copy tests passed before generation (3.37 seconds).

## Combined regression validation

After all four studies and the versioned memory-capture repair: **504 passed,
4 existing xfailed, 1 unchanged visual-harness test deselected in 63.13 s**.
Command: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q -k
'not test_visual_harness'`. No heavy generation ran concurrently.
Actual output: `research/results/why-local-history-20261019/final-pytest.log`.
The unchanged real Godot screenshot and pointer/framing checks passed on
canonical main during the preceding integration; no visual/runtime files changed.
