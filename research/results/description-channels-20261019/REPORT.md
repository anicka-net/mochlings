# Description wording-channel factorial — 19 October 2026

Completed, protocol/driver/audit frozen **f635ebd** before generation. All 448
scheduled draws and the independent audit passed. No model or runtime change.

## Question and frozen method

The preceding study recovered all 16 consumed descriptions under one fixed
question. Is recovery sufficient through transcript text, numerical question
features, or their joint change? Test both already frozen source questions,
without adding words or selecting cases by success.

All 16 consumed 92000 description cases and both frozen research heads. First
reproduce all 96 prior original/joint raw-token-input controls. Then run text-only
and feature-only substitutions for both questions: 128 new calls. Keep body,
observation, memory, seed, empty dialogue and authored targets fixed. Capture
actual greedy decisions, first hidden/sensory/word tensors and memory hashes.
Verify actual question features equal native features for the assigned feature
question; the previous-question half remains zero. All 224 cells repeat from
clean loaders, including original controls. Six frozen parameter digests.
CPU2 greedy decoding, 16-token cap, 128 context tokens, 240-second total cap;
no retries, training, new phrases or seeds. Capped outputs would be retained.

Questions (source-frequency rank, previously fixed):

1. `Describe the visible object's color and shape.`
2. `Describe this thing by its shape and color.`

“Text only” changes transcript tokens, retaining original numerical features.
“Features only” retains the original transcript and changes only its numerical
current-question representation. These deliberately inconsistent inputs are
causal diagnostics, not runtime routing templates.

## Results

Accepted descriptions out of 16:

| Head | Original | Joint 1 | Joint 2 | Text 1 | Features 1 | Text 2 | Features 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting | 11 | 13 | 16 | 15 | **16** | 15 | **16** |
| Coverage | 10 | 13 | 16 | 15 | **16** | 16 | **16** |

Feature-only substitution rescues all five/six original errors with zero harms
for either source question. Text-only still misses starting case 102 under both
questions (`Why what?` instead of `A red circle.`), and coverage case 87 under
question 1 (`Not yet.` instead of `A red triangle.`). All other text-only cases
are accepted. Joint question 1 retains the three wrong-shape errors from the
previous study even though its feature-only condition is perfect.

All 96 prior controls and 224 clean-loader repeats exact. Hidden states match
when text is fixed; numerical word tensors match when feature wording is fixed;
sensory/memory evidence stays fixed and all inputs match across heads. Actual
feature tensors are checked directly, rather than trusting condition labels.
Source/checkpoint/reserved hashes unchanged. Five corrupted records rejected.
All 448 calls terminate with EOS; no retry/cap hit. **79.3028 seconds**.
See `summary.json`, `validation.json`, `execution.json` and logs.

## Interpretation and next decision

The numerical current-question channel alone is sufficient to recover every
accepted description in this consumed cohort, for either familiar feature
question. Original language-model transcript states therefore do not prevent
those outputs under the tested alternate conditioning. The joint-1 harms show
that a beneficial numerical change can interact adversely with changed transcript
states. This is local sufficiency, not global necessity or a diagnosis of a
particular layer, and not a population-wide capacity claim.

Improve learned invariance across actual text and numerical question features;
do not install a privileged intent router or a per-case phrase lookup. A later
curriculum should counterbalance paraphrases, physical cues and history while
protecting existing correct replies and retaining fresh full-exchange gates.
The separate new-world exchange study provides the relevant history/physical
transfer evidence; this factorial alone remains conditional replay.

Protocol: `research/tasks/description-channels-20261019.json`. Driver:
`mochi/experiments/terrarium_description_channels.py`. Independent verifier:
`verify.py` here. All raw attempts retained in `runs/description-channels-20261019/`.
No reserved/unscored evaluation, training, promotion, runtime/default/MCP/service,
visual, GPU/paid, dependency, export or public-publication changes. The channel
assignment regression test passed before generation (4.47 seconds).

## Combined regression validation

After all four studies and the versioned memory-capture repair: **504 passed,
4 existing xfailed, 1 unchanged visual-harness test deselected in 63.13 s**.
Command: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q -k
'not test_visual_harness'`. No heavy generation ran concurrently.
Actual output: `research/results/why-local-history-20261019/final-pytest.log`.
The unchanged real Godot screenshot and pointer/framing checks passed on
canonical main during the preceding integration; no visual/runtime files changed.
