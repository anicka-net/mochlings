# Exact replay of supporting Why training rows — 19 October 2026

Completed, protocol/selection/driver/audit frozen **1441a99** before generation.
All 160 calls and audit checks passed. No training or model/runtime change.

## Question and selection

The preceding new-world/history studies leave Why failures even when the
preceding actual reply is correct. A retrospective corpus profile found their
coarse query/body strata represented. Do the heads actually generate correct
answers on the supporting source rows, or have they failed to fit those rows?
Other possibilities include transfer across physical/continuous-body/context
combinations and authored-target/rubric issues. Coarse coverage is not input
identity or causal evidence.

Use all 48 Why cases (16 physical cases × 3 wording conditions) from the consumed
94000 fixture to define strata: exact current question, previous question,
authored target, hunger ≥0.35 and fatigue ≥0.85. Select **every** matching row
across all five existing training sources, without inspecting its model success.
The rule yields 40 indexed rows, all from contrast-rows. Original unfamiliar
wording has zero exact support; include both familiar ranks and all their cases,
not just errors. Retain indexed duplicates if present and quantify actual unique
serialized inputs afterward.

Both frozen research heads generate from each row's **exact stored text IDs**,
appended directly to RollingInteractionContext. Do not re-encode decoded text or
infer the prefix from `history_tokens`: producer metadata can be zero even when
the actual stored tokens contain prior dialogue. Preserve observation, empty
stored memories, seed and current/previous question features. Four clean model
loads: 80 initial calls and 80 repeats of every row/head. CPU2 greedy decoding,
16-token cap, 128-token context, 120-second total cap, no retries/adaptive rows.
Positive/negative alias controls and five independent corrupted-record checks.

## Results

| Head | Correct generated training replies /40 | Unique serialized inputs | Clean repeats exact |
| --- | ---: | ---: | ---: |
| Starting | 40 | 40 | 40 |
| Coverage | 40 | 40 | 40 |

Every accepted reply terminates with EOS. All raw replies, token decisions,
first hidden/sensory/word hashes and inputs repeat exactly. Both heads receive
identical first inputs on each source row. All four parameter digests and bound
source/checkpoint/reserved hashes unchanged. **49.9439 seconds**, 160 calls,
no cap hit/retry. The independent audit reconstructs source selection, exact
prefixes, parsing, grading and coverage; all five tampered records are rejected.
See `summary.json`, `validation.json`, `execution.json` and logs.

These are **generated in-sample replies plus EOS**, not teacher-forced loss or a
held-out evaluation. They establish fit for the selected 40 rows, not all Why
training rows, all question combinations or the model's general reasoning.

## Retrospective comparison to new cases

After completion, `compare_inputs.py` compares every predefined matching
source/new-case pair without new model calls. Across both heads there are 118
source/case pairs covering 46 supported case/head combinations. All 118 source
replies are correct. All 118 numerical current/previous-word tensor hashes match
between source and new cases; two sensory hashes and zero first-hidden hashes
match. Full counts and exact source indices for the two residual local-history
errors are in `input-comparison.json`. This is an observational comparison, not
an activation intervention or layer-localization claim.

Thus the represented question-pair word vectors are available and successfully
used on their training physical/context inputs, while the consumed new examples
can fail under the same numerical words. The two remaining familiar local
errors each have two/four matching raw source rows, all generated correctly.
They still differ in full sensory input and language-model state. Neither
“those query combinations never occurred” nor “the optimizer simply failed to
fit these supporting examples” accounts for the observed residual failures.

## Next decision and limits

Prioritize transfer across jointly varying physical/body and dialogue context,
while preserving retained correct decisions. The next cheapest discriminating
comparison should prospectively match each consumed case to source evidence by
an output-independent rule, then isolate observable body/perception variation
from transcript context. Do not infer which tensor or layer causes errors from
unequal hashes, and do not immediately add training steps, an encoder, a larger
ancestor or a privileged router. A later training intervention needs its own
controlled justification and unchanged fresh whole-exchange/confirmation gates.

Protocol: `research/tasks/why-supporting-rows-20261019.json`. Frozen driver/audit:
`run.py`, `verify.py` here. Local attempts:
`runs/why-supporting-rows-20261019/attempts.jsonl`. No new physical seeds, phrases,
training, acceptance, model/default/runtime/MCP/service/visual/GPU/paid/dependency,
export or public-publication changes. 94000 remains consumed; 86000/87000 unscored,
22000 hash-only. All preceding failed acceptance gates remain failed.

The package CPU suite passed after the preceding four studies: 504 passed,
4 existing xfailed, 1 unchanged visual-harness test deselected, 63.13 s. This
fifth study adds only its frozen research scripts/data; its 160 executed model
calls, four parameter checks, 80 exact repeats and independent five-tamper audit
are its additional verification. No second full-suite run is claimed.
