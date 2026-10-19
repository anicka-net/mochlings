# Cold action/outcome question-feature replay — 2026-10-17

Familiar explicit current-question features do **not** rescue any of the five
new “Why what?” errors after balanced Why training. One phrasing rescues the
sixth regression, an outcome-content error. This differs from the earlier cold
Why probe, where the same type of feature-only intervention restored every case.

## Frozen method

Protocol and runner frozen at **1a59e62**, before generation. All32 consumed90000
cold action/outcome cases (16 attempted-action,16 outcome) included; two frozen
heads: starting09feb78f and novelWhy eeff7dd7. These are research checkpoints,
not runtime defaults. Same physical observations, stored memories, seeds, original
text and empty dialogue. Only the explicit current-question feature wording varies.

Two familiar phrasings per kind chosen by descending frequency in old contrast
training rows, with lexical tie-breaking, before generation:

| Kind | Phrase A (count) | Phrase B (count) |
| --- | --- | --- |
| tried | Tell me the action you took with the object. (39) | What have you tried doing to this object? (29) |
| happened | Tell me what your interaction caused. (35) | What did you notice after your attempt? (33) |

64 original controls precede128 interventions; clean loaders repeat first4 cases
with all3 specifications for both heads (24 calls). Total216 deterministic
temperature0/max16 CPU2 calls,42.3213s within frozen240s cap. No fits or retries.
Original controls reproduce archived parsed strings and correctness exactly.
Archives do not contain raw strings/tokenIDs; those are captured prospectively,
not claimed to match unavailable historical records.

## Results

Each cell is correct replies out of16 under the unchanged alias-aware grader.

| Head / kind | Original | Feature phrase A | Feature phrase B |
| --- | ---: | ---: | ---: |
| Starting / attempted action | 11 | 13 | 11 |
| Starting / outcome | 14 | 13 | 15 |
| Novel Why / attempted action | 9 | 10 | 9 |
| Novel Why / outcome | 10 | 10 | 11 |

Phrase A combines to26/32 starting and20/32 novel; phrase B also26/32 and20/32.
Original totals25/32 and19/32. These totals combine the corresponding kind-specific
phrases; they are not additional generations. Small net gains mask individual
harms: starting A rescues4/harms3; B rescues3/harms2. Novel A rescues1/harms0;
B rescues2/harms1. Full case lists are in `recount.json`.

All six previously observed regressions are reported, without selecting the
intervention cohort by failure:

| Flat index | Gold | Novel original | Feature A | Feature B |
| --- | --- | --- | --- | --- |
| 69 | I do not know yet. | Why what? | Why what? | Why what? |
| 99 | It moved. | I could not eat it. | I could not eat it. | It moved. |
| 128 | Not yet. | Why what? | Why what? | Why what? |
| 129 | I do not know yet. | Why what? | Why what? | Why what? |
| 159 | It moved. | Why what? | Why what? | Why what? |
| 188 | Not yet. | Why what? | Why what? | Why what? |

## Verification and limits

Independent recount covers every216 logged attempt, the full32-case cohort,
phrase-frequency selection, all64 archived parsed controls, and24 exact clean-loader
repeats. Actual utterance-feature samples/tensors match requested wording;
empty previous-question features are zero. Text tokenIDs, sensory tensors and
pre-first-token hidden states remain fixed across interventions and heads;
utterance features change. No claim that later generated hidden states match.
All parameters and bound input hashes remain unchanged; reserved22000 hash-only.
Tampered feature-question and input-token records are rejected.

Focused existing helper/gate/history tests: **14 passed in3.40s**. No production
source changes; no new full-suite claim (previous full run461passed4xfail remains
recorded separately). Source/parameter/input receipts and raw-output hashes are
in `execution.json` and `validation.json`; raw replay data live under
`runs/cold-action-feature-replay-20261017`.

Feature substitution is locally sufficient for one outcome-content correction,
but insufficient for all five clarification regressions under both selected
phrases. It does not establish lost world/action decoding: unfamiliar text context
remains fixed and may interact with the changed output head. Text/features are
deliberately inconsistent, an OOD diagnostic rather than a runtime fix. No new
held-out/generalization claim, model promotion, runtime change or training.

Next discriminating probe: complete the wording-channel factorial on these same
consumed32 cases, adding familiar text alone and familiar text+features. If joint
familiar wording still fails, investigate readout competition/grounded evidence;
if it rescues, the text channel or its interaction remains load-bearing. Freeze
that probe before generation. No blind budget increase or phrase routing.

PR8 remains OPEN+DRAFT; Gemini visuals separate.90000/88000 consumed;
86000/87000 unscored;22000 hash-only. No paid/GPU/dependencies/services.
