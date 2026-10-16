# Training-only replay of exact-fit losses

Protocol frozen in `3d1b5bf` before selection or generation, 2026-10-16.
All 54 selected indices and their SHA were committed in `281421b` before any
generation. Selection hash:
`e62f587594fdc8404901adb746fc841af3447009c3ebb0218e2cd3d6378addfc`.
Source: `mochi/experiments/terrarium_fit_replay.py`.
Plan: `research/tasks/fit-replay-plan-20261016.json`.
Raw artifacts: `runs/fit-replay-20261016`.

The preceding language-coverage and positive-step backtracking studies failed
their exact teacher-forced old-training reply/EOS retention gates. This audit
asks whether the changed fits correspond to wrong greedy answers under the
existing semantic equivalence grader. It performs no training or model edits.

Four declared variants are compared: baseline learned body-gated head, full
repeated-source control update, full novel-wording update, and the saved smallest
novel interpolation (alpha 0.0625). Every old training row whose complete gold
fit status differs across variants is selected, along with all baseline exact
fit errors and the first eight all-model-correct rows per old subset. Selection
is based only on the saved full-vocabulary teacher-forced argmax arrays and is
frozen before any actual generation.

All four variants generate on every selected prefix with identical stored token
IDs, observations, explicit memories and question fields; temperature is zero
and the cap is 16 new tokens. Raw strings are retained alongside the established
first-line representation. The existing `equivalent` aliases are unchanged.
Parameters are digest-checked before and after; the first six prefixes are
repeated from clean loaders. An independent verifier reconstructs selection
from all saved prediction arrays, recounts all grades and summaries, and replays
seven prefix positions per model, including the tail.

## Observations

Selection contains 32 changed-fit rows, ten baseline exact-fit errors and 16
stable correct controls, with four rows overlapping the first two groups. All
four old-data recounts match the frozen expected totals. On these 54 prefixes:

| Variant | Grader-accepted replies | Lost exact fits vs baseline | New grader rejections | Grader rescues |
|---|---:|---:|---:|---:|
| Baseline | 46 | — | — | — |
| Full repeated-source control | 43 | 5 | 5 | 2 |
| Full novel wording | 22 | 27 | 26 | 2 |
| Novel alpha 0.0625 | 44 | 2 | 2 | 0 |

One of the full novel update's 27 lost exact fits still generates an accepted
answer: contrast 8316 changes `Because I am hungry.` to `I am hungry.`.
The remaining 26 become rejected where the baseline was accepted.
All 16 stable controls pass in every model. Raw and first-line outputs coincide
after whitespace trimming in all 216 recorded replies; no omitted extra lines
explain the result. Six clean-loader repeats per model pass in the experiment,
and seven per model pass in the independent audit.

The smallest novel step's two new rejections are substantive reversals:

| Old contrast index | Question | Target / baseline | Small-step answer |
|---|---|---|---|
| 3185 | Do you feel a need for rest? | No. | Yes. |
| 5484 | Is your tiredness high right now? | No. | Yes. |

The full novel update also reverses hunger/sleepiness responses and changes
body explanations, for example rehearsal 2639 changes `Because I am hungry.`
to `Because I am sleepy.`. The failed retention gate therefore catches actual
answer errors, rather than only alternative wording or EOS differences.

## Interpretation and grader limits

The JSON field names `semantic_harms` and `semantic_rescues` mean changes under
the existing deterministic `equivalent` grader, not a human semantic verdict.
Its aliases are directional: `Because I am hungry.` accepts `I am hungry.`,
whereas a target of `I am hungry.` does not accept `Because I am hungry.`.
Two full novel rejections (contrast 1956 and 6307) and one control rejection
(6307) have exactly that form, preserving the hunger assertion. Another full
novel reply, `I want to play.` for `Because I am curious.`, is related in meaning
but does not explicitly provide the expected reason. These cases are visible in
the raw record; neither aliases nor reported counts were changed after seeing
them. They do not explain the two small-step No-to-Yes reversals.

The full novel update's 24 net lost training fits comprised 27 losses and three
gains. On this selected replay it also has 24 net fewer accepted replies (26
new rejections, two rescues), but matching net arithmetic does not make the
teacher-forced and generation measures equivalent. The small step loses two
accepted replies even though its exact-fit count falls by only one because a
separate exact-fit gain does not rescue a previously rejected generated reply.

The narrow conclusion is that simply weakening the old retention gate would
admit observed wrong answers. This finite audit does not establish an
architecture limit or rule out another positive step or training method. A
future training proposal should explicitly address retention of old decisions
and pass the original gates before any fresh whole-episode evaluation. No new
training proposal or optimizer run is included here.

These are selected conditional training prefixes, with correlated worlds and
questions. They are neither fresh whole episodes nor estimates of all-data
semantic accuracy. The earlier failed studies remain failed regardless of this
diagnosis. Their 86000 and 87000 fixtures remain unscored; reserved 22000 remains
hash-only. No promotion, runtime/default/MCP change, export, visual integration,
paid API, GPU, dependency or service interruption occurs. PR #8 stays draft.

## Validation and decision

Independent `verify.py` completed successfully: selection reconstruction from
all eight saved prediction arrays, all raw/stripped replies and grades, paired
summary arithmetic, and seven clean-loader repeat positions per model. The
reserved hash is unchanged and neither failed study has fresh transcripts.
Checkpoints and prediction tensors remain ignored locally; `artifact-sha256.json`
pins every raw artifact. All 216 replies and the selected indices are archived
alongside this report. The JSONs retain machine field names; the grader limits
above apply to their interpretation.

Initial full CPU testing during the concurrent cache recount produced 456 passes,
four expected failures and one MCP spectator-initialization timeout at 15 seconds
(108.25 seconds overall). The raw failure is preserved in
`initial-pytest-timeout.log`. Without code changes, the isolated MCP test passed
in 28.66 seconds. A final full suite with no concurrent owned experiment jobs
passed **457 tests with four existing expected failures in 64.80 seconds**.
The initial timeout's exact cause is not established. `validation.json` records
all three outcomes; no timeout threshold or product code was changed.

No candidate was promoted. The failed old retention gates remain binding.
Next work should test retention-aware training under a separately frozen plan,
using unchanged old-fit and fresh whole-episode gates; this audit alone supplies
no evidence for increasing model size or optimizer budget.
