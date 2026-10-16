# Matched decision-retention training

Protocol/source/test frozen in `684b17c`; final phrase bank in `5257e0a`, before
any fit or scoring. Plan: `research/tasks/decision-retention-plan-20261016.json`.
Source: `mochi/experiments/terrarium_decision_retention.py`.
Raw local root: `runs/decision-retention-20261016`.

## Question and controls

Previous novel-wording training improved added exact fit from 416 to 507/512 but
lost old decisions. The subsequent conditional replay confirmed real wrong
answers, including two No-to-Yes sleepiness reversals at the smallest tested
step. This new study tests an explicit penalty for crossing old decision
boundaries. It uses the same 512 novel rows (470 unique source rows), 2,656 added
tokens and 75,175 old tokens, features, full-vocabulary normalizers and exposure
weights. It changes neither the data nor the 9,457-scalar head architecture.

Two fits start from the same baseline `561432df`: coefficient zero versus 1,000
for the decision penalty. Both use offline CPU with two threads, LBFGS capped
at 300 iterations / 600 evaluations / 360 seconds, equal history and tolerances,
90% old / 10% added exposure and the unchanged 0.001 correction penalty.
The iteration cap is three times that of the earlier study. The matched
unconstrained arm is necessary to distinguish extra budget from the objective
change on training outcomes. No adaptive coefficient, restart, extra iteration
or interpolation fallback is allowed.

## Penalty and gates

Protect every gold token, including EOS, in every old whole-reply-correct
baseline row: 37,139 rehearsal and 37,983 contrast tokens, 75,122 total in 16,465
rows. The ten baseline-wrong rows remain in old cross-entropy but are excluded
from protection. The penalty sums squared hinge violations over protected tokens:

- Gold must beat the largest of the other 48 corrected bank logits by 0.02.
- The gold correction must not fall below its baseline FP64 correction.

Outside-bank logits receive no updates. In ideal arithmetic, nondecreasing
gold corrections therefore preserve baseline gold-vs-outside comparisons.
This is a finite soft penalty, not a hard guarantee; the actual serialized FP32
gates remain decisive. The initial unscaled penalty is 0.00024683788928115183
because some existing bank margins are smaller than 0.02. Constraints are saved
before fitting, SHA `afd5f517025ac7e66129f3345edce31a9905dd87dbe2d25162807ae4c06fb6bd`.

Both trained heads, optimizer states and closure traces must be saved before
gates. Old exact fit must remain at least 7914/7915 and 8551/8560; added fit must
be at least 487/512. This study additionally requires **zero newly lost
baseline-correct old rows**, so rescues cannot offset newly wrong decisions.
Frozen 131 tensors / 54 payload tensors, raw language 28, motor 24, cache-gradient
checks and original 120 turns / 24 episodes must then pass.

Only qualification of the predeclared retained arm permits any new 88000
scoring. The unconstrained arm is a diagnostic training control; it is included
in fresh scoring only if it independently qualifies under the identical gates.
If it is excluded, fresh baseline-versus-retained results test the combined data
and method change, not an isolated held-out penalty effect. Failure of the
retained arm closes all fresh scoring, including baseline. Earlier failed
studies remain failed; 86000/87000 stay unscored and reserved 22000 is hash-only.
Fresh/cold/kind/episode/warm criteria are unchanged; separate untouched formal
confirmation remains necessary before promotion.

## Preparation record

The first preparation stopped at the phrase guard: one proposed unused fresh
Why question matched an earlier bank. No fitting or scoring ran. Its original
plan, log and symlinks are preserved under
`runs/decision-retention-20261016-preparation-failure`. One unused fresh phrase
was replaced and all 22 phrases independently checked unique and disjoint;
`5257e0a` committed those bytes before successful preparation and training.
Training data, objective, budgets and gates were unchanged.

PR #8 stays draft and unmerged; Gemini visuals are untouched. No runtime/default,
MCP installation, export, paid API, GPU, dependency or service changes occur.

## Results — closed at added-fit gate

| Fit | Old rehearsal / 7915 | Old contrast / 8560 | Added / 512 | Newly lost baseline-correct old rows |
|---|---:|---:|---:|---:|
| Baseline | 7914 | 8551 | 416 | 0 |
| Unconstrained, 300 iterations | 7911 | 8529 | 507 | 28 |
| Decision penalty | 7914 | 8551 | 416 | 0 |

The unconstrained arm used 300 iterations and 316 closures (116.00 seconds).
It reaches the same 507 added fits as the earlier 100-iteration fit and loses
three rehearsal and 25 contrast baseline-correct rows (three contrast rescues
offset part of that loss). Its old contrast count is one below the previous
100-iteration fit. This tested budget increase alone does not resolve retention.

The penalty arm preserves all baseline-correct old rows but learns none of the
added examples. It stops after 18 iterations / 20 closures (8.85 seconds), well
below its cap. Base objective moves only from 0.01973206452 to 0.01973182158.
The unscaled decision penalty falls to 3.02923e-14; its bank component is zero
and minimum protected bank margin is 0.02012571. The residual is solely from
tiny gold-correction decreases. These observations indicate an optimization
stall in this setup; they do not show the combined constraints are infeasible.
The additional-fit gate fails (416 < 487). Neither arm runs original-dialogue
re-gates or any fresh 88000 evaluation, including baseline. No candidate qualifies.

Independent executed verification reconstructed all protection masks and gold
anchors, recomputed initial/final weighted objectives and separate bank/outside
penalties, checked optimizer state and serialization, recounted all old/added
fits and lost-row indices, and verified 131 frozen tensors, 54 protected payload
tensors, 28 raw-language losses and 24 motor cases for both failed heads. Model
weights remain local and ignored. CPU timings are not isolated hardware claims.

A separately frozen [initialization control](../retention-slack-20261016/REPORT.md)
tests whether a uniform +1 bias across corrected bank tokens gives the outside
constraint room to move. It keeps the original reference anchors and strict
gates. This first study remains failed regardless of that follow-up.

Final workstream validation: 460 CPU tests passed, four existing expected failures
(83.21 seconds). See [workstream summary](../decision-retention-20261016/SUMMARY.md)
and its validation receipt. Completed 2026-10-17, Europe/Prague.
