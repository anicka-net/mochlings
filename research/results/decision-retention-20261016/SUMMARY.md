# Retention workstream — original five studies closed at the added-fit gate

Later [balanced Why-history training](../why-history-coverage-20261017/REPORT.md)
retains all protected replies and fits 506/512 new Why rows. On a new 90000
fixture, novel scores 212/240 versus baseline/control 209/240, while cold Why
improves 18→26/32 and six cold action/outcome replies regress. All acceptance
gates remain unchanged; no model is promoted. That fixture is now consumed.

Follow-up on 2026-10-17: the [mean-penalty control](../retention-scale-20261017/REPORT.md)
clears the unchanged training qualification gate at 496/512 added replies,
old 7914/8554 and zero newly lost old correct replies. Original 120 turns / 24
episodes and numerical invariants pass. On the newly consumed 88000 fixture it
scores 200/240 versus baseline 199/240, both 19/48 complete episodes; cold
controls regress from 200/240 to 183/240. Exploratory acceptance fails, so there
is no promotion or formal confirmation. The five failed studies below remain
failed and their original scoring decisions stand.

Completed 2026-10-17 (Europe/Prague); experiment IDs retain their start date.
No candidate is accepted, promoted or exported. All work uses offline CPU;
PR #8 remains draft and unmerged while Gemini handles visuals separately.

The assistant tested explicit preservation of old correct decisions while
learning the same 512 novel-wording training examples. Only the existing
9,457-scalar speech head changes; all 131 underlying parameter tensors and
54 protected payload tensors stay exact. No model size or runtime change occurs.

| Fit | Rehearsal / 7915 | Contrast / 8560 | Added / 512 | Newly lost old correct rows |
|---|---:|---:|---:|---:|
| Baseline | 7914 | 8551 | 416 | 0 |
| Original loss, 300 iterations | 7911 | 8529 | 507 | 28 |
| Conservative decision penalty | 7914 | 8551 | 416 | 0 |
| Same penalty, fixed +1 initialization | 7914 | 8553 | 418 | 0 |
| True full-vocabulary margin | 7914 | 8553 | 421 | 0 |
| Tighter optimizer progress floors | 7914 | 8553 | 434 | 0 |
| Larger evaluation budget | 7914 | 8553 | 434 | 0 |

The intended retained heads preserve every previously correct old training
reply, with two additional old rescues in later runs. Added fit improves by 18
examples over baseline but remains below **487/512**. Counts require the entire
teacher-forced gold reply plus EOS; they are not whole-episode or held-out results.
The shifted coefficient-zero diagnostic reference (reused later) fits 507 added
rows while losing 27 previously correct old rows. It is not precision- or
budget-matched to the later retained fits.

Five separately frozen studies distinguish the numerical issues:

1. [Decision penalty](REPORT.md): preserves old rows but leaves added fit at 416.
2. [Initialization control](../retention-slack-20261016/REPORT.md): fixed uniform
   bias shift preserves old decisions and reaches 418; original anchors remain.
3. [True margin](../exact-retention-20261016/REPORT.md): replaces an overly
   conservative gold-correction anchor with measured outside-token maxima,
   reaches 421, and identifies premature absolute loss-change termination.
4. [Progress precision](../retention-precision-20261016/REPORT.md): tighter floors
   reach 434 and use the evaluation boundary; gradient criterion is still unmet.
5. [Larger CPU budget](../retention-budget-20261016/REPORT.md): about ten minutes,
   300 iterations / 1,600 evaluations, no additional fit gain. The first 500
   closure records match the shorter run bit-for-bit.

Two fixed numerical diagnostics constrain further explanations. The
[rival-tie hypothesis](../retention-rival-audit-20261016/REPORT.md) is falsified at
the saved shorter-run head: no active ties and small-step derivatives agree with
autograd. The [feature-whitening trigger](../retention-conditioning-20261016/REPORT.md)
fails: supported Gram condition 29,217.8 < the frozen 1e6 trigger. No whitening
fit is run. These results do not establish an architecture limit or joint
constraint infeasibility. A subsequent [curvature diagnostic](../retention-curvature-20261017/REPORT.md)
measures strong local stiffness from the summed penalty and motivates the
separately frozen mean-penalty control linked above.

All retained fits in these five studies fail the added-fit gate. Consequently
**no fresh 88000 scoring ran in those studies, including baseline**, and no
original 120-turn re-gate ran for these failed fits. Earlier 86000/87000 fixtures remain unscored, reserved 22000 remains
hash-only, and no acceptance threshold is relaxed. Any future qualifying model
still needs exploratory whole-episode checks and separate untouched confirmation.

Separate executed numerical verifiers reconstruct protection masks, data hashes,
initial/final objectives, serialized heads, optimizer state and floors, all
reported fit counts / lost-row indices, raw language 28 and motor 24. Full
per-token equality is additionally checked on the true-margin and later runs.
Every failed attempt and the preparation phrase-guard failure is
preserved; model weights remain ignored locally. Final CPU validation is recorded
alongside this summary. No paid API, GPU, new dependency, service interruption,
runtime/default/MCP change, public publication or visual integration occurs.

Final CPU suite: **460 passed, four existing expected failures in 83.21 seconds**.
The numerical progress-floor isolation test also verifies that scoped optimizer
changes are restored after the experimental fit. Full receipt: `validation.json`;
raw output: `full-pytest.log`.
