# Balanced Why wording/history expansion

The preceding frozen input-channel diagnostic showed that familiar explicit
question features alone rescue the consumed cold Why cases. This experiment
tests a data intervention on the existing 9,457-scalar head and frozen word
projection. The comparison separates new wording from additional exposure to
the same physical/history examples.

Initial recipe frozen at `7184297`; prepared data and corrected driver identity
locked at `7e76592`, before fitting. The initial module/test names collided with
the historical 20261014 experiment. Those historical files were restored
byte-exact; the new driver is `terrarium_why_history_coverage`, with identical
driver bytes and unchanged data recipe. The completed preparation attempt and
its original protocol SHA remain recorded in `preparation-correction.json` and
the fit lock. No fit or scoring occurred before the correction. A preliminary
unit-test sibling import was also corrected before the initial freeze.

## Frozen data and comparison

Both arms start from saved mean-penalty head `09feb78f`, a research warmstart
that failed exploratory acceptance; it is not a promoted runtime model.
The control retains familiar source Why wording; the novel arm substitutes
eight newly authored questions. The same new question occurs with and without
history at each source. Warm rows retain exact preceding tokens, previous
question and gold explanation. Cold rows preserve physical observation,
explicit memories and seed, with empty dialogue/previous question and target
“Why what?”. Query replacement cannot truncate preceding history.

Each arm contains 512 rows: 16 previous-kind × hunger/fatigue groups, two
source histories per group, eight question assignments and both history
conditions. All 32 source row indices are distinct. Physical snapshots can
repeat after history is removed: the control has 64 unique active inputs and
448 same-target repetitions; novel has 368 unique inputs and 144 repetitions.
Counts are exposure-weighted training rows, not independent physical trials.
Always replying “Why what?” fits only 256/512 and zero warm rows.

Raw combined-input and active added-input audits find no target conflicts.
All added labels are in the existing 49-token bank. Full softmax denominator
compression error is at most 7.11e-15. First/tail live-cache two-head-gradient
parity passes in preparation. Eight training and 22 fresh phrases are distinct
from all 84 prior phrase plans and from each other.

Exposure weights are .81 old training, .09 previous body-wording expansion and
.10 new Why rows; the last group balances whole replies, including EOS. Both
fits use the same data/labels/exposure except current question wording. The
loss retains weighted correction MSE .001 and coefficient 1000 on the mean
exact full-vocabulary squared margin violations, margin .02.

The fixed mask protects all currently correct whole replies: rehearsal
7914/7915 (37139 tokens), contrast 8554/8560 (38001), previous new wording
496/512 (2569). Total **77,709 protected tokens**. The effective summed
coefficient is 1000/77709. Frozen outside-bank maxima for old data are reused
by SHA; previous-wording maxima are measured and their normalizers match the
existing compressed cache exactly.

## Optimizer, gates and evaluation boundary

Sequential two-thread CPU LBFGS fits: 300 iterations, 600 evaluations, 360
seconds per arm, learning rate 1, history 20, gradient tolerance 1e-7 and main /
strong-Wolfe change floors 1e-14. No adaptive caps, restarts, weights or
interpolation. Raw head, optimizer state and every closure are saved before
qualification. The installed line search can emit a final extra closure at the
configured evaluation boundary; actual counts are reported.

Each arm must preserve every starting-correct row in all three retained sets,
meet their original counts, fit >=487/512 Why rows and >=244/256 under **each**
history condition. Frozen 131 / protected payload 54 / language 28 / motor 24 /
first-and-tail cache gradients on all four datasets / original 120 turns and
24 episodes must pass. Both arms must qualify before any new fresh scoring,
including baseline. Failed fits remain valid negative results.

The new fixture uses seeds 90000..90047 and 22 guarded phrases. If both arms
qualify, compare starting warmstart baseline, control and novel on that same
fixture. Existing dialogue gates stay fixed: >=216/240 fresh turns, >=39/48
complete episodes, greeting >=95%, other kinds >=80%; cold >=216/240 and every
kind >=80%; original perfect, warm Hi48/48 and CPU operation. A later untouched
confirmation is still required before promotion. 88000 is consumed; it is not
rescored. 86000/87000 stay unscored and reserved 22000 is hash-only.

No architecture, word-projection, runtime/default, MCP installation, visual,
GPU, paid API, dependency, service or publication change. PR #8 stays draft.

## Results — training qualifies; exploratory acceptance fails

Both arms preserve every protected starting-correct reply. Old fits remain
7914/7915 and 8554/8560. Previous body-wording fit rises from 496/512 to 499
for control and 497 for novel, with zero lost protected rows in either arm.

| Why training rows | Starting head | Fitted head | Cold / 256 | Warm / 256 |
|---|---:|---:|---:|---:|
| Control wording | 496/512 | 512/512 | 240 → 256 | 256 → 256 |
| Novel wording | 399/512 | 506/512 | 209 → 256 | 190 → 250 |

Starting-head counts are retrospective measurements on the locked training
rows; they did not select data, tune fitting or change gates. Counts require
the whole teacher-forced gold reply plus EOS. They are not held-out results.
Both fits hit 300 iterations: control 427 closures / 137.98 seconds, novel
412 closures / 139.68 seconds. Minimum protected full-vocabulary margins remain
positive (.017016 control, .011549 novel). No extra budget or restart is used.

Independent audit reconstructs the full protection mask, verifies that all
original old-correct tokens remain included, checks paired supervision, and
replays every added cache row exactly. Objective/exposure/serialization/optimizer
checks, actual native predictions and lost-row counts pass. Frozen 131 tensors,
protected payload 54, language 28, motor 24 and first/tail two-head-gradient
checks on all four datasets pass. Both original 120-turn / 24-episode preflights
are perfect before fresh scoring opens.

| Exploratory 90000 measure | Starting baseline | Control | Novel | Required |
|---|---:|---:|---:|---:|
| Fresh turns | 209/240 | 209/240 | 212/240 | >=216 |
| Complete fresh episodes | 22/48 | 23/48 | 25/48 | >=39 |
| Fresh Why | 27/32 | 27/32 | 29/32 | >=80% |
| Cold turns | 204/240 | 203/240 | 206/240 | >=216 |
| Cold Why | 18/32 | 20/32 | 26/32 | >=80% |
| Original turns / episodes | 120/120; 24/24 | same | same | perfect |
| Warm Hi | 48/48 | 48/48 | 48/48 | 48 |

All three arms fail the overall fresh/cold/episode gates and per-kind gates.
Novel fresh object-description replies remain 11/16 and thanks 9/16. Cold
action-outcome replies regress from 14/16 to 10/16 and attempted-action replies
from 11/16 to 9/16. These changes account exactly for the modest overall cold
gain: Why +8, outcome -4, attempted action -2, net +2. Relative to the matched
control, novel gains six cold Why replies but loses two outcome and two attempted
action replies (and recovers one clarification), net +3 cold turns.

Endpoint pairing finds novel fresh five rescues / two harms and cold eight
rescues / six harms. Five of the six cold harms become “Why what?”; one changes
“It moved.” to “I could not eat it.” No correctness flips preserve the same
literal assertion after adding/removing “Because”, so the earlier prefix-alias
issue does not account for these changes. `paired-changes.json` preserves all
changed strings. Fresh histories can differ between arms; pairing is descriptive
and does not isolate a matched-prefix mechanism.

Balanced Why training transfers partly to new wording, but retention of correct
training replies does not guarantee retention of other held-out behavior.
The repeated clarification replies suggest an overbroad response to missing
dialogue on unfamiliar action queries; that remains an interpretation pending
matched input intervention. A next cheap test can replay the consumed cold
action/outcome harms with familiar question features while preserving text,
physical state and episodic evidence. If that rescues them, a new data proposal
needs non-Why cold contrasts at the same states, rather than more optimizer time.
The object-description history gap (11/16 fresh versus 15/16 cold) also warrants
controlled replay before treating it as purely lexical coverage.

No head is accepted, promoted or exported. Formal confirmation does not run.
90000 is now consumed; 88000 stays consumed, 86000/87000 remain unscored, and
22000 is hash-only. All previous failed studies remain failed.

## Execution corrections and final validation

The initial fresh entry (session 52934) stopped at legacy benchmark setup because
`schedule.json` was missing. No dialogue generation ran; the baseline output
directory was empty. The failure and original entry are preserved. Adapter
`d1ca6e2` supplies the unchanged old training benchmark schedule, pinned by SHA,
then invokes the unchanged scorer. Neither models, training data, evaluation
fixture nor acceptance criteria change. The resumed session 2402 completes all
three arms, and the frozen scorer recounts correctness flags and gates from raw
transcripts. See `scoring-entry-failure.json` and `score-adapter-entry.json`.

Final sequential CPU suite: **461 passed, four existing expected failures in
55.28 seconds**, after all model jobs end. This includes both the restored
historical Why matching test and the new pairing-integrity test. Runtime source
SHA remains `82f11002…`; normal defaults, MCP installation, visuals and PR #8
state remain unchanged. Numeric traces/gates are archived here; tensors and
full transcripts remain local with fingerprints in `local-artifact-sha256.json`.
