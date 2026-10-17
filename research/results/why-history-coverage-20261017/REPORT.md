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
