# Mean retention penalty control

Protocol/source frozen at 833c04d before preparation or fitting. Plan:
`research/tasks/retention-scale-plan-20261017.json`. Raw root:
`runs/retention-scale-20261017`. One offline two-thread CPU fit.

The preceding local curvature diagnostic measured penalty curvature 718615
versus base curvature .02321 along the same direction. This control changes
only the penalty scaling: coefficient 1000 times the sum of squared violations
becomes coefficient 1000 times their mean over all 75,122 protected tokens.
The implementation uses the identical summed-loss function with effective
coefficient 1000/75122 = .01331168. The denominator counts every protected
token, including currently inactive constraints; it never changes during fitting.

This changes the objective tradeoff rather than preserving its optimum. It
tests whether gentler retention pressure permits useful learning while still
meeting the actual old-reply gate. It does not establish an equivalent
preconditioner, global feasibility, or a general model-capacity conclusion.

Same saved +1 initialization, training examples/features/exposure weights,
49-by-192 plus bias head (9457 scalars), true full-vocabulary margin .02,
correction MSE .001, 300 iterations / 600 evaluations / 360 seconds, numerical
floors 1e-14. The matched comparator is the preceding precision study under
these same nominal caps; actual work can differ. The reused coefficient-zero
reference has older floors and is diagnostic only.

No restarts or adaptive weights are allowed. All prior failed studies remain
failed. Qualification requires old counts >=7914/7915 and 8551/8560, zero newly
lost old correct replies, added >=487/512, frozen 131 / payload 54 / language 28 /
motor 24 / first-and-tail cache-gradient checks, then original 120 turns and
24 episodes. A failed fit keeps all fresh 88000 scoring closed, including
baseline. Any qualifying head still requires fresh exploratory evaluation and
separate untouched confirmation before promotion. Reserved 22000 stays hash-only.

No runtime, default, architecture, visuals, dependency, GPU, paid service or
deployment changes. PR #8 remains draft and unmerged.

## Training result — qualification passes

The single fit uses 300 iterations and 452 evaluations in 112.80 seconds. It
fits rehearsal 7914/7915, contrast 8554/8560, and added **496/512**, with **zero
newly lost old correct replies** and three old contrast rescues. Added fit gains
62 rows over the matched summed-penalty precision study and 80 over baseline.
These are teacher-forced whole-gold-plus-EOS training counts, not held-out results.

Independent verification reconstructs the protection mask, weighted objective,
serialized FP64-to-FP32 head, all old predictions, fit counts and lost-row
indices. Frozen 131 tensors / protected payload 54 / language 28 / motor 24 and
first-and-tail cache-gradient checks on all three datasets pass. Original
preflight dialogue is perfect: 120 turns / 24 episodes.

The final objective is .00531951883305 (base .00531694934509, unscaled summed
hinges .000193025075). Minimum protected full-vocabulary margin is .0103251;
no outside-bank constraints are violated. Gradient maximum .00041137 remains
above 1e-7; this is an iteration-capped result, not a convergence claim.

Candidate SHA256:
`09feb78ff857a2fc661d164ef2dfce782dab067a63a372b31c1d7dad77b3e02c`.
Exploratory scoring opens only after the independent audit and original dialogue
gate complete. Entry receipt verifies no prior 88000 fresh transcripts existed
in any of the six retention-study roots. Scorer frozen at 8c13101 before entry.
The fixture is consumed by this study and cannot be called untouched afterward.

## Exploratory evaluation — fails; no promotion

The frozen scorer independently rechecks every stored correctness flag and
recounts all unchanged gates from the raw transcripts.

| Measure | Original baseline | Mean-penalty candidate | Required |
|---|---:|---:|---:|
| Fresh correct turns | 199/240 | 200/240 | >=216 |
| Complete fresh episodes | 19/48 | 19/48 | >=39 |
| Original correct turns | 120/120 | 120/120 | 120 |
| Original complete episodes | 24/24 | 24/24 | 24 |
| Warm Hi | 48/48 | 48/48 | 48 |
| Cold correct turns | 200/240 | 183/240 | >=216 |

Both fail the overall and per-kind fresh/cold gates. Candidate fresh rates
include happened 62.5%, tried 50%, state 65%, Why 78.125%. Candidate cold Why
falls from baseline 24/32 to 8/32; cold tried falls 9/16 to 7/16, while hungry
improves 24/26 to 25/26. All other cold per-kind rates are unchanged. These
components account exactly for the 17-turn cold loss: -16 -2 +1 = -17.

Endpoint pairing finds fresh nine rescues / eight harms and cold one rescue /
18 harms. Fresh histories can differ, so these are descriptive comparisons,
not matched-prefix causal effects. The retrospective `paired-changes.json`
preserves all 24 changed replies in each scope. Two fresh harms and one fresh
rescue preserve the literal assertion after adding/removing “Because”; the
existing directional alias grader is unchanged. No cold changes have that tag;
the cold regression is not explained by this prefix issue.

Scaling permits considerably better training fit while retaining old correct
training replies. That gain does **not** establish held-out retention or
generalization. The training gate was necessary but insufficient. The candidate
fails exploratory acceptance, is not promoted/exported, and does not authorize
formal confirmation. Existing runtime reference and PR #8 remain unchanged.
86000/87000 remain unscored, reserved 22000 stays hash-only; 88000 is now consumed.

Next discriminating test: matched replay on these already-consumed cold Why
failures, fixing body/world/empty history and swapping only unfamiliar question
wording for familiar training wording in both frozen heads. This can isolate a
wording effect at those prefixes before proposing more training data or capacity.
Training already contains standalone Why rows; absence of that category is not
an established explanation. Do not tune against 88000 and call it fresh again.

Final sequential CPU suite: **460 passed, four existing expected failures in
53.96 seconds**. Raw output: `full-pytest.log`; compact receipt: `validation.json`.
No heavy experiment was active during testing. Numeric traces and gate receipts
are archived here; tensors and full generated transcripts remain local, with
SHA256 fingerprints in `local-artifact-sha256.json`.
