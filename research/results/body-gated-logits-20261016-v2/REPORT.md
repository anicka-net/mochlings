# Matched raw and learned physiological gates on frozen speech features

Completed; corrected source/protocol frozen at 505df37 before fitting or scoring.
The initial 1c85b89 preparation stopped with a missing `ambiguous` phrase key
before writing development.json, fitting or scoring. Its protocol, executed
source and error log remain in runs/body-gated-logits-20261016. V2 also corrects
question wording to express the fixture's pointed-object and preceding-answer
tasks faithfully. No generated response outcomes informed these corrections.

Freeze all 131 original controller parameter tensors. Expand the existing joint
64D Tanh speech latent z into [z, Hgate*z, Fgate*z]. Raw gates use continuous
2H−1 and 2F−1. Learned gates use signs from the previously frozen independent
physiological affine head, mapped to ±1. That four-coefficient head was fitted
in the earlier feasibility experiment on 59 native plus 16 synthetic body
vectors with mechanical hunger/sleepy labels and a known dependency assignment.
This is an explicit supervised physiological prior, not emergent grounding.
Both variants consume the same observable body fields; neither receives hidden
affordance truth, question-type labels or response lookup tables at runtime.

Each new head maps 192 features to corrections for the same 49 training-reply/EOS
token IDs: 9,457 scalars in two tensors. All original vocabulary scores remain
available. No new encoder or training rows. Reuse the original 75,175 cached
tokens, baseline logits, exact outside-bank normalizers and schedule-derived
weights from the previous calibration. Full-corpus float64 CPU LBFGS uses the
same maximum 100 iterations/200 evaluations/300 seconds and .001 logit correction
MSE, followed by FP32 serialization. Raw takes 25.530 seconds/110 closure calls;
learned takes 28.258 seconds/115 calls. Same algorithm and bounds do not mean
equal actual compute. Archived native6k is an AdamW continuation, so comparisons
against it also change optimizer and parameterization.

Both arms pass every pre-scoring gate: initial 1,024 logits and 15 replies exact;
all-state roundtrip; 54 protected payload tensors; ordinary strict loader rejects
the experimental keys; old parameters, 28 raw language losses and 24 motor cases
exact; first/tail live/cache CE and both new head gradients agree. The custom
loader validates fixed body coefficients and token IDs and freezes all parameters.
Whole-reply teacher-forced fit must not decrease on either old training dataset,
and original dialogue must remain 120/120 turns and 24/24 episodes, before ANY
new-fixture scoring. Both arms pass. No gate was relaxed.

| Endpoint | Rehearsal /7915 | Contrast /8560 |
| --- | ---: | ---: |
| Initial4k |7905|8267|
| Previous calibration |7910|8426|
| Raw gates |7915|8479|
| Learned gates |7914|8551|

New 85000..85047 worlds use 22 normalized-disjoint phrases frozen before fitting.
Every endpoint uses this identical fixture and unchanged acceptance thresholds.

| Endpoint | Fresh /240 | Complete /48 | Cold /240 | Warm /48 |
| --- | ---: | ---: | ---: | ---: |
| Native continuation |209|22|217|48|
| Previous calibration |211|23|222|48|
| Raw gates |207|22|225|48|
| Learned gates |217|28|225|48|

Cold evaluates turns without conversational history and changes Why targets to
`Why what?`; its gap from fresh is not a pure history ablation.

All original turns and episodes remain perfect. Learned gates gain eight fresh
turns and six complete episodes versus native; six turns/five episodes versus
the previous calibration; ten turns/six episodes versus matched raw gates.
This is a gain on one exploratory phrase/world batch, not evidence of a robust
general improvement or an acceptance pass. All arms fail acceptance. Learned
gates meet the aggregate fresh and cold turn thresholds, but complete episodes
are below 39/48, fresh sleepy is 5/8, fresh Why is 22/32, and cold sleepy is 3/8.
There is no promotion, reserved evaluation or runtime/default/MCP change.

Native→learned fresh per-kind changes include hungry 20→23/24, Why 19→22/32,
state 34→35/37, see 15→16/16 and tried 14→15/16, with clarification harm 16→14/16.
These are descriptive comparisons of complete generated trajectories; preceding
histories can differ, so they do not isolate a single causal prefix intervention.

Two retrospective diagnostics narrow the next question without changing any
controller. Seven of learned's ten failed Why turns follow a correct preceding
reply (native: nine of thirteen). Thus prior incorrect answers do not account
for most failures. The already fitted native-word ridge probe recognizes 21/22
new phrase types, including both Why strings; it mislabels one fatigue question
as hungry. Probe scores measure annotated-label recoverability, not calibrated
probabilities, controller use or understanding. No classifier enters inference.
Before another broad training change, the next proposed diagnostic is to compare
previous-question type decodability before and after word/world fusion on exact
consumed prefixes, followed by matched causal patches if a gap appears. That
diagnostic has not run; these results do not establish where information is lost.

Independent verification reconstructs ALL 75,175 feature vectors for each arm,
the complete weighted CE-plus-penalty objective, FP64→FP32 head serialization,
CPU LBFGS state and actual closure counts, all 131 old tensors and 54 protected
payload tensors, 28 language losses, 24 motor cases and 15 serialized fresh
replies per arm. All original rows/caches/schedules and reserved hash remain
exact. Separate raw-transcript recounts verify every dialogue gate.

Isolated CPU preflight, two threads, cached-hidden full single-token speech head:
raw 3.1089→3.3338 ms (+7.24%); learned 3.2363→3.3447 ms (+3.35%). Both pass
<=20ms and ratio<=1.35. These exclude ancestor forward and whole replies.
Full CPU suite: 444 passed, four existing xfails, 67.53 seconds. Later generation
overlaps the short query-probe application and independent audit; its timings
are not isolated comparisons. No paid calls, GPU, dependency, export or public
publication occurred. Raw evidence and all attempted setups remain preserved.
