# Previous-question decodability across speech fusion

Completed diagnostic; no controller training or behavior change. PR #8 remains
draft and separate from Gemini's visual work. No merge, model promotion, reserved
evaluation, dependency, paid call or GPU operation.

The competing explanations were weak previous-word projection, harder linear
decoding after world/hidden fusion, and a downstream decoder problem despite
available features. This measures decodability; it does not localize semantic
information or establish that any measured representation causes reply errors.

Freeze the learned body-gated candidate from the previous experiment, SHA
561432dfd7b54faaea772a54c995e8c117bad153a7cef8eef14ebfe3e658e872.
Use the existing first-reply-token caches for 1,467 training Why rows; no gold
reply token enters the features. Labels are mechanical previous-question types:
hungry, sleepy, priority (state/need share the same grounded reason family), and
empty. Training counts are 269/187/755/256 respectively. Reproduce ALL 240
already-consumed 85000-world replies exactly, then inspect their 32 Why contexts.
Test has hungry8/sleepy8/priority16, eight distinct previous-question strings and
two current Why strings. These are 32 contexts, not 32 independent paraphrases.
Every test previous-question string is normalized-disjoint from training.

Capture the identical first prediction position in each representation, before
any reply token. Compare raw previous words512, previous-only projection64,
current+previous word projection64, world/body-only64, joint preTanh64, joint
Tanh64, and learned body-gated192 features. Row-L2 normalize, then fit the same
class-balanced ridge alpha=.01 with intercept, plus three fixed row-shuffled
label controls. Different-dimensional references are not capacity-matched
localization comparisons. Teacher-forced training versus self-generated test
history is a shared distribution shift. No layer-norm ratio is used as evidence.

Source/protocol 252322d initially used (h+world)+words rather than the actual
h+(world+words) floating-point ordering. Before reading pilot outcomes, corrected
instrumentation99e58ea freezes V2 and requires torch.equal with actual cal.latent
on EVERY extraction. Original source/protocol/capture/results remain preserved.
Both runs give identical prediction vectors for all 28 probes; the superseded
pilot is not the decision record. There is no tolerance relaxation or resampling.

| Representation | Dimensions | Correct /32 | Shuffled controls /32 |
| --- | ---: | ---: | --- |
| Previous words |512|32|5,3,10|
| Previous-only projection |64|27|8,3,5|
| Full word projection |64|27|14,8,9|
| World/body only |64|4|6,8,7|
| Joint preTanh |64|27|13,9,11|
| Joint Tanh |64|19|6,10,15|
| Learned body-gated |192|14|5,11,11|

The prospective causal-followup gate FAILS: full word projection is27/32, below
the required28. The other gates pass: word-to-Tanh drop>=4, maximum relevant
shuffled score<=20, world-only<=20. Do not treat three passing subgates as a
passing protocol, or launch automatic patching/architecture changes from it.
The result does not establish missing information, a language-encoder deficit
or a capacity ceiling. The full speech decoder also receives the direct ancestor
hidden-state path, which is not represented by the joint-Tanh probe alone.

## Post-hoc numerical check

After observing the profile and failed gate, separately froze83dda0d before
evaluating an inverse-Tanh check. No refit: use the SAME existing preTanh probe
weights with preTanh, native Tanh, inverse-Tanh and clipped-preTanh features.
Inverse uses FP64 atanh after clipping to the largest FP32 value below1.

| Fixed preTanh probe applied to | Train /1467 | Test /32 |
| --- | ---: | ---: |
| Original preTanh |1442|27|
| Native Tanh |1045|11|
| Inverse-Tanh |1290|25|
| Clipped original preTanh |1290|25|

The main table's19/32 Tanh result refits a Tanh-specific probe; the11/32 here
uses the unchanged preTanh probe. These are different comparisons.
FP32 saturation is substantial: 28,393/93,888 training coordinates (30.24%) and
580/2,048 test coordinates (28.32%) equal ±1; every row has some saturation.
Inverse transformation restores much of the fixed probe's readability, while
clipping prevents exact recovery. Inverse and clipped-pre predictions match
on every test row; their training prediction vectors differ despite equal counts.
This supports a geometry/precision qualification to the linear-probe result,
not a claim that higher precision or a new activation would improve dialogue.
The original failed follow-up gate remains failed.

## Connection to actual replies

All five previous-projection probe errors follow the exact question “Is your
fatigue high at this moment?”. All five corresponding Why replies fail, although
the raw-word probe labels all five correctly. Across the306 unique existing
training queries, none contains the substring stem `fatigu`. This is a narrow
lexical inventory, not proof that fatigue semantics are unavailable everywhere.

The probe is not a behavior oracle: all three Why replies following “Is your
hunger high at this moment?” are correct while the joint-Tanh probe mislabels
all three. Another case has correct probe labels but a wrong complete reply.
These dissociations rule out treating probe accuracy as controller accuracy.

The next useful direction is a separately frozen language-coverage feasibility
study with genuine training-only paraphrases and matched repeated-old-data
controls. It must use new untouched evaluation wording/worlds if training is
eventually justified. Do not patch the consumed fatigue sentence, repeat the
already-run broad canonical-word oracle, or infer a need for a larger encoder.
No new curriculum, controller or causal intervention has been prepared or run.

Independent verification recomputes all1,467 training and32 test feature rows
for seven representations, exactly replays all32 conditional Why replies and
token prefixes, verifies all28 ridge normal equations (maximum residual5.29e-15),
all predictions and gates, and exact unchanged model tensors. The inverse check
was independently recomputed with the log1p identity and all four prediction
vectors verified. Raw captures/weights remain in runs; hashes are archived here.
CPU regression suite:454 passed, four existing xfails in68.11 seconds.
No runtime/visual/default/rollback change. Reserved data remain hash-only.
