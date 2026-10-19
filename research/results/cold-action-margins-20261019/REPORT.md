# Cold action/outcome token margins — 2026-10-19

All six known regressions diverge at the first output token. At these exact
prefixes, changing only the9457-scalar calibrator's weights reproduces each novel
first-token choice; changing only its bias preserves each starting choice. This
also holds for all32 original cold cases. The regression is an input-dependent
readout-weight effect under these conditions, rather than a bias-only shift.

A separately labelled post-hoc census finds zero cold attempted-action or outcome
training rows. That supports a matched cold non-Why coverage experiment, not a
claim that such training already repairs the model.

## Frozen measurement

Protocol, runner and independent audit frozen at **653aaa0** before model calls.
All32 consumed90000 cold tried/happened cases,16 each, original wording only;
starting head09feb78f versus novelWhy eeff7dd7. No new wording search. Same
physical observations, memories, current text and empty dialogue as the prior
factorial study.64 original temperature0/max16 generations reproduce the archived
full raw/parsed outputs, tokenIDs, digests and first inputs; clean loaders repeat
first4 cases/head (8calls). Total72 calls CPU2,16.2554s within120s cap.

Capture each actual h/f/u input and selected token, including EOS. Reconstruct
raw replies from selected tokens and account explicitly for the runtime's
first-token physiological bonus. At the first step and first differing decision,
compare the heads on identical common-prefix tensors. All8 differing pairs
diverge at step0; other24 token sequences match completely. Thus32 probe rows
suffice; no differing later prefix is misrepresented as a matched comparison.

“Native” here means the frozen speech readout before the9457-scalar calibrator,
including its existing learned sensory/body/utterance conditioning and the same
runtime first-token bonus. It does **not** mean an unadapted ancestor LM.

## First-token results

| Scores on the same32 original prefixes | First token is Why |
| --- | ---: |
| Native | 1 |
| Starting weights and bias | 4 |
| Novel weights and bias | 11 |
| Starting weights, novel bias | 4 |
| Novel weights, starting bias | 11 |

The bias-only counterfactual preserves the starting full-vocabulary argmax in
**32/32** cases. The weight-only counterfactual matches the novel argmax in
**32/32** cases. These are cached single-token counterfactuals, not freely decoded
replies or episode-success measurements. All winner gaps exceed the frozen
2e-5 stability threshold: smallest gaps0.08313 native,0.27269 starting,0.93284
novel,0.18296 bias-only,0.97564 weight-only. No observed flip is a near tie.

Original whole-reply controls remain25/32 starting and19/32 novel. The8 first-token
changes comprise6 new whole-reply failures plus2 changes between already-wrong
replies (indices68 and189 become Why). No whole-reply rescue in this cohort.

## Six regressions: paired score margins

Margin is novel-selected token minus starting-selected token, evaluated on the
identical prefix. Positive favors the novel choice. Values in logit units.

| Index | Starting → novel token | Starting margin | Novel margin | Bias contribution to change | Weight contribution to change |
| --- | --- | ---: | ---: | ---: | ---: |
| 69 | I → Why | -0.60308 | 2.75735 | 0.11107 | 3.24935 |
| 99 | It → I | -0.36198 | 0.93284 | -0.04279 | 1.33762 |
| 128 | Not → Why | -3.26944 | 1.71654 | 0.07147 | 4.91451 |
| 129 | I → Why | -2.37527 | 5.46025 | 0.11107 | 7.72445 |
| 159 | It → Why | -5.17714 | 1.43452 | 0.06828 | 6.54337 |
| 188 | Not → Why | -3.15129 | 2.04869 | 0.07147 | 5.12852 |

Each bias-only choice remains the correct starting first token in these6 cases;
each weight-only choice matches the novel erroneous first token. This does not
establish correctness of any hypothetical full counterfactual reply.

For the5 new Why errors, the pairwise margin changes are3.36–7.84, versus shared
bias contributions0.068–0.111. The weight effects vary with the input. Across
all32 cases, the Why-versus-fixed-starting-nonWhy-rival margin change spans
**-1.76864 to7.93288**. Case99's Why margin actually decreases by1.08093 while
its competing I token wins over It. A uniform increase in clarification bias
does not describe the observed changes.

`recount.json` gives the full decomposition into bias, z, Hsign*z and Fsign*z,
native margins, counterfactual argmaxes and gaps for every case. These are algebraic
parameter blocks: within a physiological quadrant the gated blocks are signed
copies of the same latent z, not independent semantic mechanisms. No causal
localization to hunger/fatigue follows from a large block contribution.

## Physical and episodic evidence audit

All32 gold labels match the existing fixture's recipe applied to working state:
no recorded action → Not yet / I do not know yet; rejected eating → tried to eat /
could not eat; successful push → pushed / moved; successful eating → ate /
feel less hungry. This is an audit of the existing authored supervision, not a
new human judgement or hidden-affordance oracle. No target label enters inference.

Four regression rows69/128/129/188 have empty working action/status and no memories.
Rows99/159 record successful pushes; their stored memories agree on action and
status and record positive displacement. The actual memory projection receives
the stored vectors with the expected mask. The input working-vector tail matches
the recorded working state. The relevant evidence is present; whether the frozen
latent uses it sufficiently is not established by this audit.

Existing representation limit: PUSH and EAT share the working-vector verb slot.
All8 push rows exhibit that alias. The memory content vectors preserve distinct
PUSH/EAT slots, and actual prefix projection receives those memories. The alias
is unchanged across heads; it is not isolated as the cause of this regression.
No representation code is changed.

Four successful-eating rows113/114/173/174 (two episode snapshots, each queried
twice) have no stored memories. Working state records eat/success, so their
recipe labels match, but these snapshots cannot independently verify a hunger
before/after delta. Consumed targets also legitimately disappear from perception.
These limitations are preserved, not filled in with invented evidence. They do
not affect the6 known regression cases.

## Post-hoc training-coverage census

After completing the frozen measurement, `coverage_audit.py` counts all17499
rows from the actual four training sources. Cold means both history_tokens and
previous_question are empty, matching these replay inputs. This was an additional
read-only census after seeing the score results; it is not a predeclared outcome
or a new controlled training experiment. Sources and hashes are in `coverage.json`.

| Source | Tried total / cold | Happened total / cold | Cold Why |
| --- | ---: | ---: | ---: |
| Old rehearsal | 684 / 0 | 684 / 0 | 64 |
| Old contrast | 204 / 0 | 204 / 0 | 192 |
| Prior body-wording batch | 0 / 0 | 0 / 0 | 0 |
| New balanced Why batch | 0 / 0 | 0 / 0 | 256 |

All512 cold Why rows target Why what. There are888 attempted-action and888
outcome rows, **zero cold rows of either kind**. Warm training retention therefore
does not itself constrain the cold action/outcome distribution. This is a
specific coverage gap consistent with the regression; it is not a demonstrated
causal remedy or proof that no other training deficit matters.

## Verification and next decision

Independent audit reconstructs native scores and192 features from cached hidden,
sensory and utterance tensors, reconstructs each head's49 corrections and full
vocabulary scores exactly, and checks common-prefix tensor identity. Every
noncalibrator checkpoint state entry matches. All parameters and bound files
remain unchanged. Float64 block-sum attribution matches FP32 margin changes
within2e-5; maximum residual in the32 Why-pair decompositions is3.96e-6.
Tampered score records are rejected. All72 calls,64 controls and8 repeats accounted.

Focused existing replay, gate, working-state and memory tests: **34 passed in3.56s**.
No production source changes or new full-suite claim. Receipts, source, raw-file
hashes and independent recount accompany this report; raw traces/cached tensors
remain at `runs/cold-action-margins-20261019`.

Next: prepare a frozen matched coverage ablation from existing training-only
action/outcome histories, adding cold counterparts balanced with warm examples
and retained Why examples. Keep9457 trainable scalars, frozen projection and
explicit old/prior/Why retention gates; compare against matched warm repetition
before considering more budget or capacity. Do not copy consumed90000 wording or
snapshots into training. No new fit is executed here, and any candidate still
needs new whole-episode evidence and untouched confirmation before promotion.

No held-out evaluation, training, promotion, export, runtime/default/MCP/visual,
paid/GPU/dependency/service changes.90000/88000 consumed;86000/87000 unscored;
22000 hash-only. PR8 remains OPEN+DRAFT and unmerged.
