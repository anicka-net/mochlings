# Proposed balanced body/query/history curriculum

Status: concrete data design with symbolic preflight, **not a frozen fit or a
training-ready physical dataset**. No model was called to prepare this design.
Machine-readable factors and exact parent hash:
`research/tasks/body-context-curriculum-proposal-20261020.json`.

The static inventory found no conflicting labels among identical recorded inputs,
but no saved Why training examples after an inconsistent/unrecognized body reply.
Exact query/target/body groups often contain just one EC pair or history depth.
The factorial studies show input interactions, not that this curriculum will work.

## 1. Target convention and provenance

Use the actual retained preceding question/reply and current observable body.
These are assistant-authored supervision conventions; reference cases have not
been independently human-reviewed. They are neither runtime response rules nor
claims about subjective intention. Offline labels must never enter neural inputs.

| Retained antecedent | Proposed Why target |
| --- | --- |
| Hungry Yes, with hunger ≥ .35 | Because I am hungry. |
| Hungry No, with hunger < .35 | I am not hungry. |
| Sleepy Yes, with fatigue ≥ .85 | Because I am sleepy. |
| Sleepy No, with fatigue < .85 | I am not sleepy. |
| Supported hungry/state or want-eat claim | Because I am hungry. |
| Supported sleepy/state or want-rest claim | Because I am sleepy. |
| Ready/play claim with both drives below thresholds | Because I am curious. |
| Unsupported, unrecognized, absent or incomplete antecedent | Why what? |

Follow the **actual supported claim**, not the canonical state argmax. If both
hunger and fatigue are high, either hungry or sleepy can be supported; the reason
must follow whichever claim was actually uttered. Likewise, asking to eat or rest
can have a supported drive even when the old target builder prioritized another.
For the limited play convention, both HF drives must be below thresholds. This
is a declared teaching task, not a general account of preferences.

`policy_v2.py` implements this proposed finite-vocabulary target builder only in
the research package. Sixteen reference cases pass, including simultaneous drives
and incomplete context; it preserves all 2,235 existing Why source labels. The
frozen inventory's v1 classifier mirrors the old canonical-priority convention;
its status names are not a truth test for every alternative statement. No existing
row, old score, alias table or acceptance target is rewritten.

Unknown/inconsistent question metadata is a data error to quarantine, not a way
to silently create negative examples. A previously true statement can disagree
with current physiology after a real transition. Clarification handles the lack
of a uniquely supported referent; it does not identify a model error or invent
what the earlier body state was. Use old primary grading unchanged, including
the known negative-explanation alias limitation. Calibrate any alias extension
separately before applying it to a new prospective score.

## 2. Exact candidate matrix

| Factor | Values / count |
| --- | --- |
| Existing consumed training-world seeds | 20000, 20001; two minimum rehearsal seeds |
| Hunger | .15, .34, .36, .65 |
| Fatigue | .15, .84, .86, .90 |
| Energy | .45, .85 |
| Curiosity | .25, .75 |
| Previous body-question kind | hungry, sleepy, state, need |
| Current Why wording | Two frozen source-frequency ranks |
| Previous-question wording | Two frozen source-frequency ranks, independently crossed |
| History | Local question/reply; or three neutral exchanges then question/reply |
| Antecedent | Supported; unsupported; unrecognized |

Exact words are in the JSON proposal, reused from consumed familiar questions.
Supported replies rotate between available true claims in dual-drive cases;
unsupported replies select an unsupported claim. The unrecognized example is
`I do not know yet.`. These are **authored histories**, not sampled parent mistakes.
Neutral exchanges are Hi!/Hi!, Thanks!/You are welcome., Hello!/Hi!.

Warm recipes: 2 worlds × 16 HF pairs × 4 EC pairs × 4 kinds × 2 histories ×
3 antecedent classes × 2 previous wordings × 2 Why wordings = **12,288**.
Cold recipes: 2 worlds × 16 HF pairs × 4 EC pairs × 2 Why wordings = **256**.
Total **12,544 symbolic recipes**, with 4,096 supported, 4,096 unsupported,
4,096 unrecognized and 256 missing-context examples. All current/previous
wording combinations are crossed; they are not locked together as a shortcut.

The executable design preflight and independent recount pass every recipe.
Tokenization uses real append-by-append rolling context, cap128; maximum is 87
actual tokens. All 12,288 immediate antecedents remain complete, and every
history annotation matches the retained prefix. No symbolic input repeats.
These are not 12,544 independent worlds or observed physical transitions.

Next preparation must instantiate real reset worlds and prescribed initial body
fixtures, capture unprivileged observations, and verify slot/appearance/ID and
label-leakage invariance. The creature controller must not set its own body.
Raw symbolic recipes contain no actual sensory frame and must not be fed directly
to a trainer. Recompute encoder inputs and frozen-backbone states from each real
body/text combination; never splice old hidden caches or transplant activations.
Memory stays explicitly empty for this body-only addition. Existing experience,
action and memory rehearsal remains intact and separately tested.

## 3. Matched training comparison

Use the same frozen `starting` checkpoint for unchanged-parent, repetition-control
and curriculum arms, preserving the existing experimental loader and 9,457-scalar
calibrator. No backbone, vocabulary, adapter, body classifier or language-projection
expansion is proposed. Parent identity/hash is in the proposal. Optimizer settings,
masses and budgets need a later frozen fit protocol; none has run here.

Control additions contain 12,544 repetitions of old Why rows, selected without
model outcomes. Match exact target and HF-threshold-stratum counts to candidate
recipes; sort source path/index and cycle with replacement. Feasibility is checked
for every recipe; 2,235 distinct old source rows are actually used. Match total
new reply mass and fit budget between arms. Original rehearsal and constraints
are identical. The comparison tests the combined curriculum package; it cannot
attribute a later improvement uniquely to one new factor.

No parent-correct row may be lost. Measure parent-correct sets on all applicable
old corpora before fitting; do not pretend every one of the 18,011 rows was already
fit correctly. Preserve the established source-fit minima and original 100%
conversation gate. Proposed addition-fit gates: ≥95% overall, each antecedent
class, each body-question kind × HF stratum × antecedent class, both cold queries,
and each negative explanation. Check both Why and previous-question wordings.
The many clarification rows must not let an always-clarify policy pass the
supported-reason gate. Full retained-correct loss, not only aggregate accuracy,
is the primary regression condition.

## 4. Preparation and evaluation sequence

1. Build immutable real observations and exact authored token histories, plus
   source/proposal/code/parent hashes. Detect conflicting targets in numerical
   encoder/context inputs. Fix metadata only in newly built records; archive
   historical annotations unchanged. Reject unavailable context or leakage.
2. Run an outcome-independent cache parity/CPU pilot: one row per 4 kinds ×
   4 HF strata × 3 antecedent classes × 2 history modes (96), plus 16 cold rows.
   Retain EC and wording variety in this fixed selection. Check direct versus
   cached logits/denominators, gradients and full physical/question inputs.
   Use the actual memory-projection capture path from the audited repair if any
   memory-bearing rehearsal is instrumented. Stop on failed controls.
3. Use measured pilot CPU time/memory to propose a concrete capped full-cache and
   fit budget. Only then freeze the matched fit, weights, protected-correct sets,
   output schedule and abort conditions. This specification does not authorize
   a fit or a larger model by itself.
4. Before evaluating any candidate, freeze two disjoint 24-world five-turn banks:
   development and confirmation, each with eight body, eight experience and eight
   clarification worlds. Allocate genuinely unused seeds after checking the
   declared ledger and concurrent work. No new bank has been allocated here.
   Fix familiar and genuinely unseen wording conditions separately; do not call
   source-frequency words or consumed development questions unseen.
5. Execute complete exchanges with actual replies retained after each append,
   unchanged greedy decoding/context/token budgets, explicit memory policy and
   faithful raw/token/first-input capture. Compare unchanged parent, repetition
   control and candidate on exactly the same physical fixtures. No source lookup,
   per-case rescue selection, truncation retry or gold-history substitution.
6. Keep old primary metrics and criteria: turn ≥.90, complete exchange ≥.80,
   greeting ≥.95 and every other kind ≥.80, plus all existing retention/invariant
   gates. A separately declared context-repair score can use policy_v2 on actual
   antecedents, but never replace an old failure or raise old scores. A later
   candidate can improve clarification after a wrong reply while the original
   complete exchange still fails; report both honestly.
7. Confirmation must remain unseen until the frozen development gates pass.
   Source-fit success alone does not open confirmation or imply acceptance.
   Preserve motor/plain-text-language behavior and measure whole CPU generation,
   not just cached readout timing, before any runtime recommendation.

86000/87000 remain unscored;22000 remains hash-only;94000 remains consumed.
No GPU use, paid inference, service/dependency change, public publication,
checkpoint promotion or default change is part of this preparation.
