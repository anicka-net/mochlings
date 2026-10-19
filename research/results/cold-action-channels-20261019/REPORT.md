# Cold action/outcome wording-channel factorial — 2026-10-19

Familiar text alone rescues three of the five new “Why what?” regressions under
one fixed familiar phrase per kind. Familiar text and features together rescue
only one of those five. Two remain incorrect in every tested condition. These
local rescues coexist with new errors across the complete32-case cohort; wording
substitution does not provide a general fix or establish lost grounded knowledge.

## Frozen inputs and controls

Protocol, runner and independent audit frozen at **8890c4e** before generation.
Same all32 consumed90000 cold action/outcome cases,16 attempted-action and16
outcome. Starting research head09feb78f and novelWhy head eeff7dd7, frozen;
no runtime/default change. The two familiar phrases per kind were selected in
prior study1a59e62 by training frequency, not selected again using these results.

| Kind | Phrase A | Phrase B |
| --- | --- | --- |
| tried | Tell me the action you took with the object. | What have you tried doing to this object? |
| happened | Tell me what your interaction caused. | What did you notice after your attempt? |

Cells are indexed **(TEXT, FEATURES)**: O original unfamiliar wording,
F familiar wording. OO original, OF feature-only, FO text-only, FF joint.
Observation, stored memories, seed and empty dialogue remain fixed. Text changes
through the shared replay helper; feature changes only through the explicit
current-question argument to the native generator. No target or kind label is
passed as a model feature.

All192 previous OO/OF controls reproduce prior full raw/parsed replies, input
tokenIDs, digests and captured input tensors before256 new FO/FF interventions.
Clean loaders repeat first4 cases, all7 specifications/head (56calls). Total504
CPU2 temperature0/max16 generations,97.0940s within frozen240s cap. No retries,
fits, additional phrasings or condition changes.

## Complete-cohort results

Correct replies/32. A and B each combine the corresponding kind-specific phrase;
these are paired diagnostic conditions, not independent sample populations.

| Head | OO | OF A | OF B | FO A | FO B | FF A | FF B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting | 25 | 26 | 26 | 20 | 25 | 21 | 26 |
| Novel Why | 19 | 20 | 20 | 16 | 20 | 17 | 21 |

Per-kind results, out of16:

| Head / kind | OO | OF A/B | FO A/B | FF A/B |
| --- | ---: | ---: | ---: | ---: |
| Starting / tried | 11 | 13 / 11 | 7 / 14 | 7 / 13 |
| Starting / happened | 14 | 13 / 15 | 13 / 11 | 14 / 13 |
| Novel Why / tried | 9 | 10 / 9 | 5 / 10 | 6 / 11 |
| Novel Why / happened | 10 | 10 / 11 | 11 / 10 | 11 / 10 |

Novel text-only A rescues5 previously incorrect replies while harming8 correct
ones (19+5-8=16); B rescues2/harms1 (20). Joint A rescues2/harms4 (17);
joint B rescues2/harms0 (21). In the starting head text-only A rescues5/harms10,
B rescues3/harms3; joint A rescues4/harms8, B rescues4/harms3.
Full case IDs, both heads and all cells are in `recount.json`.

## Six previously observed regressions

Every regression from the prior study is included. “Rescue” here means the
unchanged alias-aware exact grader accepts the generated reply; no partial credit.

| Index | Gold | Novel OO | Correct intervention cells |
| --- | --- | --- | --- |
| 69 | I do not know yet. | Why what? | FO A, FF A |
| 99 | It moved. | I could not eat it. | OF B, FO B |
| 128 | Not yet. | Why what? | FO A |
| 129 | I do not know yet. | Why what? | None |
| 159 | It moved. | Why what? | None |
| 188 | Not yet. | Why what? | FO A |

Case69 is restored by changing the text with either original or familiarA
features. Cases128/188 are restored only in the inconsistent FO A condition;
changing their features as well returns “Why what?”. Case99 is restored by either
single B-channel change, but the joint B reply is “I do not know yet.”. Case129
remains “Why what?” throughout. Case159 remains incorrect; joint A changes it to
“I do it.”. Raw malformed outputs such as case99 FF A “I could it eat it.” are
preserved and graded incorrect, without correction or retry.

Among all novel OOincorrect/FFcorrect pairs, the predeclared classification gives:
A: one feature-only-sufficient and one text-only-sufficient pair; B: one both-
singly-sufficient and one joint-required pair. These classify only joint rescues;
they do not cover every isolated rescue or establish global channel necessity.

## Audit, interpretation and next decision

Independent audit accounts for all504 attempts, verifies192 full prior controls,
56 exact clean-loader repeats, frequency selection, unchanged grader and all
paired counts. Actual utterance-feature samples/tensors match the requested
wording; previous-question half is zero. Sensory tensors remain fixed; text IDs
and pre-first-token hidden states match when only features change; utterance
features match when only text changes. Both changed channels actually vary.
Input tensor/token identities also match across heads in every condition. All
parameters and bound input files remain unchanged; reserved22000 hash-only.
Corrupted feature-question and token-ID records are rejected.

Focused existing replay/gate/history tests: **14 passed in3.40s**. No production
source changes; no new full-suite claim. Execution/validation receipts and raw
output hashes accompany this report. Raw records remain under
`runs/cold-action-channels-20261019`.

The result establishes local text-context sensitivity and interactions with the
explicit feature channel. It weakens a single-channel wording explanation of the
whole regression set. It does not show that knowledge was erased: physical and
memory inputs were never intervened on, and only two phrasings were tested. Text
substitution changes words, length and positions; no lexical-only or internal
localization claim follows. Mixed FO/OF inputs are deliberately inconsistent/OOD,
and familiar phrases may have different pragmatic implications. Neither mixed
rescues nor joint rescues establish a validated runtime repair.

Next cheapest diagnostic: audit the native and calibrated token margins at the
first output divergence on these same consumed cases and exact prefixes, comparing
both heads while checking physical/episodic evidence against the fixed targets.
Distinguish a shared clarification-logit shift from input-specific rank changes
before choosing new training contrasts or more optimization budget. Freeze that
measurement before execution; no further wording search on this cohort.

No new training, held-out evaluation, promotion, model export, runtime/default,
MCP, visual, dependency, GPU, paid API or service changes.90000/88000 consumed;
86000/87000 unscored;22000 hash-only. PR8 remains OPEN+DRAFT and unmerged.
