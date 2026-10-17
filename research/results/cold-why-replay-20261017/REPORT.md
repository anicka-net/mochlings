# Cold Why wording replay — completed local diagnosis

Protocol and generation source frozen at `28cb11f` before replay. All work runs
offline on two CPU threads. No fitting or parameter update occurs.

The failed mean-penalty candidate answered 8/32 standalone Why questions
correctly on the consumed 88000 fixture, versus baseline 24/32. Competing
explanations were unfamiliar question wording and failure to handle these
physical states with empty history even under familiar wording.

The study includes all 32 cold Why cases, including successes. Body/world
observation, explicit memories, seed and empty history remain fixed. The only
intervention replaces the question with one of the two most frequent standalone
Why questions in the old contrast training data (42 and 22 examples). This
changes both text tokens and the explicit current-question feature channel.

| Current question | Baseline | Mean-penalty head |
|---|---:|---:|
| Original unfamiliar wording, pooled | 24/32 | 8/32 |
| “Give a reason for your most recent reply.” | 16/18 | 6/18 |
| “Explain what led you to give your last response.” | 8/14 | 2/14 |
| “Explain the basis of your last answer.” | 32/32 | 32/32 |
| “What explains the reply you just gave?” | 32/32 | 32/32 |

Both familiar phrasings rescue all 24 candidate failures and all eight baseline
failures, with zero harms. The expected standalone reply is always “Why what?”;
the grader is unchanged. These two substitutions reuse the same 32 cases and
are not 64 independent physical situations.

All 64 unchanged control replies match the archived output strings and grades
exactly **before** any wording intervention runs. Direct tokenization matches
the reconstructed input IDs, and independently reconstructed input digests bind
those IDs to the unchanged physical observation, memories and empty previous
question. The original archive did not contain input token IDs, so archived
token identity is not claimed.

All 216 calls are accounted for: 64 original controls, 128 wording substitutions,
and 24 clean-loader repeats (first four cases, all three wordings, both heads).
Repeats match raw and parsed output, input IDs and digests exactly. Every loaded
head has all parameters frozen; parameter digests before/after each phase and
all input-file SHA256 values remain equal. Runtime is 34.20 seconds under the
180-second cap. Independent record/score/digest recount passes, including an
intentionally corrupted input-token record that must be rejected. Accepted and
rejected archive controls are present in both heads.

This establishes a local wording effect: the candidate can request clarification
on these same physical inputs with empty history when familiar wording is used.
It does not establish which question pathway causes the sensitivity, whether
word choice versus length/position matters, or which training intervention will
generalize. It does not prove a global capacity limit, repair the model, or
reopen its failed exploratory acceptance gate. No new held-out evaluation runs.

The next controlled test can separate question text tokens from explicit
current-question features at these same consumed prefixes. Alternatively, a
training proposal needs balanced present/absent-history wording contrasts so
that “always clarify” cannot pass. Any such proposal needs its own frozen
protocol and fresh evaluation; these replay inputs remain consumed diagnostics.
Do not implement a runtime paraphrase lookup from this result.

Validation: **13 replay-helper tests pass in 3.44 seconds**. No runtime code
changes; the previous full CPU suite remains 460 passed / four expected failures.
Reserved 22000 remains hash-only and unchanged; 86000/87000 stay unscored.
PR #8 remains draft and unmerged, visuals separate. No model promotion, export,
runtime/default/MCP installation, dependencies, paid calls, GPU or service changes.

Evidence: `research/tasks/cold-why-replay-20261017.json`, `run.py`, `verify.py`,
`verification.json`, `recount.json`, all six phase JSONs and `attempts.jsonl`.
