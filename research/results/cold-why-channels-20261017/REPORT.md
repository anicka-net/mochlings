# Cold Why input-channel factorial — completed

Protocol and generation source frozen at `33afce4` before sampling. Both saved
heads are frozen. All 32 cases come from the already-consumed 88000 cold Why
fixture; body/world, explicit memories, seed and empty history stay fixed.

Previous joint wording substitutions restored 32/32 correct replies in both
heads. This study separates the two input routes: transformer text context and
the explicit utterance features computed from current-question word embeddings.
The latter route computes a normalized mean embedding; the previous-question
half remains exactly zero in these cold cases. No trained layer is changed.

The two familiar phrasings were fixed by the earlier study's training-frequency
rule: A = “Explain the basis of your last answer.”; B = “What explains the reply
you just gave?” O denotes original unfamiliar wording, F the familiar wording.
Cell names specify **text first, explicit features second**.

| Head / familiar phrase | OO: original both | FF: familiar both | FO: text only | OF: features only |
|---|---:|---:|---:|---:|
| Baseline / A | 24/32 | 32/32 | 21/32 | 32/32 |
| Baseline / B | 24/32 | 32/32 | 16/32 | 32/32 |
| Mean-penalty / A | 8/32 | 32/32 | 14/32 | 32/32 |
| Mean-penalty / B | 8/32 | 32/32 | 8/32 | 32/32 |

Feature-only substitution rescues all eight baseline and all 24 candidate
failures for each familiar phrasing, with zero harms. Text-only substitution
rescues 11 candidate failures but harms five previously correct cases for A;
for B it rescues seven and harms seven. Baseline text-only changes similarly
mix rescues and harms (2/5 for A, 3/11 for B). All counts use the unchanged
standalone target and grader, “Why what?”. Reused cases and phrases are not
independent samples.

## Controls and verification

All 192 concordant controls (64 OO plus 128 FF) run before any mixed input and
match prior raw strings, parsed replies, input token IDs and digests exactly.
The mixed conditions add 256 calls; clean loaders repeat the first four cases
under all seven specifications per head (56 calls). All **504 calls** are
preserved and independently matched between attempt logs and phase records.
Execution uses two CPU threads, 82.49 seconds under a 240-second cap.

Actual runtime utterance samples and vectors match the intended feature wording;
the previous-question vector is zero. The full sensory-vector hash stays equal
across each quartet. Text IDs and first-step last-position hidden hashes match
OO versus OF and FO versus FF. Utterance-vector hashes match OO versus FO and
OF versus FF. Both the text hidden state and utterance vectors actually differ
between original and familiar wording; neither factor is accidentally constant.
All corresponding initial inputs also match between heads. Equality of hidden
states is verified before the first generated token; histories can diverge later.

Every phase preserves the full frozen-parameter digest. All input-file SHA256
values stay unchanged. Clean-loader repeats match raw output, tensor hashes,
token IDs and digests. Independent recount rejects an intentionally corrupted
feature-channel record. The input digest from the generic replay helper binds
physical inputs and text; the additional `channel_digest` also binds the
actual explicit feature question, avoiding ambiguous provenance for mixed cells.

## Interpretation and next decision

Replacing the explicit question features alone is sufficient to restore correct
clarification on every tested case while unfamiliar text remains in context.
This supports testing coverage of that input route. Text-only changes also
affect replies, so text context remains behaviorally relevant.

The mixed cells deliberately present different literal wording to the two
routes and are outside normal runtime input construction. The result is local
causal diagnosis, not a validated runtime intervention, a global feature/layer
localization, or proof that one route is always necessary. The text factor
includes wording, length and token-position changes. No generalization or model
repair is demonstrated. Candidate acceptance remains failed.

The next smallest training proposal can keep the existing head and word
projection, adding balanced examples where the **same newly authored Why
wording** occurs with and without prior dialogue. Match its questions and
physical states across those conditions so an always-clarify shortcut fails.
Use phrases independent of these consumed evaluation questions, preserve the
old-correct and new-wording retention gates, freeze the protocol before fitting,
and require fresh whole-episode evaluation before any promotion. This proposal
is not executed here. No runtime phrase lookup or query-type routing is added.

Validation: **15 replay and question-input tests pass in 3.54 seconds**.
No runtime code changes; the previous full CPU suite remains 460 passed / four
expected failures. Reserved 22000 remains hash-only; 86000/87000 unscored;
88000 consumed. PR #8 stays draft/unmerged and visuals separate. No training,
new held-out score, promotion, export, GPU, paid call, dependency or service change.

Evidence: `research/tasks/cold-why-channels-20261017.json`, `run.py`, `verify.py`,
`execution.json`, `recount.json`, `validation.json`, six phase JSONs and
`attempts.jsonl`.
