# History-path diagnosis — 2026-10-12

Visible transcript history contributes to the two warm-greeting failures on
both experimental checkpoints. Masking history fixes both while preserving the
original token embeddings and absolute positions. Current-only input at the
original late positions also passes. This rules out a position-only explanation
for these failures under the tested interventions. It does not establish which
history tokens are responsible or justify globally removing history.

The broader replay shows why that shortcut would be harmful: deleting transcript
history rescues 18 errors and harms 22 correct readout turns; zeroing the separate
previous-question features rescues six and harms 21. Reason answers depend
strongly on those features. No weights, deployed runtime or scoring rules changed.

## Frozen controls

Anna requested continuing. Codex reused the previously reviewed, Gemini-drafted
replay helper, wrote the intervention wrappers and tests, froze the plans and
executed the CPU diagnosis. No new external model call or private-data export
was needed. The main plan/source was committed as `9ed7fad` before replay.

The main experiment covers **every** readout development turn on the consumed
41000–41047 worlds (240 turns), all 48 appended warm `Hi!` turns, and all 48
adapter-candidate warm turns. Correct cases are retained for harm accounting;
there is no failure-only sample selection. Three transcript conditions—archived
generated replies, gold replies, or no transcript history—are crossed with the
original previous-question feature or a zeroed previous-question feature.

Current-question words/features, numerical observation and explicit memories
remain fixed. Zeroing previous features changes only the second half of the
separate word-feature vector. No-history/keep retains the genuine previous
question in that feature path even though it is absent from the transcript;
this intentionally mismatched input separates paths. Gold prior replies are
an oracle diagnostic. These are conditional single-turn replays, not closed-loop
exchange acceptance, new held-out evidence or runtime policies.

## Main replay

| Readout condition | Correct / 240 | Rescued errors | Harmed correct turns |
|---|---:|---:|---:|
| Generated history, previous feature kept | 174 | 0 | 0 |
| Generated history, previous feature zeroed | 159 | 6 | 21 |
| Gold history, previous feature kept | 178 | 8 | 4 |
| Gold history, previous feature zeroed | 164 | 10 | 20 |
| No transcript history, previous feature kept | 170 | 18 | 22 |
| No transcript history, previous feature zeroed | 152 | 9 | 31 |

Reason answers fall from 19/32 to 4/32 when previous features are zeroed with
generated history retained. Removing transcript history while keeping previous
features scores 16/32 reasons. Current-question input with both prior channels removed therefore does not
preserve performance. Gold preceding replies
improve the overall count by four; generated reply errors explain some failures,
but the intervention does not eliminate the generalization problem.

Warm greetings start at 46/48 on both checkpoints. Zeroing previous features
alone or replacing generated replies with gold replies alone remains 46/48.
Combining gold replies and zeroed previous features reaches 47/48 on readout,
46/48 on attention. Removing transcript history reaches 48/48 on both, whether
the previous-question feature is kept or zeroed. Both original failures, seeds
41008 and 41032, answer `Hi!` with “You are welcome.” Their preceding exchanges
concern object interactions; the wrong reply is not a literal copy of the last
reply. Token-level responsibility remains untested.

## Position-preserving follow-up

Deleting history also changes sequence length and absolute token positions.
After the complete warm results were available, Codex froze a separate follow-up
plan/source as `fef2a9a` before its model calls. It covers all 48 warm cases on
each checkpoint, including the 46 existing successes.

| Warm condition | Readout / 48 | Attention / 48 |
|---|---:|---:|
| Original full history | 46 | 46 |
| History masked, original embeddings and positions | 48 | 48 |
| Current-only input, early positions | 48 | 48 |
| Current-only input, original late current-token positions | 48 | 48 |

History masking retains the full input embeddings and position IDs exactly,
changing only attention visibility of history tokens. Current-only late input
retains numerical-prefix positions and restores the current tokens' original
absolute positions. Numerical prefix embeddings/masks/positions and both
separate word-feature halves match across all four conditions. The original
warm transcript tokens and input digest reproduce exactly. These interventions
support a causal role for visible history in these greeting errors while holding
absolute position fixed. They do not prove a general history mechanism, semantic
feature localization, or a deployable gating rule.

## Integrity and next step

There were **2,400 generations**: 2,016 main controls plus 384 position controls.
All 432 original-condition generations reproduced archived outputs, including
96 warm originals repeated in the follow-up. These counts are correlated within
48 worlds and two closely related checkpoints. The main fresh-turn diagnostic
uses readout only; adapter corroboration covers warm greetings only.

Hashes bind inputs, checkpoints and executed source. Every checkpoint parameter
has the same full byte digest before and after replay. Main and follow-up path
isolation assertions pass. The reserved 22000–22063 dataset remains byte-identical
and unevaluated. No training, promotion, motor/care rollout, live-service change,
GPU use or public publication took place. Some independent CPU replays overlapped;
recorded per-call durations are not latency benchmarks.

The next bounded experiment should test current-question contrast supervision
on self-generated training prefixes, retaining reason/antecedent contrasts and
original retention. Use the existing readout first. Histories and previous words
must remain available where useful; a global mask is contradicted by the harm
controls. Freeze a matched training budget, fresh development worlds/wording and
warm-greeting controls before optimizing. The consumed development questions and
worlds used here are not fresh acceptance evidence for that experiment. There is
no larger-backbone necessity claim.

Plans: `research/tasks/history-path-plan-20261012.json` and
`research/tasks/history-position-plan-20261012.json`. Run the corresponding
`mochi.experiments.terrarium_history_path` / `terrarium_history_positions` modules
with `--checkpoint readout|attention`, preserving existing output directories.
Raw rows remain local in `runs/history-path-20261012` and
`runs/history-position-20261012`. `summarize.py` recomputes counts and accounting;
compact receipts and artifact hashes are beside this report.

Validation: 16 focused replay checks and five combined position/history checks
passed (the latter selection includes the new position test).
Full offline CPU suite: **390 passed, four existing expected failures**,
46.39 seconds. See `validation.json` for the log digest and execution conditions.
