# Four-job implementation and CPU experiments — 2026-10-11

Anna requested implementation through Gemini Flash via agy, with Codex reviewing,
executing and publishing verified code. All four implementations are delivered.
Gemini Flash 3.8 medium wrote the implementation patches; Codex authored the
prospective phrase/seed plan, reviewed patches, applied exact source replacements,
corrected serialization defects, and ran the checks and experiments.

## Delivered changes

1. Care-context diagnostic: see ../agy-care-context-20261011/REPORT.md. On the
   consumed pilot, care-v3 pushes the toy in 3/3 contexts and dialogue in 2/3.
   At identical stored observation/text inputs without retrieved memories,
   24 raw motor-logit comparisons and 33 shared non-speech tensors match exactly.
   Closed-loop context and observation history remain relevant confounds.
2. Broader conversation preparation: disjoint normalized phrase sets and new
   seed splits; real observations and experienced outcomes; 32 state/need/reason
   contrasts with identical observations/retrievals. The body replies and
   thresholds reuse the approved supervision. Preparation produces 128 native
   training exchanges, 126 cue counterfactuals, 32 body contrasts, 48 development
   exchanges and 64 reserved exchanges. Training totals 286 exchanges/1,430 rows.
   Cue variants apply only to the 42 experience-family training seeds.
3. Motor rehearsal: store actual dialogue token IDs, replay them preferentially,
   honor explicit empty context, preserve legacy decoded-text rows, validate IDs,
   cap history and use left-padding masks. Opt-in --preserve-speech freezes all
   unselected parameters, restricts the optimizer to selected motor heads, and
   asserts speech parameters/buffers and unselected parameters before saving.
   Full-content rehearsal fingerprints, an explicit seed start and a bounded
   smoke limit preserve default behavior. The normal full rehearsal remains available.
4. Gameplay feedback: show loaded checkpoint ID and SHA prefix; track pending
   speech and actual reply/rejection/timeout/disconnect feedback; prevent duplicate
   submissions and preserve failed text for manual retry. Reset/load clears local
   speech feedback. ACKs echo submitted request sequences; the common command
   allocator preserves gesture sequences and synchronizes UI/backend counters.
   No runtime parser, forced response, inference route or physics change.

## Experiments

Parent dialogue SHA: 45574dd8746715d7fe7777e902076a70be74cde4c0d0491c90844c1469e13e84.
The prospective phrase/seed plan was committed before data preparation/training.
Training seeds 20000..20127, development 21000..21047, reserved 22000..22063.
The previously consumed reserved split 16000..16047 is not training data.

The new speech continuation retains 11,854 original response rows, 2,560 paired
body rows, 1,430 broader rows, and own-history recovery from 32 original training
worlds. It runs 4,000 steps with the existing rates, kind-balanced sampling,
contrast-token loss, factorial body pairs and development checks at 2,000/4,000.
Selection uses complete exchanges, then correct turns.

| Broader development | Parent | Selected continuation |
|---|---:|---:|
| Correct turns | 169/240 (70.4%) | 192/240 (80.0%) |
| Complete five-turn exchanges | 7/48 (14.6%) | 16/48 (33.3%) |
| Greetings | 46/48 | 47/48 |
| Contextual Why | 9/32 | 14/32 |

Selected speech SHA: 4ee35c0afde43dafae529c5f6322de68a9b50ebb28f16c22dc1ff8416a98e061.
This is an improvement on this development set, not an acceptable conversation
model. It fails the unchanged 90% turn, 80% complete-exchange and 80% per-other-kind
criteria. All 48 saved tensors outside the four trained speech sections match the
parent exactly; original raw-language losses remain exact. No reserved evaluation
is authorized by the failed development gate, and none has been run.

The motor smoke uses the original parent voice, two new training worlds
24000/24001, 420 collected decisions plus a deterministic 256-row rehearsal sample,
and one epoch on 528,390 selected motor parameters. It is a bounded implementation
proof, not a full training run or new independent acceptance claim. On reused
motor development trials, feeding is 18/18, toy pushing 18/18, touch WAIT 100%;
pointed feeding 23/24 and unpointed 24/24. Existing regression gates pass.
All 56 tensors outside the three trained motor sections match the parent exactly,
including speech buffers; raw ancestor losses remain exact. Motor SHA:
97c50dd2aac9a879adfdcc45f206ed23c776c382e39c38f1d8cd7bbcc690cdc1.

The broader speech first-question control scores 401/480 (83.5%), including
287/288 greetings. Standalone unfamiliar Why has no antecedent and uses the
existing "Why what?" target; all 32 such controls fail. The warm-greeting control
passes 48/48 after five turns. These are development controls on stored genuine
snapshots, not a reserved or live-world evaluation. The motor child's original
speech development scores reproduce the parent exactly: 118/120 turns and 22/24
complete exchanges, with identical per-kind scores. Frozen parameters alone
would not establish closed-loop dialogue/care preservation.

The motor and speech candidates are independent children of the same parent;
these results do not describe a combined model. Neither has been promoted.
The current distributed default and installed MCP care-v3 remain unchanged.

## Executed code validation

Full offline CPU suite: 356 passed, four existing expected failures, 52.47 seconds.
The offline Godot feedback validator passes with zero engine errors, including
reset/load, timeout/rejection, stale replies and interleaved gesture/speech sequence
checks. The real Godot pointer/protocol playtest passes on the motor-smoke checkpoint,
including socket framing, pointer interactions and reconnection. Its speech check
only establishes a nonempty reply, not conversational correctness. The platform's
V-Sync warning is unrelated to these checks. Source and log hashes are recorded in
VALIDATION.json. Stage A freeze verifies all 45 files.

## Harness and negative checks

The accepted coding outputs are identified by agy init metadata as
gemini-3.8-flash-medium, with zero tool calls. One motor round ended with harness
ERROR and a concatenated response; Codex recovered its last complete JSON object,
then verified every exact source replacement, syntax, test and actual training run.
It is recorded as recovered output, not a successful harness execution. Native terminal permissions failed in the initial pilot, so the
accepted route supplies source bundles and requests patches; agy cannot be treated
as completed merely because it exits zero or prints SUCCESS with an empty response.
Malformed unified diffs and a concatenated JSON response were rejected or recovered
mechanically, preserving original artifacts. Source substring, path and AST checks
preceded application. Review corrections included a nonexistent helper import,
incorrect cue-counterfactual count, gesture sequence overwriting, ACK counter
synchronization and duplicate Godot ready callbacks.

The first complete CPU suite exposed a historical-checkpoint fixture which
implicitly iterated every catalogue entry. The optional dialogue entry required
an uninstalled artifact and shifted historical indices; its fix declares the
original three historical IDs explicitly, preserving all original assertions.

## Reproduction and artifact locations

Tracked JSON companions contain declared seeds, data/source hashes, training plans,
results and checkpoint parity. Local raw artifacts are under
runs/agy-plan-20261011 and /var/tmp/mochlings-dialogue-20261010.
The 64 reserved exchanges remain unopened for model evaluation. Stage A is frozen;
no Stage A subject/calibration/judge call, GLM review repeat, GPU job or paid API
was used for these jobs.

Prepare broader data with python -m mochi.experiments.terrarium_dialogue_broader
--checkpoint PARENT --output NEW_DIRECTORY. Speech continuation uses
terrarium_body_contrasts --extra-dialogue-data DATA_DIRECTORY. Motor rehearsal uses
terrarium_repair --interaction-round --preserve-speech --train-seed-start NEW_START;
--rehearsal-limit is for a bounded smoke only. Explicit checkpoint SHA verification
is required for reproducing these particular experiments.

The next research question is paraphrase and contextual-reason generalization.
Low training loss and working greetings do not establish a reliable conversation.
