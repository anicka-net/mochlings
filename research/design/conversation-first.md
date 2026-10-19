# Conversation-first milestone — 2026-10-10

Anna's laptop trial identified the missing core interaction: the player cannot
have a conversation with the Mochling. Conversation is now the next acceptance
gate. Existing care acceptance remains a regression requirement, not the main
product success criterion. Do not add further game systems before this gate.

## Current diagnosis

The installed care checkpoint is a functional motor prototype. Its speech
classifier chooses Hungry., Sleepy. or Play. from body values, independently of
the player's question. Its training target was the same body label for both
"hello" and "how are you?". History varied but did not require resolving a
follow-up or responding to different communicative intentions.

The runtime already supplies numerical perception, body, working state,
retrieved memories and bounded dialogue history to speech generation. The
missing objective is learning to answer from those inputs across turns.
The default speech limit is 16 generated tokens; dialogue history is capped at
128 tokens. These are current limits to measure before changing them.

A local CPU diagnostic used four questions at unchanged seed-42 body state:
hello, are you hungry?, what can you see?, would you like to play?. Both the
installed vocabulary restriction and the same local brain with the head
**disabled** answered Hungry. to all four. A separate plain-ancestor format
check, explicitly without added special tokens, ended immediately for three
turn markers and produced only "!" after "Hello! How are you? / I am".
Evidence: `runs/conversation-audit-20261010T135933Z/results.json` and
`format-controls.json`. These are single-state smoke checks, not a general
language benchmark or proof that 27M parameters cannot learn conversation.
The live backend, checkpoint files and ancestral weights were unchanged.

## Target interaction

Short, simple, relevant exchanges about the creature's actual situation.
A plain **Hi!** must receive a greeting across hunger/fatigue states; it cannot
be treated as a request for a body label.
Examples below specify desired meaning, not mandatory strings:

- "What can you see?" → identifies a currently visible cue, such as a blue star.
- "Have you tried it?" → resolves the preceding referent and distinguishes
  an experienced outcome from an object it has not tried.
- After a real rejected EAT: "Could you eat it?" → reports the rejection.
- "Are you still hungry?" after eating → reflects the changed body state.
- An ambiguous "that one" without sufficient context → asks for clarification.

General knowledge, long assistant answers and elaborate personality are outside
this first gate. The conversation must depend on the player's words and the
Mochling's information state. Fluency alone cannot pass grounding acceptance.

## Smallest useful training proof

1. Create a compact set of authored two-to-five-turn dialogues paired with
   actual unprivileged observations, legitimate experienced outcomes and
   preceding utterances. Include question contrasts at fixed body state and
   state/memory contrasts at fixed question. No hidden edibility labels.
2. Train next-token loss over complete responses and turn endings. Remove the
   closed three-word restriction only in this separate experimental checkpoint.
   Start with the existing speech-query/prefix machinery as the minimal baseline.
3. If that cannot learn the small development task, test a speech-only,
   parameter-efficient adapter on the same frozen ancestor. Disable it for
   motor decisions and raw ancestral-language retention checks. Preserve the
   installed motor path and checkpoint as rollback. The speech-only residual decoder and upper-layer rank-8 QKV corrections
   are now implemented as experimental optional modules. They remain below
   conversation acceptance; no deployment or language-scale benefit follows
   from their implementation.
4. Evaluate complete generated exchanges on untouched worlds and held-out
   phrasings. Include the existing body-word head as a relevance floor and
   state/memory/history ablations. Training fit is insufficient.
5. Only after a successful small proof, broaden dialogue coverage. If neither
   approach generalizes, reconsider the language substrate and measure laptop
   latency/memory before selecting a replacement. Larger-model necessity is
   currently unresolved.

No external teacher/judge or paid training is needed for the initial proof.
Authored target meanings are supervision, not evidence of emergent semantics.
Do not replace numerical perception with simulator-written narrative prompts
or introduce a roleplay system prompt.

## Acceptance before promotion

Declare and save at least 40 held-out five-turn episodes before training,
separated by world seed and dialogue phrasing. Include unseen referent/history
combinations and unknown-object cases. Tag expected response meaning using
only the creature's available evidence. Inspect full outputs; do not award
success solely for presence of a state keyword.

Required: at least 90% of turns relevant and grounded; at least 80% of complete
five-turn episodes maintain the referent and avoid contradictory event claims.
Report errors per scenario, refusals/empty turns, repetitions, token count and
CPU turn latency. Inspect ambiguous cases manually and retain raw transcripts.
Use a small human player trial as the product gate after functional acceptance.
These thresholds are prospective engineering criteria, not measured results.

Re-run feeding/play/touch and sustained-care regression gates on the composed
runtime, especially after self-generated dialogue accumulates. Speech modules
must not alter motor logits at identical motor inputs; changed dialogue can
still influence action, so the closed-loop regression remains necessary.

Preserve the frozen ancestor, original care checkpoint, CPU gameplay and
separate frozen Wisdom Care Stage A. This milestone preceded the dialogue experiments. Subsequent CPU-only
training and its negative results are recorded in
`runs/caretaker-mcp/LEARNING-HANDOFF.md`; no dialogue checkpoint has yet passed
promotion acceptance.


## Next experiment after the 2026-10-11 reserved failure

The paired-physiology/own-history proof reaches118/120development turns and
22/24complete conversations, but only194/240reserved turns and18/48complete
conversations. Greetings pass bothfresh andhistory checks. New question wording
still confuses state, request, reason, attempted action and outcome. The reserved
16000..16047 set is consumed; keep it as evidence, never as a new training or
checkpoint-selection set.

The next data repair should broaden authored training phrasings and explicitly
contrast those meanings at identical genuine observations/history. Keep all
supervision grounded in perceived cues, own experienced transitions and numerical
body drives. Declare genuinely new held-out wording/worlds and unchanged scoring
before optimizing. Broader paraphrases alone remain an experimental hypothesis.

Dialogue also changes motor inputs: matching care-v3 succeeds17/18toy trials,
while the dialogue candidate succeeds12/18 despite bit-identical motor weights.
After freezing a speech candidate, rehearse only the existing motor heads on
actual generated dialogue prefixes plus original care examples. First verify
speech tensor equality and original language retention, then rerun fresh care
and conversation gates. Do not remove genuine dialogue context, force a reply,
or replace the learned action controller with simulator affordance rules.
