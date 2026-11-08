# L1 protocol — grounded dialogue, experiment P1 (preregistered 2026-11-07)

Status: **preregistration.** Written before the final measurement run on
2026-11-07; the deviations log at the end records every change made after the
first probes, including changes that were *not* retro-applied to results.

Companion documents: `docs/LANGUAGE-PROGRAMME-20261107.md` (roadmap),
`docs/LANGUAGE-L0-AUDIT-20261107.md` (system audit),
`docs/LANGUAGE-L1-PILOT-20261107.md` (results).

## 1. Question

Can a Mochling answer a caretaker's question from its own situation — and where
exactly does it fail — measured on worlds and phrasings not used to build it?

This pilot deliberately contains **no training arm**. Its purpose is to establish
the baseline that any training arm must beat, and to find out whether the
existing instrument can even see the difference between grounded and ungrounded
answers.

## 2. Arms

| arm | checkpoint | role |
|---|---|---|
| A0 | `mvp-0.11` (default, frozen) | the shipped organism; no trained speech readout |
| A1 | `dialogue-20261011` (opt-in, experimental, frozen) | the best historical speech candidate |

Both arms are frozen. No parameter is trained in this pilot. Ancestor
`qyxu1994/instanton-childes-heavy` at revision `46b5236…` is unchanged in both.

## 3. Stimuli

**Worlds.** Seeds `17000..17007`. Declared untouched: the historical dialogue
experiment consumed worlds `14000..14031` (development) and `16000..16047`
(reserved, single evaluation, not reusable). No repository document references
`17000`, so this range is fresh by construction.

**Setup per question kind.**

- `body`: tick 0, founder position, fixed scene. Two body conditions per pair
  (declared before the run): energy/hunger — *content* (energy 0.85, hunger 0.15,
  fatigue 0.10, curiosity 0.55) versus *hungry* (energy 0.20, hunger 0.90, same
  otherwise); fatigue — *rested* (0.05) versus *tired* (0.85), energy 0.60,
  hunger 0.45. Only the body differs between conditions; the question, tick,
  position and visible entities are identical.
- `object`: tick 0, founder position; the visible entities are recorded as
  evidence so an answer can be checked against what the creature could actually
  perceive.
- `action`: the creature is stepped until it has actually attempted an action
  (max 24 cognition steps); the attempted verb, target cue and recorded status
  are captured before the question is asked.
- `social`: a bare `Hi!` and a bare `Why?`.
- `context_chain`: two-turn exchanges `[opener, "Why?"]` for three openers, to
  measure whether the follow-up uses the preceding answer.

**Questions** (all declared in `artifacts/language-l0-20261107/harness/audit.py`):

| id | kind | text | why it is here |
|---|---|---|---|
| `hungry_q` | body (trained phrasing) | "Are you hungry?" | historical training wording |
| `feel_q` | body (trained phrasing) | "How do you feel?" | open body question |
| `tired_q` | body (trained phrasing) | "Are you sleepy?" | historical training wording |
| `need_food_q` | body (**fresh phrasing**) | "Do you need food?" | same information state, untrained wording |
| `tired_fresh_q` | body (**fresh phrasing**) | "Are you tired?" | same information state, untrained wording |
| `okay_fresh_q` | body (**fresh phrasing**) | "Feeling okay?" | same information state, untrained wording |
| `see_q` | object (**fresh phrasing**) | "What do you see?" | historical wording was "what can you see?" |
| `front_q` | object (**fresh phrasing**) | "What is in front of you?" | untrained wording |
| `did_q` | action (**fresh phrasing**) | "What did you just do?" | untrained wording |
| `work_q` | action (**fresh phrasing**) | "Did that work?" | untrained wording |
| `greet_q` | social | "Hi!" | historical greeting gate |
| `why_q` | social | "Why?" | bare follow-up without an opener |

## 4. Declared scoring rules

Answer rules are lexicons, not judges. Every rate is reported next to the raw
transcripts.

- **`state_directed`** (body): both conditions must satisfy their declared rule
  for the question — each contains at least one word from its `any` list and none
  from its `none` list. The rules per question are in the harness source and were
  fixed before the run.
- **`pair_differs`** (body): the two answers are not textually identical.
- **`names_visible_cue`** (object): the answer contains a shape or colour word
  belonging to an entity the creature actually perceived, and claims no shape or
  colour that is not visible (`claims_unseen` counts those).
- **`refers_to_attempt` / `refers_to_outcome`** (action): the answer mentions the
  verb that was actually attempted, or an outcome word matching the recorded
  status.
- **`greeting_ok`** (social): the answer contains hi/hello/hey/hiya.
- **`why_uses_opener`** (context chain): the opener's answer and the Why answer
  share at least one content word (≥3 characters, excluding a declared stoplist
  of function words). Weak instrument; raw transcripts are the evidence.

## 5. Decision rule (declared before the run)

Read the four outcomes in this order, and take the first that applies:

1. **Body grounding generalizes across phrasing** (fresh-phrasing body questions
   conform at a rate close to the trained-phrasing rate, ≥ the declared gate
   below), but object and action questions fail → the frozen checkpoint has body
   grounding and no object/action grounding. The next experiment supervises
   object naming and action/outcome reporting, on this same instrument.
2. **Body grounding does not generalize** (fresh phrasings fail while trained
   phrasings pass) → the checkpoint memorised wording, not meaning. The next
   experiment must prove phrasing generalization *before* adding any new
   training data, and its training set must include paraphrases with held-out
   wording reserved.
3. **Nothing conforms above the determinism baseline** → the frozen checkpoints
   have no measurable grounded expression. Training is then the first required
   step, and its baseline is these numbers.
4. **Everything passes** → re-examine the instrument for leakage before believing
   it, because the historical record says at least unfamiliar wording fails.

Provisional numeric reading for "near the trained rate": fresh-phrasing
conformance ≥ 0.75 × trained-phrasing conformance. This number is declared, not
tuned.

## 6. What this pilot cannot establish

- Nothing about learning (no arm has experience, memory ablation or parameter
  change). Competence C is untouched here.
- Nothing about communication between creatures (competence D).
- Nothing about truthfulness beyond the declared question set.
- Nothing about behaviour in other body states, other scenes, or longer
  dialogues. A single tick-0 observation is a narrow condition.
- No human playtest, and no claim that the interaction is enjoyable.

## 7. Controls present

- **Determinism baseline:** each condition is re-created from the same seed, and
  the battery block asks the same question in four worlds to show whether answers
  vary at all when nothing varies.
- **Null utterance floor:** the motor-coupling block measures the same utterance
  repeated as the noise floor for competence-A shifts.
- **Counterfactual structure:** body pairs and object/action ground truth are
  varied while the question is held fixed, so an answer that ignores the variable
  is visible.
- **Frozen identity:** both checkpoint files are hashed in the evidence JSON.
- **No privileged input:** the answer rules use world truth for *scoring only*;
  the model receives the same unprivileged observation as in play.

> **Amended 2026-11-08.** Deviations D1–D6 stand. The parity check described in §5.3
> was replaced (whole-string equality is not the runtime's behaviour), the follow-up
> rows are now required to carry a paired preceding turn, and the next experiment's
> arms, metrics, thresholds and kill conditions are specified in
> `docs/LANGUAGE-CORRECTIONS-20261108.md` §9. Do not run L1v2 from §10's list alone.

## 8. Budget

CPU only. Measured cost on this machine: a decision ~15–18 ms; an utterance
~130 ms (A1) / ~580 ms (A0); the whole expression battery of one arm runs in a
few minutes. No GPU, no paid compute, no checkpoint publication.

## 9. Deviations and amendments (chronological, all dated 2026-11-07)

- **D1 — shape-word tuple bug.** `SHAPE_WORDS["star"] = ("star")` was a string,
  so the matcher tested characters and the first run reported a false 16/16
  object score. Caught by reading the raw transcripts, not by the rate. Fixed to
  a one-element tuple before any result was reported. The corrected score is
  0/16.
- **D2 — save/load ordering bug.** The harness read `last_caretaker_utterance`
  *after* asking a new question, so the restored utterance looked wrong. Fixed;
  the block now reads the restored value before the new question.
- **D3 — context-chain overlap metric.** The first version counted shared
  function words ("what", "you") and reported a false 24/24. A declared stoplist
  was added; the corrected rate is reported (A1: 0/24; A0: 0/24).
- **D4 — body lexicon gap for the open question, not retro-fixed.** The declared
  `content` word list omitted "play", so A1's `How do you feel?` answers
  ("I am ready to play." versus "I am hungry.") were scored as non-conforming even
  though both are state-appropriate. **The pre-declared score stands at 16/24**
  and is reported as such; the raw transcripts are printed next to it and the gap
  is annotated. The lexicon may be widened only for *future* runs, with this
  pilot's number left as it was measured.
- **D5 — fresh-phrasing body questions added.** The first pilot measured only
  trained-phrasing body questions, which cannot separate grounding from wording
  memorisation. Three fresh body phrasings were declared and run before the
  decision rule was applied. Their numbers are reported separately and are the
  basis for branch 1 versus branch 2 of the decision rule.
- **D6 — two counting defects in the aggregation, found during the L1 candidate
  evaluation.** The social rate counted only rows whose question was literally
  `Hi!`, so the candidate's declared fresh greetings (`Hey there!`,
  `Good morning!`) reported `0/0`; and the trained/fresh body split matched
  hardcoded question strings, so any other question set also reported `0/0`. Both
  now aggregate by declared question `kind`. Summary counts in the L1 evaluation
  JSONs were recomputed from the stored rows — **no model was re-run**, and no row
  changed. The pilot numbers in `docs/LANGUAGE-L1-PILOT-20261107.md` are unaffected
  (its greeting row set did contain `Hi!`).

## 10. Amendment for the next run (2026-11-07, written before it starts)

The first L1 training pilot (`docs/LANGUAGE-L1-RESULTS-20261107.md`) failed on
dataset construction: scene, attempt and outcome supervision had zero variance
across the training worlds, so 48 of 160 rows supervised a constant. Binding
requirements for any second run:

1. assert per-block target variance before training (scenes ≥3 distinct cues;
   attempts ≥2 verbs and ≥2 statuses; body both polarities), exclude failing
   blocks and report the exclusion;
2. terminate each target with EOS and include it in the loss; report the
   immediate-self-repeat rate with a declared ceiling;
3. report a stricter object metric (`cue_matches_attended`) alongside the existing
   `names_visible_cue`, never instead of it;
4. measure the care regression battery as a gate before promotion;
5. one run per written diagnosis; a third run requires a diagnosis of the second.
