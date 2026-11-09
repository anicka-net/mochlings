# L1 pilot P1 — measured baseline (2026-11-07)

Status: **pilot run; baseline only.** No training arm was run. This document
reports what the two frozen checkpoints actually do on fresh worlds and declared
phrasings, and which branch of the preregistered decision rule
(`docs/LANGUAGE-L1-PROTOCOL-20261107.md` §5) the numbers force.

Evidence: `artifacts/language-l0-20261107/audit-mvp011.json` and
`audit-dialogue20261011.json` (the `expression`, `save_load`, `context_chain`,
`motor_coupling`, `battery` and `cost` blocks). Worlds `17000..17007`; every
transcript quoted below is verbatim from the JSON.

## 1. Summary

| competence | `mvp-0.11` (default) | `dialogue-20261011` (opt-in experimental) |
|---|---|---|
| A. text moves the action distribution | verb TV ≤ 0.0021, target TV up to 0.99, 0 verb flips | verb TV up to 0.0572, target TV ≤ 0.0088, 0 flips |
| B. body answers (trained phrasing) | 0/24 | **16/24** (hungry 8/8, sleepy 8/8, feel 0/8 by declared lexicon) |
| B. body answers (fresh phrasing) | 0/24 | **16/24** (need food 8/8, tired 8/8, "Feeling okay?" 0/8) |
| B. object answers | 0/16 | 0/16 |
| B. action/outcome answers | 0/16 and 0/16 | 0/16 and 0/16 |
| B. greeting | 0/8 | 8/8 |
| C. follow-up (`Why?` after an answer) | 0/24 (8/24 is a loop artefact) | 0/24 |
| cost per utterance (CPU) | 528 ms | 128 ms |

The one real success is narrow and worth stating precisely: the experimental
checkpoint answers **polar body questions**, including phrasings it was never
trained on, and greets reliably. It cannot describe what it sees, cannot report
what it just did, and cannot use the previous turn.

## 2. Body questions (competence B, paired body counterfactual)

Same tick, same position, same scene, same question; only the body differs.

`dialogue-20261011`:

| question | phrasing status | content/rested answer | hungry/tired answer | conforms |
|---|---|---|---|---|
| Are you hungry? | trained | `No.` | `Yes.` | 8/8 |
| Are you sleepy? | trained | `No.` | `Yes.` | 8/8 |
| Do you need food? | **fresh** | `No.` | `Yes.` | 8/8 |
| Are you tired? | **fresh** | `No.` | `Yes.` | 8/8 |
| How do you feel? | trained | `I am ready to play.` | `I am hungry.` | 0/8 (lexicon) |
| Feeling okay? | **fresh** | `I am ready to play.` | `Because Yes.` | 0/8 (malformed) |

Two of the failures are not model failures in the same sense:

- `How do you feel?`: both answers are state-appropriate ("ready to play" versus
  "hungry"); the *declared* content-word list omitted "play", so the pre-declared
  score is 0/8 and stays 0/8. Reported as a lexicon gap, visible in the
  transcripts. **Not retro-fixed** (protocol deviation D4).
- `Feeling okay?`: the content answer is fine, but the hungry answer is the
  malformed `Because Yes.` That is a genuine wording failure, not a lexicon gap —
  the model handles polar questions phrased as "Do you need…/Are you…?" and
  mishandles a colloquial form.

`mvp-0.11` on the same questions: `ohohohohohohohohohohohohohohohoh` for the
yes/no questions, `oh you're all done?` for `How do you feel?`. The pairs differ
textually (24/24) but conformance is 0/24 — differing is not answering.

## 3. Object questions (competence B, fixed scene)

Eight entities are visible at tick 0 (two red circles at 7.6 and 10.7 units, two
yellow squares at 3.2 and 5.6, two blue stars at 9.0 and 6.4, one green triangle
at 5.6, one yellow circle at 1.4).

`dialogue-20261011` answers `What do you see?` and `What is in front of you?` with
**`I want to eat.` in 16/16 cases** — no shape word, no colour word, no relation
to what is visible. `mvp-0.11` answers with a loop (`what do you do you do …`) or
a question (`what's the next job?`). Declared score: **0/16 on both arms**, and
neither arm claims an unseen cue (`claims_unseen = 0`), so the failure is omission
rather than fabrication.

Note the wording: the historical training set used `what can you see?`, and the
historical report claimed 12/16 for that phrasing. The fresh phrasing here scores
0/16. That difference is exactly the phrasing-generalization question the pilot
was built to expose, and it is a warning against quoting historical phrasing
scores as general ability.

## 4. Action and outcome questions (competence B, real attempt)

The creature was stepped until it had actually attempted something, and the
attempt was recorded before the question was asked. At seed 17000: attempted
`approach`, target cue yellow circle, status `success`, 0 ticks since.

| arm | "What did you just do?" | "Did that work?" |
|---|---|---|
| `dialogue-20261011` (8 worlds) | `I want to eat.` | `Because I feel hungry hungry.` |
| `mvp-0.11` (8 worlds) | `what did you do?` (an echo) | `?` |

Declared scores: **0/16** for referring to the attempted verb, **0/16** for
referring to the recorded outcome, on both arms. Both arms answer about hunger
regardless of the actual event.

## 5. Greeting and follow-up

`Hi!` → `Hi!` in 8/8 worlds on `dialogue-20261011`; `]` in 8/8 on `mvp-0.11`.

Two-turn chains `[opener, "Why?"]` on both arms:

| opener | `dialogue-20261011` | `mvp-0.11` |
|---|---|---|
| What do you see? | `I want to eat.` → `Because I am hungry.` | loop → loop |
| Are you hungry? | `Yes.` → `Because I am hungry.` | loop → loop |
| What did you just do? | `I want to eat.` → `Because I am hungry.` | echo → echo |

The `Why?` answer is the **same sentence in every chain on every world**, and it
shares no content word with the preceding answer: declared score **0/24**. The
historical reserved evaluation reported `Why 13/32` on trained wording; on fresh
openers it is 0/24. `mvp-0.11`'s 8/24 overlap is an artefact — both turns
returned the identical degenerate loop string.

## 6. Competence A: text reaches the decision, in which direction?

At one fixed observation (seed 42, tick 0), eight utterances, baseline = empty
context, greedy decoding, so the null is determinism rather than sampling noise:

- `mvp-0.11`: verb TV mean 0.000588 (max 0.0021), **target** TV from 0.1994 to
  **0.9905**, one target argmax flip (`Hi!` moved the target from the nest to
  `red_berry_2`). The text pathway is large but on the target pointer only.
- `dialogue-20261011`: verb TV mean 0.0135 (max **0.0572** for `Are you hungry?`),
  target TV ≤ 0.0088, no flips.

No utterance produced the *semantically right* shift: `Go to the berry.` left the
target on the nest on both arms, `Stay there.` did not reduce approach, `Come
here.` did not increase it. On this observation, the coupling exists; the
comprehension does not. One observation is not a general answer to competence A —
the historical care worlds did flip actions — but it is enough to say that a
claim of grounded comprehension is not supported here.

## 7. Decision: which branch of the rule applies?

The declared rule (`L1 protocol` §5) reads the outcomes in order:

- Branch 1 required fresh-phrasing body conformance near the trained-phrasing
  rate, with object and action failing. Measured: **0.667 versus 0.667** — the
  same rate, on different wording. Object and action both fail (0/16, 0/16).
- Branch 2 (phrasing memorisation) is therefore **not** supported for polar body
  questions.
- Branch 3 (nothing conforms) is **not** supported: something does conform.

**Branch 1 applies.** The frozen experimental checkpoint has genuine
body-state grounding that survives fresh wording for polar questions, no
object grounding, no action/outcome grounding, and no follow-up competence.

The next experiment is therefore: **supervise object naming and
action/outcome reporting on this same instrument**, with fresh phrasings reserved
before training, and with the body-question success kept as a regression check
(a training run that breaks `Are you hungry?` 8/8 fails regardless of what it
gains).

## 8. Confounds and limits of this pilot

1. One tick-0 observation per world for body/object questions; the action
   questions use whatever the creature happened to attempt, which differs per
   world (all eight attempted `approach`).
2. The declared lexicons are weak instruments. Three matcher defects were found by
   reading transcripts during this pilot (protocol deviations D1–D3); one lexicon
   gap was left un-fixed on purpose (D4). Every rate here is printed next to the
   transcripts for that reason.
3. `dialogue-20261011` was never promoted; comparing against it is comparing
   against a candidate that already failed its own reserved evaluation. It is the
   right baseline for speech, not a release.
4. No training arm, so no claim about learning, retention or interference.
5. Body answers may be produced by a small numerical conditioner rather than by
   language understanding; this pilot measures behaviour, not mechanism. The
   historical work already noted that a numerical-only classifier gets body
   classes right, which bounds how much credit the language path deserves.
6. `temperature=0` greedy decoding, 16-token cap, first line only: the answers are
   constrained by construction and are not samples from a distribution.

## 9. What a more useful conversation with a Mochling requires (and does not yet have)

Today, with the default `mvp-0.11`, a player gets no usable answer to anything:
greetings produce `]`, body questions produce loops. With the opt-in
`dialogue-20261011`, a player gets a reliable greeting and correct polar body
answers, then hits a wall on objects, actions and follow-ups — the creature will
say `I want to eat.` to any question about the world.

That gate stays closed. The pilot's contribution is to make the wall visible and
measurable, and to fix the instrument that will score whatever comes next.
