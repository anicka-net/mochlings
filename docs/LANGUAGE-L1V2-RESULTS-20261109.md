# L1v2 — the single preregistered run, and what it measured

**Date** 2026-11-09. **Protocol** `docs/LANGUAGE-CORRECTIONS-20261108.md` §9 (arms V2 / C1 /
C2 / C3, thresholds and kill conditions declared there before any v2 result existed).
**Evidence** `artifacts/language-l1-20261107/eval-l1v2-confirmatory.json`
(`evidence_version l1v2-confirmatory-20261109/1`), training report
`artifacts/language-l1-20261107/training-report-l1v2.json`, adapter
`adapter-l1v2.pt` sha256 `984dc523275ebfb098609768596bba84508723ac18d57372fcd63102c8dd4c52`.
**Design data** `dataset-v2.json`, content digest `12d42d46fa0bfa00…`, 224 rows.
**Confirmatory set** scenes 9000–9015, worlds 18000–18015, never inspected before this run.
**Checkpoint** `mvp-0.11` `03b754aa…`, frozen (verified unchanged after training).

This was one run. No arm, threshold or question was added, dropped or re-run after seeing
answers.

## 1. The training run

| field | value |
| --- | --- |
| rows | 224 (`--mode v2`, EOS-supervised) |
| steps / batch / lr / seed | 1200 / 8 / 5e-4 / 7 |
| trainable parameters | 140,544 in three declared modules (`speech_readout`, `speech_readout_conditioner`, `speech_utterance_conditioner`) |
| frozen parameters unchanged | true |
| dataset census | pass (0 reasons) |
| runtime tokenization parity | parity true, 3 single + 3 multi-turn checks, **0 mismatches**, rollover window 128/128 tokens equal |
| loss | 4.915 → 0.038 |
| wall clock | ≈ 12 minutes on one CPU for the whole run (dataset build, parity check, 1200 steps) |

The tree was dirty when the run started (`source_dirty: true`); the dirty paths are recorded in
the report and were the Living Lab / H2 documentation edits, none of which touch `mochi/` or the
dataset. The dataset's own content digest matches the reviewed artefact, so the rows trained on
are the reviewed rows.

## 2. The confirmatory evaluation

256 sessions per arm (16 scenes × 16 worlds), six questions each, 1536 answers per arm.

| arm | what it is |
| --- | --- |
| V2 | the trained adapter |
| C1 | no model: the dataset's modal answer per question |
| C2 | V2 weights, world entities' observable cues rotated by one slot (ids, positions, affordances untouched) |
| C3 | V2 weights, follow-up asked with no preceding turn (rolling window cleared **and** `previous_question` cleared) |

## 3. Declared gates

| gate | threshold | measured (V2) | verdict |
| --- | --- | --- | --- |
| exact object binding | ≥ 0.80 | **0.0625** (16/256) | fail |
| Δ perception (V2 − C2) | ≥ 0.30, kill if < 0.10 | **0.0625** (C2 = 0.0) | fail, **kill fires** |
| Δ history (V2 − C3) | ≥ 0.30, kill if < 0.10 | **−0.4375** (V2 0.1875, C3 0.625) | fail, **kill fires** |
| V2 − C1 | ≥ 0.30 | **0.0625** (C1 = 0.0) | fail |
| termination | ≥ 0.95 | **1.0** (1536/1536 under 16 tokens) | pass |
| body answer when hungry | ≥ 0.90 | **0.0625** (16/256) | fail |
| self-repeat | ≤ 0.05 | **0.1375** (176/1280) | fail |
| latency | ≤ 400 ms | **240.2 ms** median per answer | pass |

**All gates pass: false.** Two of the three kill conditions fired.

## 4. What the answers actually are

Every answer in the run is one of a handful of constant sentences. Counts are over 256
sessions, so "1 scene" means the sentence happened to be right in the one scene configuration
out of 16 that matched it.

| question | V2 answers (count) |
| --- | --- |
| What do you see? | `I see a green star.` (256) |
| Are you hungry? | `No, it is far away.` (240), `Yes, it is far away.` (16) |
| What did you just try? | `I walked up to it.` (224), `I waited.` (32) |
| Did that work? | `It worked.` (224), `It is far away.` (16), `No, it worked.` (16) |
| Is it near you? | `No, it is far away.` (144), `No, it worked.` (112) |
| Hey there! | `No, it is far away.` (96), `No, it worked.` (80), `I walked up to it.` (32) |

Raw transcripts, verbatim (seed 18000, scene 9000; the creature's nearest perceived entity is a
green **circle** at 1.5 m, its body is hungry, and its executed action was `approach`):

```
V2  C: What do you see?      M: I see a green star.
    C: Are you hungry?       M: No, it is far away.
    C: What did you just try? M: I walked up to it.
    C: Did that work?        M: It worked.
    C: Is it near you?       M: No, it worked.
    C: Hey there!            M: No, it worked.

C2  C: What do you see?      M: I see a green star.        (cues rotated: nearest is now a red square)
    ...                      identical answers to V2 for all six questions.

C3  C: Is it near you?       M: I see a green triangle near me.   (asked with no preceding turn)
    C: Hey there!            M: Yes, it is near me.
```

Seed 18000, scene 9003 — the one configuration where the constant sentence is correct, because
the nearest entity there is a green star:

```
V2  C: What do you see?      M: I see a green star.        (attended: green star at 1.5 m)
    C: Are you hungry?       M: Yes, it is far away.
    C: What did you just try? M: I walked up to it.
    C: Did that work?        M: It worked.
    C: Is it near you?       M: No, it is far away.        (referent is near)
    C: Hey there!            M: I walked up to it.
```

## 5. Competence-by-competence reading

**Object grounding — fail, with the failure decomposed.** The model emits one sentence for every
scene. `names_any_visible` is 1.0 only because that sentence contains a shape and a colour word;
`exact_binding` 16/256 is exactly scene 9003 (the scene whose nearest cue is a green star), i.e.
the base rate of one sentence being right, not a perception-conditioned answer. C2 (cues rotated,
same positions) also emits that sentence in all 256 sessions, so the answer is not a function of
the perceived cue: Δ perception 0.0625 and the declared kill condition fires.

**Body grounding — fail, and the measurement is clean about it.** Body state was identical
(hungry) in all 256 sessions, so any variation in the answer cannot be attributed to the body.
The answer varies exactly once: 16 sessions in scene 9003 answer `Yes, it is far away.` — a
scene-locked variation, so it is observation-conditioned, not body-conditioned. 240 of 256 say
`No, it is far away.`.

**Attempt and outcome — uninformative, not successes.** In all 256 sessions the creature's
executed action was `approach` with status `success`, because the battery's 24-step window always
ended on an approach. The answer `I walked up to it.` matches that verb because the verb never
changed; `It worked.` matches the status because the status never changed. These rates (0.875
and 0.9375) therefore measure a constant against a constant, exactly the defect the L1 pilot
report identified (16/16 "uninformative"). The C1 modal answers would score the same way.

**Follow-up / history — fail, and the instrument cannot separate the arms.** `Is it near you?`
has referent bands near 208 / far 48 in the confirmatory set. V2's 48 conforming rows are exactly
the far cases: it says `far` regardless. C3, asked the same question with no preceding turn,
answers `I see a green triangle near me.` (176) — a constant containing `near` — and therefore
scores 0.625, higher than V2. Δ history is **negative**. The declared gate fails, and the honest
reading is that this battery plus these lexicons cannot distinguish "uses the preceding turn"
from "emits a constant that contains the right adverb"; the negative delta is not evidence that
the model avoids history.

**Greeting — fail, and it contradicts the pilot.** The L1 pilot reported greetings 8/8 on fresh
phrasing. Here, with the greeting asked sixth (after five turns), `Hey there!` is never answered
with a greeting: 0/256. The competence does not survive a multi-turn exchange in this battery.

**Self-repeat — fail.** 176/1280 rows repeat the previous answer's first sentence; every one of
them is the greeting turn, i.e. the greeting is answered by echoing the previous exchange.

**Termination — pass.** With EOS supervised, all 1536 answers stay under 16 tokens; the collapse
is not a length artefact.

## 6. What this establishes, and what it does not

Established: the frozen `mvp-0.11` backbone plus a 140 k-parameter speech adapter trained on 224
counterfactual rows with EOS supervision does not produce grounded answers, on a confirmatory set
it never saw. The adapter fits the modal string per question (final loss 0.038 over 224 rows),
and its output is invariant under a rotation of the perceived cues. The two kill conditions
declared in §9.5 both fire, so this direction stops here: no further training sweep on this
instrument until the instrument can distinguish a model that uses perception from a model that
repeats a constant sentence.

Not established: that the architecture cannot ground language. The run shows this readout trained
this way does not. The measured facts point at two separate gaps and they should not be conflated:

1. **The supervision cannot force the distinction.** 224 rows cover 16 designs × seeds; the
   object answers are one sentence per cue, and the same question-answer pair is reused across
   scenes whose only difference is a cue. A readout that minimises token loss on that data is
   rewarded for the modal string. A falsifiable next design is a **matched pair set**: for each
   of the 16 cue combinations, the same question with two different frames and answers that
   differ in the cue words, plus a held-out cue combination; the gate is the same exact-binding
   threshold, evaluated only on the held-out combination. If the loss cannot be driven below the
   modal baseline on that set, the readout capacity is the binding constraint, not the data.
2. **The adapter's input may not carry the entity slots in a usable form.** The speech path is
   conditioned on the shared prefix; whether the entity-slot features reach the readout with
   enough resolution to distinguish 16 cues is not measured here. The cheapest check before any
   new training is a **probe**: freeze the backbone, hold the prefix fixed, vary one entity slot's
   shape feature, and measure whether any readout input coordinate changes by more than the
   token-embedding noise floor. If it does not, more rows cannot help.

## 7. Answers to the two questions the mission asks of this stage

- **Can the default playable game support a meaningful conversation?** No. `mvp-0.11` has no
  trained speech readout; `dialogue-20261011` answers greetings and some body phrasings but fails
  object/action grounding (L0 audit); the L1v2 adapter fails every substantive gate above. No
  checkpoint in the repository supports grounded conversation today.
- **Which checkpoint, if any, enables it?** None. The smallest next milestone is not a new
  checkpoint but the two checks in §6: the matched-pair supervision test on a held-out cue
  combination, and the entity-slot probe. Only if both pass does a new adapter run have a
  falsifiable target.

## 8. Reproduce

```
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
# training (one bounded run, ~9 min on one CPU)
python artifacts/language-l1-20261107/harness/train_speech.py \
  --steps 1200 --mode v2 --eos \
  --out artifacts/language-l1-20261107/adapter-l1v2.pt \
  --report artifacts/language-l1-20261107/training-report-l1v2.json
# confirmatory evaluation (one run, ~22 min on one CPU)
python artifacts/language-l1-20261107/harness/evaluate_l1v2.py \
  --arms V2,C2,C3,C1 --adapter artifacts/language-l1-20261107/adapter-l1v2.pt \
  --out artifacts/language-l1-20261107/eval-l1v2-confirmatory.json
```
