# Language L1 — first training pilot (2026-11-07)

**Status: negative. No promotion. One run only.**

This is the second milestone of the language mission: build the smallest honest
grounded-dialogue candidate, measure it on the instrument the L0 pilot built, and
state what it does and does not show. It supersedes nothing: `mvp-0.11` remains the
default checkpoint and `dialogue-20261011` remains the only experimental one.

> **Amended 2026-11-08 after independent review.** The measurements below are
> unchanged, but their claim strength is lower than this document implied: the 160
> training rows are 20 distinct triples, the 112 evaluation answers are 12 distinct
> strings, and the eight "held-out worlds" are one world measured eight times.
> See `docs/LANGUAGE-CORRECTIONS-20261108.md` for the effective-sample-size table,
> the provenance correction, and the falsifiable L1v2 specification. Nothing below
> has been edited; the corrections are additive.
>
> **Amendment A2 — adapter reproducibility (2026-11-08).** The adapter hash quoted in
> §1 (`62b6c370…`) is the trainable-only artefact that evaluation loaded; the training
> report's `adapter_out_sha256` (`016d0753…`) belongs to the full 113 MB state-dict save
> that was deleted. Equivalence was established by re-running the recorded
> configuration (160 rows, 1,200 steps, batch 8, lr 5e-4, seed 7) and comparing tensor
> contents, not file bytes: the re-run's file sha256 is `fdc32905…` (different), while
> the **content digest `941db496…` is identical**, and all ten tensors — six float, four
> enum flags — are bitwise equal. The byte difference is `torch.save` embedding archive
> timestamps. The experiment is therefore reproducible at the tensor level from the
> recorded config; the deleted full-state save is superseded, its only extra content
> being frozen weights whose unchanged state the frozen-identity audit had already
> proved. The harness now records `adapter_content_digest` next to the file hash so the
> two cannot be confused again.

Read this together with:

- `docs/LANGUAGE-PROGRAMME-20261107.md` — the four competences, gates, falsifiers.
- `docs/LANGUAGE-L0-AUDIT-20261107.md` — what the frozen runtime does today.
- `docs/LANGUAGE-L1-PROTOCOL-20261107.md` — the pilot protocol, deviations D1–D5.

## 1. What was built

Everything here is harness-only. `grep -c '^mochi/'` over the change set is 0: no
runtime file was edited, no architecture was rewritten, no checkpoint was promoted.

| File | Role |
| --- | --- |
| `artifacts/language-l1-20261107/harness/train_speech.py` | dataset builder, parity check, trainer, frozen-identity audit |
| `artifacts/language-l1-20261107/dataset.json` | the 160 training rows with per-row provenance |
| `artifacts/language-l1-20261107/training-report.json` | loss log, hashes, parity result, full row list |
| `artifacts/language-l1-20261107/eval-adapter-trained.json` | candidate on the protocol's question set |
| `artifacts/language-l1-20261107/eval-adapter-fresh.json` | candidate on the declared fresh phrasings |
| `artifacts/language-l1-20261107/eval-mvp011-fresh.json` | frozen default baseline, same fresh set |
| `artifacts/language-l1-20261107/eval-dialogue-fresh.json` | experimental baseline, same fresh set |

Trainable modules are exactly the three declared ones —
`speech_readout`, `speech_readout_conditioner`, `speech_utterance_conditioner` —
140,544 parameters in 10 tensors (0.5 % of the 28.4 M-parameter model). Ancestor,
motor heads (`verb_head`, `target_query_proj`, `target_entity_proj`) and every
projector stayed frozen.

Adapter artefact: `adapter-20261107-trainable.pt`, 556 KB, sha256
`62b6c370220a718f31a6038918107cc8f306d18b4b1e5f76b9e851a1fbcb32c4`.
It is *not* committed — it is a local experimental artefact, reproducible from the
harness and the recorded seed. The 113 MB full-state-dict save was deleted so the
artefact cannot hide which weights changed.

## 2. Data

160 rows, assembled by the same segmented append path the runtime uses:
`encode(prompt) + encode(reply)` where prompt is `Caretaker: {question}\nMochi:` and
reply is ` {target}\n`. Tokenization parity was asserted over the first 20 rows
before training: **0 mismatches** (the latent `add_prefix_space` boundary defect
documented in the L0 audit does not bite when both sides use the segmented path).

Training worlds are `17100…17107`; evaluation worlds are `17000…17007` (the pilot's
held-out set). Neither range overlaps any consumed set (dev 14000–14031, reserved
16000–16047).

Row census: body 80 (four body states × two questions, plus fatigue pairs), scene 32,
attempt 8, outcome 8, social 16, follow-up 16.

Every row records seed, tick, condition, question, target, generator
(`authored` / `world-derived`), and `observation_sha256`. The trainer encodes the
**row's own recorded `Observation` object** and aborts on a hash mismatch, so a row
recorded at tick 6 cannot silently be trained at tick 0.

### 2a. Dataset defect found after the run (the important part)

Scene, attempt and outcome rows had **no counterfactual variance**:

- all 32 scene rows point at the same cue — a yellow circle — because every training
  world's nearest entity happens to be that one;
- all 8 attempt rows are `approach / success`;
- all 8 outcome rows are therefore `It worked.`.

So 48 of 160 rows supervised a constant. A model trained on them can only learn a
phrase, not a mapping from perception to words. The harness did not assert variance
before training; that is the defect. It is recorded here rather than patched
silently, and §4 treats every number derived from those rows as uninformative.

## 3. The run

One run, declared hyperparameters, no sweep:

- 160 rows, 1,200 steps, batch 8, AdamW lr 5e-4, seed 7;
- 296.1 s of training on one CPU core set (inside the one-hour budget);
- loss 4.29179 → 0.03843 (plateau ≈ 0.0068 by step 1,190) — i.e. **the adapter fit
  its 160 rows almost exactly**;
- frozen-parameter audit: 0 illegal changes; `frozen_params_unchanged: true`;
- tokenization parity: pass.

A loss of 0.04 on 160 authored rows is memorisation, not learning. Everything that
matters below is measured on wording and worlds the adapter never saw.

## 4. Evaluation

Declared fresh phrasings, written before the run and absent from the dataset:
`Got a rumbly tummy?`, `Could you use a snack?`, `Are your eyes heavy?`,
`Tell me how you're doing.`, `Can you tell me what's around you?`,
`Name one thing you see.`, `What did you just try?`, `Did it go well?`,
`Hey there!`, `Good morning!`. Eight held-out worlds, declared lexicons unchanged,
raw transcripts printed next to every rate in the JSON.

| Block | Candidate (L1) | `dialogue-20261011` | `mvp-0.11` |
| --- | --- | --- | --- |
| body `state_directed` (fresh wording) | **24/32 = 0.75** | 16/32 = 0.50 | 0/32 |
| object `names_visible_cue` | **16/16** | 0/16 | 0/16 |
| action `refers_to_attempt` | **16/16** | 0/16 | 0/16 |
| action `refers_to_outcome` | 0/16 | 0/16 | 0/16 |
| social `greeting_ok` | **16/16** | 16/16 | 0/16 |

On the protocol's own question set the candidate scores body 16/24 on trained
wording and 8/24 on the protocol's fresh wording, object 16/16, attempt 16/16,
outcome 8/16, greetings 8/8.

### 4a. Per-question detail (candidate, declared fresh set)

| question | block | candidate | raw responses (content / hungry-rested-tired) |
| --- | --- | --- | --- |
| `Got a rumbly tummy?` | body | 8/8 | `No. I have had enough to eat. …` / `Because my belly is empty. …` |
| `Could you use a snack?` | body | 8/8 | `No. I am ready to play. …` / `Yes. There is a yellow circle near me. …` |
| `Are your eyes heavy?` | body | 8/8 | `No. No. …` / `Yes. Yes. …` |
| `Tell me how you're doing.` | body | **0/8** | `I am ready to play. …` / `I am hungry. …` |

The `Tell me how you're doing.` zero is the **same declared-lexicon gap as the pilot's
deviation D4**, not a behavioural failure: the answers are state-appropriate (the content
creature says "I am ready to play.", the hungry one "I am hungry."), but the declared
`content` word list omits "play"/"ready". The pre-declared rule stands and the score stays
0/8, exactly as D4 was left standing in the pilot. Behaviourally the body block is therefore
32/32; by the declared lexicon it is 24/32. Both numbers are reported; neither is edited
after the fact.

Note also that `Could you use a snack?` (hungry) answers `Yes. There is a yellow circle near
me. …` — the constant scene sentence bleeding into a body answer. That is the same
zero-variance dataset artefact as §4a.1, in a second block.

### 4b. What those numbers do not mean

1. **Object and action numbers are constant answers, not reports.** All 16 object
   rows return the byte-identical string `I see a yellow circle.`, across eight
   different worlds, two questions, and both body states. All 16 action rows return
   `I tried to approach it.`. The 16/16 scores exist because the pilot worlds happen
   to contain a yellow circle and because the creature's only recorded attempt was
   an approach. A constant answer that is accidentally true is not grounded
   expression; it is the dataset defect of §2a showing up as a score (and see §4a: it also bleeds into one body answer).
   Diagnostic (new, not a rule change): all 16 claimed colour+shape pairs are
   consistent with *some* visible entity — 16/16 — and the claim never varies.
2. **The object rule is too lenient to see this.** `names_visible_cue` passes when
   the answer contains a shape or colour word of a perceived entity. `yellow circle`
   passes in a scene whose nearest entity is a *red* circle because a yellow circle
   exists elsewhere in the frame. The rule is left as declared; a stricter
   agreement metric is declared for the next run (§7.3).
3. **Every answer degenerates into repetition.** 136 of 256 answers (53 %) repeat
   their first sentence immediately within the 16-token budget: `Hi! Hello! Hello!
   Hello! …`, `Yes. Yes. Yes. …`, `I see a yellow circle. I see a yellow circle. …`.
   This is not cosmetic: it is the difference between speech and a stuck loop. The
   cause is structural — training supervised single short sentences with no
   stop token and no termination pressure, so the highest-probability continuation
   after a finished sentence is that sentence again.
4. **The body win is real but malformed.** Content words track the body state under
   fresh wording (0.75 vs 0.50 for the experimental baseline, 0 for the default) —
   that is the one measured generalisation in this run. But the form is wrong:
   `Got a rumbly tummy?` is answered `Because my belly is empty. my belly is empty. …`,
   a rationale where a yes/no was asked. And 8/32 fresh rows fail outright, so this
   is a partial competence at best, not a conversational one.
5. **The follow-up score is an artefact.** On the protocol's chain, `Why?` "uses the
   opener" 16/24 — but both turns emit the same constant sentence, so lexical
   overlap is trivially satisfied. The metric cannot distinguish use from repetition
   and must not be reported as follow-up competence.
6. **Outcome was unlearnable in this run, not structurally impossible.** The input
   *does* carry the outcome status (working vector, dimensions 13–17, projected into
   the prefix and into `speech_features`), but all training outcomes were `success`,
   so no mapping could be learned. The fresh question `Did it go well?` instead maps
   to the trained attempt template.

## 5. Cost

| | candidate | `mvp-0.11` |
| --- | --- | --- |
| decision median | 32.0 ms | 20.4 ms |
| utterance median | **657.7 ms** | 470.0 ms |

The trained readout is slower than the untrained continuation path, and both are far
above the 400 ms cognition cadence. Gate G-L5 (utterance latency inside the cadence)
**fails** as measured.

## 6. Gates

| Gate | Requirement | Result |
| --- | --- | --- |
| G-B1 | grounded object/action expression on held-out worlds | **not assessable** — supervision had zero variance; scored as failure |
| G-B2 | fresh phrasings plus well-formed answers | **fail** — body content words generalise (0.75), form and repetition do not |
| G-C1 | retention across experience | not measured |
| G-L5 | utterance inside the 400 ms cadence | **fail** (658 ms) |
| G-A1 | text changes motor choice conditioned on perception | not measured (speech text changed, so the pilot's motor numbers do not transfer) |
| care regression | no care/behaviour regression | **not measured**; motor weights are bitwise unchanged, which is necessary but not sufficient |

No gate is dropped after seeing results. The candidate is reported as failing the
gates it was measured against and as unmeasured where it was not.

## 7. Amendments declared before the next run

Written now, before any second training run, and binding for it:

1. **Dataset variance assertion.** The builder must assert, before training, that
   each supervised block has at least three distinct target values across the
   training worlds (scenes: ≥3 distinct cues; attempts: ≥2 verbs and ≥2 statuses;
   body: both polarities of each pair). A block that fails is reported and excluded,
   not silently trained.
2. **Stop supervision.** Each target sentence is terminated with the tokenizer's EOS
   token and that token is included in the loss, so termination is learned rather
   than hoped for. Repetition rate (immediate self-repeat) becomes a reported metric
   with a declared ceiling, measured on the same battery.
3. **Stricter object metric, added not substituted.** Alongside `names_visible_cue`,
   report `cue_matches_attended`: the answer's colour *and* shape words must both
   match the entity the creature actually attended or the nearest one, and the answer
   must vary across at least three distinct cues. The old metric stays reported so
   the two can be compared.
4. **Care regression is a gate, not an afterthought.** Before any promotion, run the
   care battery (feeding, exhaustion, hand-feed) with the candidate loaded and
   compare outcome distributions against `mvp-0.11`; motor weights being unchanged
   does not demonstrate that changed speech leaves behaviour intact.
5. **One run per diagnosis.** A third run requires a written diagnosis of the
   second's failure, as with this one.

## 8. Decision

**No promotion, no second sweep now.** The honest summary:

- the pipeline works end to end — frozen identity, tokenization parity, one-hour
  budget, reproducible artefact;
- one measured competence improved under fresh wording (body content words, 0.75 vs
  0.50 baseline);
- the world-facing claims are unsupported because the dataset never varied the
  world, and the answers are constants;
- the candidate is not usable as speech: answers repeat, and the utterance path is
  slower than the cognition cadence.

What a more useful conversation still requires, in order: a dataset that actually
varies what it supervises (§7.1), termination supervision (§7.2), a stricter object
metric (§7.3), and a care regression (§7.4). All four are prerequisites; none is a
nice-to-have.

## 9. Reproduce

```bash
cd /tmp/wt-lang
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4

# dataset only (no model forward, seconds)
/home/anicka/playground/mochlings/.venv/bin/python \
  artifacts/language-l1-20261107/harness/train_speech.py --build-only

# the recorded run (~5 min: 160 rows, 1200 steps, batch 8, lr 5e-4, seed 7)
/home/anicka/playground/mochlings/.venv/bin/python \
  artifacts/language-l1-20261107/harness/train_speech.py --steps 1200

# candidate on the protocol question set, then on the declared fresh phrasings
/home/anicka/playground/mochlings/.venv/bin/python \
  artifacts/language-l0-20261107/harness/audit.py --checkpoint mvp-0.11 \
  --adapter artifacts/language-l1-20261107/adapter-20261107-trainable.pt \
  --blocks expression,context_chain \
  --out artifacts/language-l1-20261107/eval-adapter-trained.json

/home/anicka/playground/mochlings/.venv/bin/python \
  artifacts/language-l0-20261107/harness/audit.py --checkpoint mvp-0.11 \
  --adapter artifacts/language-l1-20261107/adapter-20261107-trainable.pt \
  --blocks fresh --out artifacts/language-l1-20261107/eval-adapter-fresh.json

# the same fresh set on both frozen baselines
/home/anicka/playground/mochlings/.venv/bin/python \
  artifacts/language-l0-20261107/harness/audit.py --checkpoint mvp-0.11 \
  --blocks fresh --out artifacts/language-l1-20261107/eval-mvp011-fresh.json
/home/anicka/playground/mochlings/.venv/bin/python \
  artifacts/language-l0-20261107/harness/audit.py --checkpoint dialogue-20261011 \
  --blocks fresh --out artifacts/language-l1-20261107/eval-dialogue-fresh.json
```

The adapter file itself is local and gitignored; the training report records its
sha256 so a re-run can be compared against it.
