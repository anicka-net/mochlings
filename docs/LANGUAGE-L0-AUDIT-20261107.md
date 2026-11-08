# L0 language-system audit — 2026-11-07

Status: **audit complete; measurement only.** No runtime code was changed, no
checkpoint trained or promoted, no claim promoted. Every number below comes from
`artifacts/language-l0-20261107/harness/audit.py` and its two evidence files:

- `artifacts/language-l0-20261107/audit-mvp011.json`
- `artifacts/language-l0-20261107/audit-dialogue20261011.json`

Reproduce (CPU only, both arms in a few minutes):

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  python artifacts/language-l0-20261107/harness/audit.py \
  --checkpoint mvp-0.11 --out artifacts/language-l0-20261107/audit-mvp011.json
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  python artifacts/language-l0-20261107/harness/audit.py \
  --checkpoint dialogue-20261011 --out artifacts/language-l0-20261107/audit-dialogue20261011.json
```

The `dialogue-20261011` arm needs the opt-in checkpoint present at
`checkpoints/experimental/childes_dialogue_20261011_bridge.pt`; it was fetched
from the published Hub revision `8487ac24…` during this audit and its sha256
matches the catalogue entry (`45574dd87467…`).

Arms audited:

| arm | file sha256 (prefix) | speech readout | trainable |
|---|---|---|---|
| `mvp-0.11` (default) | `03b754aa1179` | disabled | 1,018,986 |
| `dialogue-20261011` (opt-in) | `45574dd87467` | enabled, text query | 1,018,986 |

Both: 28,388,458 parameters total, ancestor `qyxu1994/instanton-childes-heavy`
frozen at revision `46b52364…`.

## 1. The path a caretaker's words take

`mochi/terrarium/session.py:handle_caretaker_say` is the only entry point
(population sessions call it with the actor's own brain, cognition and
peer-inclusive observation):

1. `clean_text = text.strip()`; empty text returns `""` without touching state.
2. The previous utterance is saved as `previous_question` and the new text stored
   as `last_caretaker_utterance`.
3. `formatted_prompt = f"Caretaker: {clean_text}\nMochi:"` is tokenized and
   appended to the brain's rolling context (`RollingInteractionContext`,
   **128 tokens**, oldest tokens dropped).
4. `generate_grounded_speech(current_obs, max_new_tokens=16, temperature=0,
   current_question=…, previous_question=…)` builds the multimodal prefix and
   greedily decodes.
5. The generated text is appended back as `f" {text}\n"`, and the runtime turns an
   empty generation into `"..."` rather than an authored fallback sentence.
6. A paired diagnostic then computes action probabilities with and without the
   text tokens and stores the deltas (`last_paired_prob_deltas`).

Measured on `mvp-0.11`, seed 42, empty context: `"hello there"` appends
**15 tokens** (`Caretaker: hello there\nMochi:` plus the reply `"what happened?"`
and its separators), and the response was `what happened?`. On
`dialogue-20261011` it appends 14 tokens and replies `Hi!`.

**The text is not a separate channel.** It is a block of token embeddings placed
immediately before the action/speech query in the shared prefix, after
`[BODY][ENTITIES 1–8][CARETAKER][WORKING][MEMORY 1–4]`. Nothing parses it, nothing
classifies intent, and no hardcoded matcher exists in the runtime.

## 2. The path from neural speech to the displayed utterance

`MochiCausalBrain.generate_grounded_speech` (`mochi/brain/causal.py`):

- Encodes the observation (body + up to 8 perceived entities + caretaker percept),
  projects the optional retrieved memories (up to 4), builds the prefix with
  `query_type="speech"`, and greedily decodes at most 16 tokens at
  `temperature=0`.
- If `speech_readout.enabled` is true (A1 only), it decodes through a residual
  readout plus a numerical observation/utterance conditioner; the first token can
  additionally be biased by a 4→16→3 body head when one is loaded (neither audited
  checkpoint carries start-token ids: both are `[-1, -1, -1]`).
- If `speech_readout.use_text_query` is true, the speech query token is removed
  and the model decodes from the last text position instead.
- Decoding stops on EOS, on a newline after more than three tokens, or at 16
  tokens. Only the first line is kept.

Measured consequence: with the trained readout enabled but **no text in context**,
A1 generated an **empty string** (which the runtime would display as `...`). With
a caretaker prompt present it answers `Hi!`. The trained speech path is therefore
window-dependent by construction: it decodes from a text position that only
exists while dialogue text is in the window.

`mvp-0.11` has no trained readout at all, so its "speech" is the frozen ancestor
continuing the prefix. Measured responses: `"]"` (to `Hi!`), `"ohohohoho…"` (to
`Are you hungry?`), `"what do you do you do you do…"` (to `What do you see?`),
`"what happened?"` (to `Why?`). These are ancestral continuations, not answers.

## 3. Tokenization and context-update semantics

- The live tokenizer config has **`add_prefix_space: true`**. Measured: encoding
  the whole string `"Caretaker: Hi\nMochi: Hi!\nCaretaker: Are you hungry?\nMochi: Hungry.\n"`
  and encoding the same text as the runtime's four segmented appends give
  **different token ids at index 13** — whole gives `38` (`"C"`), segmented gives
  `318` (`" C"`). 29 vs 29 tokens, same apparent text, different inputs.
- This is the same class of defect as the historical "prefix space" bug: the fix
  used in the historical training pipeline was to assemble training transcripts by
  the live segmented append path, not by encoding whole transcripts. That
  workaround is **not enforced by any test**, so any new experiment that encodes
  whole transcripts (or teacher-generated paraphrase strings) reintroduces it.
  The L1 protocol therefore requires a parity assertion.
- The window is **128 tokens, drop-oldest**. Measured: a 13-token marker at the
  front of the window is gone after a 40-repeat filler sentence; the retained
  window decodes as filler text (`" and on go on and on go on and on go on"`).
  A creature therefore forgets a caretaker instruction after roughly one or two
  long turns.

## 4. What working state and engrams can and cannot contribute

- Working state is projected as one `WorkingPrefixProjector` slot (last action,
  target shape/colour, outcome status, ticks since action). Engrams are projected
  into at most 4 reserved memory slots, and the count of slots is fixed so that
  toggling memory does not shift text positions.
- Measured (confounded, reported as such): asking `What do you see?` with a
  disabled memory prefix and with memory "present" gave the same result on both
  arms for the disabled comparison. For the "present" probe, **no engram was
  written in 40 cognition steps** in the tick-0 flat scene, and the observation
  had advanced (different tick and body), so the differing text (`.` on both arms)
  cannot be attributed to memory. This block does **not** measure the memory
  contribution; the H2 ablation (`docs/GARDEN-H2-20261104.md`) did, with the
  observation held fixed, and found that a retrieved harvest engram changes the
  selected *verb* while leaving the selected *target* unchanged (the nest
  out-ranked the perceived plant).
- **Corrected 2026-11-08:** `EngramContent` *does* carry `target_id` (and
  `social_context`) as metadata — `mochi/memory/engram.py:42`, serialised at :147,
  restored at :175. What excludes it is the **24-dimensional neural projection**,
  `EngramContent.to_vector()` (11 perceptual + 4 body + 6 verb one-hot + 3 outcome),
  which contains no `status` and no `target_id`. So the stored experience knows
  which object it was about, but the *vector the brain retrieves* does not: target
  identity reaches the network only through the perceptual cue dimensions.

## 5. Does generated dialogue reach motor choice?

Yes, by construction: the reply is appended to the same rolling context that the
action forward pass consumes, positioned directly before the action query. Motor
weights are untouched; the coupling is purely through text embeddings.

Measured at a **fixed** observation (tick 0, seed 42, same body and scene), 8
utterances, baseline = empty context:

| arm | post-mask verb TV (mean / max) | raw verb TV max | verb argmax flips | target argmax flips | target TV range |
|---|---|---|---|---|---|
| `mvp-0.11` | 0.000588 / 0.0021 | 0.0021 | 0/8 | 1/8 (`Hi!`: nest → `red_berry_2`, target TV 0.9905) | 0.1994 – 0.9905 |
| `dialogue-20261011` | 0.0135 / 0.0572 | 0.0572 | 0/8 | 0/8 | 0.0000 – 0.0088 |

Reading this carefully:

- On the **untrained** arm, text barely moves the verb distribution but moves the
  **target pointer** strongly (TV up to 0.99). The pathway exists and is large;
  it is not semantically directed at this observation (`Go to the berry.` left
  the target on the nest).
- On the **trained** arm, text moves the verb distribution substantially (up to
  0.057, i.e. 5.7 percentage points of total mass) with almost no target movement.
- Neither arm changed the top-1 verb at this observation. The historical care
  worlds did flip actions (`toy push 12/18` versus `17/18` baseline), so the
  coupling must be measured per state, not assumed from one tick.

Noise floor for competence-A claims: repeating the *same* utterance is not a
random draw here (greedy, `temperature=0`), so the null is *determinism* — the
same inputs give bit-identical probabilities. Any claimed effect must therefore
exceed both the determinism baseline and the per-observation spread across
utterances, which this block now provides.

## 6. Isolation, persistence, reset

- **Per-actor isolation measured**: in a two-creature population, saying `hello`
  to actor `mochi-1` left `mochi-2`'s context tokens byte-identical (0 → 0), its
  utterance state `None`, and both memory banks unchanged. Actor A's context grew
  to 13 tokens.
- **Save/load measured**: after two utterances (32 tokens on A0, 30 on A1), a
  save and a load into a fresh session restored context tokens **byte-identical**,
  restored `last_caretaker_utterance` exactly, and the same question produced the
  same reply (`what happened??` / `I want to eat.`) on both arms.
- Reset clears context, utterance state, memory bank and per-actor timers in
  place (`CognitionState.reset`); appearance survives.

## 7. Cost (this machine, CPU, batch 1)

| arm | decision mean / max | utterance mean / max | notes |
|---|---|---|---|
| `mvp-0.11` | 15.51 / 16.75 ms | 528.42 / 945.25 ms | 16-token greedy ancestral continuation |
| `dialogue-20261011` | 15.13 / 15.95 ms | 128.12 / 202.35 ms | trained readout path |

The untrained arm's speech is ~4× slower than the trained readout, and both are
far above the 400 ms cognition cadence: an utterance is not free, and a
conversation of ten turns costs seconds of wall clock.

## 8. Corpus and already-consumed evaluation sets

- Ancestor language sanity battery: `mochi/evaluation/data/language_prompts.json`
  (7 categories, e.g. grammatical continuation, elementary dialogue, colour/shape
  concepts, spatial relations, pronoun consistency); used to compare BabyLM
  candidates (`CLAIM-003`), not as a conversation gate.
- Historical conversation corpus and evaluation: `research/results/terrarium-dialogue-20261010/`
  (`REPORT.md`, `DEVELOPMENT.json`, `RELEASE.md`) with 19 recorded runs.
- **Consumed and not reusable as a blind test**: development worlds `14000..14031`
  and the reserved set `16000..16047` (single frozen-candidate evaluation,
  194/240 turns, 18/48 complete exchanges, Why 13/32, `Greetings 48/48`).
- This audit and the L1 pilot use **fresh seeds `17000..17007`**, declared before
  the run and unused anywhere in the repository. **Correction (2026-11-08):** these
  are eight unused *draw streams*, not eight different worlds — all eight produce the
  identical entity inventory, spawn position and observation hash at tick 0 and after
  20 steps. Per-seed rates in the expression blocks are therefore repeats of a single
  scene, and any claim of the form "measured on eight held-out worlds" is withdrawn.
  Scene variance must be constructed explicitly (see
  `docs/LANGUAGE-CORRECTIONS-20261108.md` §1a and §9).

## 9. Provenance requirements for any future experiment

Any new speech candidate must record: exact ancestor revision, bridge sha256,
schema version, action vocabulary, trainable parameter count, frozen-parameter
identity check, tokenisation parity **against the live runtime context**, the data's
world/scene configuration ids and question wording with a *design*/*confirmatory*
split declared in advance, the **effective sample size** (distinct
`(observation, question, target)` triples and distinct answers), the adapter's
**content digest** as well as file hash, and the full generated transcripts behind
every rate.

## 10. Negative findings (the audit's conclusions)

1. **`mvp-0.11` cannot speak.** It has no trained speech readout; its responses
   are ancestral continuations (`"]"`, `"ohohoho…"`, `"what do you do you…"`).
   On the declared battery it scores 0/16 object answers, 0/16 action answers,
   0/8 greetings, 0/24 body conformance.
2. **The experimental checkpoint answers body questions but not the world.** On
   the same fresh worlds it answers `Are you hungry?` 8/8 and `Are you sleepy?`
   8/8 correctly, and the same for fresh phrasings `Do you need food?` (8/8) and
   `Are you tired?` (8/8) — so body answering generalizes across wording. But it
   answers `What do you see?` and `What is in front of you?` with `I want to eat.`
   (16/16 wrong), and `What did you just do?` / `Did that work?` with a generic
   hunger sentence (0/16 and 0/16). Greetings are reliable (`Hi!` → `Hi!`, 8/8).
3. **No follow-up competence.** A bare `Why?` after an answer produced a fixed
   hunger rationale (`Because I am hungry.`) in 24/24 chains, sharing no content
   word with the opener's answer (0/24 by the declared metric). On `mvp-0.11` the
   8/24 "overlap" is an artefact: both turns returned the identical degenerate
   loop string.
4. **The window, not memory, currently carries whatever context works.** The 128-
   token drop-oldest window forgets an instruction after ~one long turn, and no
   measured block attributes a behaviour change to a retrieved engram at a fixed
   observation.
5. **Text does reach motor choice** — measurably through the target pointer on the
   untrained arm and through the verb distribution on the trained arm — but no
   utterance changed the top-1 verb at the audited observation, and nothing here
   shows the *direction* being semantically correct.
6. **The tokenizer boundary defect is latent and untested.** Whole-transcript
   encoding still differs from the runtime's segmented appends; only the historical
   training pipeline's convention avoided it.

## 11. What this audit does not establish

Nothing about learning, retention or communication. Nothing about other body
states, scenes or longer conversations. Nothing about whether a human would enjoy
the interaction. A single tick-0 observation is a narrow condition and every rate
quoted here is conditioned on it.
