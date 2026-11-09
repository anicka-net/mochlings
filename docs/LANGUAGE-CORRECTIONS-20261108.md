# Language programme — review corrections and L1v2 specification (2026-11-08)

**Status: corrections to PR #44 after independent review. No new training run.
No checkpoint promoted. Original measurements are left exactly as they were and
annotated here; nothing above is edited.**

The review found that the first L1 training pilot's instrument was weaker than the
report implied. Three of the findings are load-bearing and change how the existing
numbers must be read; the rest are provenance and wording corrections.

## 1. Effective sample sizes (load-bearing)

| Quantity | Reported as | Actually is |
| --- | --- | --- |
| L1 training set | 160 rows | **20** distinct `(observation, question, target)` triples; 6 distinct observations; 8 nominal seeds |
| L1 training duplicate share | not reported | **140 of 160 rows (87.5 %)** repeat an existing triple |
| L1 candidate evaluation | 112 answer instances over 8 worlds | **12** distinct answer strings; 14 distinct `(question, condition, answer)` tuples |
| Body `state_directed` (fresh) | 24/32 | 4 distinct answers × 8 repeats — **not** 24 independent trials |
| Object / action rows | 16/16 each | one constant string per question, repeated 8× |
| Pilot held-out "worlds" 17000–17007 | 8 fresh worlds | **1 world** — identical entity inventory, positions and observation hash at tick 0 and after 20 steps |

### 1a. The seeds do not vary the world (new, load-bearing)

Measured while building the v2 dataset: seeds `17500–17559` produce the *same*
entity inventory, the same positions, the same creature spawn (3.5, 3.5) and the
same nearest cue (`nest`, circle/yellow, 1.41 units). Seeds `17000–17007` are
likewise byte-identical in observation at tick 0 **and after 20 steps**.

So a "fresh world seed" varies only the random draw stream, not the scene. Any
claim of the form "measured on 8 held-out worlds" is wrong: it is one world
measured 8 times. Scene variance must be *constructed* (declared scene configs),
not assumed from seeds.

What survives: body-state variation was set explicitly, so body-conditioned answers
were a real counterfactual (one scene, two body states). Everything scene-, object-
and action-conditioned was a single trial repeated.

## 2. Follow-up supervision was not follow-up (load-bearing)

`artifacts/language-l1-20261107/dataset.json` follow-up rows carried no preceding
turn, and `encode_example()` passed `previous_question=None` with only the current
prompt. A `Why?` row conditioned on body state alone is a body question wearing the
word "Why?"; the reported context-chain rate could not have measured contextual
answering.

## 3. Tokenization parity measured the wrong thing

The old check compared my segmented assembly against a whole-string encoding. The
L0 audit itself found those two diverge (`add_prefix_space` boundary at index 13).
Whole-string equality is not the runtime's behaviour, so it was neither a necessary
nor a sufficient parity condition. Replaced (§4.2).

## 4. Adapter provenance

- `016d0753…` is the sha256 of a **full** state-dict save (all 28.4 M params) that was
  deleted after the run.
- `62b6c370…` is the sha256 of the **trainable-only** repack that evaluation loaded.

Tensor-level equivalence is now established by re-running the recorded configuration
(160 rows, 1,200 steps, batch 8, lr 5e-4, seed 7) and comparing tensor contents, not
file bytes:

- re-run file sha256 `fdc32905…` ≠ recorded `62b6c370…`;
- **content digest `941db496…` identical** for both files, over sorted key names +
  float64 tensor bytes + trainable list + meta;
- all 6 floating-point tensors bitwise identical; the 4 remaining keys are the
  non-float enable flags.

The byte difference is `torch.save` embedding archive timestamps — not weights. The
harness now records `adapter_content_digest` alongside the file hash so this cannot
be confused again, and the experiment is reproducible at the tensor level from the
recorded config. The deleted full-state save is superseded; its only extra content
was frozen weights whose unchanged state the frozen-identity audit had already
proved.

## 5. Object metric is too permissive

`names_visible_cue` passes when the answer contains *a* shape or colour word of *an*
entity visible anywhere in the frame. A constant `I see a yellow circle.` passed
16/16 in scenes whose nearest entity was a red circle, because a yellow circle
existed elsewhere in the frame. The metric is kept for historical comparison and an
**exact binding** metric becomes primary in v2 (§6.3).

## 6. Corrections to audit wording

- `EngramContent` **does** carry a `target_id` metadata field
  (`mochi/memory/engram.py:42`, serialised at :147, restored at :175). What excludes
  it is the 24-dimensional **neural projection** (`to_vector()`, :45–53: 11 perceptual
  + 4 body + 6 verb one-hot + 3 outcome). The L0 audit's phrasing ("no `status`, no
  `target_id`") conflated the dataclass with its projection; corrected here.

## 7. Claim ledger

The L0 audit and its baseline measurements (arms A0 `mvp-0.11`, A1
`dialogue-20261011`) remain as measured, but their claim strength is now bounded by
§1: per-seed counts are repeats of one scene, so scene-conditioned rates are single
trials. The exploratory L1 training run is a separate, weaker entry — it is not
evidence about the programme's hypotheses, only about the harness. Ledger entries
added in `research/claims.md`.

## 8. Harness changes (no model was trained for these)

| Change | File |
| --- | --- |
| Dataset census: effective size, distinct observations, duplicate fraction, per-family variance, polarity coverage, follow-up structure | `artifacts/language-l1-20261107/harness/census.py` |
| Training refuses to start on a degenerate dataset (`--allow-degenerate` only to reproduce a recorded run) | `harness/train_speech.py` |
| Runtime-boundary parity (live session vs assembly), rollover parity, paired-exchange integrity | `harness/train_speech.py` |
| Content digest recorded next to file sha256 | `harness/train_speech.py` |
| EOS supervision (`--eos`) so termination is learned, not hoped for | `harness/train_speech.py` |
| Paired multi-turn examples (`preceded_by`, opener row supervised as its own target) | `harness/train_speech.py` |
| Declared scene generator: design configs 8000–8011, **confirmatory configs 9000–9015 never inspected** | `harness/train_speech.py` |
| Census regression tests (rejects the recorded dataset, accepts a varied fixture) | `tests/terrarium/test_language_l1_dataset_census.py` |

The v2 dataset builder now passes the census on design data only (no training run
was performed):

```
[v2] attempt verbs: ['approach', 'eat', 'wait'], statuses: ['rejected_not_edible', 'success']
[dataset] 156 rows
[census] PASS
rows 156 | distinct seeds 24 | distinct observations 53 | distinct input pairs 83
effective size 138 | distinct answers 29 | duplicate fraction 0.1154
```

`approach`, `eat` and `wait` with both `success` and `rejected_not_edible` come from
driving real cognition *and physics* (the v1 builder stepped cognition alone, so the
creature never moved and never reached anything — that is why its only recorded
attempt was a single `approach/success`).

A two-step smoke run of the v2 path validates the plumbing and claims nothing:

```
rows 156 | dataset_mode v2 | eos_supervised True | frozen_params_unchanged True
runtime_parity: boundary check 4 rows, 0 mismatches, rollover ok, paired structure ok
first_loss 4.96 | last_loss 5.09 (two steps — no trend claim)
```

## 9. L1v2 — falsifiable experiment specification

Written before any v2 result exists. Design configs may be inspected; confirmatory
configs and worlds may not, and were declared here as `9000..9015` plus seeds
`18000..18015`.

### 9.1 Question

Does a parameter-efficient adapter on `mvp-0.11` produce answers that are a function
of **which object the creature perceives** and of **the preceding turn** — rather
than a function of the question alone?

### 9.2 Arms

| Arm | Weights | Purpose |
| --- | --- | --- |
| **V2** | adapter trained on design scenes/attempts | the candidate |
| **C1 constant** | none (script) | emits the dataset's modal answer per question; establishes the floor any real mapping must beat |
| **C2 shuffle** | V2 weights, permuted observations at evaluation | if V2 scores the same as C2, answers never depended on perception |
| **C3 history-ablation** | V2 weights, follow-up asked without the preceding turn | if V2 scores the same as C3, "follow-up" is question-answering |

C1–C3 are evaluation-side controls; they need no training.

### 9.3 Metrics (primary in bold)

- **exact binding**: the answer names exactly the nearest/attended entity's colour
  *and* shape, and the answer varies across scenes;
- **Δ perception**: exact binding on V2 minus exact binding on C2 (same weights,
  permuted inputs);
- **Δ history**: follow-up conformance with the preceding turn minus without it;
- termination: fraction of answers that emit EOS within 16 tokens;
- immediate self-repeat rate;
- utterance latency median;
- body regression: `Are you hungry?` conformance on fresh wording;
- care regression: feeding/exhaustion/hand-feed outcome distributions vs `mvp-0.11`.

### 9.4 Thresholds declared before the run

| Gate | Threshold |
| --- | --- |
| exact binding, confirmatory scenes | ≥ 0.80 |
| Δ perception (V2 − C2) | ≥ 0.30 |
| Δ history (with − without) | ≥ 0.30 |
| V2 − C1 constant | ≥ 0.30 |
| termination | ≥ 0.95 |
| immediate self-repeat | ≤ 0.05 |
| latency | ≤ 400 ms median |
| body regression | ≥ 0.90 |
| care regression | no gate may worsen by more than 5 percentage points |

### 9.5 Kill conditions (written before the run)

1. **Δ perception < 0.10** → the instrument cannot see perception use; stop and
   redesign the measurement — do **not** train longer.
2. **Δ history < 0.10** → the paired examples did not teach context; diagnose the
   data construction before any second sweep.
3. **termination < 0.95 after EOS supervision** → the decoding path, not the data,
   is wrong; fix and re-run this arm only.
4. **V2 ≈ C1** → the adapter learned the modal answer; the dataset still supervises
   a constant somewhere and the census must be tightened.
5. Any gate dropped after seeing results invalidates the run.

### 9.6 Budget and hygiene

One run, ≤ 1,500 steps, ≤ 1 hour on one CPU core set; no hyperparameter sweep; fresh
world seeds (`18000…18015`) and fresh phrasings declared before the run; raw
transcripts printed next to every rate; the adapter stays local and un-promoted.

### 9.7 What would count as success, honestly

A weak but real capability: the candidate names the object it actually perceives, its
answer changes when the observation changes but not when the question changes, it uses
the preceding turn for `Why?`, and it stops talking. That is a useful conversation
with a small creature — not fluency, not dialogue mastery, and not evidence of
understanding.

## 10. Second review (2026-11-08) — three blockers in the L1v2 implementation

Verified in code before changing anything; all three were real. No training run was
performed beyond two steps of pipeline validation.

### B1. One identical input supervised three incompatible facts

`build_dataset_v2` collected several real attempts, then encoded every one of them over
the session's **final** observation. Two causes, both in the harness:

- `collect_attempts` returned receipts (`verb`, `status`) but no frame;
- `habitat.get_observation()` stores a **live reference** to
  `creature.working_state` (`mochi/terrarium/habitat.py`), so even a frame captured at
  the right moment would have mutated into a later action. A snapshot is now taken with
  a deep copy, which is what makes a recorded frame immutable.

Measured on the defective evidence (`report-v2-smoke-defective-20261108.json`, kept
unchanged): seed 17500, observation `63c2c32557e02afc`, question `What did you just try?`
supervised `I tried to approach it.`, `I tried to eat it.` and `I tried to wait it.` — the
exact group the review cited.

The checker reports 43 groups on that artefact, and the decomposition matters: **19 are
genuine contradictions** — 12 on `What did you just try?` and 7 on `Did that work?` — which
is exactly the review's count. The other 24 are the scene block's two templates
(`I see a …` / `There is a … near me.`) being read as different facts by the legacy
fallback, because those rows declared no `fact`; once a `fact` is declared they are
paraphrases, not conflicts. So the review's by-eye count was precise, and the extra 24 are
an artefact of checking fact-less rows.

Fixes:

- `collect_attempts` now captures a deep-copied frame **at the moment** of each attempt
  and asserts the frame's own working state agrees with the attempt receipt
  (`attempt receipt disagrees with its frame` aborts the build);
- every row declares a canonical `fact` (`attempt:eat`, `outcome:success`,
  `cue:circle:red`, `referent_distance:near`, …);
- `census.contradictions()` rejects any dataset where one `(observation, question,
  preceding exchange)` supervises two different facts, and `census.paraphrases()`
  reports the permitted case: one fact in several wordings. Training refuses to start
  unless contradictions are zero and every row declares a fact (`require_fact`).

Rebuilt: **176 rows**, contradiction groups **0**, paraphrase groups **24**, and 36
attempt rows over **36 distinct frames** (one per attempt), verbs
`approach`/`eat`/`wait`, statuses `success`/`rejected_not_edible`.

One honest limitation, found while doing this: `WorkingInteractionState.to_vector()`
maps **`PUSH` to the same index as `EAT`** (`mochi/perception/working_state.py`,
`ActionVerb.PUSH: 3`), so the neural input cannot distinguish a push attempt from an eat
attempt. Reporting for those two verbs is therefore not separable from the working-state
vector; the runtime is untouched, so this stays a recorded limitation rather than a fix.

### B2. Multi-turn context was still not identified

`encode_example` passed `previous_question=None` for every row, including rows with a
preceding turn, so the utterance conditioner never saw the dialogue history that the
token context contained. Fixed via `previous_question_of(row)`, which mirrors the
runtime exactly: `handle_caretaker_say` sets `previous_question =
cognition.last_caretaker_utterance` before overwriting it, so at a follow-up that value
is the **preceding caretaker question**, not the preceding answer (the answer reaches the
model through tokens).

The old `Why?` rows were answerable from the body alone (`hungry` → "Because my belly is
empty"), so they could not measure history use even when correct. They are removed. The
history block is now **12 paired contextual counterfactuals**, and within each pair the
frame, body and current question are identical while only the preceding exchange
differs:

```
Is it near you?  |  preceded: What do you see? -> I see a red circle.    |  Yes, it is near me.
Is it near you?  |  preceded: What do you see? -> I see a green triangle. |  No, it is far away.
```

The answers are referent distances measured from the frame (`≤ 2.0` / `≥ 5.0` units,
outside the 1.0 reach), and the preceding answers are targets the dataset supervises on
other frames where they are true — not re-supervised on this frame, since two different
entities cannot both answer the same question there.

Two tests make "ignoring history" detectable rather than merely hoped for:

- `census` rejects a follow-up with no sibling sharing its input (not a pair), identical
  preceding exchanges, one fact across contexts, or identical answers;
- stripping `preceded_by` from the pairs must make the dataset **contradictory** — that
  is the proof the answer depends on the exchange. `history_sensitivity` in the parity
  report likewise requires the assembled tokens (35 vs 14) *and* the utterance features to
  differ with and without context.

### B3. Parity and evidence consistency

Parity now drives the runtime's own `handle_say` twice per follow-up, with the generator
stubbed to return the row's own preceding answer and target, and compares the **whole**
token sequence including preceding question, preceding answer, current question and
target. It also asserts the runtime's `previous_question` kwarg equals what training
feeds. Measured: **3 single-turn + 3 multi-turn checks, 0 mismatches, 0 feature
mismatches**.

Rollover is checked by **content**, not length: a preceding turn carrying
`MARKER_START … MARKER_END` longer than the window must leave identical tokens on both
paths, keep `MARKER_END` and the current question, and drop `MARKER_START`
(`tokens_equal`, `start_dropped`, `end_kept`, `current_question_kept`,
`previous_question_feature_kept` all true, window 128/128).

Artefact agreement: the v2 draft wrote a 154-row `dataset-v2.json` and then trained on a
fresh 156-row build. Training now writes the exact rows it trains on, and both artefacts
carry `dataset_content_digest` plus `source_commit`/`source_dirty`:

```
dataset-v2.json   176 rows   digest 59d55e597c06be4f…
report-v2-smoke   176 rows   digest 59d55e597c06be4f…   file_rows 176
```

The defective pair is preserved rather than overwritten:
`dataset-v2-defective-20261108.json`, `report-v2-smoke-defective-20261108.json`.

### Scope held

No full training pass, no checkpoint promoted, no confirmatory scene config inspected
(`9000–9015`) or confirmatory seed used (`18000–18015`), no runtime or default
checkpoint change, and the original negative experiment's evidence is untouched.

### Tests

`tests/terrarium/test_language_l1_dataset_census.py` — 12 tests, including the real
conflicting rows from the rejected evidence, per-attempt frame separation, the
history-counterfactual structure (and its ablation), artefact/report digest agreement,
the parity report's multi-turn and rollover fields, and the `previous_question` wiring.

## 11. Pre-training protocol amendment — scene generator (2026-11-08)

Written before the L1v2 training run, after a third review found an independent confound
in the deterministic scene generator. No confirmatory scene was built or inspected, no
runtime file changed, no checkpoint touched.

### 11a. The defect, confirmed by arithmetic

With eight entities the reviewed generator used

```
shape_i = config_id % 4;  colour_i = (config_id // 4) % 4;  focus = config_id % 8
entity(offset).shape  = SHAPES[(shape_i + offset) % 4]
entity(offset).colour = COLOURS[(colour_i + offset) % 4]
```

Two aliases follow:

- **focus shape** = `(shape_i + focus) % 4` = `2·(config_id % 4) % 4` ∈ {0, 2} — circle or
  triangle only, never square or star;
- **cues repeat with period 4**: offsets *k* and *k+4* receive the identical
  (shape, colour) pair, so every scene had 8 entities carrying only **4 distinct cues**.
  Scene 8000 contained a near red circle at offset 0 and a second, far red circle at
  offset 4.

The second alias breaks the referent-distance supervision outright: "is *it* near you?"
cannot have a correct answer when two perceived entities carry the referenced cue, and
the near/far labels may even disagree with the entity the caretaker meant.

### 11b. Fix: counterbalanced factors, not offsets of one index

`scene_grid(config_id)` now derives four factors independently:

| factor | rule | property over any 16 consecutive ids |
| --- | --- | --- |
| shape | `id % 4` | each shape 4× |
| colour | `(id // 4) % 4` | orthogonal to shape: every shape/colour pair exactly once |
| focus identity | `(id * 5 + 3) % 8` | each entity twice; two identities within each shape |
| focus direction | `(colour + shape) % 4` | all four directions within each shape *and* each colour |

`scene_cues(config_id)` allocates eight **distinct** (shape, colour) pairs with the
config's focus cue at its own entity index. `_verify_scene()` runs before any supervision
row and aborts the build unless: all eight cues are distinct; the focus entity carries the
focus cue; the focus distance is inside the near band; every other entity is inside the
far band; and **every cue matches exactly one perceived entity** in the creature's actual
observation.

Design range extended to **8000–8015** (16 configs) so all four shapes and all four
colours appear as focus cues; confirmatory range **9000–9015** unchanged and still
unbuilt.

### 11c. Declared split for held-out evaluation

The generator depends only on `config_id % 16`. Therefore **any 16 consecutive config ids
cover all 16 residues and their scenes are pairwise distinct by construction** — distinct
ids are no longer aliases for the same world. The confirmation run must be declared as:

- scenes: `CONFIRMATORY_SCENE_CONFIGS = 9000..9015` (16 consecutive ids, all residues);
- seeds: `CONFIRMATORY_SEEDS = 18000..18015`, never used in design or training;
- pairing: the audit harness applies configs in call order
  (`audit.py --scene-configs confirmatory`), recording `scene_configs` and the declared
  pairing in the result JSON.

Only the *labels* of the confirmatory focus cues were computed to verify distinctness; no
confirmatory observation has been encoded and none will be until the confirmation run.

### 11d. Referent evidence recorded per history row

Each history row now carries `referent_cue`, `referent_band`, `referent_distance` and
`referent_siblings` (entities in the same perceived frame sharing that cue). The builder
aborts if `referent_siblings != 0` or if the distance contradicts the band, so the
supervision cannot silently describe an ambiguous referent.

### 11e. Regenerated design artefacts

Rebuilt from the fixed generator (design data and smoke evidence only; the failed
artefacts from the earlier rounds are preserved unchanged as `*-defective-20261108.json`
and the v1 pilot dataset):

```
rows 224 | scene 64 | attempt 48 | outcome 48 | follow_up 32 | body 24 | social 8
census PASS | contradictions 0 | paraphrase groups 32 | history pairs 16
focus cues: 16 distinct, covering all 4 shapes and all 4 colours
history: referent_siblings 0 on every row; near distances 1.5; far 6.04–7.38
```

### 11f. Tests

`tests/terrarium/test_language_l1_scene_generator.py` encodes the *reviewed* formula and
asserts it violates the invariants (two red circles at 8000; four distinct cues per scene;
focus shapes limited to circle/triangle), so the tests fail against the generator as
reviewed. It then pins the fixed generator (8 unique cues per scene, all shapes and
colours as focus, 16 distinct focus combinations, identity and direction counterbalanced,
each shape seeing all four directions), the declared split's distinctness by residue, and
the dataset's per-row referent evidence.
