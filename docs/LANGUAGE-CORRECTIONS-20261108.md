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
