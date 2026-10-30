# Training-data audit for the binding experiment (2026-10-30)

**Purpose:** what genuine interaction records exist, whether they can identify an action–target–outcome learning
signal, and what leakage the experiment must guard against. Written **before** any training, from
`artifacts/binding-training-20261030/cache-manifest.json` (produced by `harness/build_cache.py`).

Base commit `591297a`. Checkpoint `mvp-0.11` (`03b754aa…`), asserted when the cache was built. Cache of frozen
activations: `records.pt` (21 MB, not committed; regenerate with the script).

**Cache hash reconciliation.** The hash recorded here initially was
`18c0501cd7a7da8dd4e5ef129ce10b299882e24a4dc53b4923aef82c5b1641b3` — the cache as first built. Amendment A6
(`docs/BINDING-TRAINING-PROTOCOL-20261030.md`) then found that the `flip` variant's 24-dim memory vector had been
built from the base entry instead of the flipped one, so the cache was rebuilt. The authoritative hash, the one in
`cache-manifest.json` and behind every committed result, is
**`b492caf3395395167e986140ad078d63b8592e4c591c2ba54c4614650931a452`**. The earlier hash is kept above only so
that a reader who saw the first run can identify it; results from it are discarded (amendment A6).

---

## 1. Source

Arm A captures of the negative-outcome study (PR #34, commit `b212187`, **unmerged**): default gameplay, no
research option active, one row per actor per 20-decision block, seeds 161–168, three actors per seed.

- **1,399 rows**, 8 seeds, ~175 blocks per seed (176, 164, 181, 175, 175, 166, 181, 181).
- 9,840 live entity slots in total; **8,441 competing slots** (mean 6.0 other candidates per row).
- Every row was captured with its full observation tensors and its genuine retrieved memory set (≤ 4 engrams).

## 2. What the memories contain

Counts over all retrieved memory slots (5,114 slots over 1,399 rows):

| remembered verb | recorded status | count |
| --- | --- | --- |
| `eat` | `rejected_not_edible` | 3,518 |
| `eat` | `success` | 821 |
| `push` | `rejected_not_movable` | 514 |
| `approach` | `rejected_unknown_target` / other | 215 |
| `look` | rejected | 40 |
| `retreat` | rejected | 6 |

**The limitation that decides the design.** Whether a memory's remembered target is *currently present*, i.e.
whether the memory can be bound to a candidate object at all:

| remembered outcome | memories whose target is present now |
| --- | --- |
| rejected (any verb) | **3,970** |
| **success** | **0** |

A successful `eat` consumes the berry (`habitat.step` deletes the entity), so a success memory's remembered
target is never in the scene at a later capture tick.

**Selection is by an oracle.** "Present again" is decided by exact `target_id` equality, which is exactly the
information the organism does not have: engram ids are allocated per bank and never reach the sensory side. The
dataset therefore hands the model the correct memory. Every result in the training study is conditioned on a
correct upstream selection, and memory selection itself is untested there (amendment A7). Across 821 success memories and 8 seeds, the count of
success memories with a present target is **zero**.

Consequently, the *matched* memory of every row — the nearest retrieved memory whose target is present, the rule
declared in the binding study — is a rejection:

- **1,399 / 1,399 rows are negative examples**;
- matched verbs: `eat` 1,273 (91 %), `push` 126 (9 %); no `look`, `approach`, `retreat` or `wait` target is ever
  the matched one;
- matched entity class: peer 1,163 (83 %), other/nest 236 (17 %), **food 0**.

## 3. What this means for the experiment

**A genuine positive-outcome example does not exist in these records.** Any test of "a successful action should
create a positive preference for the object it succeeded on" therefore has to be **synthetic** in this dataset.
That is reported as a limitation, not worked around silently.

The genuine signal that *does* exist is **selective suppression of a remembered failure**: 1,399 rows across 8
seeds, each with a rejection attached to an object that is present again, with a mean of 6 competing candidates.
That is enough to ask whether either architecture can learn to suppress the right candidate and not the others,
and whether the suppression disappears when the memory is removed.

Two further absences: no genuine `look`-based or `approach`-based target binding (their memories are neutral,
reward 0.0), and no genuine positive `push` outcome.

## 4. Leakage audit

| risk | assessment |
| --- | --- |
| **cue class predicts entity class** | peers are circles of several colours; the nest is a yellow circle. A model could learn "suppress the yellow circle" or "suppress peers" without reading the memory. **Control C (memory-blind)** exists precisely to catch this; it must score at chance on the memory-dependent comparison. |
| **slot position predicts outcome** | slots are ordered by distance and the matched entity is usually at contact, so slot 0/1 is over-represented among matches. Measured in the binding study: argmax concentrates at slot 5. **E6 slot permutation** and per-slot reporting are required; a model scoring well on natural rows but failing permutation is memorising position. |
| **rows are correlated** | 1,399 rows come from 24 creature trajectories, ~20-decision blocks. Splits are **by seed** (whole worlds), never by row, and evaluation reports per-seed and per-actor results. |
| **objects repeat across seeds** | the same world objects (`red_berry`, `mochi-1`, `nest`) appear in every seed, and appearances therefore appear in both train and test. A genuinely unseen object is **not available** in this world; held-out must be at the level of **cue combinations** (a shape × colour pair never seen in training) and held-out *encounters*, not object identity. |
| **the label is not simulator truth** | the label comes from what the creature recorded: the status and reward stored in its own engram (`rejected_*` vs `success`). No `is_edible`, entity type, validator call or future outcome enters any input tensor. The frozen activations are the same ones the creature's own decision used. |
| **outcome leaking through the query** | the query state is computed with the memory present, so it *already* encodes the outcome — that is legitimate (the creature saw that memory) and is exactly what both architectures must use. It is not leakage: it is the creature's own information. What would be leakage is putting the outcome into the *entity* side, which is impossible because entity states are memory-independent. |

## 5. Held-out design

| split | seeds | rows | purpose |
| --- | --- | --- | --- |
| train | 161–165 | 871 | only data on which any weight is fitted |
| validation | 166 | 166 | model selection only (fixed schedule; no search) |
| test | 167–168 | 362 | reported once, never used for selection |

Additional held-out structure evaluated on test only:

- **cue combination**: shape × colour pairs occurring in test but never in train (the world has 4 shapes × 4
  colours; the natural data covers a subset);
- **action**: `push` memories (9 %) are a minority class; per-verb results are reported separately rather than
  pooled with `eat`;
- **geometry**: rows whose matched distance band differs from the training median.

## 6. Synthetic material, declared separately

Three manipulations are synthetic and are labelled as such wherever they appear:

1. **`flip`** — the matched memory's reward set to `+1.75` and status to `success`, producing the positive class
   that the genuine record lacks. This is a counterfactual on the memory, not a creature's experience.
2. **`cue_swap`** — the matched memory's cue replaced by another present entity's cue, giving a memory whose
   outcome is attached to a cue that is present but was not the one that failed.
3. **entity-side permutations and duplications** (E6, E7) — slots reordered, cues duplicated.

The genuine-experience experiment (negative class only) and the synthetic capacity test are reported in
separate sections of the results, and no claim about learning from genuine positive experience is made.

## 7. Budget

Frozen activations are cached: **zero backbone forward passes during training**. One cache build costs 1m46s
(1,399 rows × 4 memory variants + entity states). Training a head on cached tensors is seconds per run; the
whole three-architecture comparison is bounded by the evaluation passes, not by training.
