# Binding module — correction record (2026-10-31)

**Status:** follow-up to `docs/BINDING-MODULE-20261030.md`. The original experiment, its artefacts and its
numbers are **preserved unchanged**; nothing below overwrites them. Two experiment-validity defects found in
the second review on PR #37 are corrected here, new artefacts are written under new names with hashes, and
the parts of the conclusion that the corrected measurements no longer support are withdrawn explicitly.

Base commit for this correction: `a6e971a`. Frozen checkpoint `mvp-0.11` untouched. No gameplay change, no
language change, no deployment, no retraining of B or A.

---

## 1. What was wrong

### 1.1 Control C was not memory-blind

`models_module.py` computed

```python
h_act = W_a(candidate_verb) + W_ra(mem_verbs) + w_R * mem_rewards + w_S * mem_status
```

**before** the `if self.use_memory` branch. The `use_memory=False` branch replaced `h_m`, `match` and `sign`
with constants, but kept that memory-derived `h_act`. C therefore read remembered verbs, rewards and statuses.
Its weight was `torch.full((batch, n_mem, slots), 1.0 / max(n_mem, 1))` — computed from the retrieval **count**
and never multiplied by `mem_valid`, so padded slots and the number of retrieved memories changed its output.

Measured on trained weights, original code versus corrected code (synthetic 6-row batch, 60 Adam steps on C):

| perturbation | original C | corrected C |
| --- | --- | --- |
| randomise all remembered rewards | output **changed** | bit-identical |
| change `n_mem` 4 → 1 | output changed, max\|Δ\| **0.284** | bit-identical |
| randomise all memory vectors | changed | bit-identical |
| reverse retrieval order | changed (via rewards/status alignment) | bit-identical |
| set all `mem_valid = False` | changed | bit-identical |
| has `W_m` / `W_ra` / `w_R` / `w_S` | **yes** | no |

So the original sentence "C's performance proves an ordinary visual/geometry prior is sufficient" was not
supported: C was reading episodic metadata. The conclusion happens to survive the correction (see §3), but
it survives because it was re-measured, not because it was right.

### 1.2 E11 did not implement the declared clean cue transplant

The original E11 in `evaluate_module.py`:

1. took `target = targets[0]` — the first live slot that was not the source — with no check that its
   appearance had no positive memory support of its own;
2. ignored that the source appearance could be supported by several positive memories, so editing one of
   them could not clear the source;
3. ignored that `appearance_match` returns **0.5** when only shape or only colour agrees, so a transplanted
   cue could still partially match the original entity;
4. measured **total aggregate binding** at the source and target, which sums every memory's contribution and
   then passes through `2·tanh(·/1)`;
5. required `|after_source| < 0.5·|before_source|` where `before_source` was already saturated at the 2.0 cap
   in almost every row — a condition that is hard to satisfy for reasons unrelated to cue following.

The reported "0.0–2.6 %" follow rate is therefore a measurement of the aggregate, not of the transplanted
memory.

---

## 2. What was corrected

### 2.1 Control C (implementation)

C now computes its contribution from the **current entity appearance and the current candidate action only**,
in one unconditional slot:

```python
h_act = self.W_a(candidate_verb)                     # candidate action only
interaction = h_m_const * h_e * (1 + h_act)
total = self.W_out(interaction)                      # [N, 8]
```

`W_m`, `W_ra`, `w_R`, `w_S` are not constructed for C at all, so it cannot read memory even accidentally.
C's parameter count is now **1,281** versus B's 3,267 — a deliberate asymmetry recorded in the train log.
An always-on visual prior is preserved: C does not care whether the bank is empty.

Regression tests (all in `tests/terrarium/test_binding_module.py`, 9 new, total now 22 passing + 1 strict
xfail) train C first and then perturb, singly and jointly: all memory vectors, remembered verbs, remembered
rewards, remembered status, retrieval order, validity masks, the number of retrieved memories (4→3→2→1) and
an empty bank. Every one must produce a **bit-identical** output. Two further tests confirm C still depends
on the candidate action and on entity appearance (it must not become trivial), and that a *trained* B still
contributes exactly zero when no valid memory exists.

### 2.2 Retraining

Only C was retrained, with the originally preregistered budget and splits (1,200 steps, Adam 3e-3, batch 64,
clip 1.0, init seeds 0/1/2, train 161–165, val 166, test 167–168), for both suffixes (λ = 0.05 and λ = 0).
B's and A's weights are **copied byte-for-byte** from the original checkpoint; `train-log-v2-regularised.json`
records the source file's sha256 (`124ff239d3b02fbeca9d00d96b6173c62e1c1c6c531836ce165e742fc0c0083f`), a
per-key tensor digest of the original, and the list of reused keys, so "B was reused, not retrained" is
checkable. The new file's own sha256 is
`101897d64a3acaeb0d2d9bf44f45803645e1618b4c5807afa2c807398efec75d`.

### 2.3 E11 v2 (`harness/e11_transplant.py`)

Two-tier, declared before outcomes were examined:

- **Strict tier** (the protocol's clean case): exactly one positive-labelled slot; exactly one valid positive
  memory matching the source appearance *exactly* (both shape and colour); no other valid memory overlapping
  the source at all; a destination slot disjoint from the source in **both** shape and colour and with zero
  overlap from every valid memory; measurable source contribution.
- **Relaxed tier** (declared in amendment E1, because the strict tier admitted **zero rows** in this data):
  source = the largest-\|binding\| positive slot (a rule, not a per-row choice); the rest as above.

Measurement is the edited memory's own **pre-aggregation signed contribution** (`per_memory`) and, as a
cross-check, a **difference-in-differences** marginal: `binding(keep) − binding(ablated)` at the source and at
the destination, before and after the cue transplant, with every other memory and both the candidate action
and the entity observations held fixed. Four forwards per row: original, memory removed, cue transplanted,
cue transplanted *and* removed.

Classification, per row:

| class | meaning |
| --- | --- |
| `follows_cue_preserving_sign` | the contribution moved to the new appearance and kept its sign |
| `follows_cue_reverses_sign` | the contribution moved but changed sign |
| `stays_with_original_appearance` | the contribution stayed where it was |
| `not_isolable` | the contribution is too small, or does not clear the source, to classify |

Amendment **E2**: the "not saturated" condition was moved from eligibility to a per-row flag. Reason, recorded
before any corrected follow rate was read: the aggregate binding at a labelled slot is at the cap in
essentially every row (median \|binding\| = 1.998 of 2.0), so requiring non-saturation admitted no rows at all.
The pre-aggregation contribution is not affected by the cap, which is exactly why the review asked for it to be
inspected. Saturation is reported as `saturated_rows`; the aggregate channel is reported as a separate
marginal, not as the primary statistic.

---

## 3. Which measurements changed

### 3.1 The corrected control C: B does **not** separate from it at the decision level

Regularised run, test worlds 167 / 168, three init seeds (medians):

| architecture | top-1 base → total | relative delta | suppression | max \|b\| |
| --- | --- | --- | --- | --- |
| B, status | 0.197 → 0.776 / 0.132 → 0.895–0.921 | 1.99 / 2.00 | 1.00 / 0.99–1.00 | 2.000 |
| **C v2, memory-blind** | 0.236 → **0.691–0.718** / 0.106 → **0.851** | **3.64–3.89** | 0 (cannot express it) | 2.000 |
| B, reward | 0.236 → 0.782 / 0.106 → 0.851 | 2.24–2.35 | — | 2.000 |
| **C v2, memory-blind** | same base → 0.709 / 0.851 | 3.65–3.89 | — | 2.000 |

The corrected C reaches the same top-1 accuracy as B on world 168 (0.851 against B's 0.851) and slightly less
on world 167 (0.691–0.718 against 0.776). Its *relative delta* is the largest of the three architectures,
because C spends its whole ±2 budget per slot independently while B's budget is shared across memories — those
numbers are not comparable in units and are reported, not ranked.

**Conclusion unchanged in substance, changed in strength:** the decision metric (top-1 share of the labelled
appearance) cannot distinguish a memory-conditioned module from an always-on appearance/action prior. The
original claim survived, and is now actually measured against a memory-blind control instead of against a
control that read memory.

### 3.2 The corrected E11: the module **does** carry the memory cue, but its sign is unreliable

Population: 785 candidate rows per test world; 114 carry a positive label; 73 have a single exact positive
memory with the candidate verb; **0 satisfy the strict tier**; 14–22 satisfy the relaxed tier per
evidence/seed/world cell. Every relaxed row is `relaxed_source_shared`, i.e. the source appearance is also
supported by other memories — tolerable here because the measured quantity is one memory's own contribution.

Per-memory contribution, status evidence (6 cells):

| cell | n | preserves sign | reverses sign | not isolable |
| --- | --- | --- | --- | --- |
| status-s0 167 | 15 | 9 (60 %) | 0 | 6 |
| status-s0 168 | 14 | 12 (86 %) | 0 | 2 |
| status-s1 167 | 15 | 9 (60 %) | 0 | 6 |
| status-s1 168 | 14 | 10 (71 %) | 0 | 4 |
| status-s2 167 | 15 | 9 (60 %) | 0 | 6 |
| status-s2 168 | 14 | 5 (36 %) | 0 | 9 |

Reward evidence (sign from reward alone) is different: **25–45 %** preserve sign and **50–75 % reverse** it,
because a rejection stores reward 0.0 and a positive appearance can carry a negative `raw`.

The aggregate marginal corroborates this: after the transplant, `binding(keep) − binding(ablated)` at the
destination is **+2.0** (the full cap) for status evidence and **−2.0** for reward evidence — the aggregate
moves exactly where and with the sign that the edited memory's own contribution has.

### 3.3 Synthetic representational probe (declared synthetic, not evidence of learning)

Constructed two-slot world, all 16 disjoint appearance pairs, both outcome signs, trained weights, 480 trials
per setting:

| setting | preserves sign | reverses sign | no contribution | not isolable |
| --- | --- | --- | --- | --- |
| status-s0 | 321 / 480 (67 %) | 0 | 0 | 152 |
| status-s1 | 290 / 480 (60 %) | 23 | 0 | 161 |
| status-s2 | 322 / 480 (67 %) | 20 | 0 | 138 |
| reward-s0 | 52 / 480 (11 %) | 46 | **240** | 135 |
| reward-s1 | 44 / 480 (9 %) | 60 | 240 | 133 |
| reward-s2 | 50 / 480 (10 %) | 50 | 240 | 138 |

With status evidence the trained module **has the required representational property** in about two thirds of
appearance pairs: a positive memory's contribution moves to the new appearance and stays positive. With
reward-only evidence it does not: half of all trials (the rejections) contribute nothing at all, and among the
rest sign reversal is as common as preservation.

---

## 4. Which results remain valid

- `|binding| ≤ 2.000` in every row; exact zero when disabled; exact zero with no valid memory;
  bit-identical under id shuffling; bit-identical under retrieval-order permutation; conflict flag fires.
  Unchanged, re-measured on v2 artefacts.
- Action congruence: +2.00 under the remembered verb versus 0.00–0.29 under a mismatched verb. Unchanged.
- Rejection suppression under status evidence: 0.99–1.00. Unchanged.
- The dataset audit (821 successes all reward > 0; 4,293 rejections all reward 0.0; 680 cue-present successes
  all on a different id; positives 93 % food at distance rank 3). Unchanged.
- The sign defect: a positive memory can produce a negative contribution when `raw < 0`. **Independently
  confirmed by this correction**, and now the central mechanism rather than a footnote. The strict `xfail`
  that pins it stays.
- **Withdrawn:** "the module does not bind an experience to an object; the remembered cue is only an
  eligibility gate." The corrected measurement shows the cue does gate *and* the contribution moves with it —
  binding exists at the per-memory level. What fails is valence, not binding.
- **Withdrawn:** "0–2.6 % cue following". That number measured the aggregate under saturated, confounded
  conditions. The corrected figure is 36–86 % (status) at the per-memory level, with 0 % sign reversal there
  and 50–75 % reversal under reward-only evidence.
- **Withdrawn:** C's original parameter-count parity with B. C is now deliberately smaller.

## 5. What the corrected measurements justify

The safe claim, stated as narrowly as the data allows:

> Under status evidence, the trained module carries a retrieved memory's appearance from one object to
> another and moves its contribution with it, keeping the remembered outcome's sign, in a majority (36–86 %
> of 14–15 eligible rows per cell) of the cases where a single memory unambiguously supports the source. It
> does so at the pre-aggregation level; the aggregate effect follows the same sign. Under reward-only
> evidence — the variant that matches what the 24-dim memory vector actually stores — the sign reverses in
> half or more of the cases, because the sign of the contribution is set by the appearance's learned `raw`
> term rather than by the remembered outcome.

And the negative results that stand:

> A bounded module of this shape cannot be distinguished from an always-on appearance-plus-action prior by
> the decision metric on this data, even when that prior is genuinely memory-blind. The 1,399 rows cannot
> support a clean cue-transplant population (0 strict-tier rows), and the aggregate binding saturates at the
> cap in essentially every labelled row, so aggregate-level claims are unavailable in this dataset.

Not claimed: that the binding problem is solved; that the architecture is incapable of binding; that any of
this transfers to live gameplay; that the creature "understands" anything.

## 6. Artefacts and provenance

| file | status |
| --- | --- |
| `harness/models_module.py` | **corrected** (C) |
| `harness/retrain_control_v2.py` | new: retrains C only, copies B and A verbatim |
| `harness/e11_transplant.py` | new: corrected E11 with ablation and pre-aggregation contributions |
| `harness/evaluate_module.py` | `--checkpoints` / `--report-suffix` added; original behaviour unchanged |
| `checkpoints/modules-regularised.pt`, `modules-unregularised.pt` | **original run, preserved unchanged** |
| `checkpoints/modules-v2-regularised.pt`, `modules-v2-unregularised.pt` | new: B and A reused, C retrained |
| `evaluation-regularised.json`, `evaluation-unregularised.json` | **original run, preserved** |
| `evaluation-v2-regularised.json`, `evaluation-v2-unregularised.json` | new |
| `e11-transplant-v2-regularised.json`, `e11-transplant-v2-unregularised.json` | new |
| `train-log-regularised.json`, `train-log-unregularised.json` | **original run, preserved** |
| `train-log-v2-regularised.json`, `train-log-v2-unregularised.json` | new: source-checkpoint sha256, per-key digests, reused-key list |
| `cache-manifest.json`, `cache/records.pt` | unchanged; cache sha256 `354fe3e5e6f8c7f8f00fb2e1636f781eadca764c9110c0919fb64e33c4912e7e` |

Reproduce: `retrain_control_v2.py --suffix regularised --penalty 0.05`, then
`evaluate_module.py --suffix regularised --checkpoints modules-v2-regularised.pt --report-suffix v2-regularised`,
then `e11_transplant.py --suffix regularised`.

## 7. Two interpretation errors in the original protocol, annotated

1. **The softmax cap.** The protocol claimed that a maximum binding contribution of ±2 logits bounds the
   target probability at ≈0.60. That is **false** whenever the frozen base logits are non-uniform: adding 2 to
   an already-large logit still yields probability near 1. The cap bounds the *adapter's contribution*, not
   the creature's total confidence. Measured max top probability was 0.990–0.998 with the cap satisfied
   exactly. The preregistered threshold and its measured failure are kept as written; the claim is annotated,
   not rewritten.
2. **The single-memory 60 % concentration criterion.** Requiring that no single memory account for more than
   60 % of a slot's contribution is **infeasible** when exactly one valid memory matches that slot — that
   memory is necessarily 100 %. The criterion is therefore reported as infeasible for that population, and the
   frequency of single-matching-memory slots is reported separately: across the two test worlds, of 1,829
   live slots that have at least one matching valid memory, **705 (38.5 %) have exactly one**, 582 have two,
   316 three, 226 four. For those 705 slots the criterion cannot be satisfied by construction, so concentration
   is evaluated only on the 1,124 slots with ≥ 2 matching memories, and the historical criterion stays visible
   and unrelaxed.
