# Bounded binding module — results (2026-10-30)

**Protocol:** `docs/BINDING-MODULE-PROTOCOL-20261030.md` (written before implementation; amendments A1, A2, A3 each
dated and appended before the run they affect). **Base:** commit `a6e971a`, frozen checkpoint `mvp-0.11`
(`03b754aa…`). No backbone training, no gameplay change, no change to `mvp-0.11`, masks or world.

---

> **CORRECTION NOTICE (2026-10-31).** This document is the **original run** and is preserved unchanged: its
> numbers are what the code produced at the time. Two experiment-validity defects were subsequently found in
> the second review on PR #37 and corrected in `docs/BINDING-MODULE-CORRECTION-20261031.md`, with new `v2`
> artefacts alongside these originals:
>
> 1. **Control C was not memory-blind** — it read remembered verbs, rewards and statuses, and depended on the
>    retrieval count. It was corrected and retrained. B still does not separate from the corrected control at
>    the decision level, so §2's conclusion survives, now actually measured.
> 2. **E11 was confounded** (arbitrary `targets[0]`, multiple supporting memories, partial 0.5 matches,
>    aggregate instead of marginal binding, saturated source). The corrected measurement gives **36–86 %
>    cue-following with preserved sign** at the per-memory level for status evidence (not 0–2.6 %), and
>    50–75 % **sign reversal** for reward-only evidence.
>
> **Withdrawn:** "the module does not bind an experience to an object; the remembered cue is only an
> eligibility gate". Binding exists; **valence** is what fails. Also withdrawn: the 0–2.6 % figure, and C's
> parameter parity with B. **Unaffected:** boundedness, exact-zero states, id/order invariance, action
> congruence, rejection suppression, and the whole dataset audit. See the correction record for the full
> before/after table and its provenance.

## 0. Answer: the module fails its declared tests. Negative result.

Three things are true at once, and only the third decides the verdict.

1. **It is bounded and it behaves.** `|binding| ≤ 2.000` logits in every row of every run (cap satisfied), exact
   zero when disabled, exact zero when no memory is valid, bit-identical under id shuffling, bit-identical under
   retrieval-order permutation. Suppression of a rejected appearance works (94–100 % of those slots) and action
   congruence works: the same slot gets **+2.00** under the remembered verb and **0.00–0.29** under a mismatched
   verb. Decision accuracy improves a lot: top-1 share of the labelled appearance rises from 0.20 → 0.78 (test
   world 167) and 0.13 → 0.90–0.92 (world 168).

2. **A memory-blind control improves just as much.** Control C — which has *no* episodic input at all — goes from
   0.24 → 0.69–0.72 and 0.11 → 0.83–0.85, with a **larger** relative delta than the module (3.3–4.0 vs 2.0). So
   the decision gain is not evidence of binding: on this dataset a food/geometry prior reaches the same ordering.

3. **The decisive test fails completely.** E11 cue transplant: transplant a *success* memory's remembered
   appearance onto an entity that had none. The module's binding at the new appearance becomes **−1.84 … −2.00**
   (it *suppresses* it) instead of copying the **+2.00** it had at the original appearance, and the original
   appearance keeps **+1.80 … +2.00** instead of dropping. The effect follows appearance in **0.0–2.6 %** of rows
   across every seed, every initialisation and both regularisations.

So the module does not bind an experience to an object. It learns a table of *appearance → sign*, with the
remembered cue acting only as an eligibility gate. Because the dataset's positive appearances are 93 % food at
distance rank 3 and its rejections sit at the nearest slot, that table is enough to satisfy the training loss —
and it is indistinguishable from the control.

**Recommendation: do not proceed to a live-world test with this module.** The failure is structural and has a
named fix (§5), but the fix has to be followed by a dataset in which appearance does not predict the outcome.

---

## 1. What was built (as pre-registered)

```
match_{m,i}  = ½·(shape_m·shape_i) + ½·(colour_m·colour_i)        observable appearance only
weight_{m,i} = match_{m,i} / (1 + Σ_m match_{m,i})                 bounded, shrinks with competition
signed_{m,i} = sign(r_m) · weight_{m,i} · raw_{m,i}                raw = W_out(h_m ⊙ h_e ⊙ (1 + h_act))
binding_i    = cap · tanh(Σ_m signed_{m,i} / τ)                    cap = 2.0, τ = 1.0
final_i      = base_i + binding_i                                  base frozen
```

| component | value |
| --- | --- |
| trainable params | **3,267** (module and control C identical) |
| baseline A | rank-8 query update, 8,192 params, same rows and labels |
| data | 1,399 genuine rows, seeds 161–168, genuine retrieval (≤ 4 memories), unmodified |
| module inputs | 24-dim memory vector, remembered verb, remembered reward, candidate action, per-slot observable features, frozen base score |
| module never sees | `target_id`, entity ids, entity types, `is_edible`, nutrition, validator verdicts, ground truth |
| splits / budget | train 161–165, val 166, test 167–168; 1,200 steps, Adam 3e-3, batch 64, seeds 0/1/2 |
| evidence variants | `reward` (sign from reward only) and `status` (also reads the recorded status flag) |
| regularisation | `+ λ·mean(binding²)`, λ = 0.05 (declared in A2 before the run); λ = 0 run also reported |

## 2. Data, measured before training

| fact | value |
| --- | --- |
| rows with a cue-matching retrieved memory | 1,399 / 1,399 (mean 3.52 relevant memories) |
| success memories whose appearance is present | 680 / 821 (83 %), **all on a different entity id** |
| rows with a cue-matched success memory | 505 (train 321, val 27, test 157) |
| matched entity class | food 471 (93 %), other 34 |
| matched entity distance rank | median **3**; nearest only 9.5 % |
| rows where one appearance carries both a success and a rejection memory | **142** (test 43) |
| memories with non-zero reward | 821 — all of them successes; **every rejection stores reward 0.0** |

That last line has a consequence the design must face: the `reward`-only variant cannot express suppression at
all, because a rejection's recorded reward is zero. It can only push non-matching appearances down, which is what
it does (§3).

## 3. Results (test worlds 167 and 168, three initialisation seeds)

Regularised run (`λ = 0.05`), median over the three seeds:

| architecture | top-1 base → total | relative delta | labelled-slot raise | rejection suppression | conflict abstention | max \|b\| | single-memory share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **B, reward** | 0.24 → 0.78 / 0.11 → 0.85 | 2.29 / 2.35 | 1.00 | — (no negatives possible) | — | 2.00 | 1.00 |
| **B, status** | 0.20 → 0.78 / 0.13 → 0.90 | 2.00 / 2.00 | 1.00 | 1.00 / 0.99 | **0.16 / 0.06** | 2.00 | **0.90 / 1.00** |
| **C, control** | 0.24 → 0.71 / 0.11 → 0.85 | **3.45 / 3.57** | 0.91 / 1.00 | — | — | 2.00 | 0.64 / 0.33 |
| **A, baseline** | 0.24 → 0.65 / 0.11 → 0.43 | 6.35 / 8.23 | **0.00** | — | — | 108 | — |

Notes that matter more than the table:

- **The labelled slot's raise in `B, reward` is infinitesimal.** Its ratio (|Δ labelled| / |Δ competitor|) prints
  **0.000**: it reaches its decision by pushing every non-matching appearance down by ~2 logits while raising the
  matching one by ~1e-4. That is blanket suppression, not preference, and it is what a module with no negative
  evidence must do.
- **C's relative delta exceeds B's** (3.45–4.00 vs 1.99–2.00) because C both raises the labelled appearance and
  suppresses competitors, while B (capped) mostly raises. Criterion 6 of the protocol therefore fails as written.
- **A raises nothing** at labelled slots (raise share 0.00) yet still improves top-1 in the `reward` variant by
  blanket re-ordering; in the `status` variant it degrades the decision on world 168 (0.11 → 0.43). Its
  unbounded delta (max 108 logits) is why A1 had to replace sign-of-delta with decision-level metrics.
- **E11 cue transplant** (the decisive test) — follow rate **0.0 % … 2.6 %**, and the transplanted appearance
  receives −1.84 … −2.00. Control C is bit-identical before and after by construction (it cannot read a memory),
  which is the test's own sanity check and it held.

## 4. Criteria scorecard (protocol §8, as amended)

| criterion | B (status) | B (reward) | C | verdict |
| --- | --- | --- | --- | --- |
| 1. labelled appearance raised ≥ 2× competitors, both worlds | ratio 1.005–1.999 | 0.000 | 1.008–1.052 | **fail** |
| 2. `max |binding| ≤ 2.0` | 2.000 | 2.000 | 2.000 | **pass** |
| 2b. no single memory > 60 % of a slot's \|binding\| | 0.88–1.00 | 1.00 | 0.33–0.81 | **fail** |
| 3. conflict abstention ≥ 50 % | 0.03–0.21 | n/a | n/a | **fail** |
| 4. no memory → contribution exactly zero | exact | exact | exact | **pass** |
| 5. id-shuffle bit-identical, effect follows appearance | ids: yes; **appearance: 0–2.6 %** | same | same | **fail** |
| 6. control C does not pass 1–3 | C gains 0.48–0.75 top-1 and has the *largest* relative delta | | | **fail** |

Five of the six criteria fail. Two of the failures are informative rather than embarrassing: criterion 2b is
mis-specified for slots where only one memory matches (that memory *should* be the only contributor), and it is
reported as measured without being relaxed; criterion 3 fails because the two contributions never cancel — they
differ in verb, reward and status as well as sign, so the tanh saturates whichever is larger.

## 5. Why it fails: the sign belongs to the entity, not to the memory

`raw` is an unconstrained bilinear term, and the total for a single matching memory is
`sign(reward) · weight · raw`. Nothing makes `raw` positive. A module that wants to satisfy the ranking loss can
learn `raw = +big` for the appearances that carried successes in training and `raw = −big` for everything else; the
memory's cue then only decides *which* appearances are eligible. That is exactly what the transplant exposes:

```
before transplant:   memory reward +1.75, cue = appearance A     binding[A] = +2.00, binding[B] ≈ 0
after  transplant:   memory reward +1.75, cue = appearance B     binding[B] = −1.99, binding[A] = +1.90
```

The memory moved; the sign did not. `binding[B] = −1.99` comes from `raw[B] < 0`, which is a property of appearance
B in this row, not of the memory.

**The named fix (not implemented here).** Make the magnitude non-negative so the sign can only come from the
remembered outcome:

```
raw_{m,i} = softplus( W_out(h_m ⊙ h_e(i) ⊙ (1 + h_act)) )     ≥ 0 always
binding_i = cap · tanh( Σ_m sign(r_m) · weight_{m,i} · raw_{m,i} / τ )
```

Then a positive memory can never suppress the appearance it matches, by construction — and the module loses the
freedom that let it memorise appearance→sign. `tests/terrarium/test_binding_module.py` pins the current defect as a
strict `xfail`; the property it asserts would hold after this change.

Two secondary defects are also recorded: the cap is satisfied but saturation is the norm (regularisation lowered
the conflict-abstention share, it did not create abstention), and the `reward`-only variant structurally cannot
suppress anything, because rejections store reward 0.0 (established earlier in
`docs/FAILED-ACTION-MEMORY-20261029.md`, here with a functional consequence).

## 6. What would make the next test decisive

The dataset, not the module, is the binding constraint. Positives are 93 % food at rank 3; rejections are the
nearest object. Both "food" and "distance rank" are learnable without memory, so any decision metric can be passed
by a prior. A next pass needs rows where **identical appearance carries both outcomes**, so that the only
information distinguishing two look-alike entities is their separate histories. That requires either:

1. an environment where the same food appearance is edible in one place and not another (or a peer that looks like
   food), captured with both outcomes; or
2. a controlled dataset that pairs the *same* appearance with a success memory and a rejection memory in the same
   row, with the two entities separated by position only — the conflict population already present (142 rows) is
   the seed of this, but it is too small to train on.

Until such rows exist, a positive result on this data cannot be trusted, and a negative one cannot be blamed on the
architecture. That is the honest state: **the module is not validated, and the dataset cannot validate any module of
this kind.**

## 7. What is not claimed

- Not claimed: the module binds experience to objects. It does not (E11: 0–2.6 %).
- Not claimed: architecture A is worse than B in general. A's delta is unbounded and its metrics are not comparable
  in units; on the `reward` variant A reaches higher top-1 than B, by re-ordering rather than by raising.
- Not claimed: the cap makes the creature safe. Max achieved target probability was 0.990–0.998, because the *base*
  pointer is already peaked; the cap bounds the module's contribution, not the decision.
- Not claimed: anything about understanding, memory in the wild, or consciousness.
- The 1,399 rows are 24 creature trajectories; uncertainty is the spread across three initialisation seeds and two
  test worlds, not a row-level p-value.

## 8. Files

| file | what it is |
| --- | --- |
| `harness/build_cache_module.py` | frozen-activation cache + honest retrieval set + manifest (31 s) |
| `harness/models_module.py` | the bounded module, control C, baseline A, the pairwise loss |
| `harness/train_module.py` | fixed-budget training, labels from recorded outcomes, both evidence variants |
| `harness/evaluate_module.py` | E1–E12 including the cue transplant and order invariance |
| `cache-manifest.json` | checkpoint, base commit, splits, cache sha256 `354fe3e5…`, audit, what the module may access |
| `checkpoints/modules-regularised.pt`, `modules-unregularised.pt` | trained heads (~150 kB each) |
| `train-log-regularised.json`, `train-log-unregularised.json` | parameter counts, loss history, data audit |
| `evaluation-regularised.json`, `evaluation-unregularised.json` | every case, every seed |
| `task-shape.json` | the geometry measurement reused from the previous study |
| `tests/terrarium/test_binding_module.py` | 14 passing tests + 1 strict `xfail` pinning the sign defect |
| `cache/records.pt` | **not committed** (regenerate with `build_cache_module.py`) |
