# Can a Mochling learn to bind an action, an object and an outcome? Training experiment (2026-10-30)

**Pre-registered protocol:** `docs/BINDING-TRAINING-PROTOCOL-20261030.md` (written before any weight was fitted;
amendments A5 and A6 dated and appended before the affected runs).
**Data audit:** `docs/BINDING-TRAINING-DATA-AUDIT-20261030.md` (written before training; its central limitation
is that genuine positive examples do not exist in the available records).
**Base:** commit `591297a`, frozen checkpoint `mvp-0.11`
(`03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`). Backbone, memory projector, verb head,
masks and world untouched. No backbone forward pass during training; all training ran on cached frozen
activations.

---

## 0. Answer

**Training only the existing pointer path does not produce binding.** Architecture A — a low-rank update to
`target_query_proj`, everything else frozen — learned a perturbation that is **90 % identical in every row**
(`||mean Δq|| / mean ||Δq||` = 0.90–0.94; cos(Δq, mean Δq) = 0.93–0.97) and **99 % identical with and without
the memory** (cos between the own-memory and memory-removed mean query deltas = 0.988–0.993). Its effect
survives memory removal at **98–210 % of its full-memory size**, its selectivity ratio never exceeds **1.6**
(the pre-registered bar is 2.0), and it does not invert when the remembered outcome is flipped. It is not using
the memory; it learned one fixed direction in the frozen key space, and the frozen geometry decides what that
direction hits.

**An explicit binding term does produce target binding.** Architecture B — an additive, zero-initialised
bilinear term `binding_i = W_out·(h_m ⊙ h_e ⊙ (1 + h_act))` on the target head — collapses to **0.3–6.6 %** of
its effect when the memory is removed, follows the cue when the cue is moved to another entity
(rank-1 within class 0.79–0.89), and when trained with both outcome signs it **inverts** on a sign flip:
contrast **+53.3…+58.4** with **100 %** of rows in the right direction, and it pushes the remembered object's
pointer probability from 0.028 → **1.000** and 0.115 → **1.000**.

**But B does not learn action conditioning.** Swapping the candidate action from the remembered verb to the
other verb barely changes its effect (median |Δ| 12.2 vs 14.4, a 15 % change), and in the genuine run the swap
leaves the effect essentially untouched (15.6 vs 15.5). The action axis is not learned, because the dataset
gives it almost nothing to learn from (see §6).

**Verdict: an explicit action–target–outcome binding operation is needed for the target axis, and the action
axis remains unsolved.** Training the existing query does not do it; the binding adapter does the target part
cleanly and the action part not at all.

---

## 1. Method (as pre-registered)

| item | value |
| --- | --- |
| data | 1,399 captured decision rows, seeds 161–168, default gameplay (arm A of the negative-outcome study) |
| splits | train 161–165 (871 rows), validation 166 (166), test 167–168 (362) |
| examples | `own` + `cue_swap` per row → 1,742 training examples; `flip` added for the declared synthetic run → 2,613 |
| A | `q' = (W + U Vᵀ)x + b`, r = 8, **8,192** params, `V = 0` at init so `ΔW = 0` exactly |
| B | `binding_i = W_out·(h_m ⊙ h_e ⊙ (1 + h_act))`, r = 64, **3,203** params, `W_out = 0` at init |
| C | B with every memory-derived input zeroed (memory-blind control), **3,203** params |
| loss | pairwise margin ranking, margin 0.5, against every competing live slot; `sign = ±1` from the recorded outcome |
| budget | Adam lr 3e-3, batch 64, **1,200 steps**, identical for all three; no search, no early stopping |
| runs | three initialisation seeds (0,1,2) × two architectures-with-parameters variants |
| cost | cache build 2m02s; training 9 runs in ~90 s wall; one evaluation pass ~20 s |

B is *smaller* than A (3,203 vs 8,192), so a B win is not a capacity win.

**The label comes from what the creature recorded** — `status` and `reward` stored in its own engram
(`rejected_*` → suppress, `success` → prefer). No `is_edible`, entity type, validator call or simulator truth
enters any input. The entity side of B sees only the 11 observable features the encoder gives the creature
(shape one-hot, colour one-hot, relative position, distance).

---

## 2. Genuine data (negative class only)

All 1,399 genuine matched memories are rejections (`eat` 1,273, `push` 126), so this run asks only: can the
architecture learn to suppress the object that failed, and not the others?

`Δ` is the centred score delta (amendment A5): score minus the mean over live slots, trained minus frozen.

| arch | median `Δ` matched | median `|Δ|` same-class others | ratio | rank-1 share | effect after memory removal | E4 sign-flip contrast |
| --- | --- | --- | --- | --- | --- | --- |
| **A** | −8.1 … −10.1 | 5.4 … 7.2 | **1.32 – 1.60** | 0.57 – 0.61 | **98 – 114 %** of full | −1.1 … −1.9 (wrong sign) |
| **B** | −13.8 … −16.3 | 5.1 … 8.5 | **1.81 – 2.81** | **0.86 – 0.93** | **0.3 – 2.0 %** of full | +6.6 … +7.6 |
| **C** | −4.0 … −4.9 | 5.1 … 6.3 | 0.63 – 0.97 | 0.22 – 0.48 | 55 – 62 % of full | 0.00 (no memory input) |

- A passes nothing that matters: the effect is still there when the memory is deleted, so whatever it learned is
  not about the memory.
- B's effect is memory-gated and concentrated on the remembered entity (86–93 % of rows: largest mover within
  its own class), but the ratio bar of 2.0 is met in 4 of 6 runs and missed narrowly in the two seed-167 runs
  with the least-selective initialisations (1.81 and 2.10).
- C — the memory-blind control — shows **no** selectivity, and its effect survives memory removal at 55–62 %.
  That is the visual prior the experiment was built to detect, and it is much weaker and much less specific than
  B's.
- Genuine-trained B does not invert on a flip (contrast +6.6…+7.6 instead of +53): having only ever seen
  rejections, it learned "suppress", and the flipped reward only softens it. Sign-conditional behaviour requires
  the positive class, which the genuine record does not contain.

---

## 3. Synthetic positive class (`flip`, declared synthetic)

The positive class exists only as a counterfactual (matched memory's reward → +1.75, status → `success`; the
frozen query is recomputed with that memory, so the backbone's view is honest). This run tests **capacity**, not
experience.

| arch | median `Δ` own | median `|Δ|` same-class others | ratio | rank-1 | memory-removed | `Δ` on flip | E4 contrast | rows right sign |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A** | −2.1 … −7.7 | 4.5 … 8.2 | 1.13 – 1.25 | 0.52 – 0.60 | 114 – 210 % | +7.7 at 167, **+0.24 / −0.65 at 168** | +6.7 … +9.0 | 0.97 – 0.99 |
| **B** | −11.6 … −14.4 | 3.6 – 8.3 | **1.53 – 3.78** | 0.72 – 0.77 | 0.7 – 6.6 % | **+38.4 … +46.3** | **+53.3 … +58.4** | **1.00** |
| **C** | **+0.80 … +0.99** | 0.9 – 1.5 | 0.74 – 1.21 | 0.38 – 0.49 | 145 – 241 % | +0.80 … +0.99 | 0.00 | 0.14 – 0.31 |

- **B is sign-conditional**: it prefers the object of a succeeded action (+38…+46) and suppresses the object of a
  failed one (−11.6…−14.4) on the same rows, with the contrast positive in **every** row.
- **A is not**: it produces a large positive delta on flip rows in test world 167 (+7.7) and essentially none in
  test world 168 (+0.24, −0.65, −0.28). Same trained weights, different world → the sign behaviour comes from the
  frozen key geometry, not from the architecture's use of the memory.
- **C goes the wrong way**: with labels of both signs and no memory to tell it which is which, the memory-blind
  adapter raises the labelled slot regardless (+0.8…+1.0), which is exactly a visual prior and not binding.
- Pointer probability for a positive memory's object: **0.028 → 1.000** and **0.115 → 1.000** for B; A gets
  0.028 → 0.985 in world 167 but 0.115 → 0.0012 in world 168.

---

## 4. Pre-registered criteria, scored

| criterion (protocol §6) | A | B | C |
| --- | --- | --- | --- |
| 1. selective: ratio ≥ 2 in **both** test seeds, right sign | **fail** (1.13–1.60) | **partial** (1.53–3.78; ≥2 in 4 of 6 genuine and 2 of 6 synthetic runs) | fail |
| 2. memory necessary: effect < 25 % after removal | **fail** (98–210 %) | **pass** (0.3–6.6 %) | fail (55–241 %) |
| 3. follows the entity under slot permutation | pass (0.85–0.94, tautological for content-addressed heads) | pass (0.65–0.94) | fail (0.16–0.40) |
| 4. unrelated targets below half of matched | partial (1/1.3–1.6 → 0.63–0.76) | borderline (1/1.5–3.8 → 0.26–0.65) | fail |
| 5. control C shows no such effect | — | satisfied | no selectivity, wrong sign |

So: **B passes 2 of 5 strictly and 2 of 5 partially; A passes 1 (tautologically) and fails 3.** No architecture
is a clean pass, and that is reported rather than rounded up.

---

## 5. Why architecture A fails: the mechanism

The trained query update is nearly a constant:

| statistic (6 runs) | value |
| --- | --- |
| `|Δq|` | 95 – 152 |
| `||mean Δq|| / mean ||Δq||` (1.0 = identical in every row) | **0.90 – 0.94** |
| median cos(Δq, mean Δq) | 0.93 – 0.97 |
| cos(Δq, k_matched) | −0.37 … −0.40 |
| cos(Δq, k_same-class-others) | −0.33 … −0.38 |
| rows where Δq points more away from the matched key than from its class peers | 1.00 (margin 0.01–0.04 in cosine) |
| cos(mean Δq with memory, mean Δq without memory) | **0.988 – 0.993** |

The query moves away from the matched key slightly more than from its class peers in every row, and that is why
the specificity ratio is above 1 — but the margin is tiny, and it is not caused by the memory: the same
perturbation is produced when the memory is deleted. A learned one global direction because, in the training
worlds, that direction reduces the loss nearly as well as a memory-conditional one (§6, task shape). The 6–10 %
row-specific part exists and is real; it is simply too small to carry binding.

---

## 6. Confounds, declared

1. **The genuine task is dominated by geometry.** The matched entity is the **nearest** entity in **86.8 %** of
   training rows and **58.8 %** of test rows (top-2: 95.1 % / 89.0 %). A memory-blind "suppress the nearest"
   rule is therefore nearly right on the training data, which is precisely why a fixed query direction looks
   decent. The pre-registered counterfactuals are what break this confound: on `cue_swap` rows the remembered
   cue is attached to a different entity that is the nearest in only **13.2 %** (train) / **41.2 %** (test) of
   rows, and B follows it there (rank-1 within class 0.79–0.89) while A is inconsistent across worlds.
2. **Train/test geometry gap.** The proportion of rows where the matched entity is nearest drops from 86.8 % to
   58.8 % between splits — the test worlds are systematically harder than the training worlds, and this explains
   the different A behaviour across test seed 167 and 168 (same weights, different geometry). The split is still
   by seed (whole worlds), as pre-registered, but the resulting distribution shift must be stated.
3. **No genuine positive class.** E4/E5's positive half is synthetic only. B's sign-conditional result proves
   *capacity*, not *experience*. A live creature could not learn the positive direction from these records alone.
4. **Action variety is 91 % `eat` / 9 % `push`.** That is why E3 fails: the swap test has almost no rows where the
   two verbs attach to the same cue, so nothing pushes the adapter to separate them. B has the term; the data
   gives it no gradient.
5. **The baseline already ignores the target.** The frozen pointer gives the matched (rejected) entity a median
   probability of **0.7 %** (test world 167) / **4.2 %** (test world 168). Suppressing it is nearly free, so the
   negative-direction result is weaker evidence than the positive direction, where B moves an ignored object to
   certainty.
6. **Saturation.** B drives the pointer to p = 1.000 off a single memory. Correct here, but as a runtime
   behaviour it means one remembered outcome makes the creature certain; any deployment needs a magnitude cap
   and a memory-count weighting, neither of which was in this experiment.
7. **Loss invariance.** The margin loss does not penalise a uniform shift of all slot scores, so a head that
   suppresses everything is not punished by the loss — only by the specificity criteria. C's behaviour is the
   visible consequence.
8. **Twins.** Duplicating the remembered cue on another entity gives the duplicate almost the same binding as the
   matched one (12.5 vs 14.4). The architecture cannot tell two identical appearances apart; that limit is
   structural and was already documented, not a training failure.

---

## 7. What this settles and what it does not

**Settles.** With a frozen backbone and frozen keys, the existing pointer cannot be taught target-specific,
memory-conditioned selection by updating only its query projection: it collapses to a memory-blind global
direction. A small explicit binding term can, without touching the backbone, the keys, the masks or the world,
and it reproduces the frozen baseline exactly at step 0.

**Does not settle.** Whether the action axis can be learned at all from richer genuine records (this dataset
cannot tell); whether the binding survives in a live creature (no live run was part of this mission); whether a
magnitude-capped version keeps the target effect while avoiding the p = 1.000 saturation; whether a per-instance
identity channel in perception would let twins be separated.

**Recommended next step (not authorised, not implemented).** If binding is wanted in the creature, take B with
three modifications and re-run these falsifiers: (a) a cap on `|binding|` and a memory-count normaliser so one
memory cannot saturate the pointer; (b) an explicit verb-similarity term (remembered verb versus candidate verb)
with its own weight, so the action axis has a dedicated parameter rather than an interaction term competing with
the cue match; (c) a genuine data collection with more `push`/`look` outcomes and with positive outcomes attached
to entities that are still present, so the positive class is real rather than counterfactual. Without (c), any
positive-outcome claim stays synthetic.

---

## 8. What is not claimed

- Not claimed: a Mochling understands, remembers deliberately, or learns what is edible. No accuracy number here
  is a claim about the shipped creature's behaviour.
- Not claimed: B is a finished module. It fails the action axis, the ratio bar in some runs, and twin
  discrimination.
- Not claimed: anything about consciousness, experience or understanding.
- The 1,399 rows are 24 creature trajectories, not 1,399 independent samples; uncertainty is expressed as the
  spread across initialisation seeds and the two test worlds, not as a row-level p-value.

---

## 9. Files

| file | what it is |
| --- | --- |
| `harness/build_cache.py` | builds the frozen-activation cache + manifest (2m02s) |
| `harness/models.py` | architectures A, B, C, the frozen pointer, the margin loss |
| `harness/train_binding.py` | the fixed-budget training loop for all three |
| `harness/evaluate_binding.py` | E1–E10 on held-out seeds, both suffixes |
| `harness/mechanism_query.py` | architecture A's query-update mechanism |
| `harness/task_shape.py` | the geometry confound measurement |
| `cache-manifest.json` | checkpoint identity, base commit, splits, cache sha256, audit |
| `checkpoints/adapters-genuine.pt`, `checkpoints/adapters-flip.pt` | the trained heads (small; ~150 kB) |
| `train-log-genuine.json`, `train-log-flip.json` | parameter counts, loss history, final losses |
| `evaluation-genuine.json`, `evaluation-flip.json` | every case, every run |
| `mechanism-query-genuine.json`, `mechanism-query-flip.json` | Δq statistics |
| `task-shape.json` | matched distance ranks per split |
| `tests/terrarium/test_binding_adapter.py` | the four required construction tests (10 tests, synthetic tensors) |
| `cache/records.pt` | **not committed** (21 MB); regenerate with `build_cache.py` |
