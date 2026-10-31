# Protocol — a bounded, research-only binding module (2026-10-30)

**Status:** written **before** any implementation or weight fitting. Nothing here is authorised for gameplay;
the previous study's adapters are not deployed and `mvp-0.11` is untouched. A negative result is an acceptable
outcome and will be reported as such.

**Predecessors:** `docs/BINDING-TRAINING-PROTOCOL-20261030.md` and `docs/BINDING-TRAINING-20261030.md` (results,
amendment A7 for scope and disclosure), `docs/ACTION-TARGET-BINDING-20261030.md` (frozen-checkpoint measurement).

---

## 0. What the previous experiment established — and what it did not

Established, and relied on here:

1. Entity tokens precede memory tokens under a causal mask, so the memory cannot condition the entity keys; all
   targeting influence flows through the query (`docs/ACTION-TARGET-BINDING-20261030.md`).
2. A **rank-8** update to `target_query_proj` collapsed to a memory-blind direction (90 % row-invariant, cos 0.988
   with the memory removed) and did not bind. This is a result about that regime, **not** about the pointer
   architecture (amendment A7).
3. An additive, zero-initialised bilinear term on the target head *can* bind the **target** axis with the backbone
   frozen (memory-gated to 0.3–6.6 % on removal, cue-following, sign-conditional when both signs are present), and
   reproduces the frozen baseline exactly at step 0.
4. The same term did **not** learn **action** conditioning (mismatched verb changed it by ~15 %).

Not established, and therefore the questions of this protocol:

- Whether binding works when the memory is **not** preselected by an oracle `target_id`.
- Whether a single memory's influence can be bounded so it cannot drive the target decision to certainty.
- Whether several memories with conflicting outcomes can be aggregated, with something sane happening when they
  disagree.
- Whether **genuine** positive transfer exists for a consumed object whose appearance recurs on a different object.

## 1. What the module may access

**May access** (all of it is information the organism already has at decision time):

| input | source |
| --- | --- |
| the 24-dim memory content vector per retrieved engram | `EngramContent.to_vector()` — cue 11 + body 4 + verb one-hot 6 + outcome 3 (`delta_energy`, `delta_hunger`, `reward`) |
| the retrieved engrams' own content fields | verb, `reward`, cue features (all inside that vector) |
| per-slot observable entity features | shape one-hot, colour one-hot, relative position, distance — the encoder's own slots |
| the candidate action | the action being scored |
| frozen pointer score per slot | `target_query_proj(query_state)·target_entity_proj(entity_state)/√d` |
| count of retrieved memories and their retrieval order | the retrieval result itself |

**Must not access:**

- `target_id`, `slot_to_entity_id`, entity types, `is_edible`, nutrition, validator verdicts, world ground truth.
  Ids may exist in the **evaluation** code for scoring only, never in the module's forward path.
- the recorded `status` string. It is **not** in the 24-dim vector (`docs/FAILED-ACTION-MEMORY-20261029.md`), and
  the previous study's B had it handed in directly — an input the shipped pipeline does not provide. The primary
  module therefore derives the sign from `reward` alone. A **declared secondary variant** may additionally read
  `status`, purely to measure how much that extra bit is worth; it is reported separately and cannot be the basis
  of a recommendation.
- the future. No label, outcome or reward of the current decision enters the module.

## 2. The module

For each present slot *i* and each retrieved memory *m*:

```
match_{m,i}  = ½·(shape_m · shape_i) + ½·(colour_m · colour_i)        in [0,1], observable only
raw_{m,i}    = W_out · ( h_m ⊙ h_e(i) ⊙ (1 + h_act(a, verb_m, r_m)) )  as in the previous adapter
w_{m,i}      = match_{m,i} / (1 + Σ_m match_{m,i})                     bounded weight, ≤ 1, shrinks with count
signed_{m,i} = sign(r_m) · w_{m,i} · raw_{m,i}                          r_m = remembered reward
binding_i    = cap · tanh( Σ_m signed_{m,i} / τ )                       cap = 2.0, τ = 1.0
final_i      = base_i + binding_i
```

Properties this construction is meant to guarantee, each to be **measured**, not assumed:

1. **Bounded.** `|binding_i| ≤ cap = 2.0` logits for every slot, every row, every memory set.
   **ANNOTATION (2026-10-31, correction C1):** the original text continued "on a six-slot softmax that bounds
   the best achievable probability at `e²/(e²+5) ≈ 0.596`". That is **mathematically false** whenever the
   frozen base logits are non-uniform: adding 2 logits to an already-large base score still yields a
   probability near 1. Measured maximum top-slot probability was **0.990–0.998** with `|binding|` at exactly
   2.000 everywhere. The cap bounds the *adapter's contribution*, not the creature's total confidence. The
   original sentence is left visible below and the preregistered threshold of 0.60 and its measured failure
   are preserved. See `docs/BINDING-MODULE-CORRECTION-20261031.md` §7. Original (incorrect) text: "On a six-slot
   softmax that bounds the best achievable probability at `e²/(e²+5) ≈ 0.596` — **no single memory can drive the
   target decision to certainty.** The realised maxima are reported; if any row exceeds the bound the run is void.
2. **Aggregated, bounded per memory.** `w_{m,i} ≤ 1/(1+Σ)` so adding memories cannot increase total influence
   without bound; the sum shrinks as more memories compete for the same appearance.
3. **Conflicting evidence handled explicitly, not averaged away.** A slot whose appearance carries both a
   success and a rejection memory gets opposing signed terms. The protocol declares an **abstention rule**: when
   `|binding_i| < 0.25` on a slot that has ≥ 2 cue-matching memories of opposite sign, the module is treated as
   abstaining rather than guessing, and conflict rows are **reported as their own population** (not pooled with
   unambiguous rows). Whether abstention actually happens is measured; if the module instead commits to one side,
   that is reported as a failure of the conflict requirement.
4. **Disabled means identical.** With the module disabled, `final_i = base_i` bit-for-bit, verified by test.

## 3. Data, measured before writing this protocol

From the same 1,399 captured rows (default gameplay, seeds 161–168, arm A of the negative-outcome study):

| fact | value |
| --- | --- |
| rows with at least one **cue-matching** retrieved memory | **1,399 / 1,399** (mean 3.52 relevant memories per row) |
| success memories whose remembered cue is present | **680 / 821 (83 %)** |
| …of those, present on a **different** entity id (the consumed berry's appearance recurring) | **680 / 680** |
| rows with a cue-matched **success** memory | **505** (train 321, val 27, test 157) |
| the entity that cue-matches a success memory is **food** | **471 / 505 (93 %)**; 34 are other classes (appearance collisions, reported separately) |
| …its distance rank | median **3**, nearest only **9.5 %** |
| rows where one appearance carries **both** a success and a rejection memory | **142** (test 43) |
| rows with a cue-matched rejection memory | 1,399 (mean 3.5 relevant, so most rows contain both signs on different appearances) |

**This is the key difference from the previous study.** There the matched memory was preselected by id and was
the nearest entity 87 % of the time; here the positive rows are appearance-matched entities that are usually the
**third** nearest. A proximity prior cannot solve this task — which is exactly the point.

## 4. Splits and budget

| item | value |
| --- | --- |
| train / val / test | seeds 161–165 / 166 / 167–168, split by whole world |
| budget | 1,200 steps, Adam 3e-3, batch 64, margin 0.5 — same as the previous study, so comparisons are like-for-like |
| initialisation seeds | 0, 1, 2 |
| no search | no hyperparameter sweep, no early stopping, no seed replacement |
| compute | cached frozen activations; no backbone forward pass during training |

## 5. Labels and loss

Per slot, derived **only** from recorded outcomes and observable cue matches:

- `+1` — appearance matches a memory whose recorded reward is > 0;
- `−1` — appearance matches a memory whose recorded `status` is a rejection (in the primary module: reward ≤ 0
  and the verb is present in the memory vector; the status string is used for **labelling in the dataset**, which
  is legitimate because the label is not an input);
- `0` — appearance matches only neutral memories, or no memory;
- **excluded** — an appearance carrying both signs (conflict; abstention population).

Loss: pairwise margin ranking between slots of different label, `softplus(0.5 − (s_hi − s_lo))`, over all such
pairs in a row; conflict appearances contribute no gradient. The label comes from what the creature recorded; no
simulator truth and no future outcome is used.

## 6. Evaluation cases (held-out seeds 167–168)

| id | case | what is measured |
| --- | --- | --- |
| **E1a** | same-appearance transfer, **different id** (genuine positive) | Δ of the appearance-matched slot vs other slots; is it raised? This is the question the previous study could not ask. |
| **E1b** | same-appearance, **same id** (rejection) | Δ of the rejected appearance's entity; suppression |
| **E2** | action conditioning | Δ under the remembered verb vs a mismatched verb; per-verb split; is the mismatch smaller? |
| **E3** | conflicting memories | share of conflict rows where the module abstains (`|binding| < 0.25`); never pooled with E1 |
| **E4** | boundedness | max `|binding|`, max achieved target probability, largest single-memory share of total `|binding|` |
| **E5** | memory-selection leakage | id-shuffle must be bit-identical; see §7 |
| **E6** | no relevant memory | all memories removed → `|Δ| = 0` exactly |
| **E7** | controlled geometry | permute slot order and distance ranks; effect must follow appearance, not index or rank |
| **E8** | appearance collisions | the 34 rows where the cue matched a non-food entity: does the module bind to the wrong class? |
| **E9** | baselines | A (rank-8 query update) and C (memory-blind) trained on the **same** rows and budget, for like-for-like comparison |
| **E10** | unseen worlds | seed 168 as well as 167; per-seed reporting, no pooling that hides a world |

## 7. How memory-selection leakage will be detected

The previous experiment's oracle selection is the failure mode this protocol exists to avoid. Four independent
checks, all declared now:

1. **Static audit.** `grep` the module's forward path for `target_id`, `slot_to_entity_id`, `entity_type`,
   `is_edible`, `nutrition`. Any occurrence is a failure. The module receives only the memory's 24-dim vector, its
   verb, its reward, and per-slot observable features.
2. **Id-shuffle counterfactual.** Replace every entity id in the row with a random id (and shuffle which id sits
   where), leaving tensors untouched. The module's output must be **bit-identical** (`torch.equal`). A difference
   means some id-dependent path exists.
3. **Same-cue, different-entity test.** Place the appearance-matched entity at a different slot and distance rank:
   the effect must follow the appearance. Conversely, place a *different* appearance at the previously matched
   slot: the effect must not follow the slot.
4. **Shuffled-cue control.** Randomise which memory is paired with which retrieved slot while keeping the multiset
   of memories and of appearances: a module that reads the appearance must change its output; a module that reads
   retrieval order only will not.

## 8. Success criteria — fixed now

The module **passes** only if:

1. **Genuine positive transfer exists**: on test rows with a cue-matched success memory, the appearance-matched
   slot (different id) is raised, with median `Δ` at least 2× the median `Δ` of same-class competitors, in **both**
   test seeds;
2. **boundedness holds**: `max |binding| ≤ 2.0` and `max target probability ≤ 0.60` across all rows, with no
   single memory contributing more than 60 % of a slot's total `|binding|`;
   **ANNOTATION (2026-10-31, correction C2):** the probability half of this criterion is unreachable by
   construction when the base logits are non-uniform (§7 item 1 of the correction record), and the 60 %
   concentration half is **infeasible** for any slot with exactly one matching valid memory, where that memory
   is necessarily 100 %. Frequency measured: of 1,829 live slots with ≥ 1 matching memory, **705 (38.5 %) have
   exactly one**. The criterion is therefore scored as written (and failed) *and* reported separately on the
   1,124 slots with ≥ 2 matching memories. It is not relaxed or rewritten; see
   `docs/BINDING-MODULE-CORRECTION-20261031.md` §7 item 2.
3. **conflict abstention**: in at least half of the 43 test conflict rows the module abstains rather than
   committing to one side;
4. **memory is necessary**: removing all memories returns exactly zero contribution (bit-identical to the frozen
   baseline);
5. **no selection leakage**: id-shuffle bit-identical, and the effect follows appearance under E7;
6. **control C does not pass** criteria 1–3 (otherwise what is measured is a visual prior).

Failing any of these is reported with the measured values. **No criterion may be relaxed after seeing results;
any change requires a dated amendment written before the affected run.**

## 9. What this pass does not do

No gameplay integration, no flag in the shipped profile, no change to `cozy-v2` or the frozen `cozy-v3` research
profile, no change to the backbone, checkpoint, masks, world, physiology or language. No creature retraining. No
external upload. No claim of understanding, memory use in the wild, or consciousness.

## 10. Amendments

*(appended below, dated, before any affected run)*

### A1 — decision-level metrics, and why the sign of Δ was the wrong primary statistic (written 2026-10-30, before the amended evaluation)

**What was seen.** The first evaluation pass reported, for architecture A, a *negative* median binding at
positive-appearance slots (−36 … −51) together with a near-zero validation loss (0.0002). Those two cannot both
describe the same decision. The reason is a metric error on my side: E1a as written measured the **sign of the
score delta**, and delta is not the decision. The frozen pointer is large in magnitude and already ranks the
appearance-matched positive slot **top-1 in 55 %** of test cases (median base probability 0.486), so a head that
adds a −50 offset to a slot the base already ranks +200 leaves the *ordering* intact; a head that adds a large
uniform shift moves every slot and can preserve or break order without its own sign meaning anything.

**Metric addition, fixed before recomputation.** E1a and E1b are now scored at the **decision level**, alongside
the original delta statistic (which is kept and still reported):

```
base_top1_share    fraction of rows where the frozen argmax is the labelled slot
total_top1_share   fraction of rows where the architecture's argmax is the labelled slot
top1_gain          total_top1_share − base_top1_share
relative_delta     median( Δlabelled − median Δcompetitors )     sign tells the truth about selectivity
prob_change        median( p_total(labelled) − p_base(labelled) )
```

`relative_delta` replaces the mis-specified signed delta as the primary selectivity statistic. The original
statistic remains in the artefacts. No criterion below is relaxed; §8's ratio criterion is now evaluated on
`relative_delta`, which is the same quantity in the same units that the criterion intended.

### A2 — magnitude penalty inside the cap (written 2026-10-30, before the run that uses it)

**What was seen.** The unregularised module drove **every** slot's binding to the cap (±2.000 logits): median at
positive slots +2.000, at rejections −2.000, at competitors 2.000 as well. The margin loss is satisfied long
before saturation and does not object to extra magnitude, so "bounded" was satisfied in the letter (nothing
exceeded the cap) while the intent — a contribution *proportional* to the evidence — was not. A saturated module
also cannot abstain on conflicts, because cancelling terms are each already at the rail.

**Change.** The training loss gains a fixed magnitude penalty, declared now and never tuned:

```
L = pairwise_margin(...) + λ · mean(binding²)        λ = 0.05
```

Both runs are reported: `unregularised` (λ = 0) and `regularised` (λ = 0.05), same data, same budget, same seeds,
so the effect of the penalty itself is visible rather than asserted. §8 criteria are scored on the regularised run
as the module of record; the unregularised run is kept as the comparison that shows why the penalty exists.

**Third fix, a bug not a metric.** Control C was dead in the first run: `h_m_const` was zero-initialised *as well
as* `W_out`, so the interaction term was zero, its gradient was zero, and C could not learn (validation loss
identical across all three seeds at 0.75699). This is the same double-zero error the previous study's protocol
warned about, made again in a new place. `h_m_const` is now initialised to ones with `W_out` still zero, so C has
a live gradient at step 0 while still reproducing a zero contribution at step 0. C is retrained and re-measured;
its first-run numbers are discarded.

### A3 — cue transplant and memory-order invariance, the decisive memory-dependence tests (written 2026-10-30, before the run that measures them)

**Why they are needed.** After the A1/A2 correction, control C — which has **no episodic input at all** — improved
its target decision almost as much as the module: top-1 share rose from 0.24 to 0.72 (seed 167) and 0.11 to 0.85
(seed 168), with a relative delta (3.45, 3.57) *larger* than the module's (2.00, 2.00). The reason is a property of
the dataset, not of the module: positives match a **food** entity 93 % of the time and sit at distance rank 3,
while rejections sit at the nearest slot. A memory-blind head can therefore reach most of the label ordering from
"is this food" and "where is it in the distance ranking". Criterion 6 of §8 therefore **fails as written**, and a
passing decision metric cannot by itself distinguish binding from a visual/geometry prior.

**Two tests, declared before measuring them.**

**E11 — cue transplant.** For a row whose positive memory matches slot `s`, take a second live slot `t` whose
appearance carries no positive memory, and replace the matching memory's remembered cue with `t`'s appearance
(only the cue dimensions of the 24-dim vector change; the reward, verb and body dims stay). Then:

- the module's binding at `t` must *become* the binding that `s` had (±50 %), and its binding at `s` must fall to
  near zero: the effect must follow the remembered appearance, not the entity identity or the distance rank;
- control C must be **bit-identical** before and after the transplant, because C cannot read a memory. Any change
  in C means the test itself is broken.

**E12 — retrieval-order invariance.** Permute the order of the retrieved memories (same multiset) and verify the
module's binding is bit-identical. Order sensitivity would mean the module reads retrieval rank rather than
content.

**How these change §8.** Criteria 1, 2 and 3 are still evaluated on the regularised run and their failures stand as
failures. **Criterion 6 is now scored on E11 as well as on C's decision metrics**, and the module can only be
called memory-dependent if the effect follows the transplanted appearance in the majority of rows *and* C is
bit-identical. If E11 fails, the correct verdict is that this dataset cannot separate binding from a prior, and
that is what will be reported.

---

## Amendment A4 (2026-10-31) — correction notice, appended after the original run

The second review on PR #37 found two experiment-validity defects, both confirmed by direct measurement:

1. **Control C was not memory-blind.** `h_act` was computed from remembered verbs, rewards and status before the
   `use_memory` branch, and C's weight was `1/n_mem` without applying `mem_valid`. C therefore read episodic
   metadata and depended on the retrieval count. Corrected: C now reads only the current entity appearance and
   the current candidate action, in one unconditional slot, and does not construct `W_m`/`W_ra`/`w_R`/`w_S` at
   all. C was retrained on the preregistered budget; B and A were reused byte-for-byte.
2. **E11 was confounded** by `targets[0]` selection, multiple supporting memories, partial 0.5 matches, and
   measurement of aggregate rather than marginal binding. Corrected in `harness/e11_transplant.py` with a
   declared strict tier (which admitted **zero** rows), a declared relaxed tier, a per-memory pre-aggregation
   measurement and a four-condition ablation.

The original artefacts are preserved unchanged under their original names; corrected artefacts carry `v2`
names. Full record: `docs/BINDING-MODULE-CORRECTION-20261031.md`. Two further amendments were declared before
their outcomes were read: **E1** (saturation moved from eligibility to a reported flag, because the aggregate
is at the cap in essentially every labelled row) and **E2** (relaxed tier admitted because the strict tier
admitted no rows). Both are recorded in the correction document and in the harness headers.

Nothing about the preregistered thresholds was changed. Two of them are now annotated as unreachable or
infeasible, and both remain scored as failures.
