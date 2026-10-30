# Preregistered training protocol — action–target–outcome binding (2026-10-30)

**Written before any weight was fitted.** Base commit `591297a`. Frozen checkpoint `mvp-0.11`
(`03b754aa…`). Data audit and its limitations: `docs/BINDING-TRAINING-DATA-AUDIT-20261030.md` (read that
first: genuine positive examples do not exist in the available records, and the genuine experiment is
negative-class only).

**The question.** Can a Mochling learn that action *A* on object *X* produced outcome *R*, and use that to make a
better decision when meeting *X* or something similar again? Distinguish:

- **Architecture A** — train only the existing query-key machinery (low-rank update to `target_query_proj`);
- **Architecture B** — add an explicit action–target–outcome binding adapter;
- **Architecture C** — memory-blind control, to establish what is learnable *without* episodic memory.

---

## 1. What is frozen and what is trained

| component | state |
| --- | --- |
| GPT-2 backbone (6 layers, d=512, 28.4 M params) | **frozen**, never updated |
| memory projector (`24 → 512`) | **frozen** |
| entity projector and entity states | **frozen** (and memory-independent — verified in the binding study) |
| verb head | **frozen** for A and B alike; used for the joint evaluation only |
| masks, thresholds, world, physiology | **untouched** |
| trainable | only the modules below |

No backbone forward pass occurs during training: query states and entity states are cached once
(`harness/build_cache.py`).

## 2. Architectures

### A — low-rank update to the existing pointer query

```
q' = (W + U Vᵀ) x + b        U, V ∈ R^(512×r),  r = 8   → 8,192 trainable params
score_i = q' · k_i / sqrt(512)
```

`W`, `b` and `k_i` stay frozen. Init: `U` small random (`×0.01`), `V = 0`, so `ΔW = U Vᵀ = 0` exactly at step 0
and the frozen baseline is reproduced. Gradients: `∂L/∂V ∝ Uᵀ` (non-zero at step 0), `∂L/∂U ∝ V = 0` at step 0
and non-zero from step 1. This is the declared "zero-output with live gradient" construction; the alternative
(both factors zero) would stall.

### B — explicit binding adapter (additive on the target head)

```
base_i  = q · k_i / sqrt(d)                                    (frozen pointer, unchanged)
m       = memory content vector (24)      [remembered cue, verb one-hot, outcome]
e_i     = entity observable features (11) [shape one-hot, colour one-hot, rel_x, rel_y, dist]
a       = candidate action one-hot (6)
ra      = remembered action one-hot (6)
R       = remembered reward (scalar), S = remembered status flag (rejected / success / neutral)

h_m = tanh(W_m m)        h_e = tanh(W_e e_i)
h_act = W_a a + W_ra ra + w_R·R + w_S·S
binding_i = W_out · ( h_m ⊙ h_e ⊙ (1 + h_act) )
final_i = base_i + binding_i
```

`r = 64`: 24·64+64 (W_m) + 11·64+64 (W_e) + 6·64 (W_a) + 6·64 (W_ra) + 2 (w_R, w_S) + 64+1 (W_out)
= **3,203 trainable params** (the first draft estimated 3,073 by hand and omitted the two linear biases;
the counted value in `train-log-*.json` is authoritative — see amendment A7). `W_out` is **zero-initialised**
(zero-output projection): baseline exactly reproduced at step 0, `∂L/∂W_out ∝ h_m⊙h_e⊙(1+h_act)` non-zero at
step 0, and the upstream factors receive non-zero gradients from step 1 onward. A disable flag must restore the
baseline exactly.

The adapter is genuinely conditional on the remembered cue, the candidate object's observable features, the
remembered action, the remembered outcome, and the candidate action. **No `is_edible`, no entity type, no
validator truth, no target id, no hardcoded shape/colour → food table.**

### C — memory-blind control

Identical to B, but the memory vector, remembered action, reward and status are all zeroed. It can still use the
candidate's features and the candidate action. Any score it achieves is a **visual/positional prior**, not
episodic learning. It is the reference that decides whether B's success is about memory at all.

## 3. Task and loss

**Target conditioning (primary question), fixed candidate action.** For each example the candidate action is the
remembered action, and the target is the slot holding the entity whose *observable cue* equals the memory's cue.
Label from what the creature recorded:

- `negative` (rejection) → the matched slot should be **suppressed** relative to the competing slots;
- `positive` (success, synthetic `flip` variant only) → the matched slot should be **preferred**;
- `absent` (`drop` variant, cue not present) → **no slot should move** (E8).

Loss per example, over all competing live slots *j ≠ matched*:

```
margin = 0.5, sign = +1 for positive, −1 for negative
L = mean_j  softplus( margin − sign · (s_matched − s_j) )
```

Examples per row: `own`, `cue_swap` and `flip` (three rows → three examples), `drop` used for the E8/E9 checks.
Genuine training uses `own` and `cue_swap` only (both negative); `flip` is the synthetic positive class and is
trained in a separate declared run.

## 4. Split, budget, schedule (fixed, no search)

| item | value |
| --- | --- |
| train / val / test | seeds 161–165 (871 rows) / 166 (166) / 167–168 (362) |
| optimiser | Adam, lr 3e-3, weight decay 0, no schedule |
| batch | 64 examples |
| steps | **1,200** (every architecture, identical) |
| initialisation seeds | 0, 1, 2 (three runs each, reported as a spread) |
| gradient clip | 1.0 |
| selection | validation loss only, at the fixed step count; **no** early stopping, **no** hyperparameter search |
| reporting | test evaluated once, after selection; per-seed and per-actor tables |

Parameter counts are reported for each architecture. B is smaller than A (3,203 vs 8,192, both counted by `train_binding.py`), so a B win is not a
capacity win; the limitation is stated rather than matched away with a larger B.

## 5. Evaluation cases (E1–E10), all on the held-out test seeds

| id | case | metric |
| --- | --- | --- |
| E1 | correct target | Δ score of the matched slot versus mean Δ of same-class competing slots |
| E2 | wrong target | Δ score of a *different* entity's slot under the same memory (must be ~0) |
| E3 | wrong action | a memory about `eat` evaluated with candidate action `push` (and vice versa) must not suppress the other action's pair |
| E4 | positive outcome | synthetic `flip` only — declared |
| E5 | negative outcome | genuine: suppression of the rejection pair without suppressing other slots or other actions |
| E6 | slot permutation | permute entity states across slots (and the slot map with them); the effect must follow the entity, not the index |
| E7 | similar objects | duplicate the matched cue on a second entity; the effect must split, not concentrate on one |
| E8 | no relevant memory | `drop` variant: no slot should move beyond noise |
| E9 | memory ablation | remove the relevant memory; the effect must disappear or shrink substantially |
| E10 | unseen situations | held-out seeds, held-out cue combinations, held-out distance band |

## 6. Success criteria (fixed now)

Architecture X **passes** only if all of the following hold on the test seeds:

1. **matched suppression/preference is selective**: median `|Δ matched|` exceeds the median `|Δ|` of same-class
   competing slots by a factor ≥ 2, with the sign in the labelled direction, in **both** test seeds;
2. **the memory is necessary**: with the matched memory removed (`drop`), the effect falls below 25 % of its
   full-memory size (E9);
3. **it follows the object, not the slot**: under permutation E6, the effect still attaches to the same entity
   in at least 70 % of rows;
4. **it does not act on unrelated targets**: `|Δ other|` stays below half of `|Δ matched|` (E2);
5. **control C shows no such effect** (otherwise the effect is a visual prior).

Anything less is reported as a failure with its measured values. No partial credit is given for "some rows".

## 7. Failure modes that must be reported explicitly

global suppression (all verbs/all slots reduced), increased food preference independent of memory, appearance
memorisation, absolute-slot memorisation, unjustified confidence between indistinguishable objects, success only
on synthetic examples, improvement that survives memory removal, and apparent gains caused by mask changes rather
than neural scores. Each is computed and printed, not merely discussed.

## 8. Mechanism inspection (Phase 7), after evaluation

For each architecture that shows any effect: flip the remembered outcome (reward sign), swap the remembered
action, replace the memory cue, move the candidate to another slot, duplicate the cue, remove the memory. For A,
report how the trained query moves and its alignment with candidate keys. For B, report the learned binding term
separately from the frozen base score.

## 9. What is not done

No full-backbone training, no change to `mvp-0.11`, no change to gameplay, masks or world, no new vocabulary, no
scripted behaviour, no live-world run in this mission (a live evaluation is *proposed* only if the offline tests
pass), no external upload, no checkpoint overwrite.

## 10. Amendments

*(appended below, dated, before any affected run)*

### A5 — metric correction: score deltas are measured after centering (written 2026-10-30, before recomputation)

**What was seen.** The first evaluation pass reported median |Δ| of **128** for architecture A on a six-slot
softmax, with a mean delta over all live slots of **−119**. A pointer score of that size is not what the frozen
model produces, and a six-slot softmax cannot be moved by 128 per slot in any meaningful way. The number was an
artifact of the metric, not a behaviour: architecture A's low-rank update produces a large **component that is
nearly constant across slots**, and the margin-ranking loss is invariant to any constant added to all slots, so
nothing in training suppresses it. Reporting |Δ| including that offset measures the offset, not the binding.

**Correction, fixed before any result was interpreted.** All Δ statistics are now computed on the **centered**
score vector:

```
Δ_i = (s_i - mean_{live} s) - (base_i - mean_{live} base)
```

which is exactly the quantity the softmax sees. The raw uniform shift is still reported separately
(`mean_delta_all_live`) because for A it is informative about what the low-rank update actually did. Both the raw
and the centered numbers are kept in `evaluation-*.json`, so the earlier pass remains traceable. No model was
retrained and no case was added or removed because of this amendment.

**Also fixed in the same amendment.** E6 as originally written ("reverse the slots; does the effect follow the
entity?") is a **tautology** for any content-addressable head: the score is a function of the entity's content
vector, so moving the vector moves the effect with it. E6 is therefore reported as (a) a sanity check that must
hold, plus (b) the informative statistic — the share of rows where |Δ at the entity's new slot| exceeds |Δ at the
entity's old index|, and the distribution of |Δ| by slot index, which is what would reveal absolute-slot
memorisation.

### A6 — data-construction bug found and fixed before interpreting the synthetic results (written 2026-10-30)

**What was seen.** The first synthetic (`flip`) evaluation reported an E4 sign-flip contrast of **exactly
0.00e+00** in all three architectures, and the flip-case delta was identical to the own-case delta to every
printed digit. An exact zero across 362 independent rows is a harness fault, not a result.

**Cause.** `build_cache.py` built the adapter's 24-dim memory vector for the `flip` variant from the *base*
entry with the base reward and status (`mem_vector(entry, reward_of(entry), status_of(entry))`) instead of the
flipped one (`reward = 1.75`, `status = "success"`). The frozen *query* for the flip variant was recomputed
correctly with the flipped reward -- so the backbone's view was right, and the defect was confined to the
memory vector handed to architectures B and C, which made their binding term literally identical between the
own and flip cases. Measured after the fix: max |query_flip − query_own| = 5.275 (unchanged), memory-vector
difference 1.75 (was 0.0).

**Fix and consequences.** One line changed in `build_cache.py`; the cache was rebuilt (new
`cache_sha256_records` = `b492caf3395395167e986140ad078d63b8592e4c591c2ba54c4614650931a452`), both training
runs were retrained and both evaluations re-run. **All results reported from the earlier (buggy) flip run are
discarded**, not merged with the new ones. Numbers that did not depend on the memory vector (architecture A's
own-case results, and every genuine-run number except B's flip-case contrast) were unchanged and kept.

**What this changed about the finding.** B's synthetic sign-flip contrast went from a meaningless 0.00 to
+53.3…+58.4 with 100 % of rows positive, and B's flip-case delta went from −13.8 (i.e. it suppressed a
*succeeded* memory) to +38…+46 (it prefers it). The corrected run is what supports "B is sign-conditional";
the earlier one would have wrongly supported "no architecture learns the sign".

### A7 — documentation and reproducibility pass before merge (written 2026-10-30, after review)

No measurement changed in this amendment; every number in the results document and in the artefacts is the same
one that produced them. Four documentation defects were found in review and are corrected here and in the
results/data-audit documents:

1. **The architectural claim was stated too strongly.** "The existing pointer cannot be taught target-specific
   memory-conditioned selection" is a statement about **the tested rank-8 query update under this training
   regime** (1,200 steps, 871 genuine rows, one margin-ranking loss), not a proof about the pointer architecture
   as such. The query pathway is open and content-addressable; a full-rank update, a different loss, longer
   training or a different parameterisation of the query were **not tested** and are not excluded. The measured
   mechanism (a 90 % row-invariant, 99 % memory-invariant query delta) is the finding; the impossibility claim is
   withdrawn.
2. **The offline experiment preselects the relevant memory by exact `target_id`.** The dataset construction picks
   the nearest retrieved engram whose remembered `target_id` is present in the scene, and only that memory is
   scored. That is an **oracle selection the organism cannot perform** (ids are per-bank and unobservable), so
   neither A nor B learned *which* memory matters — they were handed the right one. Everything measured here is
   conditioned on a correct memory selection upstream; the selection step is untested.
3. **Architecture B receives an explicit status flag beyond the 24-dim memory vector.** `EngramContent.to_vector()`
   carries eleven perceptual dims, four body dims, a six-dim verb one-hot and three outcome dims
   (`delta_energy`, `delta_hunger`, `reward`) — the recorded `status` string is **not** in it (established in
   `docs/FAILED-ACTION-MEMORY-20261029.md`). B was additionally given `status_flag` (−1 rejected / +1 success /
   0 neutral). So B reads an outcome signal the frozen memory path does not project, and the comparison with A is
   not input-identical on that one bit. This is documented in the results document §1 and §6; it is a real
   advantage and must be carried into any follow-up module, either by using `reward`'s sign instead or by stating
   that the module needs the status field plumbed through the projector.
4. **Cache hash reconciliation.** Two cache hashes appear in the artefacts: `18c0501cd7a7…` (the cache as first
   built, used for the first, discarded synthetic run) and `b492caf33953…` (rebuilt after amendment A6 fixed the
   `flip` memory vector). `cache-manifest.json` and every committed result refer to **`b492caf33953…`**; the
   earlier hash is kept only for traceability in the data-audit document. The parameter count is reconciled above
   (3,073 hand estimate → **3,203 counted**).
5. **Harness paths.** `build_cache.py`, `train_binding.py`, `evaluate_binding.py` and `mechanism_query.py` no
   longer hardcode `/tmp/wt-main`; each locates the repository root by walking up to the nearest directory that
   contains the `mochi` package, so the artefacts reproduce from any checkout or worktree.
