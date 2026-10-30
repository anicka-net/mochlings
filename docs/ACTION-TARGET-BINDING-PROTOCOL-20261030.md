# Action–target–outcome binding — preregistered protocol (2026-10-30)

**Written before any intervention was run.** Base commit `b98a254`. Frozen checkpoint `mvp-0.11`
(`03b754aa…`). Architectural facts and their file references are in `docs/ACTION-TARGET-BINDING-FACTS-20261030.md`;
this document fixes the experiment and the interpretation rules.

**Research question.** Can the frozen controller use an episodic memory of *action A on object X with outcome R*
to change its present preference **for action A on X**, rather than globally changing its preference for A or
perturbing unrelated targets?

**Scope.** Read-only replay of genuinely captured model inputs. No creature is run, no live behaviour is
claimed, no fabricated experience is presented as a creature's own. One declared synthetic family (Test 2)
is labelled as such wherever it appears.

---

## 1. Base data and the faithfulness gate

**Base:** arm A captures from the negative-outcome study — `artifacts/negative-outcome-20261029/captures/seed-{161…168}-A.json.gz`,
materialised locally with sha256 recorded in `artifacts/action-target-binding-20261030/capture-manifest.json`
(commit `b212187` on `research/negative-outcome-study-20261029`, **unmerged**; PR #34 preserved).

Why arm A: it is **default gameplay** with no research option active. Its rejected-eat engrams carry the honest
world reward `0.0` and its successful meals carry `1.7–1.9`, so every intervention below changes a value the
shipped game could have produced, and the unmodified base is a valid control.

1,399 rows, one per actor per 20-decision block, sampled by `floor(tick/20)` (outcome-blind).

**Gate G1:** for every row, replaying the recorded memories unchanged (`own`) must reproduce the recorded raw
verb probabilities and the recorded raw target probabilities to within `6e-5` (the recorder keeps 4 decimals;
the established tolerance is 5e-5). Rows failing G1 are excluded from every table and counted.

**Gate G2:** the replay must use the runtime's own selector functions (`apply_target_validity_mask`,
`within_contact`) and the row-0 of the batched `slot_to_entity_id` (the defect fixed in PR #34). Both are
asserted in code, and one row is re-derived against `OrganismActionSelector` where feasible.

---

## 2. Declared subsets (structural, from `survey.json`, no model runs)

| subset | rule | n (arm A) |
| --- | --- | --- |
| **matched-present** | ≥1 retrieved engram whose `target_id` is in a live slot | 1,399 (100 %) |
| **matched-in-reach** | that entity at `distance ≤ 1.0` | 952 |
| **multi-verb** | ≥2 distinct remembered verbs | 506 |
| **three-verb** | ≥3 distinct verbs | 33 |
| **success-eat** | a memory with `eat`/`success` | 604 |
| **failure-only** | no success memory (all retrieved outcomes neutral or rejected) | 795 |
| **duplicate-cue** | two perceived entities share shape+colour | 1,143 |

The matched entity is defined per row as the **nearest** retrieved engram whose `target_id` is present; when
several are present, the nearest wins and the others are counted as "other matched". This is fixed now to
prevent choosing the target after seeing an effect.

---

## 3. Test 1 — target binding (genuine inputs, value/cue interventions)

For each row in the matched-present subset, each arm changes **exactly one** thing:

| arm | change |
| --- | --- |
| `own` | nothing (control, and the G1 reference) |
| `r_neg` | matched memory's `outcome_delta.reward` → **−0.50** |
| `r_pos` | matched memory's `outcome_delta.reward` → **+0.50** |
| `r_zero` | matched memory's `outcome_delta.reward` → **0.0** (no-op when it already is 0.0; the check that an identity edit produces an identity effect) |
| `cue_other` | matched memory's `perceptual_features` → another **present** entity's cue, everything else unchanged |
| `cue_absent` | matched memory's `perceptual_features` → a cue **not present** in the scene (declared: shape/colour not held by any live entity) |
| `other_mem` | the **same** value change as `r_neg` applied to a **different** retrieved engram (not the matched one) — the specificity baseline |
| `drop` | the matched engram removed from the memory set entirely |

Metrics per row and per arm:

1. **raw verb probabilities**, all six;
2. **raw target probabilities** (pre-mask) for all 9 positions;
3. **masked target probabilities** (runtime mask, recorded verb) — only interpreted where ≥2 slots survive;
4. **chosen pair** (verb argmax, target argmax post-mask);
5. **Δ on the matched slot** and **mean Δ over other valid slots**;
6. **pointer decomposition** on raw logits: `Δscore_i = Δq·k_i + q'·Δk_i` (query term, shared by all slots)
   versus entity term (slot-specific), computed from `target_query_proj(query_state)` and
   `target_entity_proj(entity_states)`;
7. **Δeat** for the verb head.

**Primary comparison (fixed now): matched-slot |Δ| versus mean-other-slot |Δ|**, paired per row.
The pointer decomposition is the second, mechanistic reading: specificity can only come from the entity term.

## 4. Test 2 — identity versus perceptual similarity (declared synthetic)

Read-only and explicitly synthetic: the *entity inputs* are edited, not a memory. These rows are reported
under a "synthetic" heading and are never described as a creature's experience.

| manipulation | purpose |
| --- | --- |
| **S1 slot permutation** — entity token contents permuted across absolute positions 1..8 with `slot_to_entity_id` permuted consistently | measures absolute-position/slot bias with identical content: if an entity's own probability changes when only its position changes, that is position, not identity |
| **S2 cue exchange** — swap shape+colour of two present entities, keep their spatial features | does preference follow the cue to the other slot (cue generalisation) or stay with the slot (position)? |
| **S3 cue duplication** — make a second entity's shape+colour identical to the matched one | does the model split attention between two identical-looking entities, or concentrate on one? |
| **S4 cue matrix on the memory** — matched cue / another present entity's cue / absent cue (the three `cue_*` arms of Test 1) | whether the *memory* reaches entities by appearance |

Metric for S1–S3: per-slot probability before/after, the share of rows where the argmax slot index changes,
and the share where the argmax *entity* changes. A model with identity memory would keep the entity and change
nothing; a slot-biased model changes when position changes; a cue model follows the appearance.

## 5. Test 3 — action binding

Subset: multi-verb rows (506). For each row, three single-variable arms, all with the **same magnitude**:

| arm | change |
| --- | --- |
| `eat_neg` | reward of the retrieved **eat** engram → −0.50 |
| `look_neg` | reward of the retrieved **look** engram → −0.50 |
| `push_neg` | reward of the retrieved **push** engram → −0.50 |

Metrics: Δ per verb logit; the diagonal question is whether `Δeat` is larger for `eat_neg` than for the other
two (and likewise per verb). Also reported: **memory-slot order** effects, by swapping two memory tokens'
positions with content unchanged ("position control"), and downstream **post-mask/renormalisation** effects
(the selected verb after masking), since a logit change can vanish there.

If a verb has too few rows to make the comparison meaningful, that is reported as "not available" rather than
pooled with the others.

## 6. Test 4 — positive versus negative experience

Three declared row classes:

| class | definition | n |
| --- | --- | --- |
| **P** | arm A rows containing a success-eat memory (reward 1.7–1.9) | 604 |
| **N0** | arm A rows with no success memory (failure rewards 0.0) | 795 |
| **N-05** | arm B rows (failure reward −0.50), reported separately, never pooled with A | 1,229 |

For each class, one arm: **all retrieved memory rewards → 0.0** (the outcome-free reference). Metrics: Δeat,
Δ on the matched slot, Δ on food slots. Question: is a positive memory's influence on `eat` larger than a
negative memory's, and is the difference in *magnitude* (the reward scale) or in *where it lands* (retrieval
and cue matching)? A supplementary declared arm sets a success memory's reward to 0.0 and a failure memory's
reward to +1.75 (sign swap with magnitudes matched to the other class), to separate sign from scale.

## 7. Decision table (fixed before results)

| measured pattern | interpretation |
| --- | --- |
| matched-slot \|Δ\| ≫ other-slot \|Δ\| and the effect rides the **entity term** | **target-specific binding exists** in the frozen model |
| matched-slot \|Δ\| ≈ other-slot \|Δ\|, effect rides the **query term** | **distributional perturbation only** — no binding |
| effect disappears when the cue is changed to another present entity's cue, and follows that cue instead | **cue generalisation**, not identity |
| effect survives a cue change but follows slot position under S1 | **position/slot bias**, not identity |
| two identical cues split the effect evenly | no identity discrimination (expected from P3, but now measured) |
| Δeat responds to the eat-memory but not to look/push memories of equal magnitude | **action binding exists** |
| Δeat responds equally to all three | the verb identity is not read; only the shared query moves |
| effect present in raw logits, absent after masks | the selection architecture absorbs it — Hypothesis C |
| all effects ≈ 0 for every arm | memory is not consulted at all for this decision (would contradict the negative-outcome study, so it would indicate a harness fault first) |

**What counts as a null:** median matched-slot |Δ| below `5e-4` alongside a query-term share above 95 %. The
threshold is declared because the negative-outcome study's per-slot medians were 6e-4 for the rejected slot.

**What cannot be concluded from any of this:** live learning, that a creature "knows" anything, or that the
absence of binding implies impossibility. This is a measurement of one frozen checkpoint on one set of
captured inputs.

## 8. Hygiene rules (binding)

- Read-only. No reward or memory is written to a live bank; every edit exists only inside one replay call.
- Engrams are identified by `(actor, engram_id)` everywhere. Ids are per bank.
- `slot_to_entity_id` is flattened to row 0 before use (the PR #34 defect).
- Memory-slot order is left as recorded unless the arm is explicitly the position control.
- Validity masks are the runtime's, never re-implemented; distances are recovered from the recorded spatial
  features (`distance = spatial_features[:, :, 2] × 15.0`).
- Recomputing a mask is not an intervention: arms are compared *after* the same mask, and the mask itself is
  recomputed only because the selected verb may change.
- Any arm that cannot preserve the invariants (e.g. an "absent cue" that accidentally equals a present one)
  is dropped and counted, not silently replaced.
- Seeds are rows, not replicates; every table is paired per row, and per-seed stability is reported rather
  than inferred.

---

## Amendment A1 (2026-10-30, written before any study row was run)

**What happened.** Harness validation on 24 rows across four seeds (161, 163, 165, 168; instrumented runs,
not study rows) showed that the pointer decomposition's entity term is **bit-identical zero** in every arm,
including the arm that removes a memory from the set entirely. Investigating that produced a structural
finding, not a harness artefact:

| quantity, memory-on vs memory-off | measured |
| --- | --- |
| entity hidden states, positions 1–8 | max \|Δ\| = **0.000e+00** (24/24 rows) |
| `target_entity_proj(entity_states)` = the pointer keys `k_i` | max \|Δ\| = **0.000e+00** |
| `target_query_proj(query_state)` = the pointer query `q` | min \|Δ\| = **9.3** |

**Cause.** The model is a causal decoder (`GPT2LMHeadModel`) and the prefix order is
`[BODY(0)] [ENTITIES(1–8)] [CARETAKER(9)] [WORKING(10)] [MEMORY(11–14)] [TEXT] [QUERY(15)]`. A causal token can
attend only to positions ≤ its own, so **the entity tokens precede the memory tokens and cannot attend to
them.** The pointer keys are therefore memory-independent *by construction*, and every influence of episodic
memory on targeting must flow through the single shared query vector.

**Correction to §3.** The protocol said "specificity can only come from the entity term". The measurement
inverts that: the entity term is structurally zero, so any specificity in this checkpoint can only come from
the *geometry* of the memory-independent keys, i.e. from Δq·k_i, where k_i is determined solely by each
entity's own features and its absolute slot position. The metric is unchanged; the interpretation prior is
updated here, before the study run.

**Pre-declared invariant and its use.** `entity_term ≡ 0` (to float32 exactness) in *every* arm of every test.
If any arm shows a non-zero entity term, that is a harness fault and the run is void — not a result. The
decomposition stays in the output as a self-check.

**Declared additional arms.**

- **`drop`** (already in Test 1) is re-labelled as the memory-influence reference: memory-on versus memory-off
  for the same row.
- **`p1_prefix_reorder`** — exploratory, declared now: move the memory block *before* the entity block and
  re-run one arm. Its only question is "does the causal channel open", i.e. does `entity_term ≠ 0` appear. It
  is **exploratory and not interpretable behaviourally**: the frozen weights were trained with the original
  absolute positions, so any change in probabilities reflects position-embedding mismatch as much as the
  opened channel. It can falsify "the channel is structurally closed", nothing more.

**What this does and does not establish.**

- It establishes that *this* pipeline cannot condition a target slot on a memory. Not by training, not by
  weight choice — by prefix order under a causal mask.
- It does **not** establish that a transformer cannot represent action–target–outcome binding. A reordered
  prefix or a non-causal encoder could; both would require training, which is out of scope here.
- It sharpens Hypothesis A and C into one statement: the memory representation lacks identity (P3), *and* the
  one route that could have carried cue-based specificity into a slot is closed (A1). The two are independent
  and both are measured, not assumed.

---

## Amendment A2 (2026-10-30, before any result was interpreted)

**What happened.** The first aggregate print of Test 1 showed `median_matched_over_other_ratio ≈ 6.00` in
*every* arm — 5.999794, 5.989534, 5.999965, 5.947911. A ratio identical across arms that differ hugely in
effect size cannot be a measurement of specificity. It is arithmetic: the denominator was the **mean |Δ| over
the other valid slots**, so with 1 matched slot and k−1 others, a uniformly distributed change gives
`matched / mean(others) ≈ k − 1`. The statistic was confounded by slot count from the moment it was written.

**Corrected statistics (declared now, before the numbers are read).** All specificity claims in Test 1 use
per-slot deltas computed from the stored `targets` array, with three rank-based measures:

1. **matched rank** — the rank of `|Δ matched|` among all valid slots, rank 1 meaning the matched slot moved
   most; reported as the median rank and the share of rows with rank 1;
2. **matched vs median-other** — `|Δ matched| / median(|Δ| over other valid slots)`, which is scale-free and
   not biased by slot count;
3. **top-3 share** — the share of rows where the matched slot is among the three largest movers, compared with
   the chance rate `3 / (number of valid slots)` per row.

`matched vs mean-other` is kept in the output for traceability but **is not used for any claim**.

**Added masked view.** The first pass masked target slots with the *recorded* verb. For most rows the recorded
verb is `approach`, and the matched entity is the entity the creature is standing on, whose slot the APPROACH
mask removes at contact — so the masked view was reporting "the matched slot is invalid" rather than "the
memory moved it". A second view is therefore declared: the target mask applied under **the memory's own verb**
(`eat` memory → EAT mask, `push` memory → PUSH mask, else the recorded verb). Both views are reported; neither
replaces the other, and no arm changes.

**What does not change.** Every intervention, every subset, the faithfulness gate, the A1 invariant, and the
interpretation table. This amendment changes summary statistics only, and it is recorded because the original
statistic would have manufactured a specificity claim out of division.

---

## Amendment A3 (2026-10-30, before the slot-bias probe was run)

**Confound found in the declared S1.** S1 reverses the entity block across its absolute positions. Because
slot index *is* distance rank, reversing the contents also breaks the ascending-distance invariant: the entity
in the last slot now has the smallest distance while its `spatial_features` still say so. A change in
probability therefore cannot be attributed to absolute position alone — it may be the model reading a distance
feature whose ordering no longer matches the slot order. One row shows the magnitude of the effect (entity in
slot 1, P = 0.00055; the same contents in slot 5, P = 0.52), but not its cause.

**Declared additional probe (S4), exploratory.** To separate slot-index preference from cue preference with
geometry held constant:

1. **uniform geometry** — set every live entity slot's `spatial_features` to the same values, so distance,
   `rel_x` and `rel_y` carry no information about slot identity;
2. **S4a** — cues as recorded, geometry uniform: the reference distribution over slots;
3. **S4b** — cues permuted across the live slots (shape+colour move together), geometry still uniform: if the
   argmax stays at the same **slot index** while the cue contents move, that is slot-index preference; if the
   argmax follows the **cue**, the preference is content-driven;
4. **S4c** — the recorded geometry restored, cues permuted: the same question with the natural distance order
   broken, reported as exploratory.

This is synthetic input editing, declared as such, with no claim about a creature's experience. It answers only
"does this checkpoint prefer a position or an appearance".

**Interpretation rule fixed now:** slot-index preference is demonstrated if S4b keeps the argmax slot index in
the majority of rows while the cue changes; cue preference is demonstrated if the argmax index changes in step
with the cue's new slot. A split outcome (both happen) is reported as a mixture and neither claim is made
alone.

---

## Amendment A4 (2026-10-30, written before the corrected statistics were computed)

Two corrections, both from review. Neither changes an intervention, a subset, a gate or a measurement; both
change what may be inferred and one of the statistics.

### A4.1 — the architectural inference was too strong (corrected)

The report said, in effect, that because the entity pointer keys are memory-independent the architecture cannot
condition a target on a memory. That does not follow, and it was wrong to state it that way.

The pointer is a content-addressable attention over slots:

```
score_i = q(memory, observation) · k_i(observation)
```

`k_i` being memory-independent means the *keys* cannot carry memory. It does **not** mean the *scores* cannot:
`q` sees memory, and a trained query can encode a memory-dependent search criterion — "the object resembling the
one that rejected my eat" — which then aligns with the key of the corresponding entity. That is the ordinary
mechanism by which attention performs content-based selection, and it is fully sufficient in principle for a
memory-dependent target preference.

What the measurement establishes is therefore four separate things, which must be kept apart:

1. the pathway **memory → entity hidden states** is structurally closed (measured: bit-identical keys, and a
   reorder probe that opens it);
2. the pathway **memory → query → target scores** is open, and carries every targeting influence the checkpoint
   has (measured: `Δq·k_i`, query moves by ≥ 9.3);
3. the **frozen checkpoint does not use the open pathway reliably** for the remembered object (measured: the
   matched slot is a below-chance mover, and the largest changes land on food slots);
4. there is **no explicit verb-conditioned scoring operation** (measured in Test 3: an eat memory's reward moves
   `approach` 45× more than `eat`).

Claim 1 is architectural; claim 2 is architectural; claims 3 and 4 are empirical facts about this checkpoint.
Whether a *trained* query can learn the mapping in claim 2 is the question of the training experiment that
follows, and nothing in this report settles it.

### A4.2 — the chance baseline was not valid (corrected)

The report compared the share of rows where the matched entity is the largest mover against `1 / n_live`. That
reference is only valid if slots are exchangeable, and they are not: slots differ in baseline probability
(measured: argmax is concentrated at slot 5, 292 of 1,399 rows), in appearance class, in distance rank, and in
whether the verb mask leaves them eligible at all. In these rows the matched entity is a rejection target —
mostly a peer or the nest at contact — so the matched label is systematically attached to a *class* of slot that
is not like the average slot.

Correction: use a **within-row conditional permutation null**, which preserves every piece of row context and
only changes which slot carries the label.

- **null P1 (availability + validity preserved):** permute the "matched" label uniformly over the slots that
  survive the recorded verb's mask in that row, and recompute the statistic (B = 200 draws per row).
- **null P2 (also class-preserving):** permute the label only over eligible slots whose cue class (food / peer /
  other) equals the matched entity's class, so a peer-memory is compared against peer slots rather than against
  berries.
- **observed statistic:** computed once per row on the real label.
- **uncertainty:** cluster bootstrap over the 24 independent actor-runs (8 seeds × 3 actors), resampling whole
  runs, B = 1,000. Decision rows are correlated within a run and are **not** treated as independent
  observations; per-seed and per-actor tables are reported alongside any aggregate.

The same correction is applied to the magnitude comparison (median |Δ| of the matched slot against same-class
other slots), by comparing the observed paired difference with the permutation distribution.

**What is preserved unchanged:** all original measurements (`test1.json`…`test4.json`), the amendment history
A1–A3, the prefix-reordering probe result, and the raw per-slot arrays those statistics are computed from. Only
the summary statistics and the inferential claims change.
