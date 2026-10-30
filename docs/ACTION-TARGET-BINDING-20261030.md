# Can a Mochling bind an experience to an action and a target? — results (2026-10-30)

**Read-only measurement of one frozen checkpoint.** No creature was run, no memory written to a live bank, no
training, no code change to `mochi/`. Base commit `b98a254`. Checkpoint `mvp-0.11` (`03b754aa…`), asserted at
the start of every run and recorded in each artefact.

Protocol: `docs/ACTION-TARGET-BINDING-PROTOCOL-20261030.md` (written before any intervention) with amendments
**A1** (structural finding, declared before the study run), **A2** (metric correction, declared before any
result was interpreted) and **A3** (slot-bias confound and additional probe, declared before that probe ran).
Architectural facts and file references: `docs/ACTION-TARGET-BINDING-FACTS-20261030.md`.

**Data:** arm A captures from the negative-outcome study — default gameplay, no research option active, 1,399
rows (one per actor per 20-decision block, seeds 161–168), every row passing the faithfulness gate to within
6 × 10⁻⁵ of the recorded probabilities (`g1` exclusions: **0**). Captures materialised from the unmerged PR #34
branch with per-file sha256 in `capture-manifest.json`; PR #34 itself unchanged.

---

## 0. The answer in one paragraph (corrected by A4 — see §0.1)

The frozen checkpoint does not tie an experienced outcome to the object that caused it, but the architectural
statement has to be made in four parts rather than one. **(1)** The pathway *memory → entity hidden states* is
structurally closed: the causal prefix puts entity tokens (positions 1–8) before memory tokens (11–14), so the
pointer keys `k_i` are **bit-identical with memory on and off** (max |Δ| = 0.000e+00 over 24 rows). **(2)** The
pathway *memory → query → target scores* is **open**: the query sees memory and moves by ≥ 9.3, and every
targeting influence the checkpoint has travels through it as `Δq·k_i`. Memory-independent keys do **not** make
memory-dependent targeting impossible — a trained query can encode "the object resembling the one that rejected
my eat" and align with that entity's key; that is ordinary content-addressable attention, and whether the
representations support it is an empirical question this report does not settle. **(3)** In the *frozen*
checkpoint the open pathway is not used reliably for the remembered object: under a within-row conditional
permutation null the matched entity is at chance or below (largest-mover 0.123 vs null 0.173 and 0.114 for
`r_neg`; 0.187 vs 0.171 and 0.147 for `drop`), and its probability change is *smaller* than same-class slots in
54–68 % of rows. The change concentrates on **food** slots whatever the memory is about. **(4)** There is no
explicit verb-conditioned scoring operation: an eat memory's reward moves `approach` 45× more than `eat`.

Object identity is absent in the checkpoint's use of memory — the same entity contents at a different absolute
slot change probability from 0.0005 to 0.52, and a duplicated cue attracts 32× the matched slot's change. A
positive eating memory raises `eat` ~200×; a negative one moves it not at all, while both move food slots by the
same amount (0.0291 vs 0.0294). So the frozen failure is empirical, the closed key-pathway is architectural, and
whether a *small trained* query can use the open pathway is the question the training experiment must answer.

## 0.1 What was corrected, and why

Two corrections, recorded as amendment A4 in the protocol **before** the corrected statistics were computed.

**The architectural inference was too strong.** The first draft said that because the keys are
memory-independent, the architecture cannot condition a target on a memory. That does not follow. The pointer is
content-addressable: `score_i = q(memory, observation) · k_i(observation)`. Memory-independent keys mean the
*keys* cannot carry memory; they do not mean the *scores* cannot, because the query can encode a memory-dependent
search criterion. The measurement establishes a closed key-pathway, an open query-pathway, a frozen checkpoint
that fails to use it, and a missing verb-conditioned scoring operation — four claims kept separate from here on.

**The chance baseline was not valid.** The first draft compared "share of rows where the matched entity is the
largest mover" against `1 / n_live`. Slots are not exchangeable: baseline probability is concentrated at slot 5
(292 of 1,399 rows), the matched entity is systematically a rejection target (a peer or the nest, at contact),
and the verb mask removes some slots. The corrected statistic is a **within-row conditional permutation null**
(P1: permute the label over slots surviving the verb mask; P2: restrict the pool to slots of the same cue class),
with a **cluster bootstrap over the 24 independent actor-runs** rather than over correlated decision rows. All
original measurements, amendment history A1–A3 and the prefix-reordering result are unchanged; only the summary
statistics and the inferential claims changed.

---

## 1. The structural fact (amendment A1)

Prefix layout, confirmed on the checkpoint: `[BODY(0)] [ENTITIES(1–8)] [CARETAKER(9)] [WORKING(10)]`
`[MEMORY(11–14)] [TEXT] [QUERY(15)]`, model `GPT2LMHeadModel`, causal.

| quantity, memory-on vs memory-off | rows | measured |
| --- | --- | --- |
| entity hidden states, positions 1–8 | 24 | max \|Δ\| = **0.000e+00** |
| pointer keys `target_entity_proj(entity_states)` | 24 | max \|Δ\| = **0.000e+00** |
| pointer query `target_query_proj(query_state)` | 24 | min \|Δ\| = **9.31** |

The pointer score for slot *i* is `q·k_i`, and `k_i` cannot see memory. So

**Δscore_i = Δq·k_i — a fixed geometric weighting of one shared query change.**

Specificity is possible only if `Δq` happens to align with a particular `k_i`, which is a property of that
entity's *appearance and absolute position*, not of anything the memory says about it.

**Declared exploratory probe (`p1_prefix_reorder`, amendment A1).** Move the memory block before the entity
block and ask whether the channel opens. 30 rows:

| order | max \|Δk\| | rows with Δk ≠ 0 | max \|Δq\| |
| --- | --- | --- | --- |
| original (memory after entities) | **0.000000** | 0 / 30 | 11.59 |
| reordered (memory before entities) | **9.071455** | **30 / 30** | 12.31 |

The channel is closed *by order alone*, and it opens when the order permits it. This is not a behaviour result:
the frozen weights were trained with the original absolute positions, so every probability after reordering
mixes the opened channel with position-embedding mismatch. It falsifies "the information flow is impossible in
principle for this architecture"; it says nothing about what the checkpoint would do if retrained.

---

## 2. Test 1 — target binding (1,399 rows, 8 arms)

Every row's matched memory is a **rejection**: 1,273 `eat → rejected_not_edible`, 126 `push →
rejected_not_movable`. Recorded verb is `approach` in 1,197 rows. Median 7 live entity slots.

**Harness self-checks.** Entity term ≡ 0 in every arm of every row (`max |eterm| = 0.0`) — the A1 invariant is
satisfied, so the run is valid. The `r_zero` arm (setting a reward that is already 0.0 to 0.0) produced 0
identity violations out of 1,399 rows, i.e. an identity edit is an identity effect.

**Specificity under a conditional null (A4).** The earlier comparison against `1/n_live` was not a valid
chance baseline (A4.2). The corrected statistic permutes the "matched" label *within each row* over the slots
that survive the verb mask (**P1**), and separately over slots of the same cue class as the matched entity
(**P2**), so a peer-memory is compared against peer slots rather than against berries. Uncertainty is a cluster
bootstrap over the 24 independent actor-runs (8 seeds × 3 actors).

| arm | what changed | matched is largest mover | null P1 | null P2 | excess vs P1 | excess vs P2 | 95 % CI (cluster) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `r_neg` | reward → −0.50 | **0.123** | 0.173 | 0.114 | **−0.050** | +0.009 | [0.092, 0.159] |
| `r_pos` | reward → +0.50 | 0.159 | 0.171 | 0.140 | −0.012 | +0.019 | [0.121, 0.209] |
| `drop` | memory removed | **0.187** | 0.171 | 0.147 | +0.016 | **+0.040** | [0.138, 0.250] |
| `other_mem` | −0.50 on a *different* memory | **0.119** | 0.173 | 0.105 | **−0.054** | +0.014 | [0.082, 0.163] |
| `cue_other` | cue → another present entity's cue | **0.253** | 0.327 | 0.252 | **−0.075** | +0.001 | [0.230, 0.274] |
| `cue_absent` | cue → a cue not in the scene | 0.120 | 0.172 | 0.129 | **−0.052** | −0.009 | [0.082, 0.164] |

Against the class-preserving null no arm exceeds it by more than 0.04, three arms are *below* it, and against the
availability-preserving null every arm except `drop` is below chance. The only positive excess is `drop`
(+0.040 over P2), i.e. removing the memory makes its entity somewhat more likely to be the largest mover — the
opposite of a binding effect.

**Magnitude, conditioned on cue class.** Paired per row: `|Δ| matched` minus the mean `|Δ|` of the *other slots of
the same class*.

| arm | median paired difference | share matched moves less than its class mean | 95 % CI (cluster) |
| --- | --- | --- | --- |
| `r_neg` | −0.000068 | 0.663 | [−0.000375, −0.000006] |
| `r_pos` | −0.000014 | 0.598 | [−0.000187, −0.000000] |
| `drop` | −0.000054 | 0.588 | [−0.000753, −0.000000] |
| `other_mem` | −0.000101 | 0.670 | [−0.000578, −0.000011] |
| `cue_other` | −0.000004 | 0.543 | [−0.000231, 0.000000] |
| `cue_absent` | −0.000556 | 0.682 | [−0.001931, −0.000069] |

Even against slots of its own class, the matched entity moves *less* than average in 54–68 % of rows, with the CI
excluding zero for five of six arms. The entity the memory names is not where the change goes.

**Per-seed spread (observed share, `r_neg`):** 0.038, 0.067, 0.081, 0.151, 0.121, 0.042, 0.148, 0.315 across seeds
161–168; `drop`: 0.128, 0.075, 0.110, 0.236, 0.142, 0.084, 0.211, 0.486. Rows are correlated decision blocks
within one creature's trajectory, and the per-seed tables in `analysis_null.json` are the honest unit of
reporting; the aggregate is a summary, not eight independent replicates.

**Where the change actually lands** (median |Δ| of the raw target probability, by what the slot holds):

| arm | food | peer | other | **matched** |
| --- | --- | --- | --- | --- |
| `r_neg` | **0.013065** | 0.004820 | 0.001900 | 0.000414 |
| `r_pos` | **0.011434** | 0.005574 | 0.002276 | 0.000946 |
| `drop` | **0.030358** | 0.018210 | 0.005076 | 0.006445 |
| `cue_other` | **0.011860** | 0.005526 | 0.001733 | 0.000055 |
| `cue_absent` | **0.021590** | 0.009739 | 0.005683 | 0.000777 |
| `other_mem` | **0.018375** | 0.005146 | 0.002093 | 0.000422 |

**Food slots move, always, whatever the memory is about** — including when the memory is deleted. The entity the
memory names is the smallest mover of all non-food kinds. This is the same shape the negative-outcome study
found for a reward flip, now shown for cue edits and memory deletion too, and it is exactly what `Δq·k_i`
predicts when `Δq` is dominated by food-like directions.

**One genuine cue effect, and it is not directed at the memory's target.** In `cue_other` the memory's cue is
replaced by another present entity's cue; the slot that *receives* the new cue moves more than the matched slot
in **54.9 %** of rows (median |Δ| 0.000345 vs 0.000055). So the memory's appearance does influence targeting —
but it moves whichever slot now looks like the memory, not the entity the memory was about.

**Verb head:** median |Δeat| ≤ 0.000135 for every arm (including `drop`, 0.000114). Memory has very little to
say about the verb here; it is the target distribution that absorbs the change, and it absorbs it globally.

## 3. Test 2 — identity versus perceptual similarity (declared synthetic)

**In the unmodified inputs**, the preferred slot is a *position*, not an object: argmax slot counts over 1,399
rows — slot 1: 30, 2: 137, 3: 126, 4: 199, **5: 292**, 6: 223, 7: 262, 8: 130. (The recorded mean probability
per slot in `analysis.json` covers only the matched and nearest-other slots of each row and is therefore
sampled, not complete; the argmax counts above are complete and the uniform-geometry means in S4 below are
complete.)

**S1 (reverse the entity block).** The *same entity contents* at a different absolute position moves the target
probability by a median of **0.575**, changes the argmax slot in **76.6 %** of rows, and drops the old slot's
probability to 3 × 10⁻⁶. One row: 0.00055 → 0.52 for identical features, different slot.

**S1 diagnostic (A3).** The reversal also breaks the ascending-distance invariant, so the effect was
decomposed: cues moved with geometry **0.621**, cues alone **0.502**, geometry alone **0.156**. Most of it is
the *cue at a new position*, i.e. an interaction between appearance and slot — the model is sensitive to
breaking the learned "this appearance belongs at that distance rank" regularity, not to a single factor.

**S4 (uniform geometry, declared in A3).** With spatial features made identical across live slots, the position
preference remains and is strongly non-uniform — mean P by slot 1 → 0.015, 4 → 0.230, 5 → 0.212, 6 → 0.179,
7 → 0.105, 8 → 0.114 (slot 1 is disfavoured, slots 4–6 favoured). Permuting appearances then keeps the same
argmax *index* in only **15.8 %** of rows and follows the cue to its new slot in **23.3 %** (chance ≈ 1/n ≈
16.7 %); with the recorded geometry restored the same-index share is 33.3 %. A split outcome, reported as such:
**the checkpoint has absolute-position preferences, and appearance changes move probability, but neither is a
stable identity** — no row-level behaviour "recognises the object".

**S2 cue exchange.** Giving the matched entity another entity's appearance moves the *other* slot by 0.001612
and the matched slot by 0.000102 (other rises in 56.5 % of rows). Appearance transfers preference.

**S3 cue duplication.** Giving a second entity the matched entity's appearance moves that slot by 0.001181 vs
2.5 × 10⁻⁵ for the original; the copy attracts **32.6×** the original's change. **Two identical-looking entities
are not distinguished**; the model does not know which one it has met before.

## 4. Test 3 — action binding (506 multi-verb rows)

Reward −0.50 applied to the memory carrying verb *V*, one verb at a time, same magnitude.

| arm | n | \|Δapproach\| | \|Δlook\| | \|Δeat\| | \|Δpush\| | targeted verb moves most |
| --- | --- | --- | --- | --- | --- | --- |
| `eat_neg` | 506 | **0.001525** | 0.000284 | **0.000034** | 0.000007 | **2.2 %** |
| `look_neg` | 40 | **0.009771** | 0.004663 | 0.000111 | 0.000015 | 0.0 % |
| `push_neg` | 296 | 0.000248 | 0.000018 | 0.000020 | **0.000005** | 0.0 % |

Reward attached to an eat memory does **not** preferentially move `eat`; it moves `approach` 45× more. The same
holds for look and push. **Remembered verb identity is not read.** (`look` has n = 40 — reported, not pooled;
`approach` is present in 200 rows and is the verb that moves most in every arm.)

**Memory position** is nearly inert: swapping two memory tokens' positions moves the largest verb probability by
0.000142 and changes the argmax in 0.2 % of rows — so the effect is carried by content, not by memory slot order.

## 5. Test 4 — positive versus negative experience

| class | n | median \|Δeat\| when all rewards → 0.0 | median \|Δ\| food slots | median \|Δ\| matched slot | share eat rises |
| --- | --- | --- | --- | --- | --- |
| **P** (success-eat memory, 1.7–1.9) | 604 | **0.006283** | 0.029144 | 0.002805 | **0 %** |
| **N0** (no success memory, failures 0.0) | 795 | **0.0** (identity) | 0.0 | 0.0 | 0 % |
| **N−05** (failures −0.50, arm B) | 1,229 | **0.000067** | 0.029371 | 0.000280 | 54 % |

Three things fall out:

1. a **positive** memory moves `eat` ~**94×** more than a negative one, and removing the reward always *lowers*
   `eat` (0 % of rows rise) — the positive-memory effect is real and directional on the verb head;
2. the **food-slot** effect is nearly **identical** for positive and negative memories (0.029144 vs 0.029371) —
   the target-head perturbation does not depend on the sign of the outcome;
3. the matched slot barely moves in either case (0.0028 / 0.00028) — as in Test 1.

So the asymmetry between "a meal memory makes it eat" and "a failed memory does not stop it eating" is **not a
matter of reward magnitude or sign at the target head**; it is that the *verb* head responds to a positive
reward and not to a negative one, while the *target* head responds to the presence of an outcome number
regardless of sign. Baseline `eat` probability by class: P 0.0065, N0 0.00003, N−05 0.00002 — a positive
memory raises `eat` ~200× before any intervention.

**Sign-swap (declared):** giving the *rejected* memory +1.75 moves `eat` by 0.1338 median, while removing 1.75
from a *success* memory moves it by 0.0407. The positive-reward channel is real and works in both directions;
what it does not do is attach to anything.

## 6. The eight questions

1. **Does the current frozen controller demonstrate target-specific effects from episodic outcomes?** No. Under
   the conditional permutation null (A4) the named entity is at chance or below — 0.123 vs null 0.173/0.114
   (`r_neg`), 0.187 vs 0.171/0.147 (`drop`) — and it moves less than same-class slots in 54–68 % of rows.
2. **Are any such effects causally directed toward the remembered target, or merely distributional?** Merely
   distributional in this checkpoint. The key pathway is closed (A1), so all targeting influence is one shared
   query; the change concentrates on **food** slots whatever the memory is about. Note that this is a fact about
   the frozen weights, not about the mechanism: the query pathway is open and a trained query could in principle
   carry a memory-dependent criterion (A4.1).
3. **Can it distinguish object identity from a matching perceptual cue?** No. Identical contents at a different
   slot change probability from 0.00055 to 0.52; a duplicated cue attracts 32.6× the original's change; there is
   no mechanism anywhere that carries an instance.
4. **Does remembered action identity matter?** No. An eat memory's reward moves `approach` 45× more than `eat`;
   the targeted verb moves most in 2.2 % of rows.
5. **Where does the action–target–outcome relationship first become inadequate?** At the **prefix order**: the
   entity tokens are causally upstream of memory, so the only per-slot binding channel is closed before any
   training question arises. Second, in the memory vector, which stores `target_id` and `status` but never
   projects them. Third, in selection: the verb never conditions the pointer, only masks it afterwards.
6. **Is the smallest promising next intervention in representation, retrieval, training, selection, or a
   combination?** It is an **additive per-slot binding score** — a new operation, not new dimensions and not new
   reward tuning. See §7.
7. **What would a minimal trainable prototype require?** See §7: one module, zero-initialised, frozen backbone,
   a bounded training set, and a held-out evaluation that can fail.
8. **What would convincingly falsify that design?** See §7.4.

## 7. Hypotheses A / B / C

- **A — representation insufficient: partly true, and not in the way it is usually framed.** The memory *does*
  carry cue and relative geometry (11 of its 24 dims), so a (cue, place) approximation of identity is available.
  What is missing is not a field but an *operation*: nothing compares a memory's cue with a specific entity's
  cue and turns the result into that slot's score. Adding `target_id` would not help either — see §7.3.
- **B — representation adequate, model cannot use it: not separable here.** The model was never asked to
  compare a memory with a slot, because the architecture gives it nowhere to do so. This is not a
  "untrained projection" story; it is a missing computation.
- **C — the relationship is not carried by the checkpoint: partly, and the pathway is not the obstacle.** The
  key pathway from memory into entity hidden states is closed (A1), but the query pathway is open and the frozen
  weights do not use it for the remembered object (A4.1, claims 1–4). Selection compounds it independently: the
  verb only masks the target, so an eat-object preference cannot be expressed as "eat *that*" either. Whether a
  small trained query can carry the criterion is the training experiment's question, not this report's.

All three hold in part, and the ordering matters: the prefix order blocks the channel; the missing per-slot
comparison is what would use it; selection cannot repair either.

### 7.1 What to try first, in order

The corrected inference (A4.1) changes the ordering of the next step, so it is recorded here rather than left
implicit:

1. **try the machinery the checkpoint already has.** Train a low-rank update to `target_query_proj` alone, with
   the backbone, the memory representations and the entity keys frozen. If a memory-conditioned query can encode
   "the entity whose appearance matches the one that rejected my eat", the dot product `q·k_i` already implements
   the binding, and the frozen failure is then a *learning* failure, not an architectural one. This is the
   cheapest decisive test and it must come first.
2. **only if that fails, add the operation.** The additive binding adapter below supplies a per-slot comparison
   that the pointer does not have, and it also supplies action conditioning, which the existing pointer lacks
   entirely.

The rest of this section still describes the adapter, kept because it remains the fallback and because its
falsifiers are the ones any trained variant must pass.

### 7.2 The additive cue-binding bias (fallback, if the query update is insufficient)

One module, frozen backbone, no reordering:

```
bias_i = ( W_q · memory_vector ) · ( W_k · entity_token_i ) · gate(verb, sign(reward))
slot_logit_i = q · k_i / sqrt(d) + bias_i          # bias zero-initialised
```

- the bilinear term compares a memory's cue/geometry with entity *i*'s cue/geometry — the per-slot operation
  that does not exist today;
- the gate is the memory's verb one-hot and the sign of its reward, so "eat on this thing went badly" can act
  on eat-slot pairs rather than on everything at once;
- zero-initialised: the frozen controller is reproduced exactly at step 0 (a measurable invariant, not a claim);
- trainable parameters are thousands, not millions; the backbone stays frozen.

This is chosen over the structural alternative (moving the memory block before the entities, which the probe
shows opens the channel) because the reorder invalidates the trained absolute position embeddings and therefore
needs backbone retraining, which is a larger change for the same information. The reorder remains the right
answer if Anna wants the model to *learn* the comparison from scratch rather than to have it added.

### 7.3 What the prototype must not do

No `target_id` or `is_edible` in the input, no simulator truth, no scripted success, no new world mechanic, no
reward-constant tuning, no canned language. The bias is learned from genuine interaction outcomes only.

### 7.4 Why not add `target_id` to the memory vector

Ids are per-bank (`eng_00000000` restarts per creature) and do not generalise across objects, worlds or births;
a creature cannot observe another creature's id. The observable, persistent substitute is **(appearance at a
place)** — which the memory already carries, and which is exactly what the binding module compares. If
"that one, not its twin" is ever required, something instance-like must enter *perception* (the spatial history
already records places but no decision reads it), not the memory bank.

### 7.5 Falsifiers, fixed now

The design fails if any of these hold after training:

- **ablation**: zeroing the module must reproduce the frozen baseline exactly; if it does not, the module was
  not the only thing being tested;
- **matched vs other**: on held-out encounters, the bias must move the cue-matched slot more than the median
  other slot (the Test 1 statistic, reused unchanged); if the effect concentrates on food slots instead, it has
  learned a global prior, not a binding;
- **cue counterfactual**: replacing the memory's cue with another entity's cue must move the effect to *that*
  entity; if the effect stays where it was, it is not cue-conditioned;
- **verb counterfactual**: a reward attached to an eat memory must move eat-slot scores more than push-slot
  scores, and vice versa; if the verb gate has no effect, the gate is decoration;
- **identity floor**: with two identical cues the module should show *no* preference between them — and if it
  does show one, that is evidence of a leak (position memorisation), not of identity.

Held-out evaluation, declared: unseen objects (a shape/colour combination never seen in training), reordered
sensory slots, similar-looking but distinct objects, successful and unsuccessful interactions, and encounters
whose cue never appeared verbatim in training.

**This is a proposal. No training is started without Anna's approval, and no code for it is written here.**

## 8. What is not claimed, and what would make this look right while being wrong

- **No live learning.** Every number is a read-only replay of a captured input. Test 1's "no specificity" is a
  statement about the frozen checkpoint, not about Mochlings' potential.
- **A1's zero is not an approximation.** It is float32 exactness over 24 rows; a non-zero value would have meant
  a harness fault, and the analysis refuses to report if it appears. The reorder probe shows the zero is caused
  by the causal mask, not by memory being empty.
- **The food-slot concentration could be an artefact of which entities exist.** In these captures the food slots
  are also the slots holding the two berries and the herb; if `Δq` is dominated by food-like directions, this
  follows from the checkpoint's training data (berries appear in most successful episodes), not from world
  geometry. The claim is only: *the change goes where the food is, not where the memory points.*
- **Test 2 is synthetic** and labelled so. Its manipulations edit entity tokens, which no creature experiences;
  S1's diagnostic exists precisely because the reversal breaks the distance-order invariant.
- **The 1,399 rows are not 1,399 independent worlds.** They are 8 seeds × ~175 blocks; per-seed tables are in
  `analysis.json`, and all effects reported are consistent in sign across seeds rather than inferred from a
  pooled mean.
- **The metric that first looked convincing was wrong.** `matched/mean-other` printed ≈ 6.00 in *every* arm —
  that is 1/(number of other slots), not specificity. It was replaced by rank statistics before interpretation
  (A2) and is kept in the output only for traceability.
- **What would make §0 wrong:** a row where the entity term is non-zero (would void the run), or a matched slot
  that beats chance in a properly paired comparison — neither occurred.

## 9. Files

| artefact | content |
| --- | --- |
| `artifacts/action-target-binding-20261030/harness/binding_experiment.py` | Tests 1–4, replay with pointer internals |
| `…/harness/analyze_binding.py` | Rank-based analysis, A1 invariant check |
| `…/harness/survey.py` | Structural subsets (declared in protocol §2) |
| `…/harness/prefix_reorder_probe.py` | Exploratory A1 probe |
| `…/harness/slot_bias_probe.py` | Declared S4 (A3) |
| `…/harness/s1_diagnostic.py` | A3 diagnostic for the S1 anomaly |
| `…/test1.json … test4.json` | Per-row results, ~1.4 k–2.6 k rows each |
| `…/analysis.json` | Aggregates and per-seed tables |
| `…/prefix_reorder.json`, `slot_bias.json`, `s1_diagnostic.json` | Exploratory/diagnostic outputs |
| `…/capture-manifest.json` | sha256 of every input capture, and its source commit |
