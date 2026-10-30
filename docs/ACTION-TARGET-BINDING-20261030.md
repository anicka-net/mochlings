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

## 0. The answer in one paragraph

The frozen controller cannot tie an experienced outcome to the object that caused it, and this is **structural,
not learned**. In the causal prefix the entity tokens (positions 1–8) sit *before* the memory tokens (11–14), so
an entity token can never attend to memory: its hidden state, and hence the pointer key that scores it, is
**bit-identical with memory on and off** (max |Δ| = 0.000e+00 over 24 rows; query changes by ≥ 9.3). Every
memory effect on targeting therefore flows through one shared query vector, which by construction cannot
distinguish slots. Measured consequences: the entity the memory names is a *below-chance* mover of the target
head (largest-mover share 0.054–0.164 against chance 0.143, and even removing the memory entirely stays at
chance); the effect concentrates on **food** slots regardless of what the memory is about; the verb head
responds to an eat-memory's reward by moving **approach**, not eat (targeted verb moves most in 2.2 % of rows);
and object identity is absent — the same entity contents at a different absolute slot changes its probability
from 0.0005 to 0.52, while a copied cue attracts probability to the copy (32× the matched slot). A positive
eating memory still raises `eat` ~200×; a negative one does not move `eat` at all, while both move food slots
by the same amount (0.0291 vs 0.0294). The bottleneck is one line of prefix order plus a missing per-slot
comparison — not the reward constant, and not the memory's dimensions.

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

**Specificity, measured as ranks rather than means (A2).** Chance rate for "the matched slot is the single
largest mover" is 1/n_live ≈ 0.143.

| arm | what changed | matched is largest mover | median matched rank | top-3 share (chance 0.43) | median \|Δ\| matched | matched ÷ median-other |
| --- | --- | --- | --- | --- | --- | --- |
| `r_neg` | reward → −0.50 | **0.080** | 6 | 0.253 | 0.000414 | 0.039 |
| `r_pos` | reward → +0.50 | 0.119 | 5 | 0.302 | 0.000946 | 0.095 |
| `drop` | memory removed | 0.164 | 5 | 0.367 | 0.006445 | 0.297 |
| `other_mem` | −0.50 on a *different* memory | 0.073 | 6 | 0.247 | 0.000422 | 0.035 |
| `cue_other` | cue → another present entity's cue | **0.054** | 5 | 0.366 | 0.000055 | 0.023 |
| `cue_absent` | cue → a cue not in the scene | 0.092 | 6 | 0.251 | 0.000777 | 0.049 |

No arm exceeds chance, and the largest intervention available — removing the memory from the retrieval set
entirely — lands *at* chance. The matched slot is a **below-chance** mover and moves less than the median other
slot in every arm.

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

1. **Does the current frozen controller demonstrate target-specific effects from episodic outcomes?** No. The
   named entity is a below-chance mover (largest-mover share 0.054–0.164 vs chance 0.143); even deleting the
   memory leaves it at chance.
2. **Are any such effects causally directed toward the remembered target, or merely distributional?** Merely
   distributional. The entity term is identically zero (A1), so all targeting influence is one shared query; the
   change concentrates on **food** slots whatever the memory is about.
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
- **C — selection loses the relationship: true, and prior to selection.** The relationship is lost in the
  transformer prefix (entity tokens cannot see memory), and selection compounds it: the verb only masks the
  target, so an eaten-object preference cannot be expressed as "eat *that*" either.

All three hold in part, and the ordering matters: the prefix order blocks the channel; the missing per-slot
comparison is what would use it; selection cannot repair either.

### 7.1 The minimal proposal: an additive cue-binding bias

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

### 7.2 What the prototype must not do

No `target_id` or `is_edible` in the input, no simulator truth, no scripted success, no new world mechanic, no
reward-constant tuning, no canned language. The bias is learned from genuine interaction outcomes only.

### 7.3 Why not add `target_id` to the memory vector

Ids are per-bank (`eng_00000000` restarts per creature) and do not generalise across objects, worlds or births;
a creature cannot observe another creature's id. The observable, persistent substitute is **(appearance at a
place)** — which the memory already carries, and which is exactly what the binding module compares. If
"that one, not its twin" is ever required, something instance-like must enter *perception* (the spatial history
already records places but no decision reads it), not the memory bank.

### 7.4 Falsifiers, fixed now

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
