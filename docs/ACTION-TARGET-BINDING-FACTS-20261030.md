# Action–target–outcome binding: architectural facts (2026-10-30)

**Status:** established by reading the shipped implementation at `b98a254`. No experiment in this document; it
fixes the vocabulary and the pipeline so the protocol in `docs/ACTION-TARGET-BINDING-PROTOCOL-20261030.md`
cannot drift. Every claim below carries a file reference. Where a premise from the mission brief was
inaccurate or incomplete, the correction is stated and marked **corrected**.

Frozen artefacts: checkpoint `mvp-0.11` (`03b754aa…`), `max_entities = 8`, `max_retrieved_memories = 4`,
encoder `max_distance = 15.0`, `reach_distance = 1.0`, `contact_threshold = 0.25`, `view_distance = 15`.

---

## 1. The pipeline, as one diagram

```
 WORLD                      what the creature can observe                 what reaches the network
 ─────                      ───────────────────────────                  ─────────────────────────

 entity.position ──► distance, rel_x, rel_y ──► 11-dim cue per entity ──┐
 entity.shape    ──► shape one-hot (4)                                  │
 entity.color    ──► colour one-hot (4)                                 │
                                                                        │
 body state      ──► energy, hunger, fatigue, curiosity ────────────────┤
                                                                        ▼
                                        ┌────────────────────────────────────────────┐
                                        │ ENTITY TOKENS, 8 slots                     │
                                        │ ordered by ASCENDING DISTANCE              │
                                        │ shape_id, colour_id, [rel_x, rel_y, dist]  │
                                        │ absolute GPT-2 positions 1..8              │
                                        └────────────────────────────────────────────┘
                                                                        │
 retrieval: query key = 11-dim cue of ONE entity (attended target,      │
 else point, else NEAREST VISIBLE) + 4 body values, L2-normalised       │
 ──► cosine similarity vs every stored key ──► top-4, min_similarity    │
                                        ┌────────────────────────────────────────────┐
                                        │ MEMORY TOKENS, 4 reserved slots            │
                                        │ content = 24-dim vector, per engram        │
                                        │ linear proj + LayerNorm + type bias        │
                                        │ order = retrieval order (similarity desc)  │
                                        └────────────────────────────────────────────┘
                                                                        │
                    ┌───────────────────────────────────────────────────┘
                    ▼
        GPT-2 prefix: [BODY][ENT 1..8][CARETAKER][WORKING][MEM 1..4][TEXT][QUERY]
                    ▼
        query_state = last_hidden[-1]        ← ONE vector, same for both heads
              │                                    │
              ├── verb_head(query_state) ──► 6 verb logits
              │
              └── target_query_proj(query_state) · target_entity_proj(entity_states_i)
                                     ──►  8 slot scores + 1 learned null score
                    ▼
        SELECTOR (mochi/brain/selection.py)
          verb mask  ─► post-mask softmax ─► greedy argmax (or bounded exploration)
          chosen verb ─► target mask (verb-specific distances) + null-slot rule ─► argmax slot
                    ▼
        Action(verb, target_id) ─► validator / clamp to WAIT ─► executed action ─► outcome ─► engram
```

Two loss points are visible in that picture and are the subject of this mission:

- **identity** leaves the pipeline between the engram and the network: `target_id` is stored in the engram
  and is not part of the 24-dim projection or the 15-dim retrieval key;
- **the verb** enters the target decision only as a *mask* applied after both heads have already run.

---

## 2. The eight premises, verified

### P1 — "An engram stores a target ID, perceptual cue, action verb, status, and outcome." **Holds.**

`EngramContent` (`mochi/memory/engram.py:36`) has `perceptual_features` (11), `body_state_before` (4),
`action_verb`, `outcome_delta`, `target_id`, `social_context`. The status is **inside** `outcome_delta`
alongside the physical outcome — `mochi/memory/experience.py:96` writes
`{"delta_energy", "delta_hunger", "reward", "status", "nutrition_gained", "displacement"}` — so "status" is a
dictionary key, not a typed field. The retrieval `key` is a separate 15-dim normalised vector on the `Engram`
itself.

Attribute rules worth pinning, because they decide which memories exist at all:

- the **proposed** verb is stored on failure, not the clamped WAIT (`experience.py:88`), so a rejected eat
  keeps `action_verb = "eat"`;
- the target is `executed.target_id or proposed.target_id` (`:78`), so a rejection keeps its intended target;
- salience is computed from the **world** outcome (`:66`) including the fixed rejection penalty.

### P2 — "`to_vector()` projects only 24 numerical dimensions: perception, body, verb, three outcome values." **Holds exactly.**

`EngramContent.to_vector()` (`engram.py:55`) = 11 perceptual + 4 body + 6 verb one-hot + 3 outcome
(`delta_energy`, `delta_hunger`, `reward`).

### P3 — "Target identity and outcome status do not enter the projected vector directly." **Holds**, and the same is true of two more stored fields.

Absent from the 24: `target_id`, `status`, `nutrition_gained`, `displacement`. They are stored, serialised,
reported in the trace, and never read by the network. `MemoryPrefixProjector` takes `content_dim=24`
(`mochi/memory/projector.py:20`) and projects `engram.content.to_vector()` only (`:66`).

### P4 — "Retrieval is based on sensory cues and body state." **Holds**, with a correction that matters for design.

`build_retrieval_key()` (`engram.py:246`) returns 11 perceptual values of **one** cue entity plus 4 body
values, L2-normalised. `EngramMemoryBank.retrieve()` (`bank.py:88`) is cosine similarity over stored keys,
top-k, `min_similarity`, tie-broken by `(similarity, strength, timestamp)`.

**Correction:** the key contains **no verb, no outcome and no `target_id`**, so retrieval *cannot* be
conditioned on what happened or on what was done. And the cue entity is chosen by a proximity rule
(`select_memory_cue_entity`, `engram.py:212`): attended target, else caretaker point, else pointing slot, else
**the nearest visible entity**. During play the nearest visible entity is usually the sibling or food the
creature is standing on, which is why failure engrams are retrieved with high similarity at contact — not
because the creature searched for "my failures", but because proximity decided the cue.

### P5 — "The neural verb and target heads use the same action-query representation." **Holds.**

`forward_prefix_and_text()` (`mochi/brain/causal.py:438`): `query_state = last_hidden[:, -1, :]`;
`verb_logits = self.verb_head(query_state)` (`:464`); the pointer is
`slot_scores = sum(target_query_proj(query_state) * target_entity_proj(entity_states), -1) / sqrt(d)` (`:470`).
One query vector feeds both heads. `entity_states = last_hidden[:, 1:1+max_entities]` — the entity tokens'
**contextual** states, i.e. after attention over body, other entities, caretaker, working state and memory.

### P6 — "The target-pointer head is not explicitly conditioned on the verb selected afterward." **Holds.**

The pointer logits are computed in the network before any verb exists; the verb is chosen afterwards in
`OrganismActionSelector.select_action()` and only then used to build a **mask**
(`mochi/brain/selection.py:288`). Nothing in `mochi/brain/causal.py` takes a verb as input to the target head.
The code comment at `selection.py:286` ("pointer head conditioned on chosen verb") describes the masking, not
neural conditioning; that wording is misleading and should not be read as architecture.

### P7 — "Action and target masks influence the final executed decision." **Holds**, and the masks are *stricter* than the validator.

**Corrected:** the masks are not the validator's rules.

| rule | mask (`compute_valid_action_mask`, `apply_target_validity_mask`) | validator (`mochi/actions/validator.py`) |
| --- | --- | --- |
| EAT verb possible | some entity at `distance <= 1.0` | — |
| EAT/PUSH slot valid | `distance <= reach_distance` (1.0) | `distance <= reach_distance + entity.radius` (1.4 for a berry, 1.8 for a rock) |
| APPROACH slot valid | not within `contact_threshold` (0.25) | same |
| APPROACH verb possible at contact | only if `is_known_harmful` or a caretaker point elsewhere | — |
| null slot | masked when an active verb is chosen and any entity is perceived | — |
| edibility | **never consulted** | EAT requires `affordances.is_edible` |

So a berry between 1.0 and 1.4 m is unreachable *as a selected target* for EAT even though the validator
would accept the eat. Two consequences: (a) 40 cm of the reachable band is dead for selection, and (b) the
target mask for EAT is entirely distance-based, which is the mechanism behind the "manufactured failure"
result in `docs/FAILED-ACTION-MEMORY-20261029.md`.

After masking, `post_mask_verb_probs` are a renormalised softmax over the surviving verbs, and selection is
greedy argmax unless bounded exploration fires (only at contact, `curiosity >= 0.30 or hunger >= 0.35`,
`p_max = 0.40`, minus `0.80` if `is_known_harmful`).

### P8 — "A negative stored reward can alter both heads, but the observed change is not reliably directed at the rejected object." **Holds.**

Measured in `docs/NEGATIVE-OUTCOME-EXPERIMENT-20261029.md`: flipping a failure engram's stored reward
`−0.50 → 0.0` moves the verb head (4.6 % argmax flips) and the target head more strongly (16.0 % flips,
median per-row max |Δ| 0.089), but the perturbation by slot kind is food 0.0170 > peer 0.0051 > other 0.0026 >
**the rejected entity 0.0006**, with signed medians ≈ 0 for every kind.

---

## 3. Four facts the premises did not state, and why they decide the experiment

**(a) Memory can reach a slot by two structurally different routes.** Because `k_proj = target_entity_proj(entity_states_i)`
depends on the entity token and `q_proj` depends only on `query_state`:

- a change in `query_state` alone multiplies **every** slot score by the same changed query vector — it cannot
  be target-specific by construction, only a monotone-ish rescaling that differs per slot only through the
  direction of each `k_proj`;
- a change in an **entity token's** contextual state changes only that slot's `k_proj`, and is therefore the
  only route by which a memory can act on one object rather than all of them.

This decomposition (Δq·k vs q·Δk) is the sharpest available instrument for "directed at the remembered
object", and it uses exactly the machinery the model has.

**(b) Slot index is distance rank, and absolute position is learned.** Entity tokens enter the prefix in
ascending-distance order at fixed absolute positions (`SensoryEncoder.encode`, `encoder.py:91`). Slot index
is therefore perfectly confounded with proximity in any natural observation, and the model *can* learn
position-dependent biases (`position_ids` are absolute, `causal.py:417`). A preference for slot 1 cannot be
read as identity memory without a permutation test.

**(c) Memory slots are positionally reserved.** Exactly 4 memory positions exist even when the bank is empty
(`causal.py:378`), explicitly so that memory-off ablations are not confounded with position shifts. Memory
order equals retrieval order, i.e. descending similarity.

**(d) The null target is a constant learned scalar.** `null_score = self.null_target_logit.expand(bsz, 1)`
(`causal.py:476`) — identical in every row, so any change in the null probability is entirely a consequence of
the slot scores. Useful as a passive check: if P(null) moves while all slot scores are unchanged, something
other than the intended intervention is happening.

---

## 4. What this means for the question "can it bind an action to a target?"

The pipeline contains **no explicit binding mechanism**, and the brief is right that this does not settle
whether the trained weights *use* an implicit one. Two channels are available to them:

1. **Cue-conditioned entity route.** A memory token whose cue matches entity *i*'s features can make that
   entity's contextual state encode "this cue was followed by outcome R for action A". That is genuine
   binding *by appearance*, not by identity. It generalises to any look-alike and cannot distinguish two
   identical berries.
2. **Query route.** The memory changes the shared query, and both heads move together. This is the route the
   negative-outcome study measured: real, large, undirected.

Neither channel can carry the *identity* of the remembered object, because identity is absent from both the
memory vector and the retrieval key. The measurable questions are therefore:

- does the entity route exist at all, and is it specific to the slot whose cue matches the memory?
- when cues are equal (two identical berries), does anything distinguish them?
- does the memory's stored verb selectively move that verb's logit, or only the shared query?
- do masks and renormalisation destroy whatever specificity the network produced?

The protocol answers those four with read-only interventions on genuinely captured model inputs.
