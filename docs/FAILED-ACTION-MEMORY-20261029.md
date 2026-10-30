# Failed actions and their memories: where the information survives and where it dies

**Status:** read-only mechanism audit. No intervention, no reward change, no fabricated memory, no
training, no controller change. Frozen checkpoint `03b754aa…`, `cozy-v2`, layered habitat, the authored
family preparation, then no caretaker command at all.

**Data:** `artifacts/failed-action-memory-20261029/mechanism_trace.json` (analysis) and
`traces/seed-{151,152,155}.json.gz` (per-decision rows); harness `harness/mechanism_trace.py`.
Three seeds × 600 decisions × 3 actors = 1,800 decision rows per seed. Seeds 152 and 155 are the two
activity-audit seeds where founders starved against inedible targets; 151 is a reference seed with no
founder exhaustion.

This answers part of the mission question directly: *is the failed action recorded, and does the record
reach the controller?* The answer is **yes to both, and the failure still does not teach the creature
anything it can use** — but not for the reason the audit's summary suggested. The information is not
lost on the way in; it is lost on the way out, twice, at two different joints.

---

## 1. The path a rejected action takes

```
  perception                proposal                 validation
  ──────────                ────────                 ──────────
  peer at 0.10 m   ──►   eat / target=peer   ──►   EAT mask: valid (something is in reach)
   (shape+colour)          raw eat 0.0073           target mask: valid (peer is within reach)
                                                    validator: REJECTED_NOT_EDIBLE, reward 0.0
                                                              │
                                                              ▼
  ┌────────────────────────────────────────────────────────────────────────────┐
  │ world outcome:  status rejected_not_edible,  reward 0.0,                    │
  │                 nutrition 0.0, displacement 0.0, no bodily change          │
  └────────────────────────────────────────────────────────────────────────────┘
                                                              │
                                        process_experience()  ▼
  salience = w_drive·|Δdrive| + w_outcome·outcome_score + w_novelty·novelty + w_social·social
             outcome_score = min(1, |reward| + 2·nutrition + 0.9·is_rejected + 0.5·displacement)
             → 0.271–0.429 for a rejection (the 0.9 rejection penalty is what crosses threshold 0.25)
                                                              │
                                                              ▼
  ┌────────────────────────────────────────────────────────────────────────────┐
  │ engram written:  verb=eat (the PROPOSED verb, not the clamped WAIT)         │
  │                  target=the peer, cue=the peer's shape+colour               │
  │                  outcome_delta = {reward 0.0, status rejected_not_edible,   │
  │                                   delta_energy −0.002, delta_hunger +0.002} │
  └────────────────────────────────────────────────────────────────────────────┘
                                                              │
                                        retrieve(top_k=3)     ▼   cosine on cue + body state
  ┌────────────────────────────────────────────────────────────────────────────┐
  │ memory vector (24 dims):  11 perceptual + 4 body + 6 verb one-hot + 3 outcome│
  │                            └─────────────────── reward is dim 24 ───────────┘
  │                            the STATUS STRING is not in the vector at all     │
  └────────────────────────────────────────────────────────────────────────────┘
                                                              │
                                                              ▼
  frozen controller → post-mask verb probabilities → greedy argmax → next decision

  side path (the only consumer of the status string):
  _contact_has_harmful_memory() ──► is_known_harmful ──► APPROACH unmasked at contact
                                                    └──► exploration probability −0.80
```

## 2. What survives: the failure is recorded, with target, cue, verb and status

Every genuine `eat → rejected_not_edible` in these runs produced an engram. Counted by detecting the
bank's monotonic id counter advancing (an insert at capacity evicts first, so `len(bank)` can stay
pinned while new memories are still made):

| seed | rejected `eat` | written | target kinds | stored reward | salience range |
| --- | --- | --- | --- | --- | --- |
| 151 | 30 | **30** | peer 21, other 9 | all `0.0` | 0.271–0.353 |
| 152 | 20 | **20** | peer 15, other 5 | all `0.0` | 0.271–0.396 |
| 155 | 107 | **107** | peer 102, other 5 | all `0.0` | 0.271–0.429 |

Other rejections are stored the same way (`push → rejected_not_movable`: 22 in seed 152, 43 in seed 155;
`approach → rejected_unknown_target` when a berry had just been eaten by someone else). Successful eats
are stored too and carry a real reward (1.7–1.9 in every seed).

The record is faithful: proposed verb preserved despite the clamp to WAIT, target preserved, cue is the
target's own shape and colour, and the status is stored honestly. **Level 1 of the mission's ladder —
"records and later retrieves an authentic failed interaction" — holds.** These engrams come back
constantly: 3,295 / 2,871 / 2,885 retrieval rows in 1,800 decisions each.

## 3. What degrades, joint one: the status is stored but never projected

`EngramContent.to_vector()` (24 dims) carries perceptual features, body state, the verb one-hot and
three outcome numbers — `delta_energy`, `delta_hunger`, `reward`. **The status string is not among
them.** So `rejected_not_edible` never reaches the controller as such.

This is not a new finding; the earlier counterfactual established it mechanically: flipping only
`status` (`success` ↔ `rejected_not_edible`) moved the eat probability by exactly **0.000000** in all
160 rows of that study (`docs/MEMORY-MECHANISM-20261027.md` §3). The two results agree, from opposite
directions: the label is inert for cognition, and only the numeric outcome can carry consequence.

## 4. What degrades, joint two: the numeric outcome says "nothing happened"

For a rejection the stored reward is `0.0`. A real meal stores 1.7–1.9. So in the one dimension that
does reach the model, a failed attempt is numerically indistinguishable from a neutral non-event, and
its `delta_energy` is the ordinary basal cost (−0.002). The memory says *"I was here, with this thing,
and I ate it and nothing happened"*.

That is the gap the preregistered experiment asks about: it changes exactly that one number and nothing
else (`docs/NEGATIVE-OUTCOME-PROTOCOL-20261029.md`).

## 5. The joint people usually miss: the failure is manufactured by the mask, not by the model

The audit's headline was "the creature tries to eat its sibling". The trace shows *why*, and it is not a
preference for siblings:

- the verb mask admits `EAT` whenever **any** entity is within reach — it is target-agnostic;
- the target mask for `EAT` admits **any slot** within reach — it never consults edibility;
- at contact, `APPROACH` is masked (already at target), so the probability distribution is **renormalised
  over the verbs that remain**.

At the verified example below, the model's raw `eat` probability is `0.0073` and its raw `approach` is
the overwhelming favourite. Masking `approach` renormalises the residual mass and `eat` becomes
`0.7823` — a 100× amplification. The creature then proposes `eat` on its own parent, the validator
rejects it, and a zero-reward memory is written.

So a failed attempt is not a mistake the model chose in a considered way; it is what the residual mass
becomes when the mask removes the verb the model actually wanted. This also means that a change to the
*stored reward* acts on a probability of ~0.007 that will be renormalised again — see §9.

## 6. Verified example trace (seed 151, newborn `mochi-3`, ticks 25 → 26)

| | tick 25 (the failure) | tick 26 (the next decision) |
| --- | --- | --- |
| nearest entity | `mochi-1` at contact | `mochi-1` at contact |
| raw `eat` probability | **0.0073** | **0.0007** |
| post-mask `eat` probability | **0.7823** | 0.3378 |
| proposed | `eat` → `mochi-1` | `retreat` → `mochi-1` |
| executed / status | `wait` / `rejected_not_edible` | `retreat` / success |
| world reward | 0.0 | 0.0 |
| engram written | `eng_00000002`: verb `eat`, target `mochi-1`, cue `blue circle`, reward **0.0**, status `rejected_not_edible`, salience **0.277**, Δenergy −0.002, Δhunger +0.002 | — |
| retrieved | — | includes `eng_00000002` |

The engram from tick 25 is retrieved one tick later, and the eat probability collapses by an order of
magnitude. That collapse is *not* proof that the memory did it — the retrieved set also changes context —
but it is the shape the experiment then tests causally with a controlled replay.

## 7. Within-arm association (measured, not causal)

Rows in which the retrieved set contained a rejected-eat engram, versus rows in which it contained a
successful-eat engram:

| seed | retrieved failure memory | eat proposed while it was retrieved | median raw `eat` | retrieved success memory | eat proposed | median raw `eat` |
| --- | --- | --- | --- | --- | --- | --- |
| 151 | 3,295 rows | 76 (2.3 %) | 0.0001 | 1,411 rows | 279 (19.8 %) | 0.026 |
| 152 | 2,871 rows | 25 (0.9 %) | 0.0002 | 803 rows | 62 (7.7 %) | 0.046 |
| 155 | 2,885 rows | 100 (3.5 %) | 0.0006 | 1,524 rows | 396 (26.0 %) | 0.707 |

Of the proposals made while a failure memory was retrieved, seed 155 splits 64 same-kind / 4 food: the
creature still aims `eat` at peers far more often than at food. That is the pre-experimental hint that
whatever suppression exists is **not** target-specific — exactly the distinction the mission insists on
keeping.

**This table is confounded and must not be read as an effect.** Rows that retrieve a success memory are
rows near food after eating; rows that retrieve a failure memory are rows near a peer. The association
is produced by where the creature is, not by what it remembers. Only the counterfactual in the
experiment separates those.

## 8. The one existing "learn from failure" mechanism, and what it does not do

`MochiCausalBrain._contact_has_harmful_memory()` *does* read the status string: a retrieved memory whose
status is `rejected_not_edible` (or whose reward is negative) and whose cue matches the nearest visible
entity sets `is_known_harmful`. That flag has exactly two consequences in `OrganismActionSelector`:

1. at contact it **unmasks `APPROACH`** (so a creature can back away from something it remembers failing
   on);
2. it subtracts `w_harmful = 0.80` from the exploration probability (so it stops sampling at contact).

Neither touches `EAT`, and neither touches the target head. The creature can therefore remember that a
thing is bad and still propose eating it, because the mechanism that consumes that memory governs
locomotion and exploration, not ingestion.

## 9. What this predicts for the experiment, and what would falsify it

Because the stored reward is the one projected dimension that could carry consequence, the intervention
is well aimed. But two structural facts bound what it can do:

- the eat probability it acts on is tiny (0.0002–0.007) and is then **renormalised** by the contact mask
  (to 0.78 in the example), so a proportional change in a small number may not move the argmax;
- verb choice is **greedy argmax**, so behaviour changes only when the change crosses a decision
  boundary.

Prediction, stated before collection: the replay will show measurable sensitivity at the verb head, and
the live world will show small or no behavioural change at comparable opportunities unless the reward
change moves `eat` past another verb at contact. A failure to change behaviour would be a
**level-2-without-level-3** result: the architecture uses outcome content, but its operating point
(huge mask-induced renormalisation plus greedy choice) leaves the creature behaving as before.

## 10. Caveats that must travel with these numbers

- **Engram ids are per bank.** Every actor's bank restarts at `eng_00000000`, so any cross-actor join on
  an id alone silently merges two creatures' memories. The first run of this analysis did exactly that
  and produced an impossible trace (retrieval two ticks before the write); §6 is the corrected version,
  keyed on `(actor, id)`.
- **Three seeds, 600 decisions, one checkpoint, one world.** No actor-level independence is claimed
  across seeds; they are three runs of the same frozen weights.
- **The retrieval counts are not opportunity-matched.** §7 is an association, labelled as such.
- **Nothing here is a claim about experience.** "Failure", "rejected" and "bad" are the runtime's own
  status vocabulary, not assertions about what the creature feels.
- **Read-only throughout.** No reward was changed, no memory injected, no controller nudged; the
  intervention exists only in the separate experimental branch.
