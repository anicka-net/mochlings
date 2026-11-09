# M-B1 — memory-conditioned target binding (protocol)

**Written** 2026-11-09, before the corrected run. **Measurement only.** No `mochi/` change,
no constant tuning, no retraining, no checkpoint change.

## Question

After a genuine successful harvest, does the creature's decision at a *fixed* observation
select EAT **on the perceived plant it remembers**, and does that selection depend on the
remembered experience rather than on the visual arrangement?

This is the first half of the mission's memory priority (problem A: action and target are
poorly bound). It is not a test of learning, not a test of "understanding", and not a test of
the garden as a mechanic.

## Why this is the cheapest decisive test

The frozen controller receives one shared prefix (body, entities, caretaker, working state,
4 memory slots, text) and produces a verb head and a pointer head. The remembered experience
enters only through the 4 memory slots. Therefore:

- if the verb changes with memory present vs absent but the pointer does not move toward the
  remembered object, memory reaches the verb head only — the binding problem;
- if the pointer moves but the top-1 is not the remembered object, the pointer is
  memory-sensitive but not memory-*conditioned* on the right object;
- if the pointer's top-1 is the remembered object and the blind arm's is not, binding exists.

`EngramContent` carries `target_id` as **metadata**; `to_vector()` (24-d: 11 perceptual +
4 body + 6 verb one-hot + 3 outcome) excludes it. So the controller has no numeric channel for
"which object this experience was about" unless the pointer head learns it from the perceptual
vector, which is cue-level, not identity-level. The experiment measures whether that happens.

## Conditions (same observation, one forward pass each)

| arm | memory supplied |
| --- | --- |
| `full` | the creature's natural retrieval |
| `minus_focus` | natural retrieval with every engram whose `target_id` is the remembered plant removed |
| `replaced_failed` | the retrieved plant engram, same slot and rank, **only** its recorded outcome flipped to `rejected_not_edible` (reward 0, zero deltas) |
| `none` | memory-blind (prefix zeroed, gating inactive) |

Measurement primitives are the reviewed H2 harness (`artifacts/garden-h2-20261104/harness/
h2_ablation.py`, evidence version `h2-targetfix-20261109/1`): one measurement contract, imported
rather than copied.

## Matched observations

Five authored placements at 0.4/0.6/0.8/1.0/1.2 units from the plant, on the nest side; the
observation is taken **after** placement, so body state, tick, entity set, peer positions and
text context are identical across arms. Offsets span inside and outside the 1.0 reach limit.

## Gates

| gate | claim | criterion |
| --- | --- | --- |
| G1 | an experience changes a subsequent decision about the appropriate perceived target | `full` selects EAT **and** the pointer head's top slot is the perceived plant; the memory-blind arm's top slot is not that plant |
| G2 | removing that experience changes the prediction | the experience was retrieved, and removing it moves the verb **and** the target distribution (TV > 0) |
| G3 | counterfactually replacing the experience changes the prediction in the expected direction | flipping only the outcome lowers the EAT preference and/or marks the target harmful |
| G4 | a memory-blind control cannot reproduce the result from appearance | memory-blind differs from `full` (verb TV > 0 or target TV > 0) |
| G5 | failure information does not indiscriminately suppress successful eating | with rejections for *other* targets retrieved, EAT is still the selected verb with preference > 0.5 |
| G6 | the effect persists long enough to matter | after the world continues to 120 s, the experience is still retrieved and `full` still differs from `none` |
| G7 | save/load preserves memory identity and behaviour | `bank.to_dict() -> from_dict()` keeps ids and vectors (max \|Δ\| < 1e-6) and reproduces `full` verb and target distributions exactly |
| G8 | independent creatures do not exchange autobiographical engrams | every engram in the second creature's bank is one it wrote itself; the first creature's harvest engram is not in that bank |

## Decision rule

A gate passes only if it holds at **every** placement (G1–G5), or in the single instance for
G6–G8. If any gate fails, the verdict is a **recorded failure of the frozen controller**, and the
report names the minimal architectural change the measurements point to. A partial pass is
reported as a partial pass; no gate is dropped or redefined after seeing results.

## Amendment A1 — 2026-11-09, written before the corrected run

The first execution of this harness (kept as `mb1-g1-smoke.json`, annotated as defect evidence)
scored three gates against criteria that did not match their claim:

1. **G2** required the top-1 **entity** to change. That is what G1 tests; G2 claims the
   distribution changed. Corrected to require a change in the verb and target distributions.
2. **G4** required the top-1 entity to differ. A shared top-1 is the *binding failure* G1
   reports, not evidence that the blind arm reproduced the decision. Corrected to require any
   difference between `full` and `none`.
3. **G8** required the second creature's bank digest to stay unchanged. That is unsatisfiable
   for an autonomous creature, which fills its own bank from its own decisions during the run.
   Corrected to the actual claim: the bank contains only engrams that creature wrote.
   `EngramMemoryBank.allocate_id` restarts per bank, so an engram id is a per-bank local id, not
   a global identity; creature identity must be carried alongside it.

G1, G3, G5–G7 are unchanged. The smoke run's G1/G3/G5–G7 results are unchanged by the amendment.

## Confounds recorded before the run

- The plant cue is fixed by the garden; "held-out appearance" is therefore limited to the two
  plants and the offsets. A positive binding result would still require a cue-held-out test
  before being called general.
- The pointer head's top-1 slot can be the nest because the nest is a large, near, familiar
  object in every frame; a "nest bias" is indistinguishable from a "no target binding" result
  here. Both are recorded as the same measurement, and neither is claimed as a mechanism.
- The memory-blind arm also removes external gating, so a `full`-vs-`none` difference includes
  gating effects. `minus_focus` (memory present, focus memory removed) separates the focus
  memory's contribution from the presence of memory in general.
- The flipped-outcome engram changes the outcome dims of the 24-d vector; it is not a pure
  metadata intervention. Any G3 result is about the *outcome* representation, not about
  `target_id` metadata.

# Amendment A2 — retention addendum (2026-11-09, after the gate run)

The gate run measured G6 as a failure (`0/2`: at 120 s the harvest engram is no longer
retrieved). G6 says *that* the effect does not persist; it does not say *why*. Two read-only
probes were added to answer the mechanism question without changing the runtime, and they do
not alter any gate, threshold or reported result above.

## §6 Retention probe (`harness/retention_probe.py`)

Records the primary creature's **real** write stream for 120 s of the same garden session, then
replays that stream under four retention policies offline:

- `current` (capacity 50, evict lowest strength, ties oldest) — control, must reproduce the
  measured loss;
- `dedup_target` — a write whose `(target_id, action_verb, outcome bucket)` already exists
  reinforces that trace (`strength = min(1.0, strength + 0.05)`, timestamp updated) instead of
  appending;
- `dedup_cue` — the same, keyed only on what the neural vector contains (rounded perceptual
  features, verb, outcome bucket), to expose the risk of merging two same-cue objects;
- `capacity_200` — a plain capacity raise, for comparison.

Reported per policy: bank size, whether the harvest trace is present, whether it is inside the
top-4 the controller reads, how many other targets' `eat`-failure traces survive, and how many
writes were merged. The replay models the insert/eviction rule only — not strength decay and not
sleep consolidation — and is declared as a mechanism probe, not a runtime change.

## §7 Consolidation audit (`harness/consolidation_audit.py`)

Snapshots the bank immediately before and after each real `sleep_consolidate()` call, reproduces
the bank's own cluster rule over the snapshot (cosine ≥ 0.95 and `_merge_compatible`: same verb,
same outcome-delta signs), and reports for every merged cluster whether it spanned more than one
`target_id` and which target the surviving representative carries. The claim tested is narrow:
the merge predicate never compares `target_id`, so a merged cluster is the one place a success
could be relabelled with another object's identity.

Neither probe introduces a constant to tune and neither changes `mochi/`.
