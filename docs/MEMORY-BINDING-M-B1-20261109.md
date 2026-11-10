# M-B1 — memory-conditioned target binding: measured failure

**Date** 2026-11-09. **Evidence** `artifacts/memory-binding-20261109/mb1-g1.json`,
`mb1-g2.json` (`evidence_version = mb1-20261109/1`), protocol and amendments in
`artifacts/memory-binding-20261109/PROTOCOL.md`. Measurement primitives: the reviewed H2
harness at evidence version `h2-targetfix-20261109/1`. No `mochi/` file was modified for this
experiment; `mvp-0.11` (`03b754aa…`) is unchanged.

## 1. What was measured

A garden session (seed 42, `g1` and `g2`), run until a creature genuinely harvested a plant
(`mochi-1` ate `bush_terrace`, engram `eng_00000000`, success, reward 1.8, at t = 0.8 s). The
creature was then placed at five authored offsets (0.4–1.2 units, straddling the 1.0 reach
limit) and its distributions were measured on the **same observation** under four memory
conditions:

- `full` — natural retrieval (one engram: the harvest), EAT preference 0.934 / 0.866;
- `minus_focus` — the harvest engram removed, EAT preference 0.009 / 0.006, verb `look`;
- `replaced_failed` — the harvest engram in its own slot with **only** its outcome flipped to a
  rejection, EAT preference 0.0001, verb `look`;
- `none` — memory-blind, identical to `minus_focus`.

| arm | selected verb | selected target | pointer top slot | pointer top-3 (probability) |
| --- | --- | --- | --- | --- |
| full (g1) | `eat` | `nest` | `nest` | nest 0.883 · bush_terrace 0.106 · mochi-2 0.009 |
| minus_focus | `look` | `nest` | `nest` | nest 0.991 · bush_terrace 0.009 · padding 0.000 |
| none | `look` | `nest` | `nest` | nest 0.991 · bush_terrace 0.009 · padding 0.000 |
| replaced_failed | `look` | `green_herb` | `green_herb` | green_herb 0.696 · mochi-2 0.210 · bush_terrace_2 0.081 |

The same pattern holds in `g2` (full EAT 0.8661, blind 0.006, replaced 0.0001) and at every
offset. At offset 1.2 (outside reach) the pointer's first choice under `full` is the peer
`mochi-2` — still never the plant.

## 2. Gate results

| gate | claim | result | evidence |
| --- | --- | --- | --- |
| G1 | an experience changes a decision about the appropriate perceived target | **FAIL 0/10** | memory makes EAT the verb, but the pointer's first choice is the nest (or a peer at 1.2 units), never the remembered plant |
| G2 | removing the experience changes the prediction | pass 10/10 | verb TV 0.925–0.941 (g1) / 0.860–0.886 (g2), target TV 0.104–0.174 at offsets 0.4–1.0 (0.002 at 1.2), verb flips `eat`→`look` |
| G3 | replacing only the outcome changes it in the expected direction | pass 10/10 | EAT 0.934 → 0.0001 (g1), 0.866 → 0.0001 (g2); target leaves the bush entirely |
| G4 | a memory-blind control cannot reproduce it | pass 10/10 | blind is identical to `minus_focus`; full vs blind verb TV 0.925–0.941 (g1), 0.860–0.886 (g2) |
| G5 | other targets' failures do not suppress successful eating | pass 10/10, **vacuous** | EAT stays selected (0.93 / 0.87), but `other_target_rejections_retrieved` is **0 at every placement**: the bank at these probes held only the harvest engram, so the gate never exercised its condition |
| G6 | the effect persists long enough to matter | **FAIL 0/2** | at 120 s the harvest engram is no longer retrieved (`bank_size` 50 in g1, 5 in g2), `full` vs `none` verb TV falls to 0.022 |
| G7 | save/load preserves memory identity and behaviour | pass | `bank.to_dict() → from_dict()`: ids preserved, max vector difference 0.0, verb and target distributions bit-identical |
| G8 | independent creatures share no autobiographical engrams | pass | the second creature's bank contains only ids it wrote itself; the first creature's harvest engram is absent |

**Verdict: the frozen controller does not satisfy the declared binding gates.** Two independent
failures, and they are different problems:

1. **Binding (G1).** Memory strongly conditions the *verb*; it weakly conditions the *pointer
   distribution* (target TV 0.104–0.174 up to 1.0 units, 0.002 at 1.2, the plant rises from
   0.009 to 0.106–0.121); it does not make the remembered object the pointer's choice.
2. **Retention (G6).** Even where binding would be measurable, the engram is gone within
   120 s: it is evicted after ~50 further writes (bank capacity 50, weakest-trace eviction), long
   before the 35 s regrowth would matter in play. At 120 s `full` and `none` are almost identical.

## 3. Why the binding failure is structural, not a tuning problem

`EngramContent` carries `target_id` and `social_context` as **metadata**
(`mochi/memory/engram.py`), and `to_vector()` projects 24 numbers: 11 perceptual + 4 body +
6 verb one-hot + 3 outcome. The identifier is not among them. The memory slots therefore carry
*what the cue looked like, what was done, and how it turned out* — never *which object it was*.
The pointer head is conditioned on the same shared prefix as the verb head, so the only route
from a remembered object to the pointer is the perceptual vector, which is cue-level (shape,
colour, relative geometry) and cannot distinguish two same-cue entities.

That is exactly what the numbers show: the pointer reads the outcome dimensions (flipping the
outcome moves it to TV 0.997) and it is nudged by the perceptual similarity of the memory to the
current cue (target TV 0.17 toward the plant), but it has no channel that says "this experience
was about *that* object". Raising the EAT preference without a target is what produces the
observed false EAT at the nest — `rejected_not_edible` — which is the behavioural symptom the
mission opened with.

The later H2 probe shows a partial exception worth keeping in view: at bank = 50 the *masked*
selection can land EAT on the bush (`full` and `replaced` both select `eat@bush_terrace`) while
the pointer's raw top slot is a peer. That is the target-validity mask (reachability, edibility)
doing the work, not memory binding the pointer. Any future claim about binding must report the
raw pointer ranking and the masked selection separately, as this harness does.

## 3b. Failure information is global, not target-specific

The same measurement answers the third memory problem directly. When the retrieved harvest engram
is replaced by a version whose **only** difference is that the stored outcome says the plant was
`rejected_not_edible` (perceptual vector, verb, target metadata and retrieval key identical), the
distributions at the same observation become:

| quantity | `full` (success) | `replaced_failed` (failure) | `none` (blind) |
| --- | --- | --- | --- |
| raw EAT | 0.9344 | **0.0001** | 0.009 |
| masked EAT | 0.9442 | 0.1281 | 0.0249 |
| pointer P(nest) | 0.8828 | **0.0000** | 0.9905 |
| pointer P(bush_terrace) — the plant that failed | 0.1063 | **0.0110** | 0.0094 |
| pointer P(green_herb) — an unrelated plant | 0.0000 | **0.6960** | 0.0000 |
| `is_known_harmful` | false | false | false |

Read precisely: one failed experience suppresses EAT for **every** target (raw 0.0001) rather than
making that specific object unattractive — the failed plant's own probability falls back to exactly
the memory-blind level (0.0110 vs 0.0094), i.e. the memory stops supporting it but does not penalise
it, and the pointer's mass jumps to an unrelated plant and away from the nest. There is no
target-level "avoid this" signal anywhere in the measurement, and no gating flag is set either
(`is_known_harmful` stays false, so the suppression comes from the outcome dimensions themselves).

This is the behavioural symptom the mission opened with, measured: a failure is not information
about *which object* failed; it is a global brake plus a pointer perturbation that has nothing to
do with the failed object. Any correction must produce a target-level penalty (the object's own
probability below both the success level and the blind level) and must not suppress EAT at other
targets; both are checkable against this table.

## 4. Minimal architectural change indicated by these measurements

Not a constant, not more training on the same tensors. The smallest change that addresses both
failures:

1. **A memory→target channel.** Project engram target identity into a slot-aligned signal the
   pointer can consume — e.g. a per-retrieved-memory pointer bias over currently perceived
   entity slots, or pointer supervision that pairs a retrieved engram with the entity slot whose
   cue matches. This is the only way "which object" can reach the pointer; adding it to the 24-d
   vector would also make retrieved memories distinguishable by target, which they currently are
   not (H2 measured pairwise cosine 1.00 across 50 rejection engrams).
2. **A retention rule that keeps outcome-distinct memories.** §4b below measures the write
   path directly: a single success is pushed out after 50 later writes, at sim 24.0 s, and the
   plant regrows at 35 s — the memory is gone *before the world makes the question askable*.
   A deduplicating write path (one trace per (target, verb, outcome bucket), strength updated on
   repeat) keeps the success and every other target's failure without raising capacity.

Both changes are architectural and must be evaluated against the same eight gates, with the
same matched observations, before any claim is made. This experiment is the baseline those gates
run against.

## 5. Retention: measured against the real write stream (§4b)

Two further measurements, both read-only (`artifacts/memory-binding-20261109/retention-g1.json`,
`consolidation-g1.json`), on the same garden session and seed.

**When the success is lost.** In an unmolested 120 s run the harvest trace
(`eng_00000000`, `bush_terrace`, `eat`, success, reward 1.8, written at sim 0.8 s) leaves the
bank at **sim 24.0 s**, after 50 later writes — the bank's capacity is 50 and the eviction rule
is lowest strength, ties oldest first. The plant regrows at 35.0 s. The creature therefore
forgets the meal before the same plant can be eaten again.

**What consolidation does.** At sim 86.4 s the runtime's sleep consolidation
(pre-consolidation bank 50) reported `merged_count 45, remaining_count 5`. Reproducing the
bank's own cluster rule over the snapshot gives three clusters, all of which merged **only
traces of the same target** (`nest`×39 → `eng_00000005`, `bush_terrace_2`×7 → `eng_00000044`,
`nest`×2 → `eng_00000045`): `target_identity_lost` is false for every cluster in this run. So
consolidation is not, here, what destroys the success — capacity eviction at 24.0 s already did
that — and it does not merge across different targets in this configuration. It remains a
risk in principle (the merge predicate compares verb and outcome-delta signs but never
`target_id`), just not an observed defect at this bank state.

**Would deduplication fix retention, and at what cost?** Replaying the recorded 55-write stream
through four policies:

| policy | bank size | harvest present | harvest in top-4 | other targets' failures kept | duplicate writes merged |
| --- | --- | --- | --- | --- | --- |
| `current` (capacity 50, weakest eviction) | 50 | **no** | no | 3 of 3 | 0 |
| `dedup_target` (key: target, verb, outcome bucket) | 6 | yes (rank 0) | yes | 3 of 3 | 49 |
| `dedup_cue` (key: cue, verb, outcome bucket) | 7 | yes (rank 0) | yes | 3 of 3 | 48 |
| `capacity_200` | 55 | yes (rank 0) | yes | 3 of 3 | 0 |

Deduplication keeps the success **and** all three other targets' rejection traces, at six
traces instead of fifty — it is not a capacity increase, and it does not destroy negative
evidence. A capacity raise to 200 also keeps it here, but only defers the problem: the write
rate is ~55 traces per 120 s, so any fixed capacity fills again.

**Limits of this replay.** It models the insert/eviction rule only, not strength decay or sleep
consolidation; it is a mechanism probe, not a runtime change. `dedup_cue` did not merge the two
plants' traces in this run because their cues differ, so the risk that a cue-keyed dedup merges
same-cue different-target evidence is **not** exercised here — the H2 identical-vector finding
applies to repeated writes about one target, and a cue-keyed policy would need its own
counterfactual before use. The measured recommendation is therefore `dedup_target`, keyed on
the identity the memory already stores as metadata, with `target_id` compatibility required in
`_merge_compatible` before consolidation is trusted not to relabel a success.

## 6. Confound audit

- **Nest bias vs no binding are indistinguishable here.** The nest is large, near and present in
  every frame; a pointer that simply prefers the nest would produce these numbers without any
  binding mechanism. Both readings predict the same measurement, so neither is claimed as a
  mechanism — only the failure of G1 is claimed.
- **`replaced_failed` changes the outcome dims of the vector**, not `target_id` metadata, so G3
  is evidence about the outcome representation, not about the identifier channel.
- **`none` also removes external gating.** Gating was inactive (`is_known_harmful` false) in the
  primary probes, so in practice the `full`-vs-`none` contrast is a memory-prefix contrast;
  `minus_focus` isolates the focus memory's contribution and matches `none` exactly.
- **One seed, one harvest, two garden modes.** The effect is deterministic at these
  observations; that is not a population estimate, and no rate here is a proportion of
  independent trials.
- **The harness itself was corrected once.** The first execution compared top-1 entities for G2
  and G4 (which measures binding, not distribution change) and required a frozen second-creature
  bank (impossible for an autonomous creature). That run is kept as `mb1-g1-smoke.json`,
  annotated as defect evidence; the correction is protocol amendment A1, written before the
  reported run. G1, G3, G5–G7 are unchanged by it.
- **The "expected direction" in G3 was declared as "EAT preference falls and/or the target
  marks harmful"**, which the flipped outcome satisfies by collapsing EAT. That is a real
  effect, but it does not show an alternative target being *chosen*; the pointer moves to a
  different entity (`green_herb`), which is not the plant either.

## 7. Reproduce

```
cd /tmp/wt-int   # or any worktree of integration/organism-foundations-20261109
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
/home/anicka/playground/mochlings/.venv/bin/python \
  artifacts/memory-binding-20261109/harness/memory_binding.py \
  --garden-mode g1 --seed 42 --out artifacts/memory-binding-20261109/mb1-g1.json
# exit code 0 = all gates pass, 2 = a declared gate failed (this run: 2)
```

Runtime ≈ 1 minute per mode on CPU (900 s simulated, 10 placements, 4 conditions).

```
# retention probe (records one real 120 s write stream, then replays policies offline)
PYTHONPATH=. python artifacts/memory-binding-20261109/harness/retention_probe.py \
    --garden-mode g1 --seed 42 --out artifacts/memory-binding-20261109/retention-g1.json
# consolidation audit (snapshots the bank around the first sleep consolidation)
PYTHONPATH=. python artifacts/memory-binding-20261109/harness/consolidation_audit.py \
    --garden-mode g1 --seed 42 --out artifacts/memory-binding-20261109/consolidation-g1.json
```
