# X′ result — a newborn perceives, walks to and eats food that began beyond eating reach (2026-10-28)

Protocol: `docs/ARM-X-PRIME-PROTOCOL-20261028.md`, committed before the geometry preflight and
before any outcome run. Seeds 141–148, arms N′ (no authored food) and X′ (one ordinary,
non-regrowing, rooted berry 1.6 m from the birth point), 600 decisions each, 16 runs, frozen
checkpoint `mvp-0.11`, `cozy-v2` care profile, **no caretaker action of any kind**.

Headline: in every one of the eight X′ worlds the newborn perceived the berry, selected it as a
target, executed genuine `approach` actions from 1.6 m — outside the 1.4 m eat reach — closed the
distance to 0.24 m and ate it at tick 28. The **approach is preference-driven** (raw `approach`
0.991–0.995, never masked); the **final bite is mask-selected** (raw `eat` 0.0060, post-mask
0.8053). Both statements matter and neither may stand in for the other.

---

## 1. Preflight (before outcomes)

Eight seeds, child's first decision only, per protocol §4. All eight passed:

| check | result |
| --- | --- |
| authored entity is food, edible, nutrition 0.40, not regrowing, not movable | 8/8 |
| distance child→berry at the first decision | **1.60 m** in 8/8 (eat reach 1.4 m) |
| berry present in the child's perception | 8/8, distance-slot rank 7 of 8 |
| topology path child→berry | 8/8 (one waypoint: same surface) |
| no obstacle within 0.2 m of the child→berry segment | 8/8 |
| founders within eat reach of the berry | **0/8** (nearest founder 3.83 m) |
| a founder ate the berry before the child's first decision | **0/8** |

## 2. Level 1 — autonomous food-seeking (per seed, then the caveat)

The chain, in decision order, for every seed (identical across seeds, see §3):

| tick | distance to berry | perceived | proposed → executed | raw `approach` | raw `eat` | post-mask `eat` | `approach` masked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 23 | **1.60 m** | yes, rank 7 | approach → approach (success) | 0.9909 | 0.0000 | 0.0000 | no |
| 24 | 1.28 m | yes | approach → approach (success) | 0.9948 | 0.0040 | 0.0000 | no |
| 25 | 0.96 m | yes | approach → approach (success) | 0.9942 | 0.0045 | 0.0045 | no |
| 26 | 0.64 m | yes | approach → approach (success) | 0.9936 | 0.0050 | 0.0050 | no |
| 27 | 0.32 m | yes | approach → approach (success) | 0.9929 | 0.0057 | 0.0057 | no |
| 28 | 0.24 m | yes | eat → eat (**success**, nutrition 0.40) | 0.9926 | **0.0060** | **0.8053** | **yes** |

The child moved 0.32 m per decision (0.4 s), from 1.60 m to 0.24 m, by its own `approach`
actions; no founder pushed or carried it, no caretaker acted, nothing was scripted.

**Level 1 as defined in the protocol (perceive → target → approach beyond reach → distance
falls → successful nutritious eat) holds in 8/8 seeds.** Arm N′ has no authored entity, so the
chain is inapplicable there.

## 3. The caveat that matters: eight worlds, not eight behavioural draws

The child's early decisions are **byte-identical across seeds**: two distinct sequences among the
eight (a peer-view difference), with the same probabilities to six decimals, the same positions,
the same distances and the same ticks. Four pairs of seeds also produce identical founder
preparation streams (141 ≡ 148, 142 ≡ 147, 143 ≡ 144, 145 ≡ 146).

So this is **one behavioural solution realised in eight worlds**, not eight independent
behavioural replicates. The claim that survives is architectural and deterministic: *this frozen
controller, given this geometry, solves the approach problem the same way every time.* A claim
like "8 out of 8 newborns learn to go to food" would be false — nothing here is learned, and the
eight are not independent.

## 4. Level 2 — episodic dependence (supported)

When the child later proposes `eat` while retrieving at least one positive eating engram (232
such decisions across the eight seeds), those exact recorded inputs were replayed read-only
through the same checkpoint. The `own` replay reproduces the recorded raw probabilities to
**5 × 10⁻⁵** (validation). Then only the numeric `reward` field of the eat engrams was set to the
real failure value:

| measure | value |
| --- | --- |
| captured rows | 232 (8 seeds) |
| rows where `eat` moves more than 0.01 | **223 / 232** |
| rows where the flip **lowers** `eat` | 223 |
| rows where it raises `eat` | 0 |
| median |Δ eat| | **0.813** |
| max |Δ eat| | 0.979 |

This is an input→output measurement on recorded inputs, not a live intervention: the organism was
never touched. It says the later `eat` decisions depend on the retrieved reward number of the
child's own meal.

## 5. What the control arm shows, and what it does not

| | N′ (no authored food) | X′ (berry 1.6 m away) |
| --- | --- | --- |
| seeds with any child meal | 3/8 | **8/8** |
| child meals (all controller-sourced) | 29 | **153** (8 authored + 145 other) |
| median first authored meal tick | — | 28 |
| contact opportunities (nearest food ≤ 1.4 m) | 1,694 | 1,418 |
| eat proposals at contact | 340 | 337 |
| exhaustion episodes | 36 | 19 |
| mean final energy | 0.212 | 0.479 |

Per seed, meals (X′ / N′): 32/0, 7/0, 32/22, 32/1, 7/0, 10/0, 10/6, 23/0.

The difference is large but **it is not skill**. Three separate things follow from the one authored
meal, and this study cannot apportion them:

1. the meal itself (8 meals that only exist because the berry was there);
2. a genuine positive eating engram, retrieved on later decisions (§4) — the episodic mechanism;
3. a changed trajectory and body state (the child eats at tick 28 with energy 0.80, then stays in
   food-rich cells; X′ even has *fewer* contact opportunities than N′ yet more meals, so plain
   supply does not explain the gap).

**Level 3 (acquired competence) is not established.** The protocol said so before the run, and the
data give no basis to promote: there is no trajectory-matched arm, no measure of improved search,
and no test away from the authored opportunity. The missing control is an arm that gives the child
the same nutrition and the same early energy **without** its own `eat` action — which would need a
caretaker feed and is therefore excluded from this study — or a supply- and trajectory-matched arm.

## 6. Confound audit (written before reading the numbers, updated after)

1. **Seeds are correlated** (§3). Effective independent behavioural draws ≈ 1–2 for the approach;
   the later divergence is real but comes after the question is already answered.
2. **The direction is fixed at `+x`.** A child that first turns left is not tested for food on its
   left; the geometry was chosen for comparability with E1b, not because the child looks that way.
3. **One authored opportunity.** After the meal there is nothing special about the world; all later
   meals are ordinary food.
4. **The bite is mask-produced.** At contact the validator masks `approach`, the remaining mass
   lands on `eat` (0.8053 of the post-mask distribution from a raw 0.0060) and the eat succeeds.
   The `eat` preference is not demonstrated — the *approach* preference is.
5. **The child's first decision happens during the paused family preparation** (pause/step), which
   is the same fixed preparation every family study uses. Rows from that phase are included in the
   analysis; excluding them would hide the first approach.
6. **Recorded birth geometry is post-warmup.** `birth_geometry` in the traces is captured after the
   22 preparation steps, so the X′ child shows x = 7.32 (it already walked 0.32 m); the true birth
   point is x = 7.00 and the distance at tick 23 was 1.60 m, which is what the preflight used.
7. **Proposals at contact are a coarse count.** The harness records the nearest-food distance and
   the proposed target but not the proposed target's distance, so "eat proposals at contact" can
   include proposals aimed elsewhere. It is not used as evidence for any claim above.
8. **Founders could have reached the berry** (declared in advance); they did not in any seed.
9. **600 decisions** bounds the later-meal comparison; a longer run would answer "does the effect
   persist" better and is out of scope tonight.
10. **Level 2 is a replay, not a lesion.** It measures the model's dependence on a recorded input;
    it does not show that the engram was the only cause of the later behaviour.

## 7. Verdict, in the protocol's three levels

- **Autonomous food-seeking: demonstrated** (8/8 worlds, one deterministic behavioural sequence) —
  the child perceives food beyond reach, targets it, walks to it and eats it, with the approach
  preference-driven and the ingestion mask-driven.
- **Episodic dependence: supported** (223/232 captured decisions move when only the retrieved
  reward number changes).
- **Acquired competence: not established**, with the missing control named.

Nothing here establishes culture, teaching, farming, intention or a learned place preference. The
world was improved; the organism was not changed; the creature's own experience did change its
later decisions.

---

Reproduction: `artifacts/arm-x-prime-20261028/harness/{collect.py,analyze_xprime.py,counterfactual.py}`,
traces packed under `artifacts/arm-x-prime-20261028/traces/arm-{N,X}/seed-*.json.gz`.
